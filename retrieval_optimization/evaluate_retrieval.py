import os
import json
import pandas as pd
from typing import Dict, List, Tuple
from tqdm import tqdm

from beir.retrieval.evaluation import EvaluateRetrieval


from settings import *
from data_loader import DataLoader
from retrieval_strategies import RetrieverFactory


class RetrievalEvaluator:
    """Retrieval Evaluator"""

    def __init__(self):
        # Load SciFact dataset (switch to FiQA)
        self.loader = DataLoader()
        # self.corpus, self.queries, self.qrels = self.loader.load_scifact_data()
        self.corpus, self.queries, self.qrels = self.loader.load_fiqa_data()
        self.documents = self.loader.convert_beir_to_llamaindex_docs(self.corpus)

        # Evaluator
        self.evaluator = EvaluateRetrieval()

        # Store results
        self.results = []

        # Ensure results directory exists
        os.makedirs(RESULTS_DIR, exist_ok=True)

    def evaluate_single_config(
        self,
        retriever_type: str,
        use_reranker: bool,
        retrieve_k: int,
        rerank_k: int,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> Dict:
        """Evaluate a single configuration"""

        config_name = retriever_type.upper()
        if use_reranker:
            config_name += "+Reranker"

        print(f"\nEvaluating {config_name} (retrieve_k={retrieve_k}, rerank_k={rerank_k})")

        try:
            # Create retriever
            retriever = RetrieverFactory.create_retriever(
                retriever_type,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )

            # Set reranker
            if use_reranker:
                retriever.set_reranker()

            # Build index
            retriever.build_index(self.documents)

            # Perform retrieval
            retrieval_results: Dict[str, Dict[str, float]] = {}

            for qid, query in tqdm(self.queries.items(), desc=f"Retrieving {config_name}"):
                try:
                    # Retrieve documents
                    results = retriever.retrieve(query, top_k=retrieve_k)

                    # Rerank if enabled
                    if use_reranker and len(results) > 0:
                        results = retriever.rerank(query, results, top_k=rerank_k)
                    else:
                        results = results[:rerank_k]

                    # Convert to {doc_id: score}
                    doc_scores = {doc_id: float(score) for doc_id, _, score in results}
                    retrieval_results[qid] = doc_scores

                except Exception as e:
                    print(f"Error processing query {qid}: {e}")
                    retrieval_results[qid] = {}

            # Evaluate (only current rerank_k)
            eval_k_values = [rerank_k] if isinstance(rerank_k, int) else list(rerank_k)
            ndcg, _map, recall, precision = self.evaluator.evaluate(
                self.qrels, retrieval_results, eval_k_values
            )

            # Compute MRR
            mrr_scores = self.calculate_mrr(self.qrels, retrieval_results, eval_k_values)

            # Collect results
            result = {
                "retriever_type": retriever_type,
                "use_reranker": use_reranker,
                "config_name": config_name,
                "retrieve_k": retrieve_k,
                "rerank_k": rerank_k,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            }

            for k in eval_k_values:
                k_str = str(k)
                result[f"ndcg@{k}"] = round(ndcg[f"NDCG@{k_str}"], 4)
                result[f"map@{k}"] = round(_map[f"MAP@{k_str}"], 4)
                result[f"recall@{k}"] = round(recall[f"Recall@{k_str}"], 4)
                result[f"precision@{k}"] = round(precision[f"P@{k_str}"], 4)
                result[f"mrr@{k}"] = round(mrr_scores[f"MRR@{k}"], 4)

            print(f" {config_name} completed (retrieve_k={retrieve_k}, rerank_k={rerank_k}):")
            main_k = eval_k_values[-1]
            print(f"   NDCG@{main_k}: {result[f'ndcg@{main_k}']:.4f}")
            print(f"   Recall@{main_k}: {result[f'recall@{main_k}']:.4f}")
            print(f"   MAP@{main_k}: {result[f'map@{main_k}']:.4f}")
            print(f"   MRR@{main_k}: {result[f'mrr@{main_k}']:.4f}")

            return result

        except Exception as e:
            print(f"Failed to evaluate {config_name}: {e}")
            return None

    def calculate_mrr(self, qrels: Dict, results: Dict, k_values: List[int]) -> Dict:
        """Compute MRR metric"""
        mrr_scores = {}

        for k in k_values:
            reciprocal_ranks = []

            for qid in qrels.keys():
                if qid in results:
                    relevant_docs = set(qrels[qid].keys())
                    retrieved_docs = list(results[qid].keys())[:k]

                    for rank, doc_id in enumerate(retrieved_docs, 1):
                        if doc_id in relevant_docs:
                            reciprocal_ranks.append(1.0 / rank)
                            break
                    else:
                        reciprocal_ranks.append(0.0)
                else:
                    reciprocal_ranks.append(0.0)

            mrr_scores[f"MRR@{k}"] = (
                sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0
            )

        return mrr_scores

    def save_results(self):
        """Save all results"""
        results_file = os.path.join(RESULTS_DIR, "retrieval_evaluation_results.json")

        def round_floats(obj):
            if isinstance(obj, float):
                return round(obj, 4)
            elif isinstance(obj, dict):
                return {k: round_floats(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [round_floats(v) for v in obj]
            return obj

        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(round_floats(self.results), f, indent=2, ensure_ascii=False)
        print(f"Saved aggregated results to {results_file}")

    def analyze_results(self):
        """Find and save the best configuration"""
        if not self.results:
            print("No results to analyze")
            return

        print("\nAnalyzing retrieval evaluation results...")

        df = pd.DataFrame(self.results)

        # Dynamically find ndcg@* columns and select best
        ndcg_columns = [c for c in df.columns if c.startswith("ndcg@") and df[c].notna().any()]
        if not ndcg_columns:
            print("No NDCG columns found, skip best-config selection.")
            self.save_results()
            return

        best_ndcg_value = -1
        best_row = None
        best_k = None
        for col in ndcg_columns:
            max_v = df[col].max()
            if max_v > best_ndcg_value:
                best_ndcg_value = max_v
                best_row = df.loc[df[col].idxmax()]
                best_k = int(col.split("@")[-1])

        if best_row is not None:
            print(f"\nBest configuration (based on NDCG@{best_k}):")
            print(f"   Strategy: {best_row['config_name']}")
            print(f"   Retrieve K: {best_row['retrieve_k']}")
            print(f"   Rerank K: {best_row['rerank_k']}")
            print(f"   Chunk Size: {best_row['chunk_size']}, Overlap: {best_row['chunk_overlap']}")
            print(f"   NDCG@{best_k}: {best_ndcg_value:.4f}")
            print(f"   Recall@{best_k}: {best_row[f'recall@{best_k}']:.4f}")
            print(f"   MAP@{best_k}: {best_row[f'map@{best_k}']:.4f}")
            print(f"   MRR@{best_k}: {best_row[f'mrr@{best_k}']:.4f}")

            # Save best config
            best_config_file = os.path.join(RESULTS_DIR, "best_retrieval_config.json")
            payload = {
                "retriever_type": best_row["retriever_type"],
                "use_reranker": bool(best_row["use_reranker"]),
                "retrieve_k": int(best_row["retrieve_k"]),
                "rerank_k": int(best_row["rerank_k"]),
                "chunk_size": int(best_row["chunk_size"]),
                "chunk_overlap": int(best_row["chunk_overlap"]),
                "performance": {
                    f"ndcg@{best_k}": round(float(best_ndcg_value), 4),
                    f"recall@{best_k}": round(float(best_row[f"recall@{best_k}"]), 4),
                    f"map@{best_k}": round(float(best_row[f"map@{best_k}"]), 4),
                    f"mrr@{best_k}": round(float(best_row[f"mrr@{best_k}"]), 4),
                },
            }
            with open(best_config_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            print(f"Saved best config to {best_config_file}")

        # Save full results as well
        self.save_results()


# Evaluation of top-k
if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    evaluator = RetrievalEvaluator()
    chunk_size = 256
    chunk_overlap = 20

    configurations = [
        (30, 3),
        (30, 5),
        (30, 7),
    ]

    evaluator.results = []
    for retrieve_k, rerank_k in configurations:
        result = evaluator.evaluate_single_config(
            retriever_type="bge",
            use_reranker=True,
            retrieve_k=retrieve_k,
            rerank_k=rerank_k,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if result:
            evaluator.results.append(result)
            evaluator.save_results()  # save after each run

    evaluator.analyze_results()



# if __name__ == "__main__":
#     evaluator = RetrievalEvaluator()

#     # Test six combinations of BGE, BM25, DPR × {without reranker, with reranker}
#     retriever_types = ["bge", "bm25", "dpr"]
#     reranker_options = [False, True]

#     for retriever_type in retriever_types:
#         for use_reranker in reranker_options:
#             try:
#                 result = evaluator.evaluate_single_config(
#                     retriever_type=retriever_type,
#                     use_reranker=use_reranker,
#                     retrieve_k=100,
#                     rerank_k=10
#                 )
#                 if result:
#                     evaluator.results.append(result)
#             except Exception as e:
#                 print(f"{retriever_type.upper()} ({'reranker' if use_reranker else 'no reranker'}) failed: {e}")

#     # Summary
#     evaluator.analyze_results()
