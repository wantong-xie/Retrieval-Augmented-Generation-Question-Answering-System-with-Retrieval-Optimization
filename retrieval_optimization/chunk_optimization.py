import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict
from tqdm import tqdm
import pandas as pd

from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from beir.retrieval.evaluation import EvaluateRetrieval
from sentence_transformers import CrossEncoder

from settings import *
from data_loader import DataLoader


class ChunkOptimizer:
    """Chunk parameter optimizer"""

    def __init__(self, dataset: str = "scifact"):
        if dataset not in {"scifact", "fiqa"}:
            raise ValueError("Unsupported dataset. Choose from {'scifact', 'fiqa'}")
        self.dataset = dataset

        Settings.embed_model = HuggingFaceEmbedding(
            model_name=EMBEDDING_MODEL,
            device=DEVICE
        )
        self.reranker = CrossEncoder(RERANKER_MODEL, device=DEVICE)

        self.corpus, self.queries, self.qrels = None, None, None
        self.results = []

    def _load_dataset(self):
        if self.corpus is not None and self.queries is not None:
            return

        loader = DataLoader()
        if self.dataset == "scifact":
            print(" Loading SciFact dataset for chunk optimization...")
            self.corpus, self.queries, self.qrels = loader.load_scifact_data()
        elif self.dataset == "fiqa":
            print(" Loading FiQA dataset for chunk optimization...")
            self.corpus, self.queries, self.qrels = loader.load_fiqa_data()

    def build_index_with_chunks(self, chunk_size: int, chunk_overlap: int) -> VectorStoreIndex:
        print(f" Building index with chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
        text_splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        # SciFact / FiQA (BEIR format)
        documents = DataLoader.convert_beir_to_llamaindex_docs(self.corpus)

        nodes = []
        for doc in documents:
            doc_nodes = text_splitter.get_nodes_from_documents([doc])
            for node in doc_nodes:
                node.metadata.update(doc.metadata)
            nodes.extend(doc_nodes)

        print(f" Created {len(nodes)} chunks from {len(documents)} documents")
        index = VectorStoreIndex(nodes, show_progress=True)
        return index

    def evaluate_chunk_config(self, chunk_size: int, chunk_overlap: int,
                              top_k_retrieve: int = 100, top_k_rerank: int = 10) -> Dict:
        print(f"\n Evaluating chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
        self._load_dataset()  # Ensure dataset is loaded
        index = self.build_index_with_chunks(chunk_size, chunk_overlap)
        retriever = index.as_retriever(similarity_top_k=top_k_retrieve)

        retrieval_results = {}

        for qid, query in tqdm(self.queries.items(), desc="Retrieving + Reranking"):
            nodes = retriever.retrieve(query)
            docs = []
            for node in nodes:
                doc_id = node.metadata.get("doc_id", node.metadata.get("file_name", node.node_id).replace(".txt", ""))
                docs.append((doc_id, node.text))

            if len(docs) > 0:
                pairs = [[query, doc_text] for _, doc_text in docs]
                scores = self.reranker.predict(pairs)
                sorted_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)[:top_k_rerank]
                doc_scores = {doc_id: float(score) for ((doc_id, _), score) in sorted_docs}
                retrieval_results[qid] = doc_scores
            else:
                retrieval_results[qid] = {}

        evaluator = EvaluateRetrieval()
        ndcg, _map, recall, precision = evaluator.evaluate(self.qrels, retrieval_results, EVAL_K_VALUES)
        mrr_scores = evaluator.evaluate_custom(self.qrels, retrieval_results, metric="mrr", k_values=EVAL_K_VALUES)

        result = {
            'dataset': self.dataset,
            'chunk_size': chunk_size,
            'chunk_overlap': chunk_overlap,
            'top_k_retrieve': top_k_retrieve,
            'top_k_rerank': top_k_rerank
        }

        for k in EVAL_K_VALUES:
            k_str = str(k)
            result[f'ndcg@{k}'] = ndcg[f'NDCG@{k_str}']
            result[f'map@{k}'] = _map[f'MAP@{k_str}']
            result[f'recall@{k}'] = recall[f'Recall@{k_str}']
            result[f'precision@{k}'] = precision[f'P@{k_str}']
            result[f'mrr@{k}'] = mrr_scores[f'MRR@{k_str}']

        return result

    def run_chunk_optimization(self):
        print(f" Starting chunk optimization experiments for {self.dataset.upper()}...")

        self._load_dataset()  # Load dataset before running experiments

        for chunk_size in CHUNK_SIZES:
            for chunk_overlap in CHUNK_OVERLAPS:
                try:
                    result = self.evaluate_chunk_config(chunk_size, chunk_overlap)
                    self.results.append(result)
                    self.save_results()

                    print(f" --chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
                    print(f"   NDCG@10: {result.get('ndcg@10', 0):.4f}")
                    print(f"   Recall@10: {result.get('recall@10', 0):.4f}")
                    print(f"   MAP@10: {result.get('map@10', 0):.4f}")
                    print(f"   MRR@10: {result.get('mrr@10', 0):.4f}")

                except Exception as e:
                    print(f" Error with chunk_size={chunk_size}, chunk_overlap={chunk_overlap}: {e}")

        self.analyze_results()

    def save_results(self):
        os.makedirs(RESULTS_DIR, exist_ok=True)  # ensure dir exists
        results_file = os.path.join(RESULTS_DIR, f"chunk_optimization_results_{self.dataset}.json")
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)

    def load_and_plot_results(self):
        """Load saved results and generate plots"""
        results_file = os.path.join(RESULTS_DIR, f"chunk_optimization_results_{self.dataset}.json")
        if not os.path.exists(results_file):
            print(f"Error: Results file not found at {results_file}")
            return
        
        with open(results_file, 'r', encoding='utf-8') as f:
            self.results = json.load(f)
            
        print(f"Successfully loaded {len(self.results)} results from {results_file}")
        
        df = pd.DataFrame(self.results)
        self.plot_results(df)

    def analyze_results(self):
        if not self.results:
            print(" No results to analyze")
            return

        print(f"\n Analyzing chunk optimization results for {self.dataset.upper()}...")
        df = pd.DataFrame(self.results)
        best_config = df.loc[df['ndcg@10'].idxmax()]
        print(f"\n Best configuration for {self.dataset.upper()}:")
        print(f"   Chunk Size: {best_config['chunk_size']}")
        print(f"   Chunk Overlap: {best_config['chunk_overlap']}")
        print(f"   NDCG@10: {best_config['ndcg@10']:.4f}")
        print(f"   Recall@10: {best_config['recall@10']:.4f}")
        print(f"   MAP@10: {best_config['map@10']:.4f}")
        print(f"   MRR@10: {best_config['mrr@10']:.4f}")

        self.plot_results(df)

        best_config_file = os.path.join(RESULTS_DIR, f"best_chunk_config_{self.dataset}.json")
        with open(best_config_file, 'w', encoding='utf-8') as f:
            json.dump({
                'dataset': self.dataset,
                'chunk_size': int(best_config['chunk_size']),
                'chunk_overlap': int(best_config['chunk_overlap']),
                'performance': {
                    'ndcg@10': float(best_config['ndcg@10']),
                    'recall@10': float(best_config['recall@10']),
                    'map@10': float(best_config['map@10']),
                    'mrr@10': float(best_config['mrr@10'])
                }
            }, f, indent=2)

    def plot_results(self, df: pd.DataFrame):
        sns.set_theme(style="whitegrid")
        sns.set_palette("Paired")
        metrics = ['ndcg@10', 'recall@10', 'map@10', 'mrr@10']
        titles = ['NDCG@10', 'Recall@10', 'MAP@10', 'MRR@10']

        fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        for i, (metric, title) in enumerate(zip(metrics, titles)):
            ax = axes[i // 2, i % 2]
            pivot_data = df.pivot(index='chunk_overlap', columns='chunk_size', values=metric)
            sns.heatmap(
                pivot_data, annot=True, fmt='.4f',
                cmap="YlGnBu",
                ax=ax
            )
            ax.set_title(f'Effect of Chunk Size and Overlap on {title} ({self.dataset.upper()})',
                         fontsize=14, fontweight='bold')
            ax.set_xlabel('Chunk Size', fontsize=11)
            ax.set_ylabel('Chunk Overlap', fontsize=11)

        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f'chunk_optimization_heatmap_{self.dataset}.png'),
                    dpi=300, bbox_inches='tight')
        plt.show()

        fig, ax = plt.subplots(1, 1, figsize=(14, 8))
        df['config'] = df['chunk_size'].astype(str) + '&' + df['chunk_overlap'].astype(str)
        x = range(len(df))
        width = 0.2
        pastel_colors = sns.color_palette("Paired")

        for i, (metric, title) in enumerate(zip(metrics, titles)):
            bar_x = [xi + i * width for xi in x]
            ax.bar(bar_x, df[metric], width, label=title,
                   color=pastel_colors[i], alpha=0.9)

        ax.set_xlabel('Chunk Size and Overlap Settings', fontsize=12)
        ax.set_ylabel('Retrieval Score', fontsize=12)
        ax.set_title(f'Impact of Chunk Size and Overlap on Retrieval Performance ({self.dataset.upper()})',
                     fontsize=14, fontweight='bold')

        ax.set_xticks([xi + width * 1.5 for xi in x])
        ax.set_xticklabels(df['config'], rotation=45, fontsize=11)
        ax.legend(title="Metric", fontsize=10, title_fontsize=11)
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.3, color="lightgray")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f'chunk_optimization_bars_{self.dataset}.png'),
                    dpi=300, bbox_inches='tight')
        plt.show()


def run_multi_dataset_chunk_optimization():
    datasets = ["scifact", "fiqa"]
    for dataset in datasets:
        print(f"\n{'=' * 80}")
        print(f" CHUNK OPTIMIZATION FOR {dataset.upper()} DATASET")
        print('=' * 80)
        try:
            optimizer = ChunkOptimizer(dataset=dataset)
            optimizer.run_chunk_optimization()
            print(f" {dataset.upper()} chunk optimization completed successfully!")
        except Exception as e:
            print(f" {dataset.upper()} chunk optimization failed: {e}")
            continue


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Chunk Optimization for RAG Systems")
    parser.add_argument("--dataset", choices=["scifact", "fiqa", "all"],
                        default="scifact", help="Dataset to optimize")
    parser.add_argument("--plot_only", action="store_true",
                        help="Only load saved results and generate plots, skip re-running experiments.")
    args = parser.parse_args()

    if args.dataset == "all":
        run_multi_dataset_chunk_optimization()
    else:
        optimizer = ChunkOptimizer(dataset=args.dataset)
        if args.plot_only:
            optimizer.load_and_plot_results()
        else:
            optimizer.run_chunk_optimization()
