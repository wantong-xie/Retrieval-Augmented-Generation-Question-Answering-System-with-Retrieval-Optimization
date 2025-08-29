import os
import json
from typing import Dict, List, Tuple
from beir.datasets.data_loader import GenericDataLoader
from llama_index.core import Document
from settings import FIQA_DATA_PATH, SCIFACT_DATA_PATH


class DataLoader:
    """Unified Data Loader (SciFact & FiQA)"""

    @staticmethod
    def load_scifact_data() -> Tuple[Dict, Dict, Dict]:
        """Load SciFact dataset"""
        print("Loading SciFact dataset...")
        corpus, queries, qrels = GenericDataLoader(data_folder=SCIFACT_DATA_PATH).load(split="test")
        print(f"Loaded {len(corpus)} documents, {len(queries)} queries")
        return corpus, queries, qrels

    @staticmethod
    def load_fiqa_data() -> Tuple[Dict, Dict, Dict]:
        """Load FiQA dataset"""
        print("Loading FiQA dataset...")
        try:
            corpus, queries, qrels = GenericDataLoader(data_folder=FIQA_DATA_PATH).load(split="test")
            print(f"Loaded {len(corpus)} documents, {len(queries)} queries from FiQA")
            return corpus, queries, qrels
        except Exception as e:
            print(f"GenericDataLoader failed, falling back to manual loading: {e}")
            return DataLoader._load_fiqa_manual()

    @staticmethod
    def _load_fiqa_manual() -> Tuple[Dict, Dict, Dict]:
        """Manually load FiQA dataset (when BEIR loader is unavailable)"""
        print("Manually loading FiQA dataset...")

        corpus, queries, qrels = {}, {}, {}

        # Load corpus
        corpus_path = os.path.join(FIQA_DATA_PATH, "fiqa", "corpus.jsonl")
        if os.path.exists(corpus_path):
            with open(corpus_path, "r", encoding="utf-8") as f:
                for line in f:
                    doc = json.loads(line.strip())
                    doc_id = doc.get("_id", doc.get("id", ""))
                    title = doc.get("title", "")
                    text = doc.get("text", "")
                    corpus[doc_id] = {"title": title, "text": text}
            print(f"Loaded {len(corpus)} documents from corpus.jsonl")

        # Load queries
        queries_path = os.path.join(FIQA_DATA_PATH, "fiqa", "queries.jsonl")
        if os.path.exists(queries_path):
            with open(queries_path, "r", encoding="utf-8") as f:
                for line in f:
                    q = json.loads(line.strip())
                    qid = q.get("_id", q.get("id", ""))
                    text = q.get("text", q.get("query", ""))
                    queries[qid] = text
            print(f"Loaded {len(queries)} queries from queries.jsonl")

        # Load qrels
        qrels_dir = os.path.join(FIQA_DATA_PATH, "fiqa", "qrels")
        if os.path.isdir(qrels_dir):
            for fname in os.listdir(qrels_dir):
                if "test" not in fname.lower():
                    continue
                qrels_file = os.path.join(qrels_dir, fname)
                with open(qrels_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith("#"):
                            continue
                        parts = line.split("\t") if "\t" in line else line.split()
                        if len(parts) >= 4:
                            qid, _, doc_id, rel = parts[0], parts[1], parts[2], int(parts[3])
                            if rel > 0:
                                qrels.setdefault(qid, {})[doc_id] = rel
            print(f"Loaded qrels for {len(qrels)} queries")

        return corpus, queries, qrels

    @staticmethod
    def convert_beir_to_llamaindex_docs(corpus: Dict) -> List[Document]:
        """Convert BEIR-format corpus to LlamaIndex Document objects"""
        print("Converting BEIR corpus to LlamaIndex documents...")
        documents = []
        for doc_id, data in corpus.items():
            title = data.get("title", "")
            text = data.get("text", "")
            full_text = f"{title}\n\n{text}" if title else text
            documents.append(
                Document(
                    text=full_text,
                    metadata={"file_name": f"{doc_id}.txt", "doc_id": doc_id, "title": title},
                )
            )
        print(f"Created {len(documents)} LlamaIndex documents")
        return documents


# test
if __name__ == "__main__":
    loader = DataLoader()
    try:
        corpus, queries, qrels = loader.load_scifact_data()
        docs = loader.convert_beir_to_llamaindex_docs(corpus)
        print(f"SciFact: {len(docs)} documents")
    except Exception as e:
        print(f"SciFact loading failed: {e}")

    try:
        corpus, queries, qrels = loader.load_fiqa_data()
        docs = loader.convert_beir_to_llamaindex_docs(corpus)
        print(f"FiQA: {len(docs)} documents")
    except Exception as e:
        print(f"FiQA loading failed: {e}")
