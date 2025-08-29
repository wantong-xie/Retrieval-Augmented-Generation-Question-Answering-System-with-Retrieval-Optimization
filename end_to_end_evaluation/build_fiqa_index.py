# build_fiqa_index.py
import os
from rag_with_reranker1 import RagLlamaIndex

if __name__ == "__main__":
    docs_path = "./docs_fiqa"
    persist_dir = "./storage_fiqa_cs512_ov20"

    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"Document directory does not exist: {docs_path}")

    print("Starting to build FiQA index...")
    rag = RagLlamaIndex(
        documents_path=docs_path,
        use_reranker=True,
        persist_dir=persist_dir,
        retrieval_top_k=50,
        rerank_top_n=5,
        chunk_size=512,
        chunk_overlap=20,
    )
    print(f"FiQA index has been built and saved to: {persist_dir}")
