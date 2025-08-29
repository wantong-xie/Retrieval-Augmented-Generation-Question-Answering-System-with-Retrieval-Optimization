import os
import json
from typing import Dict, List, Tuple, Any
from abc import ABC, abstractmethod
from tqdm import tqdm
import numpy as np

# LlamaIndex imports
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Retrieval imports
from sentence_transformers import CrossEncoder
import torch

# BM25 imports
try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    print(" Warning: rank_bm25 not available. Install with: pip install rank-bm25")
    BM25_AVAILABLE = False

# DPR imports
try:
    from transformers import DPRQuestionEncoder, DPRContextEncoder, DPRQuestionEncoderTokenizer, DPRContextEncoderTokenizer
    import faiss
    DPR_AVAILABLE = True
except ImportError:
    print(" Warning: DPR dependencies not available. Install with: pip install transformers faiss-cpu")
    DPR_AVAILABLE = False

from settings import *
from data_loader import DataLoader

class BaseRetriever(ABC):
    """Base retriever class"""
    
    def __init__(self, name: str):
        self.name = name
        self.reranker = None
        
    def set_reranker(self, reranker_model: str = RERANKER_MODEL):
        """Set reranker model"""
        self.reranker = CrossEncoder(reranker_model, device=DEVICE)
    
    @abstractmethod
    def build_index(self, documents: List, **kwargs):
        """Build index"""
        pass
    
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 100) -> List[Tuple[str, str, float]]:
        """Retrieve documents, return list of (doc_id, text, score)"""
        pass
    
    def rerank(self, query: str, docs: List[Tuple[str, str, float]], top_k: int = 10) -> List[Tuple[str, str, float]]:
        """Rerank retrieved documents"""
        if self.reranker is None or len(docs) == 0:
            return docs[:top_k]

        pairs = [[query, doc_text] for _, doc_text, _ in docs]
        scores = self.reranker.predict(pairs)
        
        # Reorder
        reranked_docs = [(doc_id, doc_text, float(score)) 
                        for ((doc_id, doc_text, _), score) in zip(docs, scores)]
        reranked_docs.sort(key=lambda x: x[2], reverse=True)
        
        return reranked_docs[:top_k]

class BGERetriever(BaseRetriever):
    """BGE Embedding retriever"""
    
    def __init__(self, embedding_model: str = EMBEDDING_MODEL, 
                 chunk_size: int = DEFAULT_CHUNK_SIZE,
                 chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        super().__init__("BGE")
        
        # Set embedding model
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=embedding_model, 
            device=DEVICE
        )
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.index = None
        self.doc_map = {}  # Store mapping from node_id to doc_id
    
    def build_index(self, documents: List, **kwargs):
        """Build BGE vector index"""
        print(f" Building BGE index with {len(documents)} documents...")
        
        # Create text splitter
        text_splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        
        # Create nodes
        nodes = []
        for doc in documents:
            doc_nodes = text_splitter.get_nodes_from_documents([doc])
            for node in doc_nodes:
                node.metadata.update(doc.metadata)
                # Build mapping relationship
                self.doc_map[node.node_id] = doc.metadata.get("doc_id", doc.metadata.get("file_name", "").replace(".txt", ""))
            nodes.extend(doc_nodes)
        
        print(f" Created {len(nodes)} chunks")
        
        # Build index
        self.index = VectorStoreIndex(nodes, show_progress=True)
        self.retriever = self.index.as_retriever(similarity_top_k=100)  
    
    def retrieve(self, query: str, top_k: int = 100) -> List[Tuple[str, str, float]]:
        """Retrieve using BGE"""
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Dynamically set top_k
        self.retriever = self.index.as_retriever(similarity_top_k=top_k)
        nodes = self.retriever.retrieve(query)
        
        results = []
        for node in nodes:
            doc_id = node.metadata.get("doc_id", 
                    node.metadata.get("file_name", node.node_id).replace(".txt", ""))
            results.append((doc_id, node.text, node.score or 0.0))
        
        return results

class BM25Retriever(BaseRetriever):
    """BM25 retriever"""
    
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE,
                 chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        super().__init__("BM25")
        
        if not BM25_AVAILABLE:
            raise ImportError("BM25 dependencies not available")
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.bm25 = None
        self.documents = []
        self.doc_ids = []
    
    def build_index(self, documents: List, **kwargs):
        """Build BM25 index"""
        print(f" Building BM25 index with {len(documents)} documents...")
        
        # Create text splitter
        text_splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        
        # Process documents
        all_texts = []
        self.doc_ids = []
        
        for doc in documents:
            doc_nodes = text_splitter.get_nodes_from_documents([doc])
            for node in doc_nodes:
                doc_id = doc.metadata.get("doc_id", 
                        doc.metadata.get("file_name", "").replace(".txt", ""))
                
                # Simple tokenization
                tokens = node.text.lower().split()
                all_texts.append(tokens)
                self.doc_ids.append((doc_id, node.text))
        
        print(f" Created {len(all_texts)} chunks for BM25")
        
        # Build BM25 index
        self.bm25 = BM25Okapi(all_texts)
        self.documents = all_texts
    
    def retrieve(self, query: str, top_k: int = 100) -> List[Tuple[str, str, float]]:
        """Retrieve using BM25"""
        if self.bm25 is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Tokenize query
        query_tokens = query.lower().split()
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Sort and get top_k
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            doc_id, text = self.doc_ids[idx]
            score = scores[idx]
            results.append((doc_id, text, float(score)))
        
        return results




# class DPRRetriever(BaseRetriever):
#     """DPR retriever (FAISS is replaced with the same LlamaIndex search method as BGE)"""

#     def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE,
#                  chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
#         super().__init__("DPR")

#         if not DPR_AVAILABLE:
#             raise ImportError("DPR dependencies not available")

#         self.chunk_size = chunk_size
#         self.chunk_overlap = chunk_overlap

#         # DPR model loading
#         print(" Loading DPR models...")
#         self.q_encoder = DPRQuestionEncoder.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
#         self.ctx_encoder = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
#         self.q_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
#         self.ctx_tokenizer = DPRContextEncoderTokenizer.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")

#         if DEVICE == "cuda":
#             self.q_encoder = self.q_encoder.cuda()
#             self.ctx_encoder = self.ctx_encoder.cuda()

#         # Members aligned with BGE
#         self.index = None
#         self.retriever = None
#         self.doc_map = {}  # node_id -> doc_id

#     def build_index(self, documents: List, **kwargs):
#         """Build index (same as BGE: SentenceSplitter → VectorStoreIndex → ​​as_retriever)"""
#         print(f" Building DPR (LlamaIndex) index with {len(documents)} documents...")

#         # 1) chunking
#         text_splitter = SentenceSplitter(
#             chunk_size=self.chunk_size,
#             chunk_overlap=self.chunk_overlap
#         )

#         # 2) Generate nodes and synchronize metadata
#         nodes = []
#         for doc in documents:
#             doc_nodes = text_splitter.get_nodes_from_documents([doc])
#             for node in doc_nodes:
#                 node.metadata.update(doc.metadata)
#                 self.doc_map[node.node_id] = doc.metadata.get(
#                     "doc_id",
#                     doc.metadata.get("file_name", "").replace(".txt", "")
#                 )
#             nodes.extend(doc_nodes)

#         print(f" Created {len(nodes)} chunks")

#         # 3) Build vector index & retriever (using the current Settings.embed_model)
#         # This is the same as BGE, with LlamaIndex responsible for vectorization and retrieval.
#         self.index = VectorStoreIndex(nodes, show_progress=True)
#         self.retriever = self.index.as_retriever(similarity_top_k=200)

#     def retrieve(self, query: str, top_k: int = 100) -> List[Tuple[str, str, float]]:
#         """Use the same LlamaIndex search process as BGE"""
#         if self.index is None:
#             raise ValueError("Index not built. Call build_index first.")

#         # Dynamically set top_ktop_k
#         self.retriever = self.index.as_retriever(similarity_top_k=top_k)
#         nodes = self.retriever.retrieve(query)

#         results = []
#         for node in nodes:
#             doc_id = node.metadata.get(
#                 "doc_id",
#                 node.metadata.get("file_name", node.node_id).replace(".txt", "")
#             )
#             results.append((doc_id, node.text, node.score or 0.0))

#         return results









class DPRRetriever(BaseRetriever):
    """DPR retriever"""
    
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE,
                 chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        super().__init__("DPR")
        
        if not DPR_AVAILABLE:
            raise ImportError("DPR dependencies not available")
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Load DPR models
        print(" Loading DPR models...")
        self.q_encoder = DPRQuestionEncoder.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
        self.ctx_encoder = DPRContextEncoder.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
        self.q_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained("facebook/dpr-question_encoder-single-nq-base")
        self.ctx_tokenizer = DPRContextEncoderTokenizer.from_pretrained("facebook/dpr-ctx_encoder-single-nq-base")
        
        # Move to GPU if available
        if DEVICE == "cuda":
            self.q_encoder = self.q_encoder.cuda()
            self.ctx_encoder = self.ctx_encoder.cuda()
        
        self.index = None
        self.doc_ids = []
    
    def build_index(self, documents: List, **kwargs):
        """Build DPR index"""
        print(f" Building DPR index with {len(documents)} documents...")
        
        # Create text splitter
        text_splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        
        # Process documents
        all_texts = []
        self.doc_ids = []
        
        for doc in documents:
            doc_nodes = text_splitter.get_nodes_from_documents([doc])
            for node in doc_nodes:
                doc_id = doc.metadata.get("doc_id", 
                        doc.metadata.get("file_name", "").replace(".txt", ""))
                
                all_texts.append(node.text)
                self.doc_ids.append((doc_id, node.text))
        
        print(f" Created {len(all_texts)} chunks for DPR")
        
        # Encode all documents
        print(" Encoding documents with DPR...")
        doc_embeddings = []
        
        batch_size = 32
        for i in tqdm(range(0, len(all_texts), batch_size), desc="Encoding docs"):
            batch_texts = all_texts[i:i+batch_size]
            
            # Tokenize and encode
            inputs = self.ctx_tokenizer(batch_texts, truncation=True, padding=True, 
                                      return_tensors="pt", max_length=512)
            
            if DEVICE == "cuda":
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            with torch.no_grad():
                embeddings = self.ctx_encoder(**inputs).pooler_output
                doc_embeddings.append(embeddings.cpu().numpy())
        
        # Merge embeddings
        doc_embeddings = np.vstack(doc_embeddings)
        
        # Build FAISS index
        print(" Building FAISS index...")
        dimension = doc_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Use inner product similarity
        
        # Normalize vectors (for cosine similarity)
        faiss.normalize_L2(doc_embeddings)
        self.index.add(doc_embeddings.astype('float32'))
        
        print(f" DPR index built with {self.index.ntotal} vectors")
    
    def retrieve(self, query: str, top_k: int = 100) -> List[Tuple[str, str, float]]:
        """Retrieve using DPR"""
        if self.index is None:
            raise ValueError("Index not built. Call build_index first.")
        
        # Encode query
        q_inputs = self.q_tokenizer([query], truncation=True, padding=True, 
                                   return_tensors="pt", max_length=512)
        
        if DEVICE == "cuda":
            q_inputs = {k: v.cuda() for k, v in q_inputs.items()}
        
        with torch.no_grad():
            q_embedding = self.q_encoder(**q_inputs).pooler_output.cpu().numpy()
        
        # Normalize query vector
        faiss.normalize_L2(q_embedding)
        
        # Search
        scores, indices = self.index.search(q_embedding.astype('float32'), top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.doc_ids):
                doc_id, text = self.doc_ids[idx]
                results.append((doc_id, text, float(score)))
        
        return results

class RetrieverFactory:
    
    @staticmethod
    def create_retriever(retriever_type: str, **kwargs) -> BaseRetriever:
        """Create specified retriever"""
        
        if retriever_type.lower() == "bge":
            return BGERetriever(**kwargs)
        elif retriever_type.lower() == "bm25":
            if not BM25_AVAILABLE:
                raise ImportError("BM25 dependencies not available. Install with: pip install rank-bm25")
            return BM25Retriever(**kwargs)
        elif retriever_type.lower() == "dpr":
            if not DPR_AVAILABLE:
                raise ImportError("DPR dependencies not available. Install with: pip install transformers faiss-cpu")
            return DPRRetriever(**kwargs)
        else:
            raise ValueError(f"Unknown retriever type: {retriever_type}")

# Test different retrievers
if __name__ == "__main__":
    # Load dataset
    loader = DataLoader()
    corpus, queries, qrels = loader.load_scifact_data()
    documents = loader.convert_beir_to_llamaindex_docs(corpus)
    
    # Test all available retrievers
    retriever_types = ["bge"]
    
    if BM25_AVAILABLE:
        retriever_types.append("bm25")
    
    if DPR_AVAILABLE:
        retriever_types.append("dpr")
    
    for ret_type in retriever_types:
        try:
            print(f"\n Testing {ret_type.upper()} retriever...")
            
            # Create retriever
            retriever = RetrieverFactory.create_retriever(ret_type)
            
            # Build index
            retriever.build_index(documents[:100])  # Only test first 100 documents
            
            # Test retrieval
            sample_query = list(queries.values())[0]
            results = retriever.retrieve(sample_query, top_k=10)
            
            print(f" {ret_type.upper()} retriever working. Retrieved {len(results)} results")
            
        except Exception as e:
            print(f" {ret_type.upper()} retriever failed: {e}")
