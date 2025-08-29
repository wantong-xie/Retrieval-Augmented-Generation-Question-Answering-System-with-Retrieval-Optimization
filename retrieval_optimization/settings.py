import os


# Model paths
EMBEDDING_MODEL = "./BAAI/bge-large-en-v1.5"
RERANKER_MODEL = "./BAAI/bge-reranker-large"
LLM_MODEL = "./Qwen/qwen2.5-3b-instruct"

# Base data paths
BASE_DIR = "."
FIQA_DATA_PATH = "./beir_data/fiqa"
SCIFACT_DATA_PATH = "./beir_data/scifact"

# vLLM service configuration
VLLM_BASE_URL = "http://localhost:8000/v1"
VLLM_API_KEY = "token-abc123"

# Index storage paths
SCIFACT_INDEX_PATH = "./storage_scifact"
FIQA_INDEX_PATH = "./storage_fiqa"
NQ_INDEX_PATH = "./storage_nq"

# Chunk optimization parameters
CHUNK_SIZES = [128, 256, 512]
CHUNK_OVERLAPS = [10, 20, 50]

# Retrieval parameters
RETRIEVE_K_VALUES = [50, 100]
RERANK_K_VALUES = [5, 10, 20]

# Evaluation metric k values
EVAL_K_VALUES = [10]

# Default parameters
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 20
DEFAULT_TOP_K_RETRIEVE = 30
DEFAULT_TOP_K_RERANK = 5

# Device configuration
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# Results saving path
RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)
