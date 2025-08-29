from huggingface_hub import snapshot_download
import os

# Define save paths
embedding_path = "./BAAI/bge-large-en-v1.5"
reranker_path = "./BAAI/bge-reranker-large"

# Create directories if they do not exist
os.makedirs(embedding_path, exist_ok=True)
os.makedirs(reranker_path, exist_ok=True)

print("Downloading BGE embedding model...")
snapshot_download(
    repo_id="BAAI/bge-large-en-v1.5",
    local_dir=embedding_path,
    local_dir_use_symlinks=False
)
print("Embedding model saved to:", embedding_path)

print("\nDownloading BGE reranker model...")
snapshot_download(
    repo_id="BAAI/bge-reranker-large",
    local_dir=reranker_path,
    local_dir_use_symlinks=False
)
print("Reranker model saved to:", reranker_path)

print("\nAll models downloaded successfully")
