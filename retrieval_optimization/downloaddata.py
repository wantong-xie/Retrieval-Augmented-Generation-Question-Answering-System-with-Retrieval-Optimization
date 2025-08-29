import os
from beir.util import download_and_unzip

# Download SciFact dataset
print("Downloading SciFact dataset...")
scifact_url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
download_and_unzip(scifact_url, "./beir_data")
print("SciFact dataset downloaded successfully.\n")

# Download FiQA dataset
print("Downloading FiQA dataset...")
fiqa_url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
download_and_unzip(fiqa_url, "./beir_data")
print("FiQA dataset downloaded successfully.\n")
