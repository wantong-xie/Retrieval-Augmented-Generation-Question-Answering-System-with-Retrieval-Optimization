from rag_llama_index import RagLlamaIndex

def main():
    documents_path = "./docs" 
    rag = RagLlamaIndex(
        documents_path=documents_path,
        embedding_model="BAAI/bge-base-en-v1.5",
        vllm_server_url="http://localhost:8000/v1",
        model_name="qwen2.5-3b-instruct"
    )

    queries = [
        "What is the chemical formula of water?",
        "How many planets are in the Solar System?"
    ]

    for q in queries:
        resp = rag.query(q)
        print(f"Question: {q}")
        print(f"Answer: {resp}\n") 

if __name__ == "__main__":
    main()
