from rag_with_reranker1 import RagLlamaIndex
from datasets import load_dataset
import evaluate

def normalize(text: str) -> str:
    return text.strip().lower()

def evaluate_generator(rag: RagLlamaIndex, trivia_data, limit=500):
    squad_metric = evaluate.load("squad")
    predictions, references = [], []
    skipped = 0

    for i, sample in enumerate(trivia_data):
        if i >= limit:
            break

        question = sample["question"]
        answers = []
        if "answer" in sample and "aliases" in sample["answer"]:
            answers = sample["answer"]["aliases"]

        answers = [a for a in answers if a.strip()]
        if not answers:
            skipped += 1
            continue

        response = rag.query(question)
        pred = str(response).strip()

        predictions.append({"prediction_text": normalize(pred), "id": str(i)})
        references.append({
            "answers": {
                "answer_start": [0] * len(answers),
                "text": [normalize(a) for a in answers],
            },
            "id": str(i),
        })

        if i % 10 == 0:
            print(f"[{i}] Q: {question}")
            print(f" Pred: {pred}")
            print(f" Gold: {answers}\n")

    print(f"\nTotal Evaluated Samples: {len(predictions)} / {limit}")
    print(f"Skipped: {skipped}")

    if predictions:
        results = squad_metric.compute(predictions=predictions, references=references)
        em_val = results.get("exact_match", 0.0) / 100  
        f1_val = results.get("f1", 0.0) / 100

        print("\n===== Final Evaluation (TriviaQA rc.wikipedia) =====")
        print(f"EM  : {em_val:.4f}")
        print(f"F1  : {f1_val:.4f}")
        print("Raw :", results)
    else:
        print("No predictions to evaluate.")

def main():
    docs_path = "./docs_triviaqa"
    use_reranker = True

    rag = RagLlamaIndex(
        documents_path=docs_path,
        use_reranker=use_reranker,
        persist_dir="./storage_triviaqa_cs256_ov20",
        retrieval_top_k=30,
        rerank_top_n=7,
        chunk_size=256,
        chunk_overlap=20
    )

    print("Loading TriviaQA Wikipedia data...")
    trivia_data = load_dataset("trivia_qa", "rc.wikipedia", split="validation[:500]")
    evaluate_generator(rag, trivia_data, limit=500)

if __name__ == "__main__":
    main()
