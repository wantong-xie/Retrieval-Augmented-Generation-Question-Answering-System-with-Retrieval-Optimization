# prepare_triviaqa_docs.py
import os
from datasets import load_dataset

output_dir = "./docs_triviaqa"
os.makedirs(output_dir, exist_ok=True)

print("Loading TriviaQA Wikipedia (rc.wikipedia)...")
ds = load_dataset("trivia_qa", "rc.wikipedia", split="validation[:500]")

count = 0
for i, ex in enumerate(ds):

    if "entity_pages" in ex and "wiki_context" in ex["entity_pages"]:
        wiki_contexts = ex["entity_pages"]["wiki_context"]
        if isinstance(wiki_contexts, list):
            for j, ctx in enumerate(wiki_contexts):
                text = (ctx or "").strip()
                if not text:
                    continue
                fname = f"{i}_{j}.txt"
                with open(os.path.join(output_dir, fname), "w", encoding="utf-8") as f:
                    f.write(text)
                count += 1

print(f"Saved {count} text files into {output_dir}")
