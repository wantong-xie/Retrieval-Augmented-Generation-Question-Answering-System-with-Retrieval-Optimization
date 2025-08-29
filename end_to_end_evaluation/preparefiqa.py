import os
import re
import json

OUT_DIR = "./docs_fiqa"
CORPUS_FILE = "./fiqa/fiqa/corpus.jsonl"  # Local FiQA corpus path
MAX_DOCS = 0  # 0 means all documents
MIN_CHARS = 0  # Minimum number of characters (0 means no limit)

os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists(CORPUS_FILE):
    raise FileNotFoundError(f"Corpus file not found: {CORPUS_FILE}, please check the path")

print(f"Loading local corpus: {CORPUS_FILE}")

n_saved = 0
n_empty = 0
with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        ex = json.loads(line)
        _id = str(ex.get("_id", i))
        title = re.sub(r"\s+", " ", (ex.get("title") or "")).strip()
        text = re.sub(r"\s+", " ", (ex.get("text") or "")).strip()

        # Skip empty documents
        if not text:
            n_empty += 1
            continue

        # Skip documents shorter than the minimum threshold
        if len(text) < MIN_CHARS:
            continue

        content = (title + "\n\n" + text).strip() if title else text
        safe_id = re.sub(r"[^\w\-\.]+", "_", _id)[:200]
        with open(os.path.join(OUT_DIR, f"{safe_id}.txt"), "w", encoding="utf-8") as fout:
            fout.write(content)

        n_saved += 1
        if MAX_DOCS and n_saved >= MAX_DOCS:
            break

print(f"Done. Saved {n_saved} docs to {OUT_DIR}. Skipped empty docs: {n_empty}")
