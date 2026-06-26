"""
Download & cache both datasets using ir_datasets.
Outputs:
  data/<dataset_name>/docs.jsonl      – one JSON obj per line: {doc_id, text}
  data/<dataset_name>/queries.jsonl   – {query_id, text}
  data/<dataset_name>/qrels.tsv       – TREC format: qid 0 did grade
"""
import os, sys

# On Windows the default codec is cp1252; ir_datasets files are UTF-8.
# Re-launch ourselves with -X utf8 if not already in UTF-8 mode.
if sys.flags.utf8_mode == 0:
    import subprocess
    result = subprocess.run(
        [sys.executable, "-X", "utf8"] + sys.argv,
        env={**os.environ, "PYTHONUTF8": "1"},
    )
    sys.exit(result.returncode)

import json
from pathlib import Path
from tqdm import tqdm

# Resolve project root
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import ir_datasets
from shared.config import DATA_DIR, DATASETS


def save_docs(dataset, out_path: Path, max_docs=None):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for doc in tqdm(dataset.docs_iter(), desc="Saving docs", unit="doc"):
            text = getattr(doc, "text", "") or getattr(doc, "body", "") or ""
            title = getattr(doc, "title", "") or ""
            full_text = (title + " " + text).strip() if title else text
            f.write(json.dumps({"doc_id": doc.doc_id, "text": full_text}, ensure_ascii=False) + "\n")
            count += 1
            if max_docs and count >= max_docs:
                break
    print(f"  → {count:,} docs saved to {out_path}")


def save_queries(dataset, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for q in dataset.queries_iter():
            f.write(json.dumps({"query_id": q.query_id, "text": q.text}, ensure_ascii=False) + "\n")
            count += 1
    print(f"  → {count:,} queries saved to {out_path}")


def save_qrels(dataset, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for qrel in dataset.qrels_iter():
            f.write(f"{qrel.query_id}\t0\t{qrel.doc_id}\t{qrel.relevance}\n")
            count += 1
    print(f"  → {count:,} qrel entries saved to {out_path}")


def download_dataset(dataset_key: str, info: dict):
    print(f"\n{'='*60}")
    print(f"Dataset: {info['name']} ({dataset_key})")
    print(f"{'='*60}")

    # Full document corpus
    print("Loading full document collection …")
    full_ds = ir_datasets.load(info["ir_dataset_id"])
    docs_path = DATA_DIR / dataset_key / "docs.jsonl"
    if docs_path.exists():
        print(f"  docs.jsonl already exists, skipping. (delete to re-download)")
    else:
        save_docs(full_ds, docs_path)

    # Test-split queries and qrels
    print("Loading test split queries & qrels …")
    test_ds = ir_datasets.load(info["test_split_id"])
    queries_path = DATA_DIR / dataset_key / "queries.jsonl"
    qrels_path   = DATA_DIR / dataset_key / "qrels.tsv"

    if queries_path.exists():
        print(f"  queries.jsonl already exists, skipping.")
    else:
        save_queries(test_ds, queries_path)

    if qrels_path.exists():
        print(f"  qrels.tsv already exists, skipping.")
    else:
        save_qrels(test_ds, qrels_path)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for key, info in DATASETS.items():
        download_dataset(key, info)
    print("\n✓ All datasets downloaded and cached.")


if __name__ == "__main__":
    main()
