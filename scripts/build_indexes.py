"""
Build all indexes for all datasets by calling the Indexing Service.
Run this AFTER download_datasets.py and AFTER starting the services.

Usage:
  python scripts/build_indexes.py [--dataset antique|beir-quora|all] [--models tfidf,bm25,embedding] [--max-docs N]
"""
import sys, argparse, time
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import requests
from shared.config import INDEXING_URL, DATASETS


def build(dataset_name: str, models: list, max_docs: int | None):
    print(f"\nBuilding indexes for '{dataset_name}' …")
    payload = {
        "dataset_name": dataset_name,
        "models":       models,
        "max_docs":     max_docs,
    }
    r = requests.post(f"{INDEXING_URL}/build", json=payload, timeout=30)
    r.raise_for_status()
    print(f"  Started: {r.json()['message']}")

    # Poll until done
    while True:
        time.sleep(10)
        sr = requests.get(f"{INDEXING_URL}/build_status/{dataset_name}", timeout=10)
        status = sr.json().get("status", "unknown")
        print(f"  Status: {status}")
        if status == "done":
            print(f"  ✓ Indexes for '{dataset_name}' are ready.")
            break
        elif status.startswith("error"):
            print(f"  ✗ Build failed: {status}")
            break


def main():
    parser = argparse.ArgumentParser(description="Build IR indexes")
    parser.add_argument("--dataset", default="all",
                        help="Dataset key or 'all'")
    parser.add_argument("--models", default="tfidf,bm25,embedding",
                        help="Comma-separated list of models to index")
    parser.add_argument("--max-docs", type=int, default=0,
                        help="Limit number of docs (0 = all)")
    args = parser.parse_args()

    models    = [m.strip() for m in args.models.split(",")]
    max_docs  = args.max_docs if args.max_docs > 0 else None
    datasets  = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]

    for ds in datasets:
        build(ds, models, max_docs)

    print("\n✓ All index builds complete.")


if __name__ == "__main__":
    main()
