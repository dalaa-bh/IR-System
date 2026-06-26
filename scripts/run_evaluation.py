"""
Full evaluation script.
Evaluates ALL models on ALL datasets BEFORE and AFTER query refinement.
Outputs a summary table to the console and saves to results/eval_results.json.

Usage:
  python scripts/run_evaluation.py [--dataset antique|beir-quora|all]
"""
import sys, argparse, json, time
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import requests
from shared.config import GATEWAY_URL, DATASETS

MODELS = ["tfidf", "bm25", "embedding", "hybrid_serial", "hybrid_parallel"]
RESULTS_DIR = ROOT / "results"


def evaluate_model(dataset: str, model: str, apply_ref: bool, top_k: int = 100) -> dict:
    payload = {
        "dataset_name":    dataset,
        "model":           model,
        "top_k":           top_k,
        "bm25_k1":         1.5,
        "bm25_b":          0.75,
        "fusion_method":   "rrf",
        "apply_refinement":apply_ref,
    }
    try:
        r = requests.post(f"{GATEWAY_URL}/evaluate", json=payload, timeout=600)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"    ERROR: {e}")
        return {}


def print_table(rows: list):
    header = f"{'Dataset':<18} {'Model':<20} {'Variant':<18} {'MAP':>6} {'Recall':>8} {'P@10':>6} {'nDCG':>7} {'nDCG@10':>9}"
    print("\n" + "="*len(header))
    print(header)
    print("="*len(header))
    for row in rows:
        m = row.get("metrics", {})
        print(
            f"{row['dataset']:<18} {row['model']:<20} {row['variant']:<18} "
            f"{m.get('map', 0):.4f}  {m.get('recall', 0):.4f}    "
            f"{m.get('precision_at_10', 0):.4f}  {m.get('ndcg', 0):.5f}   {m.get('ndcg_at_10', 0):.5f}"
        )
    print("="*len(header))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all")
    args = parser.parse_args()

    datasets = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    RESULTS_DIR.mkdir(exist_ok=True)

    all_rows = []

    for ds in datasets:
        for model in MODELS:
            for apply_ref, variant in [(False, "Baseline"), (True, "With Refinement")]:
                print(f"\n[{ds}] {model} – {variant} …")
                result = evaluate_model(ds, model, apply_ref)
                if result:
                    row = {
                        "dataset": ds,
                        "model":   model,
                        "variant": variant,
                        "metrics": result.get("metrics", {}),
                        "query_count": result.get("query_count", 0),
                    }
                    all_rows.append(row)
                    m = row["metrics"]
                    print(f"  MAP={m.get('map',0):.4f}  Recall={m.get('recall',0):.4f}  "
                          f"P@10={m.get('precision_at_10',0):.4f}  nDCG={m.get('ndcg',0):.4f}")

    print_table(all_rows)

    out_file = RESULTS_DIR / "eval_results.json"
    with open(out_file, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\n✓ Results saved to {out_file}")


if __name__ == "__main__":
    main()
