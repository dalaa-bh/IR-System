"""
Ranking & Evaluation Service  –  Port 8004
Responsibility:
  • Compute IR evaluation metrics: MAP, Recall, P@10, nDCG, nDCG@10
  • Run full batch evaluation across all queries in a dataset
  • Compare models before/after query refinement
"""
import sys, json, time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
from fastapi import FastAPI, HTTPException
import httpx

from shared.config import (
    DATA_DIR,
    DATASETS,
    RETRIEVAL_URL,
    DEFAULT_TOP_K,
    GATEWAY_URL,
)
from shared.models import EvaluateRequest, EvaluateResponse, MetricResult

app = FastAPI(title="Ranking & Evaluation Service", version="1.0")


# ── Metric helpers ─────────────────────────────────────────────────────────────

def _precision_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    top_k = retrieved[:k]
    return sum(1 for d in top_k if d in relevant) / k if k else 0.0


def _recall(retrieved: List[str], relevant: set) -> float:
    if not relevant:
        return 0.0
    return sum(1 for d in retrieved if d in relevant) / len(relevant)


def _average_precision(retrieved: List[str], relevant: set) -> float:
    if not relevant:
        return 0.0
    hits, ap = 0, 0.0
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            hits += 1
            ap += hits / i
    return ap / len(relevant)


def _dcg(retrieved: List[str], relevance: Dict[str, int], k: int) -> float:
    dcg = 0.0
    for i, doc in enumerate(retrieved[:k], start=1):
        rel = relevance.get(doc, 0)
        dcg += (2 ** rel - 1) / np.log2(i + 1)
    return dcg


def _ndcg(retrieved: List[str], relevance: Dict[str, int], k: int) -> float:
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg  = sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(ideal))
    if idcg == 0:
        return 0.0
    return _dcg(retrieved, relevance, k) / idcg


def compute_metrics(
    retrieved: List[str],
    qrels: Dict[str, int],
    k10: int = 10,
) -> Dict[str, float]:
    """Compute all metrics for a single query."""
    relevant = {d for d, r in qrels.items() if r > 0}
    return {
        "map":          _average_precision(retrieved, relevant),
        "recall":       _recall(retrieved, relevant),
        "p10":          _precision_at_k(retrieved, relevant, k10),
        "ndcg":         _ndcg(retrieved, qrels, len(retrieved)),
        "ndcg_at_10":  _ndcg(retrieved, qrels, k10),
    }


def mean_metrics(per_query: List[Dict[str, float]]) -> Dict[str, float]:
    if not per_query:
        return {"map": 0, "recall": 0, "p10": 0, "ndcg": 0, "ndcg_at_10": 0}
    keys = per_query[0].keys()
    return {k: float(np.mean([m[k] for m in per_query])) for k in keys}


# ── qrels loader ──────────────────────────────────────────────────────────────

def _load_qrels(dataset_name: str) -> Dict[str, Dict[str, int]]:
    """
    Returns {query_id: {doc_id: relevance_grade}}.
    Reads from data/<dataset_name>/qrels.tsv
    Format: query_id  0  doc_id  grade
    """
    path = DATA_DIR / dataset_name / "qrels.tsv"
    if not path.exists():
        raise FileNotFoundError(f"qrels.tsv not found for '{dataset_name}'.")
    qrels: Dict[str, Dict[str, int]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            qid, _, did, grade = parts[0], parts[1], parts[2], parts[3]
            qrels.setdefault(qid, {})[did] = int(grade)
    return qrels


def _load_queries(dataset_name: str) -> Dict[str, str]:
    """Returns {query_id: query_text}."""
    path = DATA_DIR / dataset_name / "queries.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"queries.jsonl not found for '{dataset_name}'.")
    queries = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[row["query_id"]] = row["text"]
    return queries


# ── Endpoint: evaluate a single (retrieved, qrels) pair ───────────────────────

class SingleEvalRequest:
    pass

from pydantic import BaseModel

class SingleEvalPayload(BaseModel):
    retrieved: List[str]          # ordered list of doc_ids
    qrels: Dict[str, int]         # {doc_id: grade}


class SingleEvalResponse(BaseModel):
    map: float
    recall: float
    p10: float
    ndcg: float
    ndcg_at_10: float


@app.post("/evaluate_single", response_model=SingleEvalResponse)
def evaluate_single(payload: SingleEvalPayload):
    m = compute_metrics(payload.retrieved, payload.qrels)
    return SingleEvalResponse(**m)


# ── Endpoint: full dataset evaluation ─────────────────────────────────────────

@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest) -> EvaluateResponse:
    if req.dataset_name not in DATASETS:
        raise HTTPException(404, f"Unknown dataset '{req.dataset_name}'.")

    try:
        qrels_all = _load_qrels(req.dataset_name)
        queries   = _load_queries(req.dataset_name)
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))

    t0 = time.perf_counter()
    per_query_metrics = []

    with httpx.Client(timeout=120.0) as client:
        for qid, qtext in queries.items():
            if qid not in qrels_all:
                continue
            try:
                resp = client.post(
                    f"{GATEWAY_URL}/search",
                    json={
                        "query": qtext,
                        "dataset_name": req.dataset_name,
                        "model": req.model,
                        "top_k": req.top_k,
                        "bm25_k1": req.bm25_k1,
                        "bm25_b": req.bm25_b,
                        "fusion_method": req.fusion_method,
                        "apply_refinement": req.apply_refinement,
                    },
)
                resp.raise_for_status()
                retrieved = [r["doc_id"] for r in resp.json()["results"]]
            except Exception as e:
                print(f"  Warning: retrieval failed for query {qid}: {e}")
                retrieved = []

            m = compute_metrics(retrieved, qrels_all[qid])
            per_query_metrics.append(m)

    agg = mean_metrics(per_query_metrics)
    elapsed = time.perf_counter() - t0

    return EvaluateResponse(
        dataset_name=req.dataset_name,
        model=req.model,
        metrics=MetricResult(
            map=round(agg["map"], 4),
            recall=round(agg["recall"], 4),
            precision_at_10=round(agg["p10"], 4),
            ndcg=round(agg["ndcg"], 4),
            ndcg_at_10=round(agg["ndcg_at_10"], 4),
        ),
        query_count=len(per_query_metrics),
        evaluation_time_s=round(elapsed, 2),
    )


@app.get("/health")
def health():
    return {"status": "ok", "service": "ranking_evaluation"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8004, reload=False)
