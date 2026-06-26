"""
API Gateway  –  Port 8000
Responsibility:
  • Single entry-point for the frontend and external clients
  • Route requests to the appropriate micro-services
  • Orchestrate multi-step flows (refine → search, search → evaluate)
"""
import sys, time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from shared.config import (PREPROCESSING_URL, INDEXING_URL, RETRIEVAL_URL,
                           RANKING_URL, REFINEMENT_URL, DATASETS)
from shared.models import (BuildIndexRequest, EvaluateRequest,
                           SearchRequest, SearchResponse)

app = FastAPI(title="IR System – API Gateway", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_TIMEOUT = httpx.Timeout(300.0)  # long timeout for index building / evaluation


# ── Generic proxy helper ───────────────────────────────────────────────────────

def _proxy(method: str, url: str, **kwargs) -> Dict[str, Any]:
    try:
        with httpx.Client(timeout=_TIMEOUT) as client:
            fn  = getattr(client, method)
            res = fn(url, **kwargs)
            res.raise_for_status()
            return res.json()
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service unavailable: {e}")


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    services = {
        "preprocessing":       PREPROCESSING_URL,
        "indexing":            INDEXING_URL,
        "retrieval":           RETRIEVAL_URL,
        "ranking_evaluation":  RANKING_URL,
        "query_refinement":    REFINEMENT_URL,
    }
    statuses = {}
    with httpx.Client(timeout=httpx.Timeout(5.0)) as client:
        for name, url in services.items():
            try:
                r = client.get(f"{url}/health")
                statuses[name] = "ok" if r.status_code == 200 else "error"
            except Exception:
                statuses[name] = "unreachable"
    return {"gateway": "ok", "services": statuses}


# ── Datasets ───────────────────────────────────────────────────────────────────

@app.get("/datasets")
def list_datasets():
    return _proxy("get", f"{INDEXING_URL}/datasets")


@app.get("/index_status/{dataset_name}")
def index_status(dataset_name: str):
    return _proxy("get", f"{INDEXING_URL}/status/{dataset_name}")


# ── Index building ─────────────────────────────────────────────────────────────

class BuildRequest(BaseModel):
    dataset_name: str
    models: List[str] = ["tfidf", "bm25", "embedding"]
    max_docs: Optional[int] = None


@app.post("/build_index")
def build_index(req: BuildRequest):
    return _proxy("post", f"{INDEXING_URL}/build",
                  json=req.model_dump())


@app.get("/build_status/{dataset_name}")
def build_status(dataset_name: str):
    return _proxy("get", f"{INDEXING_URL}/build_status/{dataset_name}")


# ── Search (with optional query refinement) ────────────────────────────────────

class GatewaySearchRequest(BaseModel):
    query: str
    dataset_name: str
    model: str = "bm25"
    top_k: int = 10
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    fusion_method: str = "rrf"
    tfidf_weight: float = 0.33
    bm25_weight: float = 0.33
    embedding_weight: float = 0.34
    embedding_model_keys: List[str] = ["minilm"]
    apply_refinement: bool = False
    refinement_methods: List[str] = ["spell_correct", "expand_synonyms"]
    history: List[str] = []


@app.post("/search")
def search(req: GatewaySearchRequest):
    refined_query = req.query
    refinement_info = {}

    if req.apply_refinement:
        ref_payload = {
            "query":   req.query,
            "methods": req.refinement_methods,
            "history": req.history,
            "top_docs_texts": [],
        }
        ref_result = _proxy("post", f"{REFINEMENT_URL}/refine", json=ref_payload)
        refined_query   = ref_result.get("refined_query", req.query)
        refinement_info = {
            "corrections": ref_result.get("corrections", {}),
            "added_terms": ref_result.get("added_terms", []),
        }

    search_payload = {
        "query":                refined_query,
        "dataset_name":         req.dataset_name,
        "model":                req.model,
        "top_k":                req.top_k,
        "bm25_k1":              req.bm25_k1,
        "bm25_b":               req.bm25_b,
        "fusion_method":        req.fusion_method,
        "tfidf_weight":         req.tfidf_weight,
        "bm25_weight":          req.bm25_weight,
        "embedding_weight":     req.embedding_weight,
        "embedding_model_keys": req.embedding_model_keys,
    }
    result = _proxy("post", f"{RETRIEVAL_URL}/search", json=search_payload)
    result["query_original"] = req.query
    result["query_refined"]  = refined_query
    result["refinement"]     = refinement_info
    return result


# ── Two-stage search: initial + PRF re-query ──────────────────────────────────

@app.post("/search_prf")
def search_with_prf(req: GatewaySearchRequest):
    """Search → take top-5 docs → PRF expand query → re-search."""
    # Stage 1
    stage1 = search(req)
    top_texts = [r["text"] for r in stage1.get("results", [])[:5]]

    # PRF expansion
    prf_payload = {
        "query":            req.query,
        "methods":          ["pseudo_rf"],
        "history":          [],
        "top_docs_texts":   top_texts,
    }
    prf_result    = _proxy("post", f"{REFINEMENT_URL}/refine", json=prf_payload)
    prf_query     = prf_result.get("refined_query", req.query)

    # Stage 2 with expanded query
    req2 = req.model_copy(update={"query": prf_query, "apply_refinement": False})
    stage2 = search(req2)
    stage2["prf_original_query"] = req.query
    stage2["prf_expanded_query"] = prf_query
    stage2["prf_added_terms"]    = prf_result.get("added_terms", [])
    return stage2


# ── Evaluation ─────────────────────────────────────────────────────────────────

class GatewayEvalRequest(BaseModel):
    dataset_name: str
    model: str
    top_k: int = 100
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    fusion_method: str = "rrf"
    apply_refinement: bool = False


@app.post("/evaluate")
def evaluate(req: GatewayEvalRequest):
    return _proxy("post", f"{RANKING_URL}/evaluate", json=req.model_dump())


# ── Query suggestions ──────────────────────────────────────────────────────────

class SuggestRequest(BaseModel):
    partial: str
    history: List[str] = []
    top_n: int = 5


@app.post("/suggest")
def suggest(req: SuggestRequest):
    return _proxy("post", f"{REFINEMENT_URL}/suggest", json=req.model_dump())


# ── Preprocess ─────────────────────────────────────────────────────────────────

class PreprocessGwRequest(BaseModel):
    texts: List[str]
    lowercase: bool = True
    remove_stopwords: bool = True
    stem: bool = False
    lemmatize: bool = True
    remove_punctuation: bool = True


@app.post("/preprocess")
def preprocess(req: PreprocessGwRequest):
    return _proxy("post", f"{PREPROCESSING_URL}/preprocess", json=req.model_dump())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
