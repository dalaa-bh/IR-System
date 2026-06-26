"""
Retrieval Service  –  Port 8003
Responsibility:
  • Load pre-built indexes from disk (lazy, cached in memory)
  • Perform search with TF-IDF, BM25, Embedding, Hybrid-Serial, Hybrid-Parallel
  • Return ranked document lists
"""
import sys, pickle, json, time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import faiss
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from rank_bm25 import BM25Okapi
from scipy.sparse import load_npz
from sentence_transformers import SentenceTransformer

from shared.config import (INDEX_DIR, DATA_DIR, DATASETS, EMBEDDING_MODELS,
                           RRF_K, DEFAULT_TOP_K, HYBRID_CANDIDATE_K)
from shared.models import SearchRequest, SearchResponse, SearchResult
from shared.preprocessing_utils import preprocess, tokenize_preprocessed

app = FastAPI(title="Retrieval Service", version="1.0")

# ── In-memory cache ───────────────────────────────────────────────────────────
_cache: Dict[str, object] = {}
_doc_texts: Dict[str, Dict[str, str]] = {}        # dataset_name → {doc_id: text}
_embed_models: Dict[str, SentenceTransformer] = {}  # model_key → loaded model


def _get_embed_model(model_key: str = "minilm") -> SentenceTransformer:
    """Return (and cache) a SentenceTransformer by model key."""
    if model_key not in _embed_models:
        model_id = EMBEDDING_MODELS.get(model_key)
        if not model_id:
            raise ValueError(f"Unknown embedding model key '{model_key}'.")
        _embed_models[model_key] = SentenceTransformer(model_id)
    return _embed_models[model_key]


def _load_doc_texts(dataset_name: str) -> Dict[str, str]:
    if dataset_name not in _doc_texts:
        path = DATA_DIR / dataset_name / "docs.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"docs.jsonl not found for '{dataset_name}'.")
        texts = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                texts[row["doc_id"]] = row["text"]
        _doc_texts[dataset_name] = texts
    return _doc_texts[dataset_name]


def _load_tfidf(dataset_name: str):
    key = f"tfidf_{dataset_name}"
    if key not in _cache:
        d = INDEX_DIR / dataset_name / "tfidf"
        _cache[key] = {
            "vectorizer": joblib.load(d / "vectorizer.pkl"),
            "matrix":     load_npz(str(d / "matrix.npz")),
            "doc_ids":    pickle.load(open(d / "doc_ids.pkl", "rb")),
        }
    return _cache[key]


def _load_bm25(dataset_name: str, k1: float = 1.5, b: float = 0.75):
    """Load BM25 index; rebuild with new params if they differ from stored."""
    key = f"bm25_{dataset_name}_{k1}_{b}"
    if key not in _cache:
        d = INDEX_DIR / dataset_name / "bm25"
        stored = pickle.load(open(d / "bm25.pkl", "rb"))
        # If params match the default stored object, use it directly
        if abs(stored.k1 - k1) < 1e-6 and abs(stored.b - b) < 1e-6:
            bm25_obj = stored
        else:
            # Rebuild with new params from stored tokenized corpus
            corpus = pickle.load(open(d / "tokenized_corpus.pkl", "rb"))
            bm25_obj = BM25Okapi(corpus, k1=k1, b=b)
        doc_ids = pickle.load(open(d / "doc_ids.pkl", "rb"))
        _cache[key] = {"bm25": bm25_obj, "doc_ids": doc_ids}
    return _cache[key]


def _load_faiss(dataset_name: str, model_key: str = "minilm"):
    """Load FAISS index for a specific embedding model key."""
    cache_key = f"faiss_{dataset_name}_{model_key}"
    if cache_key not in _cache:
        # Try per-model dir first, fall back to legacy "embedding/" for minilm
        per_model_dir = INDEX_DIR / dataset_name / f"embedding_{model_key}"
        legacy_dir    = INDEX_DIR / dataset_name / "embedding"
        d = per_model_dir if (per_model_dir / "faiss.index").exists() else legacy_dir
        if not (d / "faiss.index").exists():
            raise FileNotFoundError(
                f"Embedding index for model '{model_key}' not found in '{dataset_name}'. "
                f"Run build with model key '{model_key}' first."
            )
        index   = faiss.read_index(str(d / "faiss.index"))
        doc_ids = pickle.load(open(d / "doc_ids.pkl", "rb"))
        _cache[cache_key] = {"index": index, "doc_ids": doc_ids}
    return _cache[cache_key]


# ── Individual retrieval functions ────────────────────────────────────────────

def _search_tfidf(query: str, dataset_name: str, top_k: int) -> List[Tuple[str, float]]:
    data  = _load_tfidf(dataset_name)
    vec   = data["vectorizer"]
    mat   = data["matrix"]
    ids   = data["doc_ids"]
    q_vec = vec.transform([preprocess(query)])
    scores = (mat @ q_vec.T).toarray().flatten()
    top_idx = np.argpartition(scores, -min(top_k, len(scores)))[-top_k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    return [(ids[i], float(scores[i])) for i in top_idx if scores[i] > 0]


def _search_bm25(query: str, dataset_name: str, top_k: int,
                 k1: float = 1.5, b: float = 0.75) -> List[Tuple[str, float]]:
    data   = _load_bm25(dataset_name, k1, b)
    bm25   = data["bm25"]
    ids    = data["doc_ids"]
    tokens = tokenize_preprocessed(preprocess(query))
    scores = bm25.get_scores(tokens)
    top_idx = np.argpartition(scores, -min(top_k, len(scores)))[-top_k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    return [(ids[i], float(scores[i])) for i in top_idx if scores[i] > 0]


def _search_embedding(query: str, dataset_name: str, top_k: int,
                      model_key: str = "minilm") -> List[Tuple[str, float]]:
    """Dense retrieval using a single embedding model identified by model_key."""
    data    = _load_faiss(dataset_name, model_key)
    index   = data["index"]
    ids     = data["doc_ids"]
    model   = _get_embed_model(model_key)
    q_emb   = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append((ids[idx], float(score)))
    return results


# ── Hybrid retrieval ──────────────────────────────────────────────────────────

def _rrf_fusion(ranked_lists: List[List[Tuple[str, float]]], k: int = RRF_K) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion across multiple ranked lists."""
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def _linear_fusion(ranked_lists: List[List[Tuple[str, float]]],
                   weights: List[float]) -> List[Tuple[str, float]]:
    """Weighted linear combination of normalised scores."""
    all_docs: Dict[str, float] = {}
    for ranked, w in zip(ranked_lists, weights):
        if not ranked:
            continue
        max_s = max(s for _, s in ranked) or 1.0
        for doc_id, score in ranked:
            all_docs[doc_id] = all_docs.get(doc_id, 0.0) + w * (score / max_s)
    return sorted(all_docs.items(), key=lambda x: x[1], reverse=True)


def _search_hybrid_serial(query: str, dataset_name: str, top_k: int,
                          bm25_k1: float, bm25_b: float,
                          model_key: str = "minilm") -> List[Tuple[str, float]]:
    """
    Serial Hybrid: Stage-1 BM25 → large candidate set → Stage-2 Embedding re-rank.
    Uses a single embedding model for the re-ranking stage.
    """
    cands = _search_bm25(query, dataset_name, HYBRID_CANDIDATE_K, bm25_k1, bm25_b)
    if not cands:
        return []
    cand_ids   = [d for d, _ in cands]
    model      = _get_embed_model(model_key)
    doc_lookup = _load_doc_texts(dataset_name)
    cand_texts = [doc_lookup.get(d, "") for d in cand_ids]
    q_emb      = model.encode([query], normalize_embeddings=True).astype("float32")
    c_emb      = model.encode(cand_texts, batch_size=64, normalize_embeddings=True).astype("float32")
    scores     = (c_emb @ q_emb.T).flatten()
    top_idx    = np.argsort(scores)[::-1][:top_k]
    return [(cand_ids[i], float(scores[i])) for i in top_idx]


def _search_hybrid_parallel(query: str, dataset_name: str, top_k: int,
                             bm25_k1: float, bm25_b: float,
                             fusion_method: str,
                             tfidf_w: float, bm25_w: float, emb_w: float,
                             embedding_model_keys: List[str] = None,
                             ) -> List[Tuple[str, float]]:
    """
    Parallel Hybrid: TF-IDF + BM25 + one or more Embedding models run simultaneously.
    All result lists are fused via RRF or weighted linear combination.
    Using multiple embedding models gives richer signal — each captures different
    semantic facets (e.g. MiniLM is optimised for speed, MPNet for accuracy).
    """
    if embedding_model_keys is None:
        embedding_model_keys = ["minilm"]

    ranked_lists: List[List[Tuple[str, float]]] = []
    ranked_lists.append(_search_tfidf(query, dataset_name, DEFAULT_TOP_K))
    ranked_lists.append(_search_bm25(query, dataset_name, DEFAULT_TOP_K, bm25_k1, bm25_b))

    # Run each requested embedding model and add its ranked list
    for key in embedding_model_keys:
        try:
            ranked_lists.append(_search_embedding(query, dataset_name, DEFAULT_TOP_K, key))
        except FileNotFoundError:
            # Index for this model not built yet — skip gracefully
            pass

    if fusion_method == "rrf":
        fused = _rrf_fusion(ranked_lists)
    else:  # linear — split emb_w equally across all embedding models
        n_emb = max(len(embedding_model_keys), 1)
        per_emb_w = emb_w / n_emb
        weights = [tfidf_w, bm25_w] + [per_emb_w] * n_emb
        fused = _linear_fusion(ranked_lists, weights)

    return fused[:top_k]


# ── Endpoint ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "retrieval"}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    if req.dataset_name not in DATASETS:
        raise HTTPException(404, f"Unknown dataset '{req.dataset_name}'.")

    idx_dir = INDEX_DIR / req.dataset_name
    if not idx_dir.exists():
        raise HTTPException(400, f"No indexes built for '{req.dataset_name}'. Run /build first.")

    t0 = time.perf_counter()
    model = req.model.lower()

    try:
        if model == "tfidf":
            results = _search_tfidf(req.query, req.dataset_name, req.top_k)
        elif model == "bm25":
            results = _search_bm25(req.query, req.dataset_name, req.top_k, req.bm25_k1, req.bm25_b)
        elif model == "embedding":
            key = req.embedding_model_keys[0] if req.embedding_model_keys else "minilm"
            results = _search_embedding(req.query, req.dataset_name, req.top_k, key)
        elif model == "hybrid_serial":
            key = req.embedding_model_keys[0] if req.embedding_model_keys else "minilm"
            results = _search_hybrid_serial(req.query, req.dataset_name, req.top_k,
                                            req.bm25_k1, req.bm25_b, key)
        elif model == "hybrid_parallel":
            results = _search_hybrid_parallel(req.query, req.dataset_name, req.top_k,
                                              req.bm25_k1, req.bm25_b,
                                              req.fusion_method,
                                              req.tfidf_weight, req.bm25_weight, req.embedding_weight,
                                              req.embedding_model_keys or ["minilm"])
        else:
            raise HTTPException(400, f"Unknown model '{model}'.")
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))

    elapsed_ms = (time.perf_counter() - t0) * 1000
    doc_lookup = _load_doc_texts(req.dataset_name)

    search_results = [
        SearchResult(
            rank=rank,
            doc_id=doc_id,
            score=score,
            text=doc_lookup.get(doc_id, "")[:500],
        )
        for rank, (doc_id, score) in enumerate(results[:req.top_k], start=1)
    ]

    return SearchResponse(
        query_original=req.query,
        query_refined=req.query,
        model=model,
        dataset_name=req.dataset_name,
        results=search_results,
        search_time_ms=round(elapsed_ms, 2),
    )


@app.get("/models")
def list_models():
    return {
        "models": ["tfidf", "bm25", "embedding", "hybrid_serial", "hybrid_parallel"],
        "descriptions": {
            "tfidf":            "Vector Space Model with TF-IDF weighting",
            "bm25":             "BM25 probabilistic model (Okapi BM25)",
            "embedding":        "Dense retrieval using sentence-transformers + FAISS",
            "hybrid_serial":    "Serial: BM25 candidate set → Embedding re-rank",
            "hybrid_parallel":  "Parallel: TF-IDF + BM25 + N×Embedding models → score fusion",
        },
        "embedding_model_keys": list(EMBEDDING_MODELS.keys()),
        "embedding_models": EMBEDDING_MODELS,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8003, reload=False)
