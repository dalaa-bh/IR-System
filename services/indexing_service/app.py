"""
Indexing Service  –  Port 8002
Responsibility:
  • Download / load ir_datasets
  • Build TF-IDF, BM25, and Embedding (FAISS) indexes
  • Persist indexes to disk for the Retrieval Service to consume
"""
import sys, pickle, json, time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import joblib
import faiss
from fastapi import FastAPI, BackgroundTasks, HTTPException
from rank_bm25 import BM25Okapi
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from shared.config import DATA_DIR, INDEX_DIR, DATASETS, EMBEDDING_MODELS, EMBED_BATCH_SIZE
from shared.models import BuildIndexRequest, BuildIndexResponse, IndexStatusResponse
from shared.preprocessing_utils import preprocess, tokenize_preprocessed

app = FastAPI(title="Indexing Service", version="1.0")

# ── In-memory build-status tracker ───────────────────────────────────────────
_build_status: Dict[str, str] = {}   # dataset_name → "idle|building|done|error"

# ── Helpers ───────────────────────────────────────────────────────────────────

def _dataset_index_dir(dataset_name: str) -> Path:
    p = INDEX_DIR / dataset_name
    p.mkdir(parents=True, exist_ok=True)
    return p


def _dataset_data_dir(dataset_name: str) -> Path:
    p = DATA_DIR / dataset_name
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_docs_from_cache(dataset_name: str):
    """Load docs.jsonl → list of (doc_id, text) tuples."""
    docs_path = _dataset_data_dir(dataset_name) / "docs.jsonl"
    if not docs_path.exists():
        raise FileNotFoundError(f"Docs cache not found. Run scripts/download_datasets.py first.")
    docs = []
    with open(docs_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append((row["doc_id"], row["text"]))
    return docs


def _preprocess_docs(docs, max_docs: Optional[int] = None):
    texts_raw = [t for _, t in docs[:max_docs]] if max_docs else [t for _, t in docs]
    doc_ids   = [d for d, _ in docs[:max_docs]] if max_docs else [d for d, _ in docs]
    print(f"  Preprocessing {len(texts_raw):,} docs …")
    processed = [preprocess(t) for t in tqdm(texts_raw, ncols=80)]
    return doc_ids, processed


# ── Index builders ────────────────────────────────────────────────────────────

def _build_tfidf(doc_ids, processed_texts, idx_dir: Path):
    print("  Building TF-IDF index …")
    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(processed_texts)
    tfidf_dir = idx_dir / "tfidf"
    tfidf_dir.mkdir(exist_ok=True)
    joblib.dump(vectorizer, tfidf_dir / "vectorizer.pkl")
    save_npz(str(tfidf_dir / "matrix.npz"), matrix)
    with open(tfidf_dir / "doc_ids.pkl", "wb") as f:
        pickle.dump(doc_ids, f)
    print(f"  TF-IDF index saved ({matrix.shape[0]:,} docs, {matrix.shape[1]:,} terms).")


def _build_bm25(doc_ids, processed_texts, idx_dir: Path, k1=1.5, b=0.75):
    print("  Building BM25 index …")
    tokenized = [tokenize_preprocessed(t) for t in processed_texts]
    bm25 = BM25Okapi(tokenized, k1=k1, b=b)
    bm25_dir = idx_dir / "bm25"
    bm25_dir.mkdir(exist_ok=True)
    with open(bm25_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    with open(bm25_dir / "doc_ids.pkl", "wb") as f:
        pickle.dump(doc_ids, f)
    # save tokenized corpus for parameter re-building on demand
    with open(bm25_dir / "tokenized_corpus.pkl", "wb") as f:
        pickle.dump(tokenized, f)
    print(f"  BM25 index saved ({len(doc_ids):,} docs).")


def _build_embedding(doc_ids, raw_texts, idx_dir: Path, model_key: str = "minilm"):
    """Build a FAISS index for a specific embedding model identified by model_key."""
    model_id = EMBEDDING_MODELS.get(model_key)
    if not model_id:
        raise ValueError(f"Unknown embedding model key: '{model_key}'. "
                         f"Available: {list(EMBEDDING_MODELS.keys())}")
    print(f"  Building Embedding index [{model_key}] ({model_id}) …")
    model = SentenceTransformer(model_id)
    embeddings = model.encode(
        raw_texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.array(embeddings, dtype="float32")
    dim = embeddings.shape[1]
    if len(doc_ids) > 50_000:
        n_clusters = min(int(np.sqrt(len(doc_ids))), 2048)
        quantizer  = faiss.IndexFlatIP(dim)
        index      = faiss.IndexIVFFlat(quantizer, dim, n_clusters, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
        index.add(embeddings)
        index.nprobe = min(64, n_clusters)
    else:
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
    # Store each model in its own subdirectory: embedding_minilm / embedding_mpnet
    emb_dir = idx_dir / f"embedding_{model_key}"
    emb_dir.mkdir(exist_ok=True)
    faiss.write_index(index, str(emb_dir / "faiss.index"))
    with open(emb_dir / "doc_ids.pkl", "wb") as f:
        pickle.dump(doc_ids, f)
    # Also write to legacy "embedding/" dir if this is the default model (minilm)
    if model_key == "minilm":
        legacy = idx_dir / "embedding"
        legacy.mkdir(exist_ok=True)
        faiss.write_index(index, str(legacy / "faiss.index"))
        with open(legacy / "doc_ids.pkl", "wb") as f:
            pickle.dump(doc_ids, f)
    print(f"  Embedding [{model_key}] saved ({len(doc_ids):,} docs, dim={dim}).")


def _build_inverted_index(doc_ids, processed_texts, idx_dir: Path):
    """Simple term → [doc_ids] inverted index stored as JSON."""
    print("  Building Inverted Index …")
    inv_idx: Dict[str, List[str]] = {}
    for doc_id, text in zip(doc_ids, processed_texts):
        for term in set(text.split()):
            if term:
                inv_idx.setdefault(term, []).append(doc_id)
    inv_dir = idx_dir / "inverted"
    inv_dir.mkdir(exist_ok=True)
    with open(inv_dir / "index.pkl", "wb") as f:
        pickle.dump(inv_idx, f)
    print(f"  Inverted index saved ({len(inv_idx):,} unique terms).")


# ── Background task ───────────────────────────────────────────────────────────

def _do_build(dataset_name: str, models: List[str], max_docs: Optional[int]):
    _build_status[dataset_name] = "building"
    try:
        idx_dir  = _dataset_index_dir(dataset_name)
        docs     = _load_docs_from_cache(dataset_name)
        doc_ids, processed = _preprocess_docs(docs, max_docs)
        raw_texts = [t for _, t in (docs[:max_docs] if max_docs else docs)]

        if "tfidf" in models:
            _build_tfidf(doc_ids, processed, idx_dir)
        if "bm25" in models:
            _build_bm25(doc_ids, processed, idx_dir)
        # Build a FAISS index for every requested embedding model key
        emb_keys = [m for m in models if m in EMBEDDING_MODELS]
        if not emb_keys and "embedding" in models:
            emb_keys = list(EMBEDDING_MODELS.keys())   # build all if generic "embedding" requested
        for key in emb_keys:
            _build_embedding(doc_ids, raw_texts, idx_dir, model_key=key)
        # Always build inverted index last
        _build_inverted_index(doc_ids, processed, idx_dir)

        # Save doc count
        with open(idx_dir / "meta.json", "w") as f:
            json.dump({"doc_count": len(doc_ids), "dataset": dataset_name}, f)

        _build_status[dataset_name] = "done"
        print(f"\n✓ Indexes for '{dataset_name}' built successfully.")
    except Exception as e:
        _build_status[dataset_name] = f"error: {e}"
        print(f"✗ Index build failed for '{dataset_name}': {e}")
        raise


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "indexing"}


@app.get("/datasets")
def list_datasets():
    return {"datasets": list(DATASETS.keys()), "info": DATASETS}


@app.post("/build", response_model=BuildIndexResponse)
def build_index(req: BuildIndexRequest, bg: BackgroundTasks):
    if _build_status.get(req.dataset_name) == "building":
        raise HTTPException(400, f"Already building index for '{req.dataset_name}'.")
    if req.dataset_name not in DATASETS:
        raise HTTPException(404, f"Unknown dataset '{req.dataset_name}'.")
    bg.add_task(_do_build, req.dataset_name, req.models, req.max_docs)
    return BuildIndexResponse(
        status="started",
        message=f"Background index build started for '{req.dataset_name}'.",
        dataset_name=req.dataset_name,
        doc_count=0,
    )


@app.get("/status/{dataset_name}")
def index_status(dataset_name: str) -> IndexStatusResponse:
    idx_dir = INDEX_DIR / dataset_name
    ready: Dict[str, bool] = {
        "tfidf":    (idx_dir / "tfidf"    / "vectorizer.pkl").exists(),
        "bm25":     (idx_dir / "bm25"     / "bm25.pkl").exists(),
        "inverted": (idx_dir / "inverted" / "index.pkl").exists(),
    }
    # Report status for each embedding model individually
    for key in EMBEDDING_MODELS:
        ready[f"embedding_{key}"] = (idx_dir / f"embedding_{key}" / "faiss.index").exists()
    return IndexStatusResponse(dataset_name=dataset_name, indexes_ready=ready)


@app.get("/build_status/{dataset_name}")
def get_build_status(dataset_name: str):
    return {"dataset_name": dataset_name, "status": _build_status.get(dataset_name, "idle")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8002, reload=False)
