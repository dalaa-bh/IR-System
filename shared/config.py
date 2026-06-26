import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "indexes"

# ── Service URLs ──────────────────────────────────────────────────────────────
PREPROCESSING_URL = os.getenv("PREPROCESSING_URL", "http://localhost:8001")
INDEXING_URL      = os.getenv("INDEXING_URL",      "http://localhost:8002")
RETRIEVAL_URL     = os.getenv("RETRIEVAL_URL",     "http://localhost:8003")
RANKING_URL       = os.getenv("RANKING_URL",       "http://localhost:8004")
REFINEMENT_URL    = os.getenv("REFINEMENT_URL",    "http://localhost:8005")
GATEWAY_URL       = os.getenv("GATEWAY_URL",       "http://localhost:8000")

# ── Datasets ──────────────────────────────────────────────────────────────────
DATASETS = {
    "antique": {
        "name": "ANTIQUE",
        "description": "Yahoo! Answers passages (~403K docs)",
        "ir_dataset_id": "antique",
        "test_split_id": "antique/test",
        "doc_count": 403666,
    },
    "beir-quora": {
        "name": "BEIR/Quora",
        "description": "Quora question-pairs dataset (~522K docs)",
        "ir_dataset_id": "beir/quora",
        "test_split_id": "beir/quora/test",
        "doc_count": 522931,
    },
}

# ── BM25 defaults ─────────────────────────────────────────────────────────────
BM25_K1_DEFAULT = 1.5
BM25_B_DEFAULT  = 0.75

# ── Embedding models (key → HuggingFace model ID) ────────────────────────────
EMBEDDING_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",   # 384-dim, very fast
    "mpnet":  "sentence-transformers/all-mpnet-base-v2",   # 768-dim, higher quality
}
EMBEDDING_DIMS = {
    "minilm": 384,
    "mpnet":  768,
}
EMBEDDING_MODEL = EMBEDDING_MODELS["minilm"]   # default for single-model search
EMBEDDING_DIM   = EMBEDDING_DIMS["minilm"]

# ── Retrieval ─────────────────────────────────────────────────────────────────
DEFAULT_TOP_K        = 100
HYBRID_CANDIDATE_K   = 500   # candidates for serial hybrid first stage
RRF_K                = 60    # constant for Reciprocal Rank Fusion

# ── Batch processing ──────────────────────────────────────────────────────────
EMBED_BATCH_SIZE = 256
