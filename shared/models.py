from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Preprocessing ─────────────────────────────────────────────────────────────
class PreprocessRequest(BaseModel):
    texts: List[str]
    lowercase: bool = True
    remove_stopwords: bool = True
    stem: bool = False
    lemmatize: bool = True
    remove_punctuation: bool = True


class PreprocessResponse(BaseModel):
    processed: List[str]


# ── Indexing ──────────────────────────────────────────────────────────────────
class BuildIndexRequest(BaseModel):
    dataset_name: str
    models: List[str] = ["tfidf", "bm25", "embedding"]
    max_docs: Optional[int] = None   # None → full dataset


class BuildIndexResponse(BaseModel):
    status: str
    message: str
    dataset_name: str
    doc_count: int


class IndexStatusResponse(BaseModel):
    dataset_name: str
    indexes_ready: Dict[str, bool]


# ── Search ────────────────────────────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str
    dataset_name: str
    model: str = "bm25"                    # tfidf | bm25 | embedding | hybrid_serial | hybrid_parallel
    top_k: int = 10
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    fusion_method: str = "rrf"             # rrf | linear  (for hybrid_parallel)
    embedding_models: List[str] = ["all-MiniLM-L6-v2"]   # for hybrid parallel
    tfidf_weight: float = 0.33
    bm25_weight: float = 0.33
    embedding_weight: float = 0.34
    # For embedding / hybrid models: which embedding model keys to use
    # e.g. ["minilm"], ["mpnet"], or ["minilm","mpnet"] for multi-model fusion
    embedding_model_keys: List[str] = ["minilm"]
    apply_refinement: bool = False
    refinement_methods: List[str] = ["spell_correct", "expand_synonyms"]


class SearchResult(BaseModel):
    rank: int
    doc_id: str
    score: float
    text: str
    title: Optional[str] = None


class SearchResponse(BaseModel):
    query_original: str
    query_refined: str
    model: str
    dataset_name: str
    results: List[SearchResult]
    search_time_ms: float


# ── Evaluation ────────────────────────────────────────────────────────────────
class EvaluateRequest(BaseModel):
    dataset_name: str
    model: str
    top_k: int = 100
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    fusion_method: str = "rrf"
    apply_refinement: bool = False


class MetricResult(BaseModel):
    map: float
    recall: float
    precision_at_10: float
    ndcg: float
    ndcg_at_10: float


class EvaluateResponse(BaseModel):
    dataset_name: str
    model: str
    metrics: MetricResult
    query_count: int
    evaluation_time_s: float


# ── Query Refinement ──────────────────────────────────────────────────────────
class RefineRequest(BaseModel):
    query: str
    methods: List[str] = ["spell_correct", "expand_synonyms"]
    history: List[str] = []
    top_docs_texts: List[str] = []   # for pseudo-relevance feedback


class RefineResponse(BaseModel):
    original_query: str
    refined_query: str
    corrections: Dict[str, str] = {}
    added_terms: List[str] = []


class SuggestionRequest(BaseModel):
    partial: str
    history: List[str] = []
    top_n: int = 5


class SuggestionResponse(BaseModel):
    suggestions: List[str]
