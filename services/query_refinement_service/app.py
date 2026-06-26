"""
Query Refinement Service  –  Port 8005
Responsibility:
  • Spell correction
  • Synonym expansion (WordNet)
  • Pseudo-Relevance Feedback (PRF) term expansion
  • Query suggestion from search history
"""
import sys, re, math
from collections import Counter
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import nltk
from nltk.corpus import wordnet, stopwords
from spellchecker import SpellChecker
from fastapi import FastAPI
from shared.models import (RefineRequest, RefineResponse,
                           SuggestionRequest, SuggestionResponse)
from shared.preprocessing_utils import tokenize

# Ensure required NLTK corpora are available
for _pkg in ("wordnet", "stopwords", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

app = FastAPI(title="Query Refinement Service", version="1.0")

_SPELL    = SpellChecker()
_STOPW    = set(stopwords.words("english"))
_MAX_SYNS = 2    # max synonyms per query token
_PRF_TERMS = 5   # how many new terms to add from PRF


# ── Spell correction ──────────────────────────────────────────────────────────

def _spell_correct(query: str) -> tuple[str, Dict[str, str]]:
    tokens = query.split()
    corrections: Dict[str, str] = {}
    corrected_tokens = []
    for t in tokens:
        if not t.isalpha():
            corrected_tokens.append(t)
            continue
        correction = _SPELL.correction(t)
        if correction and correction != t:
            corrections[t] = correction
            corrected_tokens.append(correction)
        else:
            corrected_tokens.append(t)
    return " ".join(corrected_tokens), corrections


# ── Synonym expansion via WordNet ─────────────────────────────────────────────

def _get_synonyms(word: str) -> List[str]:
    syns = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            name = lemma.name().replace("_", " ").lower()
            if name != word and name not in _STOPW and len(name) > 2:
                syns.add(name)
    return list(syns)[:_MAX_SYNS]


def _expand_synonyms(query: str) -> tuple[str, List[str]]:
    tokens = tokenize(query)
    added: List[str] = []
    for t in tokens:
        if t in _STOPW:
            continue
        syns = _get_synonyms(t)
        added.extend(syns)
    unique_added = list(dict.fromkeys(added))[:6]  # deduplicate, max 6 new terms
    expanded = query
    if unique_added:
        expanded = query + " " + " ".join(unique_added)
    return expanded, unique_added


# ── Pseudo-Relevance Feedback (Rocchio-style term extraction) ─────────────────

def _prf_expand(query: str, top_doc_texts: List[str]) -> tuple[str, List[str]]:
    """Add high-IDF terms from top retrieved documents to the query."""
    if not top_doc_texts:
        return query, []
    query_terms = set(tokenize(query))
    tf_counter: Counter = Counter()
    doc_freq: Counter = Counter()
    for text in top_doc_texts:
        tokens = set(tokenize(text))
        tokens -= _STOPW
        tokens -= query_terms
        for t in tokens:
            doc_freq[t] += 1
        tf_counter.update(tokenize(text))
    N = len(top_doc_texts)
    scored = []
    for term, df in doc_freq.items():
        if term in query_terms or term in _STOPW or len(term) < 3:
            continue
        idf = math.log((N + 1) / (df + 1))
        scored.append((term, tf_counter[term] * idf))
    scored.sort(key=lambda x: x[1], reverse=True)
    new_terms = [t for t, _ in scored[:_PRF_TERMS]]
    expanded  = query + " " + " ".join(new_terms) if new_terms else query
    return expanded, new_terms


# ── History-based query weighting ─────────────────────────────────────────────

def _history_weight(query: str, history: List[str]) -> str:
    """Re-weight query by adding terms that appeared in recent history."""
    if not history:
        return query
    hist_tokens = Counter(t for h in history[-5:] for t in tokenize(h))
    query_terms = set(tokenize(query))
    extra = [t for t, c in hist_tokens.most_common(3)
             if t not in query_terms and t not in _STOPW and c > 1]
    if extra:
        return query + " " + " ".join(extra)
    return query


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/refine", response_model=RefineResponse)
def refine_query(req: RefineRequest) -> RefineResponse:
    query = req.query
    all_corrections: Dict[str, str] = {}
    all_added: List[str] = []

    if "spell_correct" in req.methods:
        query, corrs = _spell_correct(query)
        all_corrections.update(corrs)

    if "history" in req.methods:
        query = _history_weight(query, req.history)

    if "expand_synonyms" in req.methods:
        query, syns = _expand_synonyms(query)
        all_added.extend(syns)

    if "pseudo_rf" in req.methods and req.top_docs_texts:
        query, prf_terms = _prf_expand(query, req.top_docs_texts)
        all_added.extend(prf_terms)

    return RefineResponse(
        original_query=req.query,
        refined_query=query,
        corrections=all_corrections,
        added_terms=list(dict.fromkeys(all_added)),
    )


@app.post("/suggest", response_model=SuggestionResponse)
def suggest_queries(req: SuggestionRequest) -> SuggestionResponse:
    """
    Return query suggestions based on partial input and search history.
    Simple prefix-match on history; real systems would use a trie or ML model.
    """
    partial = req.partial.lower().strip()
    matches = [h for h in req.history if h.lower().startswith(partial) and h != partial]
    # Remove duplicates, keep order
    seen, unique = set(), []
    for m in matches:
        if m not in seen:
            seen.add(m)
            unique.append(m)
    return SuggestionResponse(suggestions=unique[:req.top_n])


@app.get("/health")
def health():
    return {"status": "ok", "service": "query_refinement"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8005, reload=False)
