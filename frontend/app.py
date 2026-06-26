"""
IR System – Streamlit Frontend
Connects to the API Gateway (port 8000) to provide a full UI for:
  - Dataset selection
  - Model selection with parameter controls
  - Query input + refinement options
  - Result display
  - Evaluation dashboard
"""
import json
import time
from typing import Any, Dict, List, Optional

import requests
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Config ─────────────────────────────────────────────────────────────────────
GATEWAY = "http://localhost:8000"
DATASETS_INFO = {
    "antique":    {"label": "ANTIQUE (~403K docs, Yahoo! Answers)",   "color": "#4C8BF5"},
    "beir-quora": {"label": "BEIR/Quora (~522K docs, Quora Q-pairs)", "color": "#34A853"},
}
MODELS = {
    "tfidf":            "VSM / TF-IDF",
    "bm25":             "BM25 (Okapi)",
    "embedding":        "Embedding (FAISS)",
    "hybrid_serial":    "Hybrid – Serial",
    "hybrid_parallel":  "Hybrid – Parallel",
}
REFINEMENT_METHODS = {
    "spell_correct":  "Spell Correction",
    "expand_synonyms":"Synonym Expansion",
    "pseudo_rf":      "Pseudo-Relevance Feedback",
    "history":        "History-based Weighting",
}

# ── Session state defaults ──────────────────────────────────────────────────────
if "search_history" not in st.session_state:
    st.session_state.search_history: List[str] = []
if "last_results" not in st.session_state:
    st.session_state.last_results = None


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get(path: str, **kwargs) -> Optional[Dict]:
    try:
        r = requests.get(f"{GATEWAY}{path}", timeout=30, **kwargs)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Request failed: {e}")
        return None


def _post(path: str, payload: Dict, timeout: int = 300) -> Optional[Dict]:
    try:
        r = requests.post(f"{GATEWAY}{path}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Request failed: {e}")
        return None


def _service_status() -> Dict[str, str]:
    data = _get("/health")
    return data.get("services", {}) if data else {}


# ── Page: Search ───────────────────────────────────────────────────────────────

def page_search():
    st.header("Search")

    col_left, col_right = st.columns([2, 1])

    with col_left:
        # Dataset selector
        dataset = st.selectbox(
            "Dataset",
            options=list(DATASETS_INFO.keys()),
            format_func=lambda k: DATASETS_INFO[k]["label"],
        )

        # Query input + history suggestions
        history = st.session_state.search_history
        query = st.text_input("Enter your query", placeholder="Type something…")

        if query and history:
            matches = [h for h in history if h.lower().startswith(query.lower()) and h != query]
            if matches:
                chosen = st.selectbox("Did you mean?", ["—"] + matches[:5])
                if chosen != "—":
                    query = chosen

    with col_right:
        # Model selection
        model = st.selectbox("Retrieval Model", options=list(MODELS.keys()),
                             format_func=lambda k: MODELS[k])
        top_k = st.slider("Results to show (Top-K)", 5, 50, 10)

        # BM25 parameter controls (always visible for transparency)
        with st.expander("BM25 Parameters", expanded=(model == "bm25")):
            bm25_k1 = st.slider("k₁  (term saturation)", 0.5, 3.0, 1.5, 0.1)
            bm25_b  = st.slider("b   (length normalisation)", 0.0, 1.0, 0.75, 0.05)
            st.caption("**k₁**: higher → more weight on term frequency. "
                       "**b=1** = full length normalisation; **b=0** = none.")

        # Hybrid-specific controls
        # Embedding model selector (for embedding / hybrid modes)
        emb_model_keys = ["minilm"]
        if model in ("embedding", "hybrid_serial", "hybrid_parallel"):
            with st.expander("Embedding Model", expanded=True):
                if model == "hybrid_parallel":
                    emb_model_keys = st.multiselect(
                        "Embedding models to fuse (select ≥1)",
                        options=["minilm", "mpnet"],
                        default=["minilm", "mpnet"],
                        format_func=lambda k: {
                            "minilm": "MiniLM-L6 (fast, 384-dim)",
                            "mpnet":  "MPNet-base (accurate, 768-dim)",
                        }.get(k, k),
                    )
                    if not emb_model_keys:
                        emb_model_keys = ["minilm"]
                    st.caption(
                        "Parallel Hybrid fuses TF-IDF + BM25 + **all selected "
                        "embedding models**. More models = richer signal."
                    )
                else:
                    chosen_key = st.selectbox(
                        "Embedding model",
                        options=["minilm", "mpnet"],
                        format_func=lambda k: {
                            "minilm": "MiniLM-L6 (fast, 384-dim)",
                            "mpnet":  "MPNet-base (accurate, 768-dim)",
                        }.get(k, k),
                    )
                    emb_model_keys = [chosen_key]

        if model == "hybrid_parallel":
            with st.expander("Fusion Settings", expanded=True):
                fusion = st.selectbox("Fusion Method", ["rrf", "linear"],
                                      format_func=lambda x: "Reciprocal Rank Fusion (RRF)" if x == "rrf" else "Weighted Linear Combination")
                if fusion == "linear":
                    w1 = st.slider("TF-IDF weight", 0.0, 1.0, 0.33)
                    w2 = st.slider("BM25 weight",   0.0, 1.0, 0.33)
                    w3 = st.slider("Embedding weight (split across models)", 0.0, 1.0, 0.34)
                else:
                    w1, w2, w3 = 0.33, 0.33, 0.34
        else:
            fusion = "rrf"
            w1, w2, w3 = 0.33, 0.33, 0.34

    # Query refinement
    with st.expander("Query Refinement Options"):
        apply_ref = st.checkbox("Enable Query Refinement", value=False)
        ref_methods = st.multiselect(
            "Refinement Methods",
            options=list(REFINEMENT_METHODS.keys()),
            default=["spell_correct"],
            format_func=lambda k: REFINEMENT_METHODS[k],
            disabled=not apply_ref,
        )
        use_prf = st.checkbox("Use Pseudo-Relevance Feedback (2-stage search)", value=False)

    # Search button
    if st.button("Search", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a query.")
            return

        # Save to history
        if query not in st.session_state.search_history:
            st.session_state.search_history.insert(0, query)
            st.session_state.search_history = st.session_state.search_history[:20]

        with st.spinner("Searching…"):
            payload = {
                "query":                query,
                "dataset_name":         dataset,
                "model":                model,
                "top_k":                top_k,
                "bm25_k1":              bm25_k1,
                "bm25_b":               bm25_b,
                "fusion_method":        fusion,
                "tfidf_weight":         w1,
                "bm25_weight":          w2,
                "embedding_weight":     w3,
                "embedding_model_keys": emb_model_keys,
                "apply_refinement":     apply_ref,
                "refinement_methods":   ref_methods,
                "history":              history,
            }
            endpoint = "/search_prf" if use_prf else "/search"
            data = _post(endpoint, payload)

        if not data:
            return

        st.session_state.last_results = data
        _display_results(data, use_prf)


def _display_results(data: Dict, use_prf: bool = False):
    results = data.get("results", [])
    q_orig  = data.get("query_original", "")
    q_ref   = data.get("query_refined", q_orig)
    ref_info = data.get("refinement", {})
    elapsed  = data.get("search_time_ms", 0)

    # Header metrics
    c1, c2, c3 = st.columns(3)
    c1.metric("Results Found", len(results))
    c2.metric("Search Time", f"{elapsed:.1f} ms")
    c3.metric("Model", MODELS.get(data.get("model", ""), data.get("model", "")))

    # Refinement info
    if q_ref != q_orig or ref_info.get("corrections") or ref_info.get("added_terms"):
        with st.expander("Query Refinement Details", expanded=True):
            st.write(f"**Original query:** `{q_orig}`")
            st.write(f"**Refined query:**  `{q_ref}`")
            if ref_info.get("corrections"):
                st.write("**Spell corrections:**", ref_info["corrections"])
            if ref_info.get("added_terms"):
                st.write("**Added terms:**", ", ".join(ref_info["added_terms"]))
            if use_prf:
                st.write(f"**PRF expanded query:** `{data.get('prf_expanded_query', '')}`")
                st.write("**PRF new terms:**", ", ".join(data.get("prf_added_terms", [])))

    st.divider()

    if not results:
        st.info("No results found. Try a different query or model.")
        return

    for r in results:
        with st.container():
            col_rank, col_body = st.columns([1, 10])
            with col_rank:
                st.markdown(f"### #{r['rank']}")
                st.caption(f"Score: {r['score']:.4f}")
            with col_body:
                st.markdown(f"**Doc ID:** `{r['doc_id']}`")
                text = r.get("text", "")
                # Highlight query terms
                st.write(text[:600] + ("…" if len(text) > 600 else ""))
            st.divider()


# ── Page: Evaluation ───────────────────────────────────────────────────────────

def page_evaluation():
    st.header("System Evaluation")
    st.info(
        "Runs the selected model against all test queries and computes "
        "**MAP, Recall, P@10, nDCG** using the dataset's qrels."
    )

    col1, col2 = st.columns(2)
    with col1:
        dataset = st.selectbox("Dataset", list(DATASETS_INFO.keys()),
                               format_func=lambda k: DATASETS_INFO[k]["label"],
                               key="eval_ds")
        model   = st.selectbox("Model", list(MODELS.keys()),
                               format_func=lambda k: MODELS[k], key="eval_model")
        top_k   = st.slider("Top-K for retrieval", 10, 1000, 100, key="eval_k")
    with col2:
        bm25_k1 = st.slider("BM25 k₁", 0.5, 3.0, 1.5, 0.1, key="eval_k1")
        bm25_b  = st.slider("BM25 b",  0.0, 1.0, 0.75, 0.05, key="eval_b")
        fusion  = st.selectbox("Fusion (hybrid)", ["rrf", "linear"], key="eval_fus")

    run_ref = st.checkbox("Also evaluate WITH query refinement (spell + synonyms)")

    if st.button("Run Evaluation", type="primary"):
        results_table = []
        with st.spinner("Evaluating baseline …"):
            payload = {
                "dataset_name":    dataset,
                "model":           model,
                "top_k":           top_k,
                "bm25_k1":        bm25_k1,
                "bm25_b":         bm25_b,
                "fusion_method":  fusion,
                "apply_refinement": False,
            }
            data = _post("/evaluate", payload, timeout=600)
        if data:
            m = data["metrics"]
            results_table.append({
                "Variant": "Baseline",
                "MAP":  m["map"],
                "Recall": m["recall"],
                "P@10": m["precision_at_10"],
                "nDCG": m["ndcg"],
                "nDCG@10": m["ndcg_at_10"],
                "Queries": data["query_count"],
                "Time (s)": data["evaluation_time_s"],
            })

        if run_ref:
            with st.spinner("Evaluating with query refinement …"):
                payload["apply_refinement"] = True
                data2 = _post("/evaluate", payload, timeout=600)
            if data2:
                m2 = data2["metrics"]
                results_table.append({
                    "Variant": "With Refinement",
                    "MAP":  m2["map"],
                    "Recall": m2["recall"],
                    "P@10": m2["precision_at_10"],
                    "nDCG": m2["ndcg"],
                    "nDCG@10": m2["ndcg_at_10"],
                    "Queries": data2["query_count"],
                    "Time (s)": data2["evaluation_time_s"],
                })

        if results_table:
            import pandas as pd
            df = pd.DataFrame(results_table)
            st.subheader("Results")
            st.dataframe(df.set_index("Variant"), use_container_width=True)

            # Bar chart
            metrics_cols = ["MAP", "Recall", "P@10", "nDCG", "nDCG@10"]
            fig = go.Figure()
            colors = ["#4C8BF5", "#F4A261"]
            for i, row in df.iterrows():
                fig.add_trace(go.Bar(
                    name=row["Variant"],
                    x=metrics_cols,
                    y=[row[c] for c in metrics_cols],
                    marker_color=colors[i % len(colors)],
                ))
            fig.update_layout(
                barmode="group",
                title=f"Evaluation Metrics – {MODELS[model]} on {DATASETS_INFO[dataset]['label']}",
                yaxis=dict(range=[0, 1]),
                xaxis_title="Metric",
                yaxis_title="Score",
            )
            st.plotly_chart(fig, use_container_width=True)


# ── Page: Index Management ──────────────────────────────────────────────────────

def page_indexes():
    st.header("Index Management")
    st.write("Build and monitor indexes for each dataset.")

    dataset = st.selectbox("Dataset", list(DATASETS_INFO.keys()),
                           format_func=lambda k: DATASETS_INFO[k]["label"],
                           key="idx_ds")

    # Status
    status = _get(f"/index_status/{dataset}")
    if status:
        st.subheader("Index Status")
        for name, ready in status.get("indexes_ready", {}).items():
            icon = "✅" if ready else "❌"
            st.write(f"{icon}  **{name.upper()}** index")

    # Build
    st.subheader("Build Indexes")
    models_to_build = st.multiselect("Which models to index",
                                     ["tfidf", "bm25", "embedding"],
                                     default=["tfidf", "bm25", "embedding"])
    max_docs = st.number_input("Max documents (0 = all)", min_value=0, value=0)

    if st.button("Start Building", type="primary"):
        payload = {
            "dataset_name": dataset,
            "models":       models_to_build,
            "max_docs":     None if max_docs == 0 else int(max_docs),
        }
        result = _post("/build_index", payload)
        if result:
            st.success(result.get("message", "Build started."))

    # Poll build status
    bs = _get(f"/build_status/{dataset}")
    if bs:
        status_val = bs.get("status", "idle")
        if status_val == "building":
            st.info("Index build in progress … refresh to update.")
        elif status_val == "done":
            st.success("Indexes are ready!")
        elif status_val.startswith("error"):
            st.error(f"Build error: {status_val}")


# ── Page: Compare Models ────────────────────────────────────────────────────────

def page_compare():
    st.header("Compare Models")
    st.write("Run the same query through multiple models and compare results side-by-side.")

    dataset = st.selectbox("Dataset", list(DATASETS_INFO.keys()),
                           format_func=lambda k: DATASETS_INFO[k]["label"],
                           key="cmp_ds")
    query   = st.text_input("Query", key="cmp_q")
    top_k   = st.slider("Top-K", 5, 20, 5, key="cmp_k")
    models_sel = st.multiselect("Models to compare",
                                list(MODELS.keys()),
                                default=["tfidf", "bm25", "embedding"],
                                format_func=lambda k: MODELS[k])

    if st.button("Compare", type="primary"):
        if not query.strip():
            st.warning("Enter a query.")
            return
        cols = st.columns(len(models_sel)) if models_sel else []
        for col, model in zip(cols, models_sel):
            with col:
                st.subheader(MODELS[model])
                with st.spinner(f"Running {MODELS[model]}…"):
                    data = _post("/search", {
                        "query": query, "dataset_name": dataset,
                        "model": model, "top_k": top_k,
                        "bm25_k1": 1.5, "bm25_b": 0.75,
                    })
                if data:
                    st.caption(f"⏱ {data.get('search_time_ms', 0):.1f} ms")
                    for r in data.get("results", []):
                        st.markdown(f"**#{r['rank']}** `{r['doc_id']}` ({r['score']:.4f})")
                        st.write(r.get("text", "")[:200] + "…")
                        st.divider()


# ── Page: Preprocessing ─────────────────────────────────────────────────────────

def page_preprocessing():
    st.header("Preprocessing Demo")
    st.write("See how the preprocessing pipeline transforms raw text.")

    text = st.text_area("Input text", value="Running quickly towards the beautiful garden!")
    c1, c2, c3 = st.columns(3)
    with c1:
        lower = st.checkbox("Lowercase", True)
        rm_punct = st.checkbox("Remove punctuation", True)
    with c2:
        rm_sw = st.checkbox("Remove stopwords", True)
        stem  = st.checkbox("Stemming", False)
    with c3:
        lemma = st.checkbox("Lemmatisation", True)

    if st.button("Process"):
        data = _post("/preprocess", {
            "texts": [text],
            "lowercase": lower,
            "remove_punctuation": rm_punct,
            "remove_stopwords": rm_sw,
            "stem": stem,
            "lemmatize": lemma,
        })
        if data:
            st.subheader("Result")
            st.code(data["processed"][0])


# ── Page: System Status ──────────────────────────────────────────────────────────

def page_status():
    st.header("System Status")
    status = _service_status()
    if status:
        for svc, state in status.items():
            icon = "🟢" if state == "ok" else "🔴"
            st.write(f"{icon} **{svc.replace('_', ' ').title()}** – {state}")
    else:
        st.warning("Could not reach the API Gateway. Make sure all services are running.")

    st.subheader("Architecture Overview")
    st.code("""
┌──────────────────────────────────────────────────────────────────┐
│                         Streamlit UI (:8501)                      │
└─────────────────────────────┬────────────────────────────────────┘
                              │ HTTP REST
                    ┌─────────▼──────────┐
                    │   API Gateway :8000 │
                    └──┬───┬───┬───┬───┬─┘
          ┌────────────┘   │   │   │   └──────────────┐
          ▼               ▼   ▼   ▼                  ▼
   ┌──────────┐  ┌───────────┐ ┌────────┐  ┌──────────────────┐  ┌────────────────┐
   │Preproc.  │  │ Indexing  │ │Retriev.│  │Ranking/Evaluation│  │Query Refinement│
   │  :8001   │  │   :8002   │ │  :8003 │  │      :8004       │  │     :8005      │
   └──────────┘  └───────────┘ └────────┘  └──────────────────┘  └────────────────┘
         │             │            │
    NLTK/spaCy    TF-IDF(sklearn)  FAISS
                  BM25(rank_bm25)  sentence-transformers
                  Inverted Index
    """, language="text")


# ── Sidebar + routing ──────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="IR System",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.sidebar.title("🔍 IR System")
    st.sidebar.caption("Information Retrieval – 2026")

    pages = {
        "Search":          page_search,
        "Compare Models":  page_compare,
        "Evaluation":      page_evaluation,
        "Index Management":page_indexes,
        "Preprocessing":   page_preprocessing,
        "System Status":   page_status,
    }
    choice = st.sidebar.radio("Navigation", list(pages.keys()))

    # History display
    if st.session_state.search_history:
        st.sidebar.divider()
        st.sidebar.subheader("Recent Searches")
        for h in st.session_state.search_history[:5]:
            st.sidebar.caption(f"• {h}")

    pages[choice]()


if __name__ == "__main__":
    main()
