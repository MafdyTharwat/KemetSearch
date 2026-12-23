import math
import os
import re
import streamlit as st
from search_engine import HybridSearchEngine

RESULTS_PER_PAGE = 5

st.set_page_config(
    page_title="KemetSearch | Ancient Egypt IR Engine",
    page_icon="🏺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Custom Professional CSS ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    .hero-box {
        background: linear-gradient(135deg, #0b192c 0%, #162b49 60%, #1e3a5f 100%);
        border: 1px solid rgba(212, 175, 55, 0.35);
        border-radius: 16px;
        padding: 26px 32px;
        margin-bottom: 20px;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 6px 0;
        letter-spacing: -0.02em;
    }
    .hero-accent {
        color: #f4d03f;
    }
    .hero-sub {
        color: #cbd5e1;
        font-size: 0.96rem;
        margin: 0;
    }
    .stat-row {
        display: flex;
        gap: 14px;
        margin-top: 16px;
        flex-wrap: wrap;
    }
    .stat-pill {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 10px;
        padding: 6px 14px;
        color: #e2e8f0;
        font-size: 0.82rem;
    }
    .stat-pill b {
        color: #f4d03f;
    }
    .result-card {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-left: 4px solid #f4d03f;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 16px;
        transition: border-color 0.2s ease, transform 0.15s ease;
    }
    .result-card:hover {
        border-color: #334155;
        border-left-color: #fde047;
    }
    .card-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 10px;
    }
    .card-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #f1f5f9;
        margin: 0;
    }
    .rank-badge {
        background: #f4d03f;
        color: #0b192c;
        font-weight: 700;
        font-size: 0.78rem;
        padding: 3px 9px;
        border-radius: 6px;
        margin-right: 8px;
    }
    .badges {
        display: flex;
        gap: 6px;
        flex-wrap: wrap;
    }
    .badge {
        font-size: 0.75rem;
        padding: 3px 9px;
        border-radius: 999px;
        font-weight: 500;
    }
    .badge-cat {
        background: rgba(56, 189, 248, 0.14);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
    .badge-score {
        background: rgba(244, 208, 63, 0.14);
        color: #fde047;
        border: 1px solid rgba(244, 208, 63, 0.3);
    }
    .badge-sub {
        background: rgba(148, 163, 184, 0.12);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.2);
    }
    .snippet-text {
        color: #cbd5e1;
        font-size: 0.94rem;
        line-height: 1.75;
        margin: 0;
    }
    mark.hl {
        background-color: rgba(244, 208, 63, 0.28);
        color: #fef08a;
        padding: 1px 4px;
        border-radius: 4px;
        font-weight: 600;
    }
    .meta-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: #94a3b8;
        font-size: 0.88rem;
        margin: 8px 0 14px 0;
    }
    .page-indicator {
        text-align: center;
        padding-top: 8px;
        color: #cbd5e1;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine():
    return HybridSearchEngine()


def highlight_snippet(text: str, query: str) -> str:
    terms = [t for t in re.findall(r"\b\w+\b", query) if len(t) > 1]
    highlighted = text
    for term in sorted(set(terms), key=len, reverse=True):
        pattern = re.compile(rf"(\b{re.escape(term)}\b)", re.IGNORECASE)
        highlighted = pattern.sub(r'<mark class="hl">\1</mark>', highlighted)
    return highlighted


if not os.path.exists("index_store/faiss.index"):
    st.error("Index not found! Please run `python indexer.py` first.")
    st.stop()

engine = load_engine()
categories = ["All"] + engine.get_categories()

# ---------- Session State ----------
if "page" not in st.session_state:
    st.session_state.page = 1
if "query_input" not in st.session_state:
    st.session_state.query_input = ""
if "last_query" not in st.session_state:
    st.session_state.last_query = ""
if "last_mode" not in st.session_state:
    st.session_state.last_mode = "hybrid"
if "last_category" not in st.session_state:
    st.session_state.last_category = "All"

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### Search Settings")
    selected_category = st.selectbox("Historical Era / Category", categories)
    mode = st.radio(
        "Retrieval Mode",
        options=["hybrid", "bm25", "semantic"],
        format_func=lambda x: {
            "hybrid": "Hybrid (BM25 + Semantic RRF)",
            "bm25": "Lexical (BM25 Only)",
            "semantic": "Semantic (FAISS Vectors)",
        }[x],
        index=0,
    )
    st.divider()
    st.markdown("### Engine Info")
    st.caption(
        "**Architecture:** Pure IR (Zero LLM)\n\n"
        "**Lexical:** `BM25Okapi`\n\n"
        "**Semantic:** `all-MiniLM-L6-v2` + `FAISS`\n\n"
        "**Fusion:** Reciprocal Rank Fusion (`k=60`)"
    )

# ---------- Hero Header ----------
st.markdown(
    f"""
    <div class="hero-box">
        <h1 class="hero-title">Kemet<span class="hero-accent">Search</span></h1>
        <p class="hero-sub">Hybrid Information Retrieval Engine for Ancient Egyptian History — Pure IR, Zero LLM</p>
        <div class="stat-row">
            <div class="stat-pill">Passages Indexed: <b>{len(engine.passages)}</b></div>
            <div class="stat-pill">Categories: <b>{len(categories) - 1}</b></div>
            <div class="stat-pill">Active Mode: <b>{mode.upper()}</b></div>
            <div class="stat-pill">Results / Page: <b>{RESULTS_PER_PAGE}</b></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Search Bar ----------
query = st.text_input(
    "Search Ancient Egypt documents",
    value=st.session_state.query_input,
    placeholder="Search pharaohs, tombs, temples, or ask a question (e.g., KV62 tomb, Rosetta Stone 1799)...",
    label_visibility="collapsed",
)

# Quick Search Chips
st.caption("Quick queries:")
chip_cols = st.columns(4)
samples = [
    "Rosetta Stone 1799",
    "female ruler mortuary temple",
    "Great Pyramid engineering",
    "KV62 Tutankhamun tomb",
]
for col, sample in zip(chip_cols, samples):
    if col.button(sample, use_container_width=True):
        st.session_state.query_input = sample
        st.session_state.page = 1
        st.rerun()

if query != st.session_state.query_input:
    st.session_state.query_input = query

if (
    query != st.session_state.last_query
    or mode != st.session_state.last_mode
    or selected_category != st.session_state.last_category
):
    st.session_state.page = 1
    st.session_state.last_query = query
    st.session_state.last_mode = mode
    st.session_state.last_category = selected_category

# ---------- Results ----------
if query.strip():
    results = engine.search(
        query, mode=mode, category_filter=selected_category, top_k_candidates=50
    )
    total_results = len(results)

    if total_results == 0:
        st.warning("No matching passages found. Try another query or change the category filter.")
    else:
        total_pages = math.ceil(total_results / RESULTS_PER_PAGE)
        current_page = min(max(st.session_state.page, 1), total_pages)
        start_idx = (current_page - 1) * RESULTS_PER_PAGE
        end_idx = start_idx + RESULTS_PER_PAGE
        page_results = results[start_idx:end_idx]

        st.markdown(
            f"""
            <div class="meta-bar">
                <span>Showing <b>{start_idx + 1}–{min(end_idx, total_results)}</b> of <b>{total_results}</b> passages</span>
                <span>Filter: <b>{selected_category}</b></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        for rank, item in enumerate(page_results, start=start_idx + 1):
            snippet_html = highlight_snippet(item["text"], query)
            source_name = item["source"].replace(".txt", "").replace(".pdf", "").replace("_", " ")

            sub_badges = ""
            if mode == "hybrid":
                sub_badges = (
                    f'<span class="badge badge-sub">BM25: {item["bm25_score"]:.2f}</span>'
                    f'<span class="badge badge-sub">Sem: {item["semantic_score"]:.3f}</span>'
                )

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="card-header">
                        <div class="card-title">
                            <span class="rank-badge">#{rank}</span>
                            {source_name} <span style="color:#64748b; font-weight:400; font-size:0.85rem;">· Page {item["page"]}</span>
                        </div>
                        <div class="badges">
                            <span class="badge badge-cat">{item.get("category", "General")}</span>
                            <span class="badge badge-score">Score: {item["score"]:.4f}</span>
                            {sub_badges}
                        </div>
                    </div>
                    <p class="snippet-text">{snippet_html}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Pagination Controls
        st.divider()
        nav1, nav2, nav3 = st.columns([1, 2, 1])
        with nav1:
            if st.button("← Previous", disabled=(current_page <= 1), use_container_width=True):
                st.session_state.page -= 1
                st.rerun()
        with nav2:
            st.markdown(
                f'<div class="page-indicator">Page <b>{current_page}</b> of <b>{total_pages}</b></div>',
                unsafe_allow_html=True,
            )
        with nav3:
            if st.button("Next →", disabled=(current_page >= total_pages), use_container_width=True):
                st.session_state.page += 1
                st.rerun()
else:
    st.markdown(
        "<div style='text-align:center; color:#64748b; padding: 48px 0;'>"
        "Enter a keyword or click one of the quick queries above to search the archive."
        "</div>",
        unsafe_allow_html=True,
    )
