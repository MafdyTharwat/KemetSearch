# KemetSearch — Hybrid IR Engine for Ancient Egypt

A pure **Information Retrieval (IR)** search engine (Zero LLM) combining **BM25** lexical search with **Semantic Search (Sentence-Transformers + FAISS)** using **Reciprocal Rank Fusion (RRF)**, featuring snippet highlighting, category filtering, and paginated results (5 per page).

## Project Structure
```text
kemet_search_project/
├── data/               # Add your .pdf or .txt Ancient Egypt documents here (includes 6 samples)
├── indexer.py          # Chunks documents and builds BM25 + FAISS indexes
├── search_engine.py    # Hybrid search engine (BM25 + Semantic + RRF)
├── app.py              # Streamlit UI with highlighting, filters & pagination
├── requirements.txt    # Python dependencies
└── README.md
```

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Build the search indexes (run this whenever you add new files to `data/`):
   ```bash
   python indexer.py
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```
