import os
import pickle
import re
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_DIR = "index_store"
MODEL_NAME = "all-MiniLM-L6-v2"


def tokenize(text: str):
    return re.findall(r"\b\w+\b", text.lower())


class HybridSearchEngine:
    def __init__(self, index_dir=INDEX_DIR):
        with open(os.path.join(index_dir, "passages.pkl"), "rb") as f:
            self.passages = pickle.load(f)
        with open(os.path.join(index_dir, "bm25.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)
        self.faiss_index = faiss.read_index(os.path.join(index_dir, "faiss.index"))
        self.model = SentenceTransformer(MODEL_NAME)

    def get_categories(self):
        return sorted({p.get("category", "General") for p in self.passages})

    def search(self, query: str, mode="hybrid", category_filter="All", top_k_candidates=50, rrf_k=60):
        num_docs = len(self.passages)
        k_cand = min(top_k_candidates, num_docs)

        # 1) BM25 Retrieval
        query_tokens = tokenize(query)
        bm25_scores = self.bm25.get_scores(query_tokens)
        bm25_ranked = np.argsort(bm25_scores)[::-1][:k_cand]

        # 2) Semantic Retrieval (FAISS)
        q_emb = self.model.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype="float32")
        sem_scores, sem_ranked = self.faiss_index.search(q_emb, k_cand)
        sem_ranked = sem_ranked[0]
        sem_scores = sem_scores[0]

        def matches_filter(idx: int) -> bool:
            if category_filter == "All":
                return True
            return self.passages[idx].get("category", "General") == category_filter

        if mode == "bm25":
            return [
                {**self.passages[int(idx)], "score": float(bm25_scores[idx]), "id": int(idx)}
                for idx in bm25_ranked
                if bm25_scores[idx] > 0 and matches_filter(int(idx))
            ]

        if mode == "semantic":
            return [
                {**self.passages[int(idx)], "score": float(score), "id": int(idx)}
                for idx, score in zip(sem_ranked, sem_scores)
                if matches_filter(int(idx))
            ]

        # 3) Hybrid Search via Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        bm25_map = {int(idx): float(bm25_scores[idx]) for idx in bm25_ranked}
        sem_map = {int(idx): float(sc) for idx, sc in zip(sem_ranked, sem_scores)}

        for rank, doc_idx in enumerate(bm25_ranked, start=1):
            doc_idx = int(doc_idx)
            if matches_filter(doc_idx):
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))

        for rank, doc_idx in enumerate(sem_ranked, start=1):
            doc_idx = int(doc_idx)
            if matches_filter(doc_idx):
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))

        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for doc_idx, score in sorted_docs:
            results.append({
                **self.passages[doc_idx],
                "score": float(score),
                "bm25_score": bm25_map.get(doc_idx, 0.0),
                "semantic_score": sem_map.get(doc_idx, 0.0),
                "id": doc_idx,
            })
        return results
