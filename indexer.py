import os
import pickle
import re
import faiss
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
INDEX_DIR = "index_store"
CHUNK_SIZE = 180
OVERLAP = 30
MODEL_NAME = "all-MiniLM-L6-v2"

os.makedirs(INDEX_DIR, exist_ok=True)


def tokenize(text: str):
    return re.findall(r"\b\w+\b", text.lower())


def infer_category(filename: str) -> str:
    lower = filename.lower()
    if "old_kingdom" in lower or "pyramid" in lower or "giza" in lower:
        return "Old Kingdom"
    if "new_kingdom" in lower or "tutankhamun" in lower or "ramesses" in lower or "hatshepsut" in lower:
        return "New Kingdom"
    if "temple" in lower or "karnak" in lower or "luxor" in lower:
        return "Temples & Architecture"
    if "rosetta" in lower or "language" in lower or "hieroglyph" in lower:
        return "Language & Scripts"
    return "General"


def chunk_words(text: str, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size]).strip()
        if len(chunk.split()) >= 15:
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks


def load_and_chunk_documents():
    passages = []
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"Directory '{DATA_DIR}/' not found.")

    for filename in sorted(os.listdir(DATA_DIR)):
        path = os.path.join(DATA_DIR, filename)
        if not os.path.isfile(path):
            continue
        category = infer_category(filename)

        if filename.lower().endswith(".pdf"):
            reader = PdfReader(path)
            for page_num, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text() or ""
                for chunk in chunk_words(raw_text):
                    passages.append({
                        "text": chunk,
                        "source": filename,
                        "page": page_num,
                        "category": category,
                    })
        elif filename.lower().endswith(".txt"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
            for chunk in chunk_words(raw_text):
                passages.append({
                    "text": chunk,
                    "source": filename,
                    "page": 1,
                    "category": category,
                })
    return passages


def build_indexes():
    print("Loading and chunking documents...")
    passages = load_and_chunk_documents()
    if not passages:
        raise ValueError(f"No readable .pdf or .txt files found in '{DATA_DIR}/'")

    print(f"Created {len(passages)} passages. Building BM25 index...")
    tokenized_corpus = [tokenize(p["text"]) for p in passages]
    bm25 = BM25Okapi(tokenized_corpus)

    print(f"Building Semantic (FAISS) index with '{MODEL_NAME}'...")
    model = SentenceTransformer(MODEL_NAME)
    texts = [p["text"] for p in passages]
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")

    dimension = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(embeddings)

    with open(os.path.join(INDEX_DIR, "passages.pkl"), "wb") as f:
        pickle.dump(passages, f)
    with open(os.path.join(INDEX_DIR, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25, f)
    faiss.write_index(faiss_index, os.path.join(INDEX_DIR, "faiss.index"))

    print("Done! Indexes saved to 'index_store/'")


if __name__ == "__main__":
    build_indexes()
