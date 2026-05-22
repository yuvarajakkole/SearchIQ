import faiss
import numpy as np
import pickle
import os
from sentence_transformers import SentenceTransformer
from app.core.config import settings

INDEX_PATH = "/app/index/faiss.index"
META_PATH = "/app/index/metadata.pkl"

_model = None
_index = None
_metadata = []

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model)
    return _model

def get_index():
    global _index, _metadata
    if _index is None:
        if os.path.exists(INDEX_PATH):
            _index = faiss.read_index(INDEX_PATH)
            with open(META_PATH, "rb") as f:
                _metadata = pickle.load(f)
        else:
            dim = get_model().get_sentence_embedding_dimension()
            _index = faiss.IndexFlatIP(dim)  # Inner product (cosine after normalize)
            _metadata = []
    return _index, _metadata

def add_documents(texts: list[str], metadatas: list[dict] = None):
    model = get_model()
    index, metadata = get_index()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.array(embeddings, dtype="float32")
    index.add(embeddings)
    for i, text in enumerate(texts):
        metadata.append({"text": text, **(metadatas[i] if metadatas else {})})
    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)
    return len(texts)

def search(query: str, top_k: int = 50) -> list[dict]:
    model = get_model()
    index, metadata = get_index()
    if index.ntotal == 0:
        return []
    query_vec = model.encode([query], normalize_embeddings=True)
    query_vec = np.array(query_vec, dtype="float32")
    scores, indices = index.search(query_vec, min(top_k, index.ntotal))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({"score": float(score), "doc_id": int(idx), **metadata[idx]})
    return results

def get_stats():
    _, metadata = get_index()
    return {"total_documents": len(metadata)}
