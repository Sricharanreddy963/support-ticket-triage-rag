import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/sop_chunks.json")
MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.45


class RAGEngine:
    def __init__(self, chunks_path=CHUNKS_PATH):
        path = Path(chunks_path)
        self.chunks = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        self.embedder = SentenceTransformer(MODEL_NAME)
        if not self.chunks:
            self.index = None
            return
        texts = [c["text"] for c in self.chunks]
        emb = np.array(
            self.embedder.encode(texts, normalize_embeddings=True),
            dtype="float32",
        )
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def retrieve(self, query: str, top_k: int = 2):
        if not self.chunks or self.index is None:
            return []
        q = np.array(
            self.embedder.encode([query], normalize_embeddings=True),
            dtype="float32",
        )
        scores, idxs = self.index.search(q, min(top_k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            results.append({
                "source": chunk["source"],
                "text": chunk["text"],
                "score": round(float(score), 3),
            })
        return results
