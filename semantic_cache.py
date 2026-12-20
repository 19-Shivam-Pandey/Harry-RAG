import json
import sqlite3
import threading
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from embed_index import MODEL_NAME as EMBED_MODEL_NAME

BASE = Path(__file__).parent
CACHE_DB = BASE / "db" / "semantic_cache.db"
SIMILARITY_THRESHOLD = 0.92


class SemanticCache:
    """Cache answers by query meaning — similar questions hit the same entry."""

    def __init__(
        self,
        threshold: float = SIMILARITY_THRESHOLD,
        model_name: str = EMBED_MODEL_NAME,
    ):
        self.threshold = threshold
        self.encoder = SentenceTransformer(model_name)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(CACHE_DB), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                answer TEXT NOT NULL,
                sources_json TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self._conn.commit()

    def _embed(self, text: str) -> np.ndarray:
        return self.encoder.encode(text, normalize_embeddings=True)

    @staticmethod
    def _to_blob(vec: np.ndarray) -> bytes:
        return vec.astype(np.float32).tobytes()

    @staticmethod
    def _from_blob(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)

    def get(self, query: str) -> dict | None:
        """Return cached result if any stored query is semantically similar."""
        q_vec = self._embed(query)
        with self._lock:
            rows = self._conn.execute(
                "SELECT query_text, embedding, answer, sources_json FROM cache"
            ).fetchall()
        best_sim, best_row = -1.0, None
        for row in rows:
            sim = float(np.dot(q_vec, self._from_blob(row[1])))
            if sim > best_sim:
                best_sim, best_row = sim, row
        if best_row is not None and best_sim >= self.threshold:
            return {
                "answer": best_row[2],
                "sources": json.loads(best_row[3]),
                "cached": True,
                "matched_query": best_row[0],
                "similarity": round(best_sim, 4),
            }
        return None

    def set(self, query: str, answer: str, sources: list[dict]) -> None:
        vec = self._embed(query)
        with self._lock:
            self._conn.execute(
                "INSERT INTO cache (query_text, embedding, answer, sources_json) "
                "VALUES (?, ?, ?, ?)",
                (query, self._to_blob(vec), answer, json.dumps(sources)),
            )
            self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM cache")
            self._conn.commit()

    def __del__(self):
        try:
            self._conn.close()
        except Exception:
            pass


_cache = None
_cache_lock = threading.Lock()


def get_cache() -> SemanticCache:
    global _cache
    if _cache is None:
        with _cache_lock:
            if _cache is None:
                _cache = SemanticCache()
    return _cache
