import re
import sqlite3
from pathlib import Path

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

BASE = Path(__file__).parent
DB_PATH = BASE / "db" / "books.db"
QDRANT_PATH = BASE / "db" / "qdrant"
COLLECTION = "harry_potter"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RRF_K = 60
CANDIDATE_POOL = 20


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


class HybridRetriever:
    def __init__(self):
        print("Loading Qdrant ...")
        self.client = QdrantClient(path=str(QDRANT_PATH))
        print("Loading embedding model ...")
        self.model = SentenceTransformer(MODEL_NAME)
        print("Building BM25 index ...")
        conn = sqlite3.connect(str(DB_PATH))
        rows = conn.execute(
            "SELECT id, text FROM chunks ORDER BY id"
        ).fetchall()
        conn.close()
        self.ids = [r[0] for r in rows]
        self.id_to_row = {r[0]: r for r in rows}
        tokenized = [tokenize(r[1]) for r in rows]
        self.bm25 = BM25Okapi(tokenized)
        print(f"  ready: {len(self.ids)} chunks")
        print("Loading reranker ...")
        self.reranker = CrossEncoder(RERANKER_NAME)
        print("  ready")

    def dense_search(self, query: str, k: int) -> list[dict]:
        vec = self.model.encode(query, normalize_embeddings=True).tolist()
        hits = self.client.query_points(
            collection_name=COLLECTION,
            query=vec,
            limit=k,
            with_payload=True,
        )
        return [
            {"id": h.id, "score": h.score, "payload": h.payload}
            for h in hits.points
        ]

    def _payloads_from_qdrant(self, ids: list[int]) -> dict[int, dict]:
        if not ids:
            return {}
        points = self.client.retrieve(
            collection_name=COLLECTION,
            ids=ids,
            with_payload=True,
            with_vectors=False,
        )
        return {p.id: p.payload for p in points}

    def sparse_search(self, query: str, k: int) -> list[dict]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top = []
        for i in ranked:
            if scores[i] <= 0:
                break
            top.append((self.ids[i], float(scores[i])))
            if len(top) >= k:
                break
        payloads = self._payloads_from_qdrant([cid for cid, _ in top])
        return [
            {"id": cid, "score": sc, "payload": payloads.get(cid, {})}
            for cid, sc in top
        ]

    @staticmethod
    def rrf_fuse(
        rankings: list[list[dict]], k: int = 5, rrf_k: int = RRF_K
    ) -> list[dict]:
        scores: dict[int, float] = {}
        payloads: dict[int, dict] = {}
        for ranking in rankings:
            for rank, item in enumerate(ranking, start=1):
                cid = item["id"]
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
                payloads.setdefault(cid, item["payload"])
        ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [
            {"id": cid, "score": score, "payload": payloads[cid]}
            for cid, score in ordered[:k]
        ]

    def rerank(self, query: str, candidates: list[dict], k: int) -> list[dict]:
        if not candidates:
            return []
        pairs = [(query, c["payload"].get("text", "")) for c in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(
            zip(candidates, scores), key=lambda x: float(x[1]), reverse=True
        )
        return [
            {**cand, "score": float(sc), "rerank_score": float(sc)}
            for cand, sc in ranked[:k]
        ]

    def search(
        self, query: str, k: int = 5, mode: str = "hybrid", rerank: bool = True
    ) -> list[dict]:
        if mode == "dense":
            hits = self.dense_search(query, k)
        elif mode == "sparse":
            hits = self.sparse_search(query, k)
        else:
            dense = self.dense_search(query, CANDIDATE_POOL)
            sparse = self.sparse_search(query, CANDIDATE_POOL)
            hits = self.rrf_fuse([dense, sparse], k=CANDIDATE_POOL)
        if rerank and mode in ("hybrid", "dense", "sparse"):
            return self.rerank(query, hits, k)
        return hits[:k]


if __name__ == "__main__":
    r = HybridRetriever()
    queries = [
        "Who killed Dumbledore?",
        "What is the Elder Wand?",
        "Hermione's cat",
    ]
    for q in queries:
        print(f"\n{'='*60}\nQ: {q}")
        for mode in ("dense", "sparse", "hybrid"):
            print(f"\n  [{mode} + rerank]")
            for i, hit in enumerate(r.search(q, k=3, mode=mode), 1):
                p = hit["payload"]
                ch = p.get("chapter") or "-"
                text = p.get("text", "")[:90].replace("\n", " ")
                print(f"    {i}. {hit['score']:.4f} | {ch} | {text}...")
