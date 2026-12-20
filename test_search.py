from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent
client = QdrantClient(path=str(BASE / "db" / "qdrant"))
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

queries = [
    "Who killed Dumbledore?",
    "What is the Elder Wand?",
    "Hermione's cat",
]

for q in queries:
    vec = model.encode(q, normalize_embeddings=True).tolist()
    hits = client.query_points(
        collection_name="harry_potter",
        query=vec,
        limit=3,
        with_payload=True,
    )
    print(f"\nQ: {q}")
    for h in hits.points:
        p = h.payload
        print(
            f"  score={h.score:.3f} | {p['book'][:30]}... | "
            f"ch={p['chapter']} | cat={p['category']} | p{p['page_start']}-{p['page_end']}"
        )
        print(f"    {p['text'][:120]}...")

client.close()
