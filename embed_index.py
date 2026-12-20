import re
import sqlite3
import time
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent
DB_PATH = BASE / "db" / "books.db"
QDRANT_PATH = BASE / "db" / "qdrant"
COLLECTION = "harry_potter"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 256

CHAPTER_NUM = {
    "ONE": 1, "TWO": 2, "THREE": 3, "FOUR": 4, "FIVE": 5,
    "SIX": 6, "SEVEN": 7, "EIGHT": 8, "NINE": 9, "TEN": 10,
    "ELEVEN": 11, "TWELVE": 12, "THIRTEEN": 13, "FOURTEEN": 14,
    "FIFTEEN": 15, "SIXTEEN": 16, "SEVENTEEN": 17, "EIGHTEEN": 18,
    "NINETEEN": 19, "TWENTY": 20, "TWENTY-ONE": 21, "TWENTY-TWO": 22,
    "TWENTY-THREE": 23, "TWENTY-FOUR": 24, "TWENTY-FIVE": 25,
    "TWENTY-SIX": 26, "TWENTY-SEVEN": 27, "TWENTY-EIGHT": 28,
    "TWENTY-NINE": 29, "THIRTY": 30, "THIRTY-ONE": 31, "THIRTY-TWO": 32,
    "THIRTY-THREE": 33, "THIRTY-FOUR": 34, "THIRTY-FIVE": 35,
    "THIRTY-SIX": 36, "THIRTY-SEVEN": 37, "THIRTY-EIGHT": 38,
    "THIRTY-NINE": 39, "FORTY": 40, "FORTY-ONE": 41, "FORTY-TWO": 42,
    "FORTY-THREE": 43, "FORTY-FOUR": 44, "FORTY-FIVE": 45,
    "FORTY-SIX": 46, "FORTY-SEVEN": 47, "FORTY-EIGHT": 48,
    "FORTY-NINE": 49, "FIFTY": 50, "FIFTY-ONE": 51, "FIFTY-TWO": 52,
    "FIFTY-THREE": 53, "FIFTY-FOUR": 54, "FIFTY-FIVE": 55,
    "FIFTY-SIX": 56, "FIFTY-SEVEN": 57, "FIFTY-EIGHT": 58,
    "FIFTY-NINE": 59, "SIXTY": 60, "SIXTY-ONE": 61, "SIXTY-TWO": 62,
    "SIXTY-THREE": 63, "SIXTY-FOUR": 64, "SIXTY-FIVE": 65,
    "SIXTY-SIX": 66, "SIXTY-SEVEN": 67, "SIXTY-EIGHT": 68,
    "SIXTY-NINE": 69, "SEVENTY": 70,
}

CHAPTER_RE = re.compile(
    r"\b(" + "|".join(CHAPTER_NUM.keys()) + r")\s+([A-Z][A-Za-z'’\- ]{2,60})"
)
CONTENTS_RE = re.compile(r"\bCONTENTS\b", re.IGNORECASE)
DEDICATION_RE = re.compile(r"\bFOR\s+[A-Z]{2,},?\s+WHO\b", re.IGNORECASE)
PAGE_RE = re.compile(r"\[Page (\d+)\]")


def normalize_with_map(raw: str) -> tuple[str, list[int]]:
    norm: list[str] = []
    mapping: list[int] = []
    i, n = 0, len(raw)
    while i < n:
        if raw[i].isspace():
            j = i
            while j < n and raw[j].isspace():
                j += 1
            if norm:
                norm.append(" ")
                mapping.append(i)
            i = j
        else:
            norm.append(raw[i])
            mapping.append(i)
            i += 1
    text = "".join(norm)
    # match .strip() from chunk_store
    ls = len(text) - len(text.lstrip())
    rs = len(text) - len(text.rstrip())
    if ls or rs:
        text = text.strip()
        mapping = mapping[ls : len(mapping) - rs if rs else len(mapping)]
    return text, mapping


CHAPTER_RAW_RE = re.compile(
    r"^(?:" + "|".join(CHAPTER_NUM.keys()) + r")[ \t]*\r?\n[ \t]*([^\n]{2,80})",
    re.MULTILINE,
)


def find_chapters(raw: str, mapping: list[int]) -> list[dict]:
    chapters = []
    for m in CHAPTER_RAW_RE.finditer(raw):
        title = m.group(1).strip()
        if not title or not title[0].isupper():
            continue
        num_word = m.group(0).split()[0].upper()
        idx = CHAPTER_NUM.get(num_word)
        if idx is None:
            continue
        raw_pos = m.start()
        # map raw pos -> norm pos (first norm index whose raw pos >= raw_pos)
        lo, hi = 0, len(mapping)
        while lo < hi:
            mid = (lo + hi) // 2
            if mapping[mid] < raw_pos:
                lo = mid + 1
            else:
                hi = mid
        chapters.append({"title": title, "index": idx, "pos": lo})
    return chapters


def find_pages(full_text: str) -> list[tuple[int, int]]:
    return [(int(m.group(1)), m.start()) for m in PAGE_RE.finditer(full_text)]


def chunk_spans(full_text: str, n_chunks: int) -> list[tuple[int, int]]:
    spans = []
    start = 0
    size, overlap = 1000, 200
    for _ in range(n_chunks):
        end = min(start + size, len(full_text))
        spans.append((start, end))
        if end >= len(full_text):
            break
        start = end - overlap
    return spans


def chapter_for(pos: int, chapters: list[dict]) -> tuple[str | None, int | None]:
    cur = None
    for ch in chapters:
        if ch["pos"] <= pos:
            cur = ch
        else:
            break
    if cur:
        return cur["title"], cur["index"]
    return None, None


def pages_in(start: int, end: int, pages: list[tuple[int, int]]) -> tuple[int | None, int | None]:
    nums = [n for n, p in pages if start <= p < end]
    if not nums:
        return None, None
    return nums[0], nums[-1]


def classify(text: str, chapter: str | None, chunk_index: int) -> str:
    if DEDICATION_RE.search(text[:500]):
        return "front_matter_dedication"
    if CONTENTS_RE.search(text[:500]) and chunk_index < 30:
        return "front_matter_contents"
    if chapter:
        return "chapter_body"
    return "body"


def load_chunks() -> list[dict]:
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute(
        "SELECT id, book, book_index, chunk_index, text FROM chunks ORDER BY book_index, chunk_index"
    ).fetchall()
    conn.close()

    by_book: dict[str, list[tuple]] = {}
    for row in rows:
        by_book.setdefault(row[1], []).append(row)

    txt_files = sorted((BASE / "txt").glob("*.txt"))
    book_norm = {}
    book_raw = {}
    for p in txt_files:
        stem = re.sub(r"^\d+\s+", "", p.stem)
        raw = p.read_text(encoding="utf-8")
        norm, mapping = normalize_with_map(raw)
        book_norm[stem] = norm
        book_raw[stem] = (raw, mapping)

    chunks = []
    for book, rows_b in by_book.items():
        full = book_norm.get(book, "")
        raw, mapping = book_raw.get(book, ("", []))
        chapters = find_chapters(raw, mapping)
        pages = find_pages(full)
        spans = chunk_spans(full, len(rows_b))
        for (cid, _, bi, ci, text), (s, e) in zip(rows_b, spans):
            chapter, ch_idx = chapter_for(s, chapters)
            category = classify(text, chapter, ci)
            ps, pe = pages_in(s, e, pages)
            chunks.append(
                {
                    "id": cid,
                    "book": book,
                    "book_index": bi,
                    "chapter": chapter,
                    "chapter_index": ch_idx,
                    "category": category,
                    "chunk_index": ci,
                    "page_start": ps,
                    "page_end": pe,
                    "char_length": len(text),
                    "word_count": len(text.split()),
                    "text": text,
                }
            )
    chunks.sort(key=lambda c: c["id"])
    return chunks


def main():
    print("Loading chunks from SQLite ...")
    chunks = load_chunks()
    print(f"  {len(chunks)} chunks")

    print(f"Loading model: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)

    texts = [c["text"] for c in chunks]
    print("Embedding ...")
    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    print(f"  done in {time.time() - t0:.1f}s  dim={embeddings.shape[1]}")

    print(f"Opening Qdrant at {QDRANT_PATH} ...")
    client = QdrantClient(path=str(QDRANT_PATH))
    dim = int(embeddings.shape[1])

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = []
    for c, vec in zip(chunks, embeddings):
        payload = {
            "chunk_db_id": c["id"],
            "book": c["book"],
            "book_index": c["book_index"],
            "chapter": c["chapter"],
            "chapter_index": c["chapter_index"],
            "category": c["category"],
            "chunk_index": c["chunk_index"],
            "page_start": c["page_start"],
            "page_end": c["page_end"],
            "char_length": c["char_length"],
            "word_count": c["word_count"],
            "text": c["text"],
        }
        points.append(PointStruct(id=c["id"], vector=vec.tolist(), payload=payload))

    print("Upserting to Qdrant ...")
    for i in range(0, len(points), BATCH_SIZE):
        client.upsert(collection_name=COLLECTION, points=points[i : i + BATCH_SIZE])

    info = client.get_collection(COLLECTION)
    print(f"\nDone. Collection '{COLLECTION}': {info.points_count} points")

    cats = {}
    for c in chunks:
        cats[c["category"]] = cats.get(c["category"], 0) + 1
    print("Categories:", cats)

    with_ch = sum(1 for c in chunks if c["chapter"])
    print(f"Chunks with detected chapter: {with_ch}/{len(chunks)}")
    client.close()


if __name__ == "__main__":
    main()
