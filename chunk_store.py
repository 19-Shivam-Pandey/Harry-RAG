import re
import sqlite3
from pathlib import Path

BASE = Path(__file__).parent
TXT_DIR = BASE / "txt"
DB_PATH = BASE / "db" / "books.db"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def parse_book_title(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"^\d+\s+", "", stem)
    return stem


def split_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end]
        if end < len(text):
            space = chunk.rfind(" ")
            if space > size * 0.5:
                chunk = chunk[:space]
        chunks.append(chunk.strip())
        if end >= len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def init_db(conn: sqlite3.Connection):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book TEXT NOT NULL,
            book_index INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_book ON chunks(book)")
    conn.commit()


def main():
    DB_PATH.parent.mkdir(exist_ok=True)
    txts = sorted(TXT_DIR.glob("*.txt"))
    if not txts:
        print("No txt files found. Run extract.py first.")
        return

    conn = sqlite3.connect(str(DB_PATH))
    init_db(conn)
    conn.execute("DELETE FROM chunks")
    conn.commit()

    total = 0
    for bi, txt_path in enumerate(txts, start=1):
        title = parse_book_title(txt_path.name)
        text = txt_path.read_text(encoding="utf-8")
        chunks = split_chunks(text)
        conn.executemany(
            "INSERT INTO chunks (book, book_index, chunk_index, text) VALUES (?, ?, ?, ?)",
            [(title, bi, ci, c) for ci, c in enumerate(chunks)],
        )
        conn.commit()
        total += len(chunks)
        print(f"{title}: {len(chunks)} chunks")

    conn.execute("VACUUM")
    conn.close()
    print(f"\nDone. {total} chunks stored in {DB_PATH}")


if __name__ == "__main__":
    main()
