"""A tiny, original retrieval challenge. No novels or NVIDIA API key needed."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

import chunk_store
import embed_index
import extract
import retrieval


NOTES = {
    "The Lost Key": ("The Observatory", "Mira hid the brass key inside the blue teapot in the observatory."),
    "The Night Shift": ("The Kitchen", "Ren put a silver spoon next to the blue teapot in the kitchen."),
    "The Orchard": ("The Sundial", "A copper key opens the orchard gate at sunrise."),
    "The Tower": ("The Bell", "Mira rings a brass bell whenever the moon is red."),
    "The Map": ("The Archive", "Ren borrowed a map of the observatory from the archive."),
}
QUESTION = "Where did Mira hide the brass key?"


def main():
    # This standalone process redirects every index path to a disposable folder.
    with TemporaryDirectory(prefix="harry-rag-") as folder:
        base = Path(folder)
        extract.DATA_DIR = base / "data"
        extract.TXT_DIR = chunk_store.TXT_DIR = base / "txt"
        embed_index.BASE = base
        chunk_store.DB_PATH = embed_index.DB_PATH = retrieval.DB_PATH = base / "db" / "books.db"
        embed_index.QDRANT_PATH = retrieval.QDRANT_PATH = base / "db" / "qdrant"
        extract.DATA_DIR.mkdir()
        for name, (chapter, text) in NOTES.items():
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((60, 80), f"ONE\n{chapter}\n{text}")
                pdf.save(extract.DATA_DIR / f"{name}.pdf")
        extract.main()
        chunk_store.main()
        embed_index.main()
        search = retrieval.HybridRetriever()
        try:
            print(f"\nQuestion: {QUESTION}")
            for mode in ("sparse", "dense", "hybrid"):
                hits = search.search(QUESTION, k=3, mode=mode, rerank=(mode == "hybrid"))
                titles = [h["payload"]["book"] for h in hits]
                print(f"{mode:>7}: {', '.join(titles)}")
            best = hits[0]["payload"]
            print(f"Evidence: {best['text']}")
            if best["book"] != "The Lost Key" or "blue teapot" not in best["text"]:
                sys.exit("The correct evidence did not rank first.")
            print("PASS: the hybrid search and reranker found the key.")
        finally:
            search.client.close()


if __name__ == "__main__":
    main()
