import argparse
import re
import sys
from pathlib import Path

import pymupdf

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
TXT_DIR = BASE / "txt"


def extract_pymupdf(pdf_path: Path) -> str:
    doc = pymupdf.open(str(pdf_path))
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        pages.append(f"[Page {i}]\n{text}")
    doc.close()
    raw = "\n\n".join(pages)
    return re.sub(r"\n{3,}", "\n\n", raw).strip() + "\n"


def extract_docling(pdf_path: Path) -> str:
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    return result.document.export_to_markdown() + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--engine",
        choices=["pymupdf", "docling"],
        default="pymupdf",
        help="pymupdf = fast text; docling = structured markdown (slower)",
    )
    args = parser.parse_args()

    TXT_DIR.mkdir(exist_ok=True)
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        print("No PDFs found in data/")
        sys.exit(1)

    extract = extract_docling if args.engine == "docling" else extract_pymupdf
    print(f"Engine: {args.engine}\n")

    for pdf in pdfs:
        out = TXT_DIR / (pdf.stem + ".txt")
        print(f"Extracting: {pdf.name} ...", end=" ", flush=True)
        text = extract(pdf)
        out.write_text(text, encoding="utf-8")
        print(f"-> {len(text):,} chars")


if __name__ == "__main__":
    main()
