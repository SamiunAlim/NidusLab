"""Extract the PDF, attach figure descriptions, chunk, save and print stats.

Run:  python -m scripts.build_chunks
Output: data/processed/chunks.json
"""

from pathlib import Path

from app.chunking import build_chunks, chunk_stats, save_chunks
from app.figures import attach_descriptions, load_descriptions
from app.pdf_extract import extract_pdf

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "Machine_Learning_Essentials.pdf"
OUT = ROOT / "data" / "processed" / "chunks.json"


def main() -> None:
    elements = extract_pdf(PDF)
    missing = attach_descriptions(elements, load_descriptions(ROOT / "data" / "figure_descriptions.json"))
    if missing:
        print("Figures without description:", missing)
    chunks = build_chunks(elements)
    save_chunks(chunks, OUT)
    print(f"{len(elements)} elements -> {len(chunks)} chunks, saved to {OUT}")
    print(chunk_stats(chunks))


if __name__ == "__main__":
    main()
