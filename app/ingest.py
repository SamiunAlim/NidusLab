"""Ingestion pipeline: PDF -> elements -> figure descriptions -> chunks -> indexes.

Used by scripts/ingest.py and by the API at startup (it builds the index if
the generated files are missing).
"""

from __future__ import annotations

from app.chunking import build_chunks, chunk_stats, load_chunks, save_chunks
from app.config import CHUNKS_PATH, DESCRIPTIONS_PATH, FAISS_PATH, PDF_PATH, TFIDF_PATH
from app.embeddings import Embedder
from app.figures import attach_descriptions, load_descriptions
from app.pdf_extract import extract_pdf
from app.retriever import Retriever


def ingest(embedder: Embedder | None = None, verbose: bool = True) -> Retriever:
    """Run the full pipeline and save chunks.json, index.faiss and tfidf.pkl."""
    elements = extract_pdf(PDF_PATH)  # raises PDFReadError if missing/unreadable
    missing = attach_descriptions(elements, load_descriptions(DESCRIPTIONS_PATH))
    chunks = build_chunks(elements)
    save_chunks(chunks, CHUNKS_PATH)
    retriever = Retriever.build(chunks, embedder or Embedder())
    retriever.save(FAISS_PATH, TFIDF_PATH)
    if verbose:
        print(f"{len(elements)} elements -> {len(chunks)} chunks")
        if missing:
            print("Figures without description:", missing)
        print(chunk_stats(chunks))
        print(f"Saved {CHUNKS_PATH.name}, {FAISS_PATH.name}, {TFIDF_PATH.name} in {CHUNKS_PATH.parent}")
    return retriever


def load_or_build(embedder: Embedder | None = None) -> Retriever:
    """Load the saved indexes, or build them if any file is missing or broken."""
    embedder = embedder or Embedder()
    if all(p.exists() for p in (CHUNKS_PATH, FAISS_PATH, TFIDF_PATH)):
        try:
            return Retriever.load(load_chunks(CHUNKS_PATH), FAISS_PATH, TFIDF_PATH, embedder)
        except Exception as exc:  # stale or corrupt files: rebuild them
            print(f"Rebuilding index ({exc})")
    return ingest(embedder, verbose=False)
