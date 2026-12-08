"""Build everything the chatbot needs from the PDF.

Run:  python -m scripts.ingest
Writes data/processed/chunks.json, index.faiss and tfidf.pkl (git-ignored).
"""

from app.ingest import ingest

if __name__ == "__main__":
    ingest()
