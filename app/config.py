"""File paths and settings shared by the whole app.

Secrets (API keys) are read from environment variables, which can be put in a
local .env file (never committed; see .env.example).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

PDF_PATH = ROOT / "data" / "Machine_Learning_Essentials.pdf"
DESCRIPTIONS_PATH = ROOT / "data" / "figure_descriptions.json"
FIGURES_DIR = ROOT / "data" / "figures"
PROCESSED_DIR = ROOT / "data" / "processed"
CHUNKS_PATH = PROCESSED_DIR / "chunks.json"
FAISS_PATH = PROCESSED_DIR / "index.faiss"
TFIDF_PATH = PROCESSED_DIR / "tfidf.pkl"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
TOP_K = 6
