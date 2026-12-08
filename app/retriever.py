"""Step 4b - Hybrid retrieval: dense (FAISS) + keyword (TF-IDF), fused with RRF.

Why hybrid: dense embeddings find paraphrases ("model memorises the training
data" -> overfitting), but this book is full of exact terms that matter
("ridge", "lasso", "Table 3.5.1", "0.45"), and keyword search finds those
reliably. Reciprocal rank fusion (RRF) combines the two rankings without
having to calibrate their very different score scales:

    rrf(chunk) = sum over rankings of 1 / (k + rank),  k = 60

If the question names a table, figure or equation ("Table 3.5.1",
"Figure 7.1.1", "equation 2.3.1"), that chunk is always put first.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from app.chunking import Chunk
from app.embeddings import Embedder

RRF_K = 60
CANDIDATES = 30          # how deep each ranking goes before fusion
# keeps "3.5.1", "0.45", "f1" as single tokens
TOKEN_PATTERN = r"(?u)\b\w+(?:\.\w+)*\b"
LABEL_RE = re.compile(r"\b(table|figure|fig\.?|equation|eq\.?)\s*([A-Z0-9]+\.\d+\.\d+)", re.I)


@dataclass
class Hit:
    chunk: Chunk
    score: float         # fused RRF score (higher = better)
    dense: float         # cosine similarity to the question
    forced: bool = False # included because the question named its label


@dataclass
class SearchResult:
    hits: list[Hit]
    best_dense: float    # best cosine over ALL chunks (used for "I don't know")


def build_tfidf(chunks: list[Chunk]) -> tuple[TfidfVectorizer, object]:
    vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=TOKEN_PATTERN,
                          stop_words="english", sublinear_tf=True)
    matrix = vec.fit_transform([c.search_text() for c in chunks])
    return vec, matrix


def build_faiss(vectors: np.ndarray) -> faiss.Index:
    index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine on unit vectors
    index.add(vectors)
    return index


def named_labels(question: str) -> list[str]:
    """'What does table 3.5.1 show?' -> ['Table 3.5.1']; equations -> ['eq 2.3.1']."""
    out = []
    for kind, num in LABEL_RE.findall(question):
        kind = kind.lower()
        if kind.startswith("tab"):
            out.append(f"Table {num.upper()}")
        elif kind.startswith("fig"):
            out.append(f"Figure {num.upper()}")
        else:
            out.append(f"eq {num}")
    return out


class Retriever:
    def __init__(self, chunks: list[Chunk], index: faiss.Index, tfidf: TfidfVectorizer,
                 tfidf_matrix, embedder: Embedder):
        self.chunks = chunks
        self.index = index
        self.tfidf = tfidf
        self.tfidf_matrix = tfidf_matrix
        self.embedder = embedder

    # ------------------------------------------------------------ persistence
    def save(self, faiss_path, tfidf_path) -> None:
        faiss.write_index(self.index, str(faiss_path))
        with open(tfidf_path, "wb") as f:
            pickle.dump((self.tfidf, self.tfidf_matrix), f)

    @classmethod
    def load(cls, chunks: list[Chunk], faiss_path, tfidf_path, embedder: Embedder) -> "Retriever":
        index = faiss.read_index(str(faiss_path))
        with open(tfidf_path, "rb") as f:
            tfidf, matrix = pickle.load(f)
        if index.ntotal != len(chunks):
            raise ValueError("index and chunks.json are out of sync; run python -m scripts.ingest")
        return cls(chunks, index, tfidf, matrix, embedder)

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "Retriever":
        vectors = embedder.encode_passages([c.search_text() for c in chunks])
        tfidf, matrix = build_tfidf(chunks)
        return cls(chunks, build_faiss(vectors), tfidf, matrix, embedder)

    # ----------------------------------------------------------------- search
    def dense_scores(self, question: str) -> np.ndarray:
        """Cosine similarity of the question to every chunk."""
        q = self.embedder.encode_query(question)
        scores, ids = self.index.search(q, len(self.chunks))
        out = np.zeros(len(self.chunks), dtype="float32")
        out[ids[0]] = scores[0]
        return out

    def keyword_scores(self, question: str) -> np.ndarray:
        q = self.tfidf.transform([question])
        return (self.tfidf_matrix @ q.T).toarray().ravel()

    def forced_ids(self, question: str) -> list[int]:
        """Chunks whose table/figure label or equation number is named in the question."""
        wanted = named_labels(question)
        ids = []
        for i, c in enumerate(self.chunks):
            if c.label in wanted or any(f"eq {e}" in wanted for e in c.equations):
                ids.append(i)
        return ids

    def search(self, question: str, k: int = 6) -> SearchResult:
        dense = self.dense_scores(question)
        keyword = self.keyword_scores(question)

        fused: dict[int, float] = {}
        for scores in (dense, keyword):
            ranked = [i for i in np.argsort(-scores)[:CANDIDATES] if scores[i] > 0]
            for rank, i in enumerate(ranked, start=1):
                fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (RRF_K + rank)

        forced = self.forced_ids(question)
        order = forced + [i for i in sorted(fused, key=fused.get, reverse=True) if i not in forced]
        hits = [Hit(self.chunks[i], fused.get(i, 0.0), float(dense[i]), i in forced) for i in order[:k]]
        return SearchResult(hits=hits, best_dense=float(dense.max()))
