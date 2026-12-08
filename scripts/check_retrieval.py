"""Check that retrieval finds the right chunk for every eval question.

Run:  python -m scripts.check_retrieval          (all eval questions)
      python -m scripts.check_retrieval --mr-x   (the four example questions)
For each question: is an expected page/label among the top-6 chunks, at what
rank, and the best dense cosine (used later to tune the "I don't know" gate).
"""

import json
import sys

from app.config import ROOT, TOP_K
from app.ingest import load_or_build


def matches(chunk, expected: dict) -> bool:
    return chunk.page == expected["page"] and (not expected.get("label") or chunk.label == expected["label"])


def main() -> None:
    retriever = load_or_build()
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
    if "--mr-x" in sys.argv:  # only the four example questions from the assessment
        questions = [q for q in questions if q.get("mr_x")]
    found = total = 0
    print(f"{'id':>3} {'cat':12} {'rank':>4} {'best_cos':>8}  top chunks")
    for q in questions:
        res = retriever.search(q["question"], k=TOP_K)
        rank = next((r for r, h in enumerate(res.hits, 1)
                     if any(matches(h.chunk, e) for e in q["expected_sources"])), None)
        if q["expected_sources"]:
            total += 1
            found += rank is not None
        top = ", ".join(f"p{h.chunk.page}{'/' + h.chunk.label if h.chunk.label else ''}" for h in res.hits)
        shown = "-" if not q["expected_sources"] else (rank or "MISS")
        print(f"{q['id']:>3} {q['category']:12} {shown!s:>4} {res.best_dense:8.3f}  {top}")
    print(f"\nExpected chunk in top {TOP_K}: {found}/{total}")


if __name__ == "__main__":
    main()
