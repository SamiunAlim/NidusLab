"""Ask the chatbot one question from the command line (real retrieval + real LLM).

Run:  python -m scripts.ask "Which algorithms are slow to scale to big data?"
"""

import json
import sys

from app.ingest import load_or_build
from app.qa import answer_question


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('usage: python -m scripts.ask "your question"')
    question = " ".join(sys.argv[1:])
    out = answer_question(question, load_or_build())
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
