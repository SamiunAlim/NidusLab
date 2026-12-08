"""Step 2c (optional) - Describe each figure image with a vision model (Gemini).

    python -m scripts.describe_figures            # only figures without a description
    python -m scripts.describe_figures --all      # redo every figure

Needs GEMINI_API_KEY in the environment (.env). The result is written to
data/figure_descriptions.json, which is committed so that the chatbot itself
never needs a vision model at question time.

The prompt asks for facts only: every label, value, branch and trend that is
drawn, so that questions answered only by a figure (e.g. the loan decision
tree) can be found by search and answered from text.
"""

import argparse
import base64
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

from app.figures import figure_image_name
from app.pdf_extract import extract_pdf

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "Machine_Learning_Essentials.pdf"
FIG_DIR = ROOT / "data" / "figures"
OUT = ROOT / "data" / "figure_descriptions.json"

PROMPT = """You are describing a figure from a machine learning textbook so that
it can be found by text search and used to answer questions.
Caption: {caption}

Describe ONLY what is drawn. Include: the type of figure, every panel and its
title, axis names and ranges, every legend entry, all numbers and labels shown,
the shape and trend of each curve, and for diagrams every box, arrow and
branch (write decision trees as explicit if/then rules). Do not add facts that
are not visible. Plain text, one paragraph, at most 180 words."""


def describe(image_path: Path, caption: str, api_key: str, model: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{
            "parts": [
                {"text": PROMPT.format(caption=caption)},
                {"inline_data": {"mime_type": "image/png",
                                 "data": base64.b64encode(image_path.read_bytes()).decode()}},
            ]
        }],
        "generationConfig": {"temperature": 0.0},
    }
    r = requests.post(url, params={"key": api_key}, json=body, timeout=90)
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="redo figures that already have a description")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        sys.exit("GEMINI_API_KEY is not set (see .env.example)")
    model = os.getenv("GEMINI_VISION_MODEL", "gemini-2.5-flash")

    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for fig in (e for e in extract_pdf(PDF) if e.type == "figure"):
        if data.get(fig.label) and not args.all:
            continue
        image = FIG_DIR / figure_image_name(fig.label)
        if not image.exists():
            print(f"skip {fig.label}: run python -m scripts.crop_figures first")
            continue
        data[fig.label] = describe(image, fig.caption, api_key, model)
        print(f"{fig.label}: {data[fig.label][:80]}...")
    data.setdefault("_about", f"Figure descriptions generated with {model}.")
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
