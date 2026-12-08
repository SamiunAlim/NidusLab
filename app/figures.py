"""Step 2b - Make figures searchable.

A figure becomes one searchable text made of three parts:
  1. its label and caption           ("Figure 7.1.1. A two-level decision tree ...")
  2. a description of what is drawn   (from a vision model, saved in
                                       data/figure_descriptions.json)
  3. the words printed inside it      (axis labels, node text, legends; from step 1)

The descriptions are committed to the repository, so the chatbot runs
without calling a vision model. scripts/describe_figures.py can regenerate them.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.pdf_extract import Element


def load_descriptions(path: str | Path) -> dict[str, str]:
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def attach_descriptions(elements: list[Element], descriptions: dict[str, str]) -> list[str]:
    """Fill in the text of every figure element. Returns labels with no description."""
    missing = []
    for e in elements:
        if e.type != "figure":
            continue
        desc = descriptions.get(e.label, "")
        if not desc:
            missing.append(e.label)
        inner = " / ".join(r[0] for r in e.rows if r and r[0])
        parts = [f"{e.label}. {e.caption}"]
        if desc:
            parts.append(f"What the figure shows: {desc}")
        if inner:
            parts.append(f"Text printed inside the figure: {inner}")
        e.text = "\n".join(parts)
    return missing


def figure_image_name(label: str) -> str:
    """'Figure 7.1.1' -> 'figure_7_1_1.png' (same rule as scripts/crop_figures.py)."""
    return label.lower().replace(" ", "_").replace(".", "_") + ".png"
