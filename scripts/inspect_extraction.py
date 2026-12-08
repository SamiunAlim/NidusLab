"""Step 1 check: extract the PDF and write a human-readable report.

    python -m scripts.inspect_extraction

Writes data/processed/elements.json (all elements) and
data/processed/extraction_report.md (every table and figure, plus counts),
so you can look at what was extracted before building anything on top.
"""

from collections import Counter
from pathlib import Path

from app.pdf_extract import extract_pdf, rows_to_markdown, save_elements

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "Machine_Learning_Essentials.pdf"
OUT = ROOT / "data" / "processed"


def main() -> None:
    elements = extract_pdf(PDF)
    save_elements(elements, OUT / "elements.json")

    types = Counter(e.type for e in elements)
    kinds = Counter(e.block_kind for e in elements if e.type == "text")
    lines = [
        "# Extraction report",
        "",
        f"Elements: {len(elements)} ({dict(types)})",
        f"Text block kinds: {dict(kinds)}",
        f"Pages with content: {len({e.page for e in elements})} of 48",
        "",
        "## Tables",
    ]
    for e in elements:
        if e.type == "table":
            lines += ["", f"### {e.label} (PDF page {e.page}, section {e.section})",
                      f"Caption: {e.caption}", "", rows_to_markdown(e.rows)]
    lines += ["", "## Figures"]
    for e in elements:
        if e.type == "figure":
            inner = " / ".join(r[0] for r in e.rows) or "(no text inside the figure)"
            lines += ["", f"### {e.label} (PDF page {e.page}, section {e.section})",
                      f"Caption: {e.caption}", f"Text drawn inside the figure: {inner}"]
    lines += ["", "## Formulas"]
    for e in elements:
        if e.equations:
            lines += ["", f"- p.{e.page} {e.section} eq. {', '.join(e.equations)}: "
                      + e.text.splitlines()[-1][:200]]
    (OUT / "extraction_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(elements)} elements: {dict(types)}")
    print(f"Report written to {OUT / 'extraction_report.md'}")


if __name__ == "__main__":
    main()
