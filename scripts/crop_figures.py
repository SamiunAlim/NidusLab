"""Step 2a - Cut every figure out of its page as a PNG image.

    python -m scripts.crop_figures

The figures in this book are drawn into the page (vector graphics), not
stored as image files, so we cannot "extract images". Instead we render the
page at 2x resolution and crop the figure's region, which step 1 found
(from the last body-text line above the caption down to the caption).
Output: data/figures/figure_7_1_1.png, ...
"""

from pathlib import Path

import pypdfium2 as pdfium

from app.pdf_extract import extract_pdf

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "Machine_Learning_Essentials.pdf"
OUT = ROOT / "data" / "figures"
SCALE = 2.0  # 144 dpi: sharp enough for a vision model, small files


def figure_filename(label: str) -> str:
    """'Figure 7.1.1' -> 'figure_7_1_1.png'"""
    return label.lower().replace(" ", "_").replace(".", "_") + ".png"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    figures = [e for e in extract_pdf(PDF) if e.type == "figure"]
    doc = pdfium.PdfDocument(str(PDF))
    for fig in figures:
        page = doc[fig.page - 1]
        image = page.render(scale=SCALE).to_pil()
        x0, top, x1, bottom = fig.bbox
        box = (int(x0 * SCALE), int(top * SCALE), int(x1 * SCALE), int((bottom + 2) * SCALE))
        image.crop(box).save(OUT / figure_filename(fig.label))
        print(f"{fig.label:13s} page {fig.page:2d} -> {figure_filename(fig.label)}")
    print(f"{len(figures)} figures saved to {OUT}")


if __name__ == "__main__":
    main()
