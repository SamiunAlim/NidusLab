"""Step 1 - Read the whole PDF into structured elements.

What this module produces (one list of "elements", in reading order):

  * text    - a paragraph-like block (a definition, a term, a worked example ...)
  * table   - a table kept as rows and columns (rendered to Markdown)
  * figure  - the region of a figure on the page, its caption and the
              labels drawn inside it (the description comes in step 2)

Every element carries: page (PDF page 1..48), section ("7.1 Decision Trees"),
chapter, and for tables/figures: label ("Table 3.5.1"), caption and bbox.

How the book is laid out (found by looking at fonts and positions):
  * body text: URW Palladio, size 10
  * section headings: bold, size ~14.3, e.g. "3.5 Regularisation"
  * chapter titles: bold, size ~24.8; chapter numbers: size ~60
  * captions: bold, size 9, "Table 3.5.1." / "Figure 7.1.1."
  * a table caption is ABOVE its table; a figure caption is BELOW its figure
  * tables use "booktabs" rules: thick top rule, thin mid rule, thick bottom rule
  * running header (top of page) and page number (bottom) are size 9
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pdfplumber

BODY_SIZE = 10.0
CAPTION_RE = re.compile(r"^(Table|Figure) ([A-Z0-9]+\.\d+\.\d+)\.\s*(.*)$")
SECTION_RE = re.compile(r"^([A-Z0-9]+\.\d+)\s+(.+)$")
EQUATION_RE = re.compile(r"\((\d+\.\d+\.\d+)\)\s*$")

# Words that start a boxed block in this book.
BOX_STARTERS = ("Definition", "Worked Example", "Key Idea", "Avoid data leakage")


class PDFReadError(Exception):
    """Raised when the PDF cannot be opened or contains no text."""


@dataclass
class Line:
    page: int
    top: float
    bottom: float
    x0: float
    x1: float
    text: str
    size: float
    bold: bool


@dataclass
class Element:
    type: str                      # "text" | "table" | "figure"
    page: int                      # PDF page number, 1-based
    chapter: str
    section: str
    text: str                      # main searchable text
    label: str = ""                # "Table 3.5.1", "Figure 7.1.1" or ""
    caption: str = ""
    bbox: list[float] = field(default_factory=list)  # x0, top, x1, bottom
    block_kind: str = ""           # definition / worked_example / key_idea / ...
    rows: list[list[str]] = field(default_factory=list)  # tables only
    equations: list[str] = field(default_factory=list)   # equation numbers


# ----------------------------------------------------------------- lines ---

def _page_lines(page) -> list[Line]:
    """Turn a pdfplumber page into Line objects, keeping only upright text."""
    page = page.filter(lambda o: o.get("object_type") != "char" or o.get("upright", True))
    out = []
    for raw in page.extract_text_lines(x_tolerance=1.5, return_chars=True):
        chars = [c for c in raw["chars"] if c["text"].strip()]
        if not chars:
            continue
        size = Counter(round(c["size"], 1) for c in chars).most_common(1)[0][0]
        bold = "Bold" in chars[0]["fontname"]
        out.append(Line(page.page_number, raw["top"], raw["bottom"], raw["x0"],
                        raw["x1"], raw["text"].strip(), size, bold))
    return out


def _is_header_or_footer(line: Line) -> bool:
    return line.size <= 9.1 and (line.top < 40 or line.top > 675)


def _is_chapter_number(line: Line) -> bool:
    return line.size > 40


def _is_chapter_title(line: Line) -> bool:
    return 20 < line.size < 40


def _is_section_heading(line: Line) -> bool:
    return line.bold and 13 < line.size < 16 and SECTION_RE.match(line.text) is not None


def _is_caption_start(line: Line) -> bool:
    return line.bold and abs(line.size - 9) < 0.6 and CAPTION_RE.match(line.text) is not None


# ---------------------------------------------------------------- tables ---

def _horizontal_rules(page) -> list[tuple[float, float]]:
    """(y, linewidth) of long horizontal lines, sorted top to bottom."""
    rules = []
    for ln in page.lines:
        if abs(ln["top"] - ln["bottom"]) < 1.5 and ln["x1"] - ln["x0"] > 100:
            rules.append((ln["top"], ln.get("linewidth", 0.5)))
    return sorted(rules)


def _table_region(page, caption_bottom: float, lines: list[Line]) -> tuple[float, float, float | None]:
    """Return (top, bottom, mid_rule) of the table below a caption.

    Normal case: the first thick rule below the caption is the top, the next
    thick rule is the bottom, and a thin rule between them ends the header.
    Fallback (a table drawn without rules, e.g. the confusion matrix): the
    table ends at the first normal body paragraph or heading below it.
    """
    rules = [r for r in _horizontal_rules(page) if r[0] > caption_bottom - 1]
    thick = [r for r in rules if r[1] >= 0.7]
    if len(thick) >= 2:
        top, bottom = thick[0][0], thick[1][0]
        mids = [r[0] for r in rules if top + 1 < r[0] < bottom - 1 and r[1] < 0.7]
        return top, bottom, (mids[0] if mids else None)
    end = page.height - 50
    for ln in lines:
        if ln.top > caption_bottom + 5 and (
            _is_section_heading(ln) or (ln.bold and ln.size == BODY_SIZE and ln.x0 < 60)
        ):
            end = ln.top - 2
            break
    return caption_bottom, end, None


def _group_words_into_lines(words: list[dict], tol: float = 3.0) -> list[list[dict]]:
    rows: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if rows and abs(rows[-1][0]["top"] - w["top"]) <= tol:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [sorted(r, key=lambda w: w["x0"]) for r in rows]


MIN_COLUMN_GAP = 3.6  # points; wider than a normal space between words


def _column_starts(text_lines: list[list[dict]]) -> list[float]:
    """Find column left edges from vertical "rivers" of white space.

    Lay every word of the table (all rows) onto the x-axis. Inside a cell the
    gap between two words is covered by the words of other rows, but the gap
    between two columns stays empty in every row. Each empty run wider than
    a normal space therefore separates two columns.
    """
    words = [w for ln in text_lines for w in ln]
    lo, hi = min(w["x0"] for w in words), max(w["x1"] for w in words)
    step = 0.5
    n = int((hi - lo) / step) + 2
    covered = [False] * n
    for w in words:
        for i in range(int((w["x0"] - lo) / step), int((w["x1"] - lo) / step) + 1):
            covered[i] = True
    starts, run = [lo], 0
    for i, c in enumerate(covered):
        if not c:
            run += 1
        else:
            if run * step >= MIN_COLUMN_GAP:
                starts.append(lo + i * step)
            run = 0
    return starts


def _assign_cells(line_words: list[dict], starts: list[float]) -> list[str]:
    cells = [""] * len(starts)
    for w in line_words:
        idx = max(i for i, s in enumerate(starts) if w["x0"] >= s - 2.5) if w["x0"] >= starts[0] - 2.5 else 0
        cells[idx] = (cells[idx] + " " + w["text"]).strip()
    return cells


# Words before a line-break hyphen that form real compounds ("high-dimensional").
KEEP_HYPHEN = {"high", "low", "long", "self", "non", "multi", "two", "one", "mini",
               "k", "leave", "out", "back", "feed", "well", "add", "least", "zig", "out-of"}


def _join_hyphenated(a: str, b: str) -> str:
    """Join two pieces of text split across lines, repairing hyphenation:
    "re-" + "gression" -> "regression", but "high-" + "dimensional" keeps its hyphen."""
    if not a:
        return b
    if not b:
        return a
    if a.endswith("-") and not a.endswith(" -") and b[:1].islower():
        last = re.split(r"[\s/(]", a[:-1])[-1].lower()
        return a + b if last in KEEP_HYPHEN else a[:-1] + b
    return a + " " + b


_join_cell = _join_hyphenated


def _extract_table_rows(page, top: float, bottom: float, mid: float | None) -> list[list[str]]:
    region = page.within_bbox((0, top + 0.5, page.width, bottom - 0.5))
    region = region.filter(lambda o: o.get("object_type") != "char" or o.get("upright", True))
    words = region.extract_words(x_tolerance=1.5, keep_blank_chars=False)
    if not words:
        return []
    text_lines = _group_words_into_lines(words)
    header_lines = [ln for ln in text_lines if mid is not None and ln[0]["top"] < mid]
    body_lines = [ln for ln in text_lines if mid is None or ln[0]["top"] >= mid]
    # Columns are found from the body only: header phrases such as
    # "Distance to centre (km)" would otherwise create false columns.
    starts = _column_starts(body_lines or text_lines)

    body_cells = [_assign_cells(ln, starts) for ln in body_lines]
    head_cells = [_assign_header(ln, starts, body_lines) for ln in header_lines]
    head_cells, body_cells = _fold_columns(head_cells, body_cells)
    ncols = len(body_cells[0]) if body_cells else len(starts)

    rows: list[list[str]] = []
    if head_cells:
        header = [""] * ncols
        for cells in head_cells:
            header = [_join_cell(h, c) for h, c in zip(header, cells)]
        rows.append(header)

    body: list[list[str]] = []
    for cells in body_cells:
        filled = sum(1 for c in cells if c)
        # Long cells wrap inside their column. A wrapped continuation line has
        # an empty first cell, or fills only a few of the cells.
        new_row = not body or (bool(cells[0]) and (ncols <= 2 or filled > ncols / 2))
        if new_row:
            body.append(cells)
        else:
            body[-1] = [_join_cell(a, b) for a, b in zip(body[-1], cells)]
    rows.extend(body)
    return rows


def _assign_header(line_words: list[dict], starts: list[float], body_lines: list[list[dict]]) -> list[str]:
    """Place header phrases over the column whose body text they overlap most.

    Header cells are often centred or right-aligned over numbers, so their
    left edge alone is not reliable (e.g. "Ordinary least squares" in Table 3.5.1).
    """
    spans = []
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else 1e9
        ws = [w for ln in body_lines for w in ln if s - 2.5 <= w["x0"] < nxt - 2.5]
        spans.append((min(w["x0"] for w in ws), max(w["x1"] for w in ws)) if ws else (s, s + 1))
    phrases: list[list[dict]] = []
    for w in line_words:
        if phrases and w["x0"] - phrases[-1][-1]["x1"] < 5:
            phrases[-1].append(w)
        else:
            phrases.append([w])
    cells = [""] * len(starts)
    for ph in phrases:
        x0, x1 = ph[0]["x0"], ph[-1]["x1"]
        overlap = [max(0.0, min(x1, b) - max(x0, a)) for a, b in spans]
        if max(overlap) > 0:
            idx = overlap.index(max(overlap))
        else:
            mid = (x0 + x1) / 2
            idx = min(range(len(spans)), key=lambda i: abs((spans[i][0] + spans[i][1]) / 2 - mid))
        cells[idx] = (cells[idx] + " " + " ".join(w["text"] for w in ph)).strip()
    return cells


def _fold_columns(head: list[list[str]], body: list[list[str]]):
    """Remove false columns found by the white-space detector.

    A column is false when no body line has text in it (it came from a gap in
    a header phrase), or when only one line has a word there and the header
    is empty (a justified cell such as "Radial basis func-" opened a gap).
    Its text is folded into the column on its left.
    """
    if not body:
        return head, body
    ncols = len(body[0])
    keep: list[int] = []
    for c in range(ncols):
        filled = sum(1 for r in body if r[c])
        header_text = " ".join(r[c] for r in head).strip()
        false_col = c > 0 and (filled == 0 or (filled == 1 and not header_text))
        if false_col:
            for r in head + body:
                r[keep[-1]] = _join_cell(r[keep[-1]], r[c]) if r[c] else r[keep[-1]]
        else:
            keep.append(c)
    return [[r[c] for c in keep] for r in head], [[r[c] for c in keep] for r in body]


def rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def rows_to_sentences(label: str, rows: list[list[str]]) -> str:
    """Also write each row as a sentence ("Kernel SVM: Scales to big data = slow").

    This helps keyword and embedding search: a question about "slow to scale"
    then matches the row text directly instead of a grid of short cells.
    """
    if len(rows) < 2:
        return ""
    header = rows[0]
    out = []
    for r in rows[1:]:
        name = r[0] or "(row)"
        parts = [f"{h or 'value'} = {c}" for h, c in zip(header[1:], r[1:]) if c]
        out.append(f"{label}, {name}: " + "; ".join(parts) + ".")
    return "\n".join(out)


# --------------------------------------------------------------- figures ---

def _figure_region(caption: Line, lines: list[Line], page) -> list[float]:
    """A figure sits between the last body line above its caption and the caption.

    Text drawn inside figures is never set at the body size (10 pt): plots use
    6.8-8.2 pt and diagrams 7-9 pt. So the last 10 pt line above the caption
    marks the top of the figure.
    """
    top = 40.0
    for ln in lines:
        if ln.bottom <= caption.top - 1 and (
            ln.size == BODY_SIZE or _is_section_heading(ln)
            or _is_chapter_title(ln) or (ln.size == 9 and ln.bold and _is_caption_start(ln))
        ):
            top = max(top, ln.bottom + 2)
    return [40.0, top, page.width - 40.0, caption.top - 2]


# ------------------------------------------------------------- main pass ---

def extract_pdf(pdf_path: str | Path) -> list[Element]:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise PDFReadError(f"PDF not found: {pdf_path}")
    try:
        pdf = pdfplumber.open(str(pdf_path))
    except Exception as exc:  # corrupted / not a PDF
        raise PDFReadError(f"Cannot open PDF {pdf_path}: {exc}") from exc

    elements: list[Element] = []
    chapter, section = "Front matter", "Front matter"
    chapter_num, chapter_num_page = "", 0
    with pdf:
        if not pdf.pages:
            raise PDFReadError("PDF has no pages")
        for page in pdf.pages:
            pno = page.page_number
            lines = [ln for ln in _page_lines(page) if not _is_header_or_footer(ln)]
            lines.sort(key=lambda l: (round(l.top), l.x0))

            # 1) find captions (a caption may wrap onto following size-9 lines)
            captions: list[tuple[Line, str, str, str]] = []  # (line, kind, label, full caption)
            used: set[int] = set()
            for i, ln in enumerate(lines):
                if not _is_caption_start(ln):
                    continue
                kind, num, rest = CAPTION_RE.match(ln.text).groups()
                cap, last = rest, ln
                for j in range(i + 1, len(lines)):
                    nxt = lines[j]
                    if abs(nxt.size - 9) < 0.6 and not nxt.bold and 0 < nxt.top - last.bottom < 6:
                        cap = _join_hyphenated(cap, nxt.text)
                        used.add(j)
                        last = nxt
                    else:
                        break
                used.add(i)
                captions.append((ln, kind, f"{kind} {num}", cap.strip()))
                ln.bottom = last.bottom

            # 2) regions occupied by tables and figures
            regions: list[tuple[float, float, Element, Line]] = []
            for cap_line, kind, label, cap_text in captions:
                if kind == "Table":
                    top, bottom, mid = _table_region(page, cap_line.bottom, lines)
                    rows = _extract_table_rows(page, top, bottom, mid)
                    md = rows_to_markdown(rows)
                    el = Element("table", pno, chapter, section,
                                 text=f"{label}. {cap_text}\n\n{md}\n\n{rows_to_sentences(label, rows)}".strip(),
                                 label=label, caption=cap_text, bbox=[40, cap_line.top, page.width - 40, bottom],
                                 rows=rows)
                    regions.append((cap_line.top - 1, bottom + 1, el, cap_line))
                else:
                    bbox = _figure_region(cap_line, lines, page)
                    inner = [l.text for l in lines if bbox[1] <= l.top and l.bottom <= bbox[3] + 1]
                    el = Element("figure", pno, chapter, section,
                                 text=f"{label}. {cap_text}", label=label, caption=cap_text,
                                 bbox=[bbox[0], bbox[1], bbox[2], cap_line.bottom])
                    el.rows = [[t] for t in inner]  # raw labels drawn inside the figure
                    regions.append((bbox[1] - 1, cap_line.bottom + 1, el, cap_line))

            def in_region(ln: Line):
                for top, bottom, el, _ in regions:
                    if top <= ln.top and ln.bottom <= bottom:
                        return el
                return None

            # 3) walk the page top to bottom, building text blocks and placing
            #    tables/figures where they appear
            current: list[Line] = []
            placed: set[int] = set()

            def flush():
                nonlocal current
                if current:
                    elements.append(_make_text_block(current, chapter, section))
                current = []

            for idx, ln in enumerate(lines):
                if idx in used and not any(r[3] is ln for r in regions):
                    continue
                region_el = in_region(ln)
                if region_el is not None:
                    if id(region_el) not in placed:
                        flush()
                        region_el.chapter, region_el.section = chapter, section
                        elements.append(region_el)
                        placed.add(id(region_el))
                    continue
                if _is_chapter_number(ln):
                    chapter_num, chapter_num_page = ln.text, pno
                    continue
                if _is_chapter_title(ln):
                    flush()
                    if chapter_num_page != pno:   # title page / preface / contents
                        section = chapter = "Front matter"
                    elif chapter.startswith(chapter_num + " "):  # title wraps onto a 2nd line
                        chapter = section = chapter + " " + ln.text
                    else:
                        chapter = section = f"{chapter_num} {ln.text}"
                    continue
                if _is_section_heading(ln):
                    flush()
                    section = ln.text
                    continue
                starts_block = (ln.bold and ln.size == BODY_SIZE) or (
                    current and ln.x0 - current[-1].x0 > 10 and ln.size == BODY_SIZE  # indented new paragraph
                ) or (current and ln.top - current[-1].bottom > 9)  # vertical gap
                if starts_block:
                    flush()
                current.append(ln)
            flush()

    elements = _merge_blocks(elements)
    _sections_from_labels(elements)
    if not elements:
        raise PDFReadError("No text could be extracted from the PDF")
    return elements


def _make_text_block(lines: list[Line], chapter: str, section: str) -> Element:
    text = _join_lines([l.text for l in lines])
    first = lines[0].text
    if first.startswith("Definition"):
        kind = "definition"
    elif first.startswith("Worked Example"):
        kind = "worked_example"
    elif first.startswith("Key Idea") or first.startswith("Avoid data leakage"):
        kind = "key_idea"
    elif first.startswith("Chapter Summary"):
        kind = "summary"
    elif re.match(r"^\d+\.\d+\s", first) and section.startswith("Exercises"):
        kind = "exercise"
    elif lines[0].bold:
        kind = "term"
    else:
        kind = "paragraph"
    eqs = [m.group(1) for l in lines if (m := EQUATION_RE.search(l.text))]
    return Element("text", lines[0].page, chapter, section, text, block_kind=kind,
                   bbox=[min(l.x0 for l in lines), lines[0].top, max(l.x1 for l in lines), lines[-1].bottom],
                   equations=eqs)


def _join_lines(parts: list[str]) -> str:
    out = ""
    for p in parts:
        out = _join_hyphenated(out, p)
    return out


# Two display formulas are fractions; the extractor reads them as two
# separate lines (numerator and denominator). We write them back in one line.
FORMULA_FIXES = {
    "2.2.1": "P(hypothesis | evidence) = P(evidence | hypothesis) × P(hypothesis) / P(evidence)",
    "4.1.1": "sigmoid(z) = 1 / (1 + e^(−z))",
}
DISPLAY_X0 = 75  # display maths is centred; body text starts at x <= 69


def _merge_blocks(elements: list[Element]) -> list[Element]:
    """Glue pieces that belong together, so a chunk never cuts them apart:

    * a display formula (centred, x0 > 75) joins the block above it, which is
      the definition or sentence that introduces it;
    * the body of a worked example joins its "Worked Example: ..." title.
    """
    out: list[Element] = []
    for e in elements:
        prev = out[-1] if out else None
        same_page_text = prev is not None and prev.type == "text" and e.type == "text" and prev.page == e.page
        is_display = e.type == "text" and bool(e.bbox) and (
            e.bbox[0] > DISPLAY_X0 or (bool(e.equations) and e.block_kind == "paragraph"))
        if same_page_text and is_display:
            prev.text += "\n" + e.text
            prev.equations += e.equations
            prev.bbox[3] = e.bbox[3]
            continue
        if (same_page_text and prev.block_kind == "worked_example" and e.block_kind == "paragraph"
                and abs(e.bbox[0] - prev.bbox[0]) < 3):
            prev.text += "\n" + e.text
            prev.bbox[3] = e.bbox[3]
            continue
        out.append(e)
    for e in out:
        for num in e.equations:
            if num in FORMULA_FIXES:
                # replace the garbled display lines with the clean formula
                lines = e.text.split("\n")
                start = next(i for i, l in enumerate(lines) if f"({num})" in l)
                end = start + 1
                while end < len(lines) and len(lines[end]) < 20:   # denominator line
                    end += 1
                lines[start:end] = [f"{FORMULA_FIXES[num]}   ({num})"]
                e.text = "\n".join(lines)
        if e.equations and e.type == "text":
            e.block_kind = e.block_kind or "formula"
    return out


def _sections_from_labels(elements: list[Element]) -> None:
    """A table or figure belongs to the section in its number, not to the
    section where LaTeX happened to float it (Figure 3.4.1 is printed after
    the heading of 3.5, Figure 5.3.1 after the heading of 5.4)."""
    titles: dict[str, str] = {}
    for e in elements:
        m = SECTION_RE.match(e.section)
        if m:
            titles.setdefault(m.group(1), e.section)
    for e in elements:
        if e.label:
            num = ".".join(e.label.split()[1].split(".")[:2])
            if num in titles:
                e.section = titles[num]


def save_elements(elements: list[Element], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(e) for e in elements], indent=1, ensure_ascii=False), encoding="utf-8")


def load_elements(path: str | Path) -> list[Element]:
    return [Element(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]
