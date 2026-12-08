"""Step 3 - Structure-aware chunking.

The unit of chunking is one Element from app/pdf_extract.py. Units are never
split. Two kinds of units:

* Atomic units are always a chunk of their own: every table, every figure,
  every worked example, every definition box and every block that contains a
  numbered equation. Their meaning is lost if they are cut or diluted.
* Small text units (terms, paragraphs, key ideas, summaries) are merged with
  their neighbours in the same section and on the same page, up to about
  MAX_WORDS words. Keeping one page per chunk makes the page citation exact.

Why ~180 words (~250 tokens): the book is built from short, self-contained
definitions of about 40-120 words. Small chunks give precise retrieval and
precise citations; 180 words keeps 2-3 related definitions together for
context and stays far below the 512-token limit of the embedding model.

Front matter: only the preface (PDF page 2) is kept. The title page and the
table of contents (pages 3-4) would only add noise to search.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.pdf_extract import Element

MAX_WORDS = 180
PREFACE_PAGE = 2
ATOMIC_KINDS = {"worked_example", "definition"}


@dataclass
class Chunk:
    id: str
    text: str
    type: str            # "text" | "table" | "figure" | "formula"
    section: str
    page: int            # PDF page (1-based) where the chunk starts
    label: str = ""      # "Table 3.5.1", "Figure 7.1.1" or ""
    chapter: str = ""
    block_kinds: list[str] = field(default_factory=list)
    equations: list[str] = field(default_factory=list)

    @property
    def words(self) -> int:
        return len(self.text.split())

    def search_text(self) -> str:
        """Text that is embedded / indexed: metadata prefix adds context."""
        head = f"{self.section} | page {self.page}"
        if self.label:
            head += f" | {self.label}"
        return f"[{head}] {self.text}"


def is_atomic(e: Element) -> bool:
    """True for units that must always be a chunk on their own."""
    return e.type in ("table", "figure") or e.block_kind in ATOMIC_KINDS or bool(e.equations)


def keep_element(e: Element) -> bool:
    """Drop front matter except the preface page."""
    if e.chapter == "Front matter":
        return e.page == PREFACE_PAGE
    return bool(e.text.strip())


def _chunk_type(elements: list[Element]) -> str:
    first = elements[0]
    if first.type in ("table", "figure"):
        return first.type
    if any(e.equations for e in elements):
        return "formula"
    return "text"


def _join_texts(group: list[Element]) -> str:
    """Join unit texts: a space before a continuation fragment, else a blank line."""
    out = group[0].text.strip()
    for e in group[1:]:
        t = e.text.strip()
        out += (" " if t[:1].islower() else "\n\n") + t
    return out


def _make_chunk(idx: int, group: list[Element]) -> Chunk:
    first = group[0]
    section = "Preface" if first.chapter == "Front matter" else first.section
    return Chunk(
        id=f"c{idx}",
        text=_join_texts(group),
        type=_chunk_type(group),
        section=section,
        page=first.page,
        label=first.label if first.type in ("table", "figure") else "",
        chapter=first.chapter,
        block_kinds=sorted({e.block_kind for e in group if e.block_kind}),
        equations=[q for e in group for q in e.equations],
    )


def is_continuation(e: Element, prev_text: Element | None) -> bool:
    """True if `e` is the second half of a sentence that extraction split in two.

    This happens at page breaks, around a figure printed in the middle of a
    paragraph, and in bullet lists. The text then starts with a lowercase
    letter and the previous text element does not end a sentence.
    """
    if e.type != "text" or prev_text is None:
        return False
    starts_lower = e.text.lstrip()[:1].islower()
    prev_open = not prev_text.text.rstrip().endswith((".", "?", "!"))
    return starts_lower and prev_open


def group_elements(elements: list[Element]) -> list[list[Element]]:
    """Group elements into chunks without ever splitting an element.

    A continuation fragment is always glued to the group of the previous text
    element (even across a page or a figure), so a sentence, definition or
    worked example split by the PDF layout ends up in one chunk again.
    """
    groups: list[list[Element]] = []
    current: list[Element] = []
    words = 0
    last_text: Element | None = None
    last_text_group: list[Element] | None = None

    def flush():
        nonlocal current, words
        if current:
            groups.append(current)
        current, words = [], 0

    for e in filter(keep_element, elements):
        if is_continuation(e, last_text):
            last_text_group.append(e)
            if last_text_group is current:
                words += len(e.text.split())
            last_text = e
            continue
        if is_atomic(e):
            flush()
            groups.append([e])
            if e.type == "text":
                last_text, last_text_group = e, groups[-1]
            continue
        n = len(e.text.split())
        same_place = current and current[0].section == e.section and current[0].page == e.page
        if not same_place or words + n > MAX_WORDS:
            flush()
        current.append(e)
        words += n
        last_text, last_text_group = e, current
    flush()
    return groups


def build_chunks(elements: list[Element]) -> list[Chunk]:
    """Elements (with figure descriptions attached) -> chunks."""
    return [_make_chunk(i, g) for i, g in enumerate(group_elements(elements))]


def save_chunks(chunks: list[Chunk], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps([asdict(c) for c in chunks], indent=1, ensure_ascii=False), encoding="utf-8"
    )


def load_chunks(path: str | Path) -> list[Chunk]:
    return [Chunk(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]


def chunk_stats(chunks: list[Chunk]) -> str:
    """Count and min/avg/max words per chunk type, as a printable table."""
    lines = [f"{'type':8} {'count':>5} {'min':>5} {'avg':>6} {'max':>5}"]
    for t in ("text", "formula", "table", "figure", "all"):
        ws = [c.words for c in chunks if t == "all" or c.type == t]
        if ws:
            lines.append(f"{t:8} {len(ws):5d} {min(ws):5d} {sum(ws) / len(ws):6.1f} {max(ws):5d}")
    return "\n".join(lines)
