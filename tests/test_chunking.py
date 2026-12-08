"""Chunking must never split a table, figure, worked example, definition or formula."""

import re
from pathlib import Path

import pytest

from app.chunking import build_chunks, is_atomic, keep_element
from app.figures import attach_descriptions, load_descriptions
from app.pdf_extract import extract_pdf

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data():
    elements = extract_pdf(ROOT / "data" / "Machine_Learning_Essentials.pdf")
    attach_descriptions(elements, load_descriptions(ROOT / "data" / "figure_descriptions.json"))
    return elements, build_chunks(elements)


def test_atomic_units_are_whole_and_alone(data):
    elements, chunks = data
    atomic = [e for e in elements if keep_element(e) and is_atomic(e)]
    for e in atomic:
        holders = [c for c in chunks if e.text.strip() in c.text]
        assert len(holders) == 1, f"{e.label or e.text[:40]} is in {len(holders)} chunks"
        others = [a for a in atomic if a is not e and a.text.strip() in holders[0].text]
        assert not others, f"{e.label or e.text[:40]} shares a chunk with another atomic unit"


def test_counts(data):
    _, chunks = data
    assert sum(c.type == "table" for c in chunks) == 15
    assert sum(c.type == "figure" for c in chunks) == 18
    assert sum(c.type == "formula" for c in chunks) == 4
    assert sum("worked_example" in c.block_kinds for c in chunks) == 10


def test_every_kept_element_is_in_a_chunk(data):
    elements, chunks = data
    everything = "\n".join(c.text for c in chunks)
    for e in elements:
        if keep_element(e):
            assert e.text.strip() in everything


def test_no_chunk_starts_mid_sentence(data):
    _, chunks = data
    assert not [c.id for c in chunks if re.match(r"[a-z]", c.text)]


def test_front_matter_only_preface(data):
    _, chunks = data
    front = [c for c in chunks if c.chapter == "Front matter"]
    assert front and all(c.page == 2 and c.section == "Preface" for c in front)


def test_tables_and_figures_have_labels(data):
    _, chunks = data
    for c in chunks:
        if c.type in ("table", "figure"):
            assert re.fullmatch(r"(Table|Figure) [A-Z0-9]+\.\d+\.\d+", c.label), c.label
