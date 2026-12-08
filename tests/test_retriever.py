"""Retriever tests: label parsing (fast) and real hybrid search (loads the model)."""

import pytest

from app.retriever import named_labels


def test_named_labels():
    assert named_labels("What does table 3.5.1 show?") == ["Table 3.5.1"]
    assert named_labels("Explain Figure 7.1.1 and Table A.1.1") == ["Figure 7.1.1", "Table A.1.1"]
    assert named_labels("Use equation 2.3.1") == ["eq 2.3.1"]
    assert named_labels("What is overfitting?") == []


@pytest.fixture(scope="module")
def retriever():
    from app.ingest import load_or_build
    return load_or_build()


def test_named_label_is_forced_first(retriever):
    res = retriever.search("What is in Table 9.3.1?")
    assert res.hits[0].chunk.label == "Table 9.3.1" and res.hits[0].forced


@pytest.mark.parametrize("question,label,page", [
    ("Loan tree: income above 40k, debt ratio 0.5. Approve?", "Figure 7.1.1", 33),
    ("Which algorithms are slow to scale to big data?", "Table A.1.1", 47),
    ("Which mainly reduces bias, bagging or gradient boosting?", "Table 7.2.1", 35),
])
def test_right_chunk_in_top_6(retriever, question, label, page):
    hits = retriever.search(question).hits
    assert any(h.chunk.label == label and h.chunk.page == page for h in hits)


def test_off_topic_question_scores_low(retriever):
    assert retriever.search("What is the capital of France?").best_dense < 0.6
