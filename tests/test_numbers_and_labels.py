"""Numbers must come from the question; table/figure labels must come from the context."""

import pytest

from app.labels import labels_in, remove_unknown_labels, unknown_labels
from app.numbers_in_text import QuestionNumbers, has_numbers


@pytest.mark.parametrize("question,value", [
    ("House-price model:70m^2", 70), ("area 70m2, age 5", 5), ("a flat of 70 m²", 70),
    ("disease affects 10% of people", 0.1), ("disease affects 10% of people", 10),
    ("10 percent are ill", 0.1), ("1 in 100 people are ill", 0.01), ("one in a hundred is ill", 0.01),
    ("income of 40k", 40_000), ("10,000 transactions", 10_000), ("10 000 transactions", 10_000),
    ("z = -2", -2), ("z is −0.5", -0.5), ("minus 3", -3), ("a learning rate of 1e-3", 0.001),
    ("learning rate 0,5", 0.5), ("scores 2,1,0.1", 0.1), ("seventy-five square metres", 75),
    ("a five year old house", 5), ("two hundred and five flagged", 205), ("lower the feature by 2", -2),
    ("a one-unit increase", 1), ("TP=95, FP=5", 95),
])
def test_number_is_found_in_question(question, value):
    assert QuestionNumbers(question).take([value])


@pytest.mark.parametrize("question,value", [
    ("House-price model:70m^2", 5), ("House-price model:70m^2", 2),          # ^2 is a unit, not a value
    ("area 70m2", 2), ("R2 and F1 score", 2), ("R2 and F1 score", 1),
    ("What does Table 3.5.1 show in section 4.2?", 4.2), ("Exercise 3.1", 3.1),
    ("z = -2", 2), ("300 flagged, 95 correct", 205),                        # the LLM's own arithmetic
    ("5 years old price?", 70), ("house-price model", 40),
])
def test_number_not_written_in_question_is_rejected(question, value):
    assert not QuestionNumbers(question).take([value])


def test_one_written_number_backs_only_one_argument():
    q = QuestionNumbers("House-price model: 70")
    assert q.take([70]) and not q.take([70])
    assert not QuestionNumbers("scores 2 and 1").take([2, 2])
    assert QuestionNumbers("scores 2, 2 and 1").take([2, 2, 1])
    both = QuestionNumbers("learning rate and gradient are both 0.1")
    assert both.take([0.1]) and both.take([0.1])


def test_has_numbers_with_words_and_references():
    assert has_numbers("a seventy square metre house")
    assert not has_numbers("Which one is better?")
    assert not has_numbers("What does Table A.1.1 show about R2?")


def test_labels_in_finds_all_spellings():
    assert labels_in("See Fig. 7.1.1, Tables 3.5.1 and A.1.1, and Table 3.2.") == [
        "Figure 7.1.1", "Table 3.5.1", "Table A.1.1", "Table 3.2"]
    assert labels_in("a table of 5 rows; the figure shows 3 curves; section 3.2") == []


@pytest.mark.parametrize("raw,clean", [
    ("Using the house-price model from Table 3.2, the price is 179.5.", "Using the house-price model, the price is 179.5."),
    ("According to Table 3.2, the price is 179.5.", "The price is 179.5."),
    ("It is slow. As shown in Figure 9.9.9, k-NN is slow.", "It is slow. K-NN is slow."),
    ("Table 3.2 shows that ridge shrinks weights.", "The book shows that ridge shrinks weights."),
    ("Ridge shrinks weights (Table 3.2).", "Ridge shrinks weights."),
    ("Only lasso does (see Table 3.5.1 and Table 3.2).", "Only lasso does (see Table 3.5.1)."),
    ("Only lasso does, see Tables 3.2 and 3.5.1.", "Only lasso does, see Table 3.5.1."),
    ("Ridge and the values in Table 3.2 agree.", "Ridge and the values agree."),
    ("The model from Table 1.2.1 and section 3.2 gives 179.5.", "The model from section 3.2 gives 179.5."),
    ("The model from Table 1.2.1 / section 3.2 (intercept 40) gives 179.5.",
     "The model from section 3.2 (intercept 40) gives 179.5."),
    ("According to Table 3.5.1, only lasso does.", "According to Table 3.5.1, only lasso does."),
])
def test_unknown_labels_are_removed_and_the_sentence_stays_readable(raw, clean):
    out = remove_unknown_labels(raw, {"Table 3.5.1"})
    assert out == clean and unknown_labels(out, {"Table 3.5.1"}) == []


def test_percentage_is_not_a_count_and_never_means_zero():
    assert not QuestionNumbers("1% of transactions are fraud").take([1], count=True)
    assert QuestionNumbers("1% of transactions are fraud").take([0.01])
    assert QuestionNumbers("a model that never flags anything").take([0], count=True)
