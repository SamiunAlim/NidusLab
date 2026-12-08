"""Every calculator formula, checked against the book's worked examples where possible."""

import pytest

from app.calculator import (CalcError, TOOLS, bayes_posterior, classification_metrics,
                            gradient_descent_step, has_numbers, house_price, linear_prediction,
                            maybe_calculate, odds_multiplier, run_tool, sigmoid, softmax)

approx = pytest.approx


def test_house_price():
    assert house_price(70, 5)[0] == approx(179.5)
    assert house_price(100, 20)[0] == approx(220)          # book worked example, p.16
    assert "$179,500" in house_price(70, 5)[1]


def test_bayes_posterior():
    assert bayes_posterior(0.01)[0] == approx(95 / 590)      # book: "about 16%", p.11
    post, work = bayes_posterior(0.10)
    assert post == approx(950 / 1400) and "950" in work and "450" in work


def test_sigmoid():
    assert sigmoid(0)[0] == approx(0.5)                      # book: zero maps to one half
    assert sigmoid(2)[0] == approx(0.880797, abs=1e-6)


def test_odds_multiplier():
    assert odds_multiplier(0.7)[0] == approx(2.0138, abs=1e-4)
    assert odds_multiplier(0.4)[0] == approx(1.49, abs=0.01)  # book: "about 1.5", p.21
    assert odds_multiplier(-0.7)[0] == approx(0.4966, abs=1e-4)  # book: "halve the odds"


def test_softmax():
    probs, _ = softmax([2.0, 1.0, 0.1])                       # book: 66%, 24%, 10%, p.22
    assert probs == approx([0.659, 0.242, 0.099], abs=1e-3) and sum(probs) == approx(1)
    with pytest.raises(CalcError):
        softmax([1.0])


def test_classification_metrics_fraud_question():
    m, work = classification_metrics(tp=95, predicted_positive=300, actual_positive=100)
    assert m["precision"] == approx(95 / 300) and m["recall"] == approx(0.95)
    assert "FP = flagged − TP = 300 − 95 = 205" in work


def test_classification_metrics_book_example():
    # p.26: 10 000 transactions, 100 frauds, 120 flagged, 80 truly fraudulent
    m, _ = classification_metrics(tp=80, predicted_positive=120, actual_positive=100, total=10_000)
    assert m["precision"] == approx(0.6667, abs=1e-4) and m["recall"] == approx(0.8)
    assert m["f1"] == approx(0.7273, abs=1e-4) and m["accuracy"] == approx(0.994)


def test_gradient_descent_step():
    assert gradient_descent_step(1.0, 0.1, 4)[0] == approx(0.6)


def test_linear_prediction():
    assert linear_prediction(40, [2.1, -1.5], [100, 20])[0] == approx(220)
    with pytest.raises(CalcError):
        linear_prediction(40, [2.1], [100, 20])


def test_validation():
    assert run_tool("bayes_posterior", {"prior": 10}).args["prior"] == 0.1   # "10" -> 10%
    assert run_tool("house_price", {"area_m2": "70", "age_years": 5}).result == approx(179.5)
    for name, args in [("house_price", {"area_m2": 70}), ("sigmoid", {"z": "abc"}),
                       ("bayes_posterior", {"prior": 150}), ("nope", {})]:
        with pytest.raises(CalcError):
            run_tool(name, args)


def test_every_tool_cites_a_formula_source():
    for tool in TOOLS.values():
        assert tool.sources and tool.sources[0]["type"] == "formula" and tool.sources[0]["page"] >= 1


def test_has_numbers_ignores_references():
    assert has_numbers("House-price model: 70 m², 5 years old. Price?")
    assert not has_numbers("What does Table 3.5.1 show?")
    assert not has_numbers("Explain section 4.2 and Figure 7.1.1")


def test_maybe_calculate_with_fake_picker():
    pick = lambda s, u: {"tool": "house_price", "args": {"area_m2": 70, "age_years": 5}}
    calc = maybe_calculate("House-price model: 70 m², 5 years old. Price?", pick)
    assert calc.result == approx(179.5) and calc.sources[0]["page"] == 16
    assert maybe_calculate("Loan tree: income 40k", lambda s, u: {"tool": None}) is None
    assert maybe_calculate("x 5", lambda s, u: {"tool": "house_price", "args": {}}) is None  # bad args
    called = []
    assert maybe_calculate("What is overfitting?", lambda s, u: called.append(1)) is None and not called
