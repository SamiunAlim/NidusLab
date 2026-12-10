"""Step 6 - Calculations with the book's own formulas, computed in Python.

The LLM is never trusted with arithmetic. When a question contains numbers,
one LLM call only *chooses a tool and copies the numbers* from the question
into JSON ({"tool": "house_price", "args": {...}}). The arguments are
validated here, the result and a step-by-step working are computed in Python,
and the answer prompt receives them as a trusted CALCULATION RESULT block.

Arguments may only come from the question: every number is looked up in the
question text (app/numbers_in_text.py) and dropped if it is not written there.
If a required value is then missing, nothing is computed; the user is told
which value is missing (MissingInput), without another LLM call.

Each tool cites where its formula comes from (section, PDF page).
Two formulas are not printed in the book and use the standard definition:
softmax (p.22 describes it and gives a worked example, reproduced exactly by
softmax([2.0, 1.0, 0.1])) and F1 (Table 5.3.2 says "harmonic mean of
precision and recall", i.e. 2PR / (P + R)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from app.llm import LLMBadOutput, LLMNoAnswer, chat_json
from app.numbers_in_text import QuestionNumbers, has_numbers


class CalcError(ValueError):
    """Arguments are missing or invalid for the chosen tool."""


class MissingArgs(CalcError):
    """Required arguments that the question does not give (names as in Tool.ask)."""

    def __init__(self, names: list[str], given: dict | None = None):
        super().__init__("missing argument(s): " + ", ".join(names))
        self.names = names
        self.given = given or {}     # what the question did give


def fmt(x: float, digits: int = 4) -> str:
    """Round for display: 179.5 -> '179.5', 0.678571 -> '0.6786', 2.0 -> '2'."""
    s = f"{x:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# ----------------------------------------------------------------- formulas

def house_price(area_m2: float, age_years: float) -> tuple[float, str]:
    """Worked example p.16: price (thousand $) = 40 + 2.1 * area - 1.5 * age."""
    if area_m2 <= 0 or age_years < 0:
        raise CalcError("area must be > 0 and age >= 0")
    a, b = 2.1 * area_m2, 1.5 * age_years
    price = 40 + a - b
    work = (f"price = 40 + 2.1 × area − 1.5 × age (thousand dollars)\n"
            f"= 40 + 2.1 × {fmt(area_m2)} − 1.5 × {fmt(age_years)}\n"
            f"= 40 + {fmt(a)} − {fmt(b)}\n"
            f"= {fmt(price)} thousand dollars ≈ ${price * 1000:,.0f}")
    return price, work


def bayes_posterior(prior: float, sensitivity: float = 0.95,
                    false_positive_rate: float = 0.05) -> tuple[float, str]:
    """Eq. 2.2.1 applied as in the medical test example (p.11), per 10 000 people."""
    n = 10_000
    ill = prior * n
    healthy = n - ill
    tp = sensitivity * ill
    fp = false_positive_rate * healthy
    post = tp / (tp + fp) if tp + fp else 0.0
    work = (f"P(ill | positive) = P(positive | ill) × P(ill) / P(positive)   (eq. 2.2.1)\n"
            f"Out of {n:,} people: {fmt(ill)} are ill (prior {pct(prior)}), {fmt(healthy)} are healthy.\n"
            f"True positives = {fmt(sensitivity)} × {fmt(ill)} = {fmt(tp)}\n"
            f"False positives = {fmt(false_positive_rate)} × {fmt(healthy)} = {fmt(fp)}\n"
            f"P(ill | positive) = {fmt(tp)} / ({fmt(tp)} + {fmt(fp)}) = {fmt(post)} ≈ {pct(post)}")
    return post, work


def sigmoid(z: float) -> tuple[float, str]:
    """Eq. 4.1.1: sigmoid(z) = 1 / (1 + e^(-z))."""
    s = 1 / (1 + math.exp(-z))
    work = (f"sigmoid(z) = 1 / (1 + e^(−z))   (eq. 4.1.1)\n"
            f"= 1 / (1 + e^(−{fmt(z)})) = 1 / (1 + {fmt(math.exp(-z))}) = {fmt(s)}")
    return s, work


def odds_multiplier(weight: float, units: float = 1) -> tuple[float, str]:
    """p.21: raising a feature by one unit adds its weight to the log-odds,
    so the odds are multiplied by e^weight."""
    m = math.exp(weight * units)
    work = (f"Raising the feature by {fmt(units)} unit(s) adds {fmt(units)} × {fmt(weight)} to the log-odds,\n"
            f"so the odds are multiplied by e^({fmt(weight * units)}) = {fmt(m, 3)}")
    return m, work


def softmax(scores: list[float]) -> tuple[list[float], str]:
    """p.22: softmax turns class scores into probabilities: e^s_i / sum_j e^s_j."""
    if len(scores) < 2:
        raise CalcError("softmax needs at least two scores")
    exps = [math.exp(s) for s in scores]
    total = sum(exps)
    probs = [e / total for e in exps]
    work = ("softmax(s_i) = e^(s_i) / Σ_j e^(s_j)\n"
            + "e^scores = " + ", ".join(f"e^{fmt(s)} = {fmt(e)}" for s, e in zip(scores, exps))
            + f"\nsum = {fmt(total)}\n"
            + "probabilities = " + ", ".join(f"{fmt(e)} / {fmt(total)} = {fmt(p, 3)} ({pct(p)})"
                                             for e, p in zip(exps, probs)))
    return probs, work


def classification_metrics(tp: float, fp: float | None = None, fn: float | None = None,
                           tn: float | None = None, predicted_positive: float | None = None,
                           actual_positive: float | None = None, total: float | None = None
                           ) -> tuple[dict, str]:
    """Table 5.3.2 (p.26): accuracy, precision, recall, specificity, F1.

    fp / fn / tn can be given directly or derived in Python from the number of
    flagged examples (predicted_positive), true positives in the data
    (actual_positive) and the total number of examples.
    """
    lines = []
    if fp is None and predicted_positive is not None:
        fp = predicted_positive - tp
        lines.append(f"FP = flagged − TP = {fmt(predicted_positive)} − {fmt(tp)} = {fmt(fp)}")
    if fn is None and actual_positive is not None:
        fn = actual_positive - tp
        lines.append(f"FN = actual positives − TP = {fmt(actual_positive)} − {fmt(tp)} = {fmt(fn)}")
    if tn is None and total is not None and fp is not None and fn is not None:
        tn = total - tp - fp - fn
        lines.append(f"TN = total − TP − FP − FN = {fmt(total)} − {fmt(tp)} − {fmt(fp)} − {fmt(fn)} = {fmt(tn)}")
    if fp is None and fn is None:
        raise MissingArgs(["fp|fn"])
    if any(v is not None and v < 0 for v in (tp, fp, fn, tn)):
        raise CalcError("counts cannot be negative")

    out: dict[str, float] = {}
    if fp is not None and tp + fp > 0:
        out["precision"] = tp / (tp + fp)
        lines.append(f"Precision = TP / (TP + FP) = {fmt(tp)} / ({fmt(tp)} + {fmt(fp)}) = {fmt(out['precision'])} ≈ {pct(out['precision'])}")
    if fn is not None and tp + fn > 0:
        out["recall"] = tp / (tp + fn)
        lines.append(f"Recall = TP / (TP + FN) = {fmt(tp)} / ({fmt(tp)} + {fmt(fn)}) = {fmt(out['recall'])} ≈ {pct(out['recall'])}")
    if tn is not None and fp is not None and tn + fp > 0:
        out["specificity"] = tn / (tn + fp)
        lines.append(f"Specificity = TN / (TN + FP) = {fmt(tn)} / ({fmt(tn)} + {fmt(fp)}) = {pct(out['specificity'])}")
    if tn is not None and fp is not None and fn is not None:
        out["accuracy"] = (tp + tn) / (tp + tn + fp + fn)
        lines.append(f"Accuracy = (TP + TN) / all = ({fmt(tp)} + {fmt(tn)}) / {fmt(tp + tn + fp + fn)} = {pct(out['accuracy'])}")
    if "precision" in out and "recall" in out and out["precision"] + out["recall"] > 0:
        p, r = out["precision"], out["recall"]
        out["f1"] = 2 * p * r / (p + r)
        lines.append(f"F1 = 2 × P × R / (P + R) = 2 × {fmt(p)} × {fmt(r)} / ({fmt(p)} + {fmt(r)}) = {fmt(out['f1'])} ≈ {pct(out['f1'])}")
    return out, "\n".join(lines)


def gradient_descent_step(weight: float, learning_rate: float, gradient: float) -> tuple[float, str]:
    """Eq. 2.3.1: new weight = old weight - learning rate * gradient."""
    step = learning_rate * gradient
    new = weight - step
    work = (f"new weight = old weight − learning rate × gradient   (eq. 2.3.1)\n"
            f"= {fmt(weight)} − {fmt(learning_rate)} × {fmt(gradient)} = {fmt(weight)} − {fmt(step)} = {fmt(new)}")
    return new, work


def linear_prediction(intercept: float, weights: list[float], values: list[float]) -> tuple[float, str]:
    """Eq. 3.1.1: prediction = intercept + sum of weight * feature."""
    if len(weights) != len(values) or not weights:
        raise CalcError("weights and values must be non-empty lists of the same length")
    terms = [w * v for w, v in zip(weights, values)]
    y = intercept + sum(terms)
    work = ("predicted value = intercept + Σ weight × feature   (eq. 3.1.1)\n"
            f"= {fmt(intercept)} + " + " + ".join(f"{fmt(w)} × {fmt(v)}" for w, v in zip(weights, values))
            + f"\n= {fmt(intercept)} + " + " + ".join(fmt(t) for t in terms) + f" = {fmt(y)}")
    return y, work


# ----------------------------------------------------------------- registry

def _src(section: str, page: int) -> dict:
    return {"section": section, "page": page, "type": "formula", "label": ""}


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, str]          # name -> "number" | "probability" | "count" | "numbers", "?" = optional
    func: Callable
    sources: list[dict] = field(default_factory=list)
    title: str = ""                 # "the book's <title>", used when a value is missing
    # name -> (short name, unit, optional longer name), used when a value is missing
    ask: dict[str, tuple] = field(default_factory=dict)
    book_defaults: dict[str, str] = field(default_factory=dict)   # optional value taken from the book if not given

    @property
    def required(self) -> list[str]:
        return [p for p, spec in self.params.items() if not spec.endswith("?")]


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("house_price",
         "Book's fitted house-price model (worked example): price in thousand dollars from area in m² and age in years.",
         {"area_m2": "number", "age_years": "number"}, house_price,
         [_src("3.2 Fitting by Least Squares", 16)],
         "house-price model",
         {"area_m2": ("the area", " m²", "the area in m²"), "age_years": ("the age", " years", "the age in years")}),
    Tool("bayes_posterior",
         "Bayes' theorem / medical test example: fraction of positive test results that are true cases. "
         "prior = how common the condition is. The book's example test has sensitivity 0.95 and false positive rate 0.05; "
         "omit them to use those values.",
         {"prior": "probability", "sensitivity": "probability?", "false_positive_rate": "probability?"},
         bayes_posterior, [_src("2.2 Probability and Uncertainty", 11)],
         "medical test example (Bayes' theorem)",
         {"prior": ("how common the condition is", "", "how common the condition is (e.g. 10%)"),
          "sensitivity": ("the sensitivity", ""), "false_positive_rate": ("the false positive rate", "")},
         {"sensitivity": "sensitivity 0.95", "false_positive_rate": "false positive rate 0.05"}),
    Tool("sigmoid", "Sigmoid (logistic) function of a score z.",
         {"z": "number"}, sigmoid, [_src("4.1 Logistic Regression", 20)],
         "sigmoid formula", {"z": ("the score z", "")}),
    Tool("odds_multiplier",
         "Logistic regression: factor by which the odds are multiplied when a feature with this weight rises by `units` (default 1).",
         {"weight": "number", "units": "number?"}, odds_multiplier, [_src("4.2 Training a Classifier", 21)],
         "odds rule for logistic regression",
         {"weight": ("the feature's weight", ""), "units": ("the change in the feature", "")}),
    Tool("softmax", "Softmax: convert a list of class scores into probabilities.",
         {"scores": "numbers"}, softmax, [_src("4.3 More Than Two Classes", 22)],
         "softmax", {"scores": ("the class scores", "")}),
    Tool("classification_metrics",
         "Precision, recall, F1, accuracy, specificity from counts. Copy numbers from the question: tp = true positives "
         "(e.g. correctly flagged); fp, fn, tn if given; predicted_positive = number flagged/predicted positive; "
         "actual_positive = number of real positives in the data; total = all examples.",
         {"tp": "count", "fp": "count?", "fn": "count?", "tn": "count?",
          "predicted_positive": "count?", "actual_positive": "count?", "total": "count?"},
         classification_metrics,
         [_src("5.3 Measuring Classification Performance", 26),
          {"section": "5.3 Measuring Classification Performance", "page": 26, "type": "table", "label": "Table 5.3.2"}],
         "classification measures",
         {"tp": ("the true positives", "", "the true positives (positives found correctly)"),
          "fp|fn": ("the false positives or false negatives", "",
                    "the false positives or false negatives (or how many were flagged or are really positive)"),
          "fp": ("the false positives", ""), "fn": ("the false negatives", ""), "tn": ("the true negatives", ""),
          "predicted_positive": ("the number flagged as positive", ""),
          "actual_positive": ("the number of real positives", ""), "total": ("the total number of examples", "")}),
    Tool("gradient_descent_step", "One gradient descent update of a weight.",
         {"weight": "number", "learning_rate": "number", "gradient": "number"},
         gradient_descent_step, [_src("2.3 Optimisation", 13)],
         "gradient descent rule",
         {"weight": ("the current weight", ""), "learning_rate": ("the learning rate", ""),
          "gradient": ("the gradient", "")}),
    Tool("linear_prediction", "Linear model prediction: intercept plus weights times feature values (same order).",
         {"intercept": "number", "weights": "numbers", "values": "numbers"},
         linear_prediction, [_src("3.1 The Linear Model", 15)],
         "linear model",
         {"intercept": ("the intercept", ""), "weights": ("the weights", ""), "values": ("the feature values", "")}),
]}


def _number(name: str, value, kind: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        try:
            value = float(str(value).replace(",", "").rstrip("%"))
        except ValueError:
            raise CalcError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise CalcError(f"{name} must be finite")
    if kind == "probability":
        if 1 < value <= 100:   # "10" meaning 10%
            value /= 100
        if not 0 <= value <= 1:
            raise CalcError(f"{name} must be a probability between 0 and 1")
    if kind == "count" and value < 0:
        raise CalcError(f"{name} must be >= 0")
    return value


def validate_args(tool: Tool, args: dict, question: str | None = None) -> dict:
    """Check and convert the arguments the LLM extracted.

    With `question`, every number must be written in the question; a value the
    LLM guessed, calculated or took from elsewhere counts as not given.
    Raises MissingArgs if a required value is not given, CalcError if invalid.
    """
    if not isinstance(args, dict):
        raise CalcError("args must be an object")
    written = QuestionNumbers(question) if question is not None else None
    clean, missing = {}, []
    for name, spec in tool.params.items():
        kind = spec.rstrip("?")
        value = args.get(name)
        if value is not None and written is not None:
            items = value if isinstance(value, list) else [value]
            if not written.take([_number(name, v, "number") for v in items], count=kind == "count"):
                value = None
        if value is None or value == []:
            if not spec.endswith("?"):
                missing.append(name)
        elif kind == "numbers":
            if not isinstance(value, list):
                raise CalcError(f"{name} must be a list of numbers")
            clean[name] = [_number(name, v, "number") for v in value]
        else:
            clean[name] = _number(name, value, kind)
    if missing:
        raise MissingArgs(missing, clean)
    return clean


@dataclass
class Calculation:
    tool: str
    args: dict
    result: object
    working: str
    sources: list[dict]

    def result_text(self) -> str:
        if isinstance(self.result, dict):
            return ", ".join(f"{k} = {fmt(v)} ({pct(v)})" for k, v in self.result.items())
        if isinstance(self.result, list):
            return ", ".join(fmt(v, 3) for v in self.result)
        return fmt(self.result)

    def block(self) -> str:
        """Text given to the answer LLM as the trusted CALCULATION RESULT."""
        src = "; ".join(f"{s['section']}, page {s['page']}" for s in self.sources)
        return (f"Tool: {self.tool} (book source: {src})\nInputs: {self.args}\n"
                f"Working:\n{self.working}\nResult: {self.result_text()}")


@dataclass
class MissingInput:
    """The question needs a book formula but does not give every value."""
    tool: str
    given: dict
    missing: list[str]
    message: str
    sources: list[dict]


def _join(items: list[str], word: str = "and") -> str:
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {word} {items[-1]}"


def missing_input(tool: Tool, given: dict, missing: list[str]) -> MissingInput:
    """Say what the formula needs, what the question gave and what is missing."""
    def short(name: str) -> str:
        return tool.ask[name][0]

    def show(name: str) -> str:
        v, unit = given[name], tool.ask[name][1]
        return f"{short(name)} ({', '.join(map(fmt, v)) if isinstance(v, list) else fmt(v)}{unit})"

    needed = [tool.ask[n][-1] if len(tool.ask[n]) == 3 else short(n)
              for n in tool.required + [m for m in missing if m not in tool.params]]
    src = tool.sources[0]
    message = (f"To use the book's {tool.title} (section {src['section'].split()[0]}, p.{src['page']}) I need "
               f"{'both ' if len(needed) == 2 else ''}{_join(needed)}. "
               f"You gave {_join([show(n) for n in given])} but not {_join([short(n) for n in missing], 'or')}.")
    return MissingInput(tool.name, given, missing, message, tool.sources[:1])


def run_tool(name: str, args: dict, question: str | None = None) -> Calculation:
    """Validate and compute. Raises CalcError for unknown tools or bad args."""
    tool = TOOLS.get(name)
    if tool is None:
        raise CalcError(f"unknown tool {name}")
    clean = validate_args(tool, args, question)
    try:
        result, working = tool.func(**clean)
    except MissingArgs as exc:
        exc.given = clean
        raise
    if assumed := [text for p, text in tool.book_defaults.items() if p not in clean]:
        working += f"\nNot given in the question, so the book's value is used: {_join(assumed)}."
    return Calculation(name, clean, result, working, tool.sources)


# ----------------------------------------------------------- tool selection

PICKER_PROMPT = """You choose a calculator tool for a question about a machine learning textbook.
You do NOT calculate anything. You only pick a tool and copy the numbers from the question into its arguments.

Tools (name: description; arguments, '?' = optional):
{tools}

Rules:
- Pick a tool if the question asks for the number that the tool computes. The question may be short or incomplete: if it clearly asks for that number but leaves out a value, still pick the tool and set the missing argument to null.
- Copy numbers exactly as written in the question; write percentages as fractions (10% -> 0.1). Do not do any arithmetic.
- Never guess, assume or convert a value, and never use one number for two arguments. A value that is not written in the question is null.
- If no tool fits (e.g. a question about a decision tree, a figure or a table lookup, or a question that asks for an explanation, a definition or the effect of a change), return {{"tool": null}}.

Return only JSON: {{"tool": "<name>" or null, "args": {{...}}}}"""


def picker_prompt() -> str:
    lines = [f"- {t.name}: {t.description} Arguments: "
             + ", ".join(f"{p} ({k})" for p, k in t.params.items()) for t in TOOLS.values()]
    return PICKER_PROMPT.format(tools="\n".join(lines))


def maybe_calculate(question: str, llm: Callable[[str, str], dict] = chat_json
                    ) -> Calculation | MissingInput | None:
    """If the question needs a book formula, compute it in Python.

    Returns a MissingInput if the question gives some but not all values, and
    None if no formula is needed. Rate-limit and provider errors propagate (the
    API answers 503 / 502); an unusable or empty reply in this optional step
    just means "no calculation", and the normal answer flow continues.
    """
    if not has_numbers(question):
        return None
    try:
        choice = llm(picker_prompt(), f"QUESTION from a reader of the machine learning textbook: {question}")
    except (LLMBadOutput, LLMNoAnswer):
        return None
    name = choice.get("tool") if isinstance(choice, dict) else None
    if not name:
        return None
    try:
        return run_tool(name, choice.get("args") or {}, question)
    except MissingArgs as exc:
        # Nothing usable given: not really a calculation question, let the LLM answer from the book.
        return missing_input(TOOLS[name], exc.given, exc.names) if exc.given else None
    except (CalcError, TypeError, OverflowError, ZeroDivisionError):
        return None
