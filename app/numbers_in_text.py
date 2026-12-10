"""Which numbers did the user really write in the question?

The tool picker (an LLM) copies numbers from the question into tool arguments.
This module lets Python check that: an argument is accepted only if the same
number is written in the question, as digits ("70 m²", "10%", "40k", "10 000",
"1 in 100", "-0.5") or as words ("five", "seventy-five", "a hundred").

Digits that are not values are ignored: references ("Table 3.5.1",
"section 4.2"), exponents and units ("m^2", "m2") and names ("R2", "F1", "x1").
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# "Table 3.5.1", "section 4.2", "exercise 3.1": references, not values
_REF_RE = re.compile(r"\b(?:tables?|figures?|fig\.?|equations?|eq\.?|sections?|chapters?|definitions?|exercises?)"
                     r"\s*(?:[A-Z]\.)?\d+(?:\.\d+)*", re.I)
# "m^2", "m2", "R2", "F1", "x1": exponents, units and names, not values
_NAME_RE = re.compile(r"(?<=[A-Za-z])\s?\^\s?\d+|(?:(?<![A-Za-z])(?:[ckm]?m|ft)|(?<![A-Za-z0-9])[RFLwx])\d(?!\d|\.\d)", re.I)

_SMALL = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_BIG = {"thousand": 1_000, "million": 1_000_000}
_SUB100 = rf"(?:(?:{'|'.join(_TENS)})(?:[\s-](?:{'|'.join(list(_SMALL)[1:10])}))?|{'|'.join(sorted(_SMALL, key=len, reverse=True))})"
_WORDS_RE = re.compile(rf"\b(?:(?:an?|{_SUB100})\s+(?:hundred|thousand|million)(?:\s+(?:and\s+)?{_SUB100})?|{_SUB100})\b", re.I)

_NUMBER_RE = re.compile(
    r"(?P<grouped>\d{1,3}(?:[,   ]\d{3})+(?!\d)(?:\.\d+)?)"      # 10,000 or 10 000
    r"|(?P<plain>\d+(?:\.\d+)?(?:e[-+]?\d+)?|\.\d+)", re.I)
_SUFFIX_RE = re.compile(r"\s*(?:(?P<pct>%|percent\b|per cent\b)|(?P<k>k\b|thousand\b)|(?P<mil>million\b))", re.I)
_MINUS_RE = re.compile(r"(?:(?:^|[\s=(\[,:;])[-−–]|\b(?:minus|negative)\s+)$", re.I)
_DECREASE_RE = re.compile(r"\b(?:decreas|lower|reduc|drop|fall|less|down)", re.I)
_RATIO_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:in every|in|out of every|out of|of every|per|/)\s*(\d+(?:\.\d+)?)", re.I)
_ZERO_RE = re.compile(r"\b(?:no|none|never|nothing)\b", re.I)      # "it never flags anything" = 0 flagged
_SHARED_RE = re.compile(r"\b(?:both|each|all|same|equal|equally)\b", re.I)


def _words_to_digits(text: str) -> str:
    """'seventy-five years' -> '75 years', 'one in a hundred' -> '1 in 100'."""
    def value(m: re.Match) -> str:
        total = current = 0
        for w in re.split(r"[\s-]+", m.group(0).lower()):
            if w in ("a", "an"):
                current = 1
            elif w == "hundred":
                current *= 100
            elif w in _BIG:
                total, current = total + current * _BIG[w], 0
            elif w != "and":
                current += _SMALL.get(w, 0) + _TENS.get(w, 0)
        return str(total + current)
    return _WORDS_RE.sub(value, text)


def _prepare(question: str) -> str:
    """Remove digits that are not values; number words become digits."""
    return _words_to_digits(_NAME_RE.sub(" ", _REF_RE.sub(" ", question)))


@dataclass
class WrittenNumber:
    values: tuple[float, ...]   # readings of one written number: "10%" -> (10, 0.1)
    percent: bool = False
    used: bool = False

    def matches(self, value: float) -> bool:
        return any(math.isclose(v, value, rel_tol=1e-9, abs_tol=1e-12) for v in self.values)


def written_numbers(question: str) -> list[WrittenNumber]:
    """All numbers written in the question, each with its possible readings."""
    text = _prepare(question)
    out = []
    for m in _NUMBER_RE.finditer(text):
        raw = m.group(0)
        v = float(re.sub(r"[,   ]", "", raw))
        values = [v]
        if s := _SUFFIX_RE.match(text, m.end()):
            values.append(v / 100 if s["pct"] else v * 1_000 if s["k"] else v * 1_000_000)
        if _MINUS_RE.search(text[:m.start()]):
            values = [-x for x in values]
        elif _DECREASE_RE.search(text):
            values += [-x for x in values]      # "lower the feature by 2" may be copied as -2
        out.append(WrittenNumber(tuple(values), percent=bool(s and s["pct"])))
        if m["grouped"]:                        # "100 200" may also be two separate numbers
            out += [WrittenNumber((float(p),)) for p in re.split(r"[,   ]", raw)]
    for a, b in re.findall(r"(?<![\d.,])(\d+),(\d{1,2})(?![\d.,])", text):
        out.append(WrittenNumber((float(f"{a}.{b}"),)))       # decimal comma: "0,5"
    for a, b in _RATIO_RE.findall(text):
        if float(b):
            out.append(WrittenNumber((float(a) / float(b),)))   # "1 in 100" -> 0.01
    if _ZERO_RE.search(text):
        out += [WrittenNumber((0.0,)) for _ in range(3)]      # flagged = 0 also means TP = 0 and FP = 0
    return out


def has_numbers(question: str) -> bool:
    """True if the question contains a value (digits, or a number word other
    than "one"/"zero"), not just a table/figure/section reference."""
    text = _NAME_RE.sub(" ", _REF_RE.sub(" ", question))
    return bool(re.search(r"\d", text)) or any(
        m.group(0).lower() not in ("one", "zero") for m in _WORDS_RE.finditer(text))


class QuestionNumbers:
    """Checks tool arguments against the numbers written in one question.

    Each written number can back only one argument, so a single "70" cannot
    fill both area and age (unless the question says "both", "each", ...).
    """

    def __init__(self, question: str):
        self.numbers = written_numbers(question)
        self.shared = bool(_SHARED_RE.search(question))

    def take(self, values: list[float], count: bool = False) -> bool:
        """True (and mark as used) if every value is written in the question.
        With count=True a percentage does not match: "1%" is not 1 example."""
        picked: list[WrittenNumber] = []
        for value in values:
            found = next((n for n in self.numbers
                          if n.matches(value) and not (count and n.percent)
                          and (self.shared or not (n.used or any(n is p for p in picked)))), None)
            if found is None:
                return False
            picked.append(found)
        for n in picked:
            n.used = True
        return True
