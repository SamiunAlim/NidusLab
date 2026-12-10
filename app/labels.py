"""Check the table/figure numbers the LLM writes in its answer text.

Sources come from our own metadata and cannot be wrong, but the answer TEXT is
written by the model, which once turned "section 3.2" into "Table 3.2" (no such
table). Every "Table X.Y.Z" / "Figure X.Y.Z" in an answer must therefore be a
label of the chunks the answer is based on. app/qa.py first asks the model
again; if the label is still wrong it is removed here.
"""

from __future__ import annotations

import re

_NUM = r"(?:[A-Z]\.)?\d+(?:\.\d+)*"
# "Table 3.5.1", "Fig. 7.1.1", "Tables 3.5.1 and 6.2.1"
MENTION_RE = re.compile(
    rf"\b(?P<kind>tables?|figures?|figs?\.?)\s+(?P<nums>{_NUM}(?:(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or|&)\s+){_NUM})*)", re.I)


def _kind(word: str) -> str:
    return "Table" if word.lower().startswith("tab") else "Figure"


def _labels(m: re.Match) -> list[str]:
    nums = re.findall(_NUM, m["nums"], re.I)
    if not m["kind"].lower().rstrip(".").endswith("s"):
        nums = nums[:1]          # singular: "Table 3.5.1, 2 of them" names one table only
    return [f"{_kind(m['kind'])} {n.upper()}" for n in nums]


def labels_in(text: str) -> list[str]:
    """'see Fig. 7.1.1 and Tables 3.5.1, 6.2.1' -> ['Figure 7.1.1', 'Table 3.5.1', 'Table 6.2.1']."""
    out: list[str] = []
    for m in MENTION_RE.finditer(text):
        out += [x for x in _labels(m) if x not in out]
    return out


def unknown_labels(answer: str, allowed: set[str]) -> list[str]:
    """Labels named in the answer that are not allowed."""
    return [x for x in labels_in(answer) if x not in allowed]


def remove_unknown_labels(answer: str, allowed: set[str]) -> str:
    """Take invented labels out of the text and keep the sentence readable.

    "the model from Table 3.2 gives ..."   -> "the model gives ..."
    "According to Table 3.2, the price .." -> "The price .."
    "Table 3.2 shows that ..."             -> "The book shows that ..."
    """
    if not unknown_labels(answer, allowed):
        return answer
    bad = "\x00"                         # placeholder for an invented label

    def mark(m: re.Match) -> str:
        labels = _labels(m)
        good = [x for x in labels if x in allowed]
        if len(good) == len(labels):
            return m.group(0)
        plural = m["kind"].lower().rstrip(".").endswith("s")
        rest = "" if plural else m["nums"][len(re.match(_NUM, m["nums"], re.I).group(0)):]
        return (" and ".join(good) if good else bad) + rest

    text = MENTION_RE.sub(mark, answer)
    label = r"(?:Table|Figure)\s"
    text = re.sub(rf"{bad}\s*(?:,|and|or|&)\s*(?={label})", "", text)                 # "BAD and Table X" -> "Table X"
    text = re.sub(rf"({label}{_NUM})\s*(?:,|and|or|&)\s*{bad}", r"\1", text)         # "Table X and BAD" -> "Table X"
    other = r"(?:the\s+)?(?:section|chapter|definition|worked example|equation|eq\.|page|p\.)"
    text = re.sub(rf"{bad}\s*(?:,|/|and|or|&)\s*(?={other}\s)", "", text, flags=re.I)   # "BAD and section 3.2" -> "section 3.2"
    text = re.sub(rf"\s*[(\[](?:see|from|in|cf\.?)?\s*(?:the\s+)?{bad}\s*[)\]]", "", text)     # "(see BAD)"
    phrase = (rf"(?:,?\s*\b(?:as\s+)?(?:(?:shown|given|listed|stated|described|seen|found|reported)\s+)?"
              rf"(?:according to|based on|from|in|by|using|per|see|of)\s+(?:the\s+)?{bad})")
    text = re.sub(rf"(^|[.!?:]\s+|\n){phrase.replace(',?', '', 1)},?\s*(\w)",                         # sentence start
                  lambda m: m.group(1) + m.group(2).upper(), text, flags=re.I)
    text = re.sub(phrase, "", text, flags=re.I)
    text = re.sub(rf"(^|[.!?]\s+)(?:the\s+)?{bad}", r"\1The book", text, flags=re.I)
    text = re.sub(rf"(?:the\s+)?{bad}", "the book", text, flags=re.I)
    text = re.sub(r"\s+([).,;:])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()
