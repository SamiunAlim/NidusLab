"""Step 5b - Question -> answer, using only retrieved chunks.

Flow:
  1. hybrid retrieval (top 6 chunks)
  2. cheap gate: if even the best chunk is far from the question
     (dense cosine < GATE_THRESHOLD), answer "I don't know" without an LLM call
  3. calculator (app/calculator.py): if the question has numbers and needs a
     book formula, compute it in Python and pass a CALCULATION RESULT block
  4. LLM call with the numbered chunks; it must return JSON
     {"status": "answered" | "not_in_book" | "false_premise",
      "answer": "...", "used_chunk_ids": ["c12", ...]}
  5. sources are built from OUR chunk metadata for used_chunk_ids, never from
     text the model writes, so section / page / label are always correct.

Gate threshold (measured with scripts/check_retrieval.py on eval/questions.json):
not-in-book questions scored 0.44-0.66, real questions 0.711-0.87. The gate is
set conservatively at 0.60 so that differently worded real questions are not
blocked; the 0.60-0.71 zone is left to the LLM, which is the main judge.
"""

from __future__ import annotations

import os
import re
from typing import Callable

from app.calculator import maybe_calculate
from app.chunking import Chunk
from app.llm import LLMBadOutput, LLMError, chat_json
from app.retriever import Hit

GATE_THRESHOLD = float(os.getenv("IDK_THRESHOLD", "0.60"))
IDK_ANSWER = "I don't know — the book does not cover this."
STATUSES = {"answered", "not_in_book", "false_premise"}

SYSTEM_PROMPT = """You answer questions about one book, "Machine Learning Essentials".
You may use ONLY the numbered context chunks given by the user. They are excerpts from the book.

Rules:
1. Answer only with facts stated in the context. Never use outside or general knowledge, even if you know the answer.
2. If the context does not contain the answer, return status "not_in_book" (empty used_chunk_ids). A topic that is only mentioned by name, without the asked detail, is not_in_book.
3. If the question assumes or asks you to confirm something that the context contradicts (a false premise, including a yes/no question whose answer is "no" because the book says the opposite), return status "false_premise": say clearly that it is not so, state what the book actually says, and if the book names the method or case for which it IS true, name it.
4. Tables are given as Markdown plus one sentence per row: read the right row and column. Figures are given as a description of what is drawn: reason from it step by step. For a decision tree, write the path in the answer: each test, the example's value, which branch it takes, then the final leaf (e.g. "feature A = 7 > 5 -> right branch; feature B = no -> leaf X").
5. Comparison tables: if the question asks whether one item has a property and the context contains a comparison table, answer yes/no AND name the item(s) in the same row that do have it, citing the table.
Example (made-up names): table row 'Supports streaming | Method P: no | Method Q: no | Method R: yes'. Question: 'Does Method Q support streaming?' Good answer: 'No. According to the table, only Method R supports streaming; Method P and Method Q do not.'
6. If a CALCULATION RESULT block is given, it was computed exactly in Python with the book's formula. State its final result in 1-2 sentences, quoting the numbers exactly; do not recompute or change them, and do not repeat the working (it is shown to the user automatically). The formula's source is added automatically, so in used_chunk_ids list only chunks that state this same formula, model or worked example; an empty list is fine.
7. Be concise: 1-5 sentences, or a short list. Never give a bare one-word answer: always add the evidence from the book (the tree path, the table row and value, or the stated fact). If the question compares options, say what the book says about each. Mention the table or figure number when you use one.
8. used_chunk_ids: the ids of ONLY the chunks you actually used (e.g. ["c12"]). Never write chunk ids in the answer text itself.

Return only a JSON object: {"status": "answered" | "not_in_book" | "false_premise", "answer": "...", "used_chunk_ids": ["..."]}"""


def format_context(hits: list[Hit]) -> str:
    """Numbered context block with the metadata of every chunk."""
    parts = []
    for h in hits:
        c = h.chunk
        meta = f"id={c.id} | section={c.section} | page={c.page} | type={c.type}"
        if c.label:
            meta += f" | label={c.label}"
        parts.append(f"[{meta}]\n{c.text}")
    return "\n\n---\n\n".join(parts)


def build_user_prompt(question: str, hits: list[Hit], calculation: str | None = None) -> str:
    prompt = f"CONTEXT CHUNKS:\n\n{format_context(hits)}\n\n"
    if calculation:
        prompt += f"CALCULATION RESULT (trusted, computed in Python):\n{calculation}\n\n"
    return prompt + f"QUESTION: {question}"


def source_of(c: Chunk) -> dict:
    """Contract-shaped source from chunk metadata."""
    return {"section": c.section, "page": c.page, "type": c.type, "label": c.label}


def dedupe_sources(sources: list[dict]) -> list[dict]:
    """Remove repeated sources, keep the order."""
    out, seen = [], set()
    for src in sources:
        key = (src["section"], src["page"], src["type"], src["label"])
        if key not in seen:
            seen.add(key)
            out.append(src)
    return out


def clean_answer(text: str) -> str:
    """Remove internal chunk ids the model sometimes writes ("see c61", "in c64").

    The prompt forbids them, but the model does not always obey; ids mean
    nothing to the user (sources are returned separately).
    """
    text = re.sub(r"\s*\((?:see\s+)?(?:chunks?\s+)?c\d+(?:\s*(?:,|and|&)\s*c\d+)*\)", "", text)
    text = re.sub(r"\s+(?:in|from)\s+(?:chunks?\s+)?c\d+\b", "", text)
    text = re.sub(r"\b(?:chunks?\s+)?c\d+\b(?:\s*(?:,|and|&)\s*)?", "", text)
    text = re.sub(r"\(\s*(?:see\s*)?\)", "", text)          # empty "(see )"
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+([).,;:])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _check_reply(data: dict, allowed_ids: set[str], ids_required: bool = True) -> str | None:
    """Return a problem description, or None if the reply is usable."""
    if data.get("status") not in STATUSES:
        return f"status must be one of {sorted(STATUSES)}"
    if not isinstance(data.get("answer"), str) or not data["answer"].strip():
        if data["status"] != "not_in_book":
            return "answer must be a non-empty string"
    ids = data.get("used_chunk_ids", [])
    if not isinstance(ids, list):
        return "used_chunk_ids must be a list"
    unknown = [i for i in ids if i not in allowed_ids]
    if unknown:
        return f"used_chunk_ids {unknown} are not in the context; use only ids shown in the context"
    if ids_required and data["status"] != "not_in_book" and not ids:
        return "used_chunk_ids must name the chunks you used"
    return None


def ask_llm(question: str, hits: list[Hit], calculation: str | None = None,
            llm: Callable[[str, str], dict] = chat_json) -> dict:
    """Call the LLM; on bad JSON or a bad reply, retry once with the problem stated."""
    allowed = {h.chunk.id for h in hits}
    user = build_user_prompt(question, hits, calculation)
    problem = None
    data: dict | None = None
    for _ in range(2):
        prompt = user if problem is None else f"{user}\n\nYour previous reply was invalid: {problem}. Reply again."
        try:
            data = llm(SYSTEM_PROMPT, prompt)
        except LLMBadOutput as exc:
            data, problem = None, str(exc)
            continue
        problem = _check_reply(data, allowed, ids_required=calculation is None)
        if problem is None:
            return data
    if data is None:
        raise LLMError("the model did not return valid JSON (after one retry)")
    # Second reply still imperfect but JSON: keep what is safe.
    status = data.get("status") if data.get("status") in STATUSES else "answered"
    ids = [i for i in data.get("used_chunk_ids", []) or [] if i in allowed] if isinstance(
        data.get("used_chunk_ids"), list) else []
    if status != "not_in_book" and not ids and calculation is None:
        ids = [hits[0].chunk.id]  # fall back to the best retrieved chunk
    return {"status": status, "answer": str(data.get("answer") or ""), "used_chunk_ids": ids}


def answer_question(question: str, retriever, llm: Callable[[str, str], dict] = chat_json) -> dict:
    """Full pipeline for one question.

    Returns {answer, sources, status, best_dense, used_chunk_ids, gated, calculation}.
    Raises LLMError (LLMRateLimited when rate-limited) if the language model fails.
    """
    result = retriever.search(question)
    base = {"best_dense": round(result.best_dense, 3), "calculation": None}
    if result.best_dense < GATE_THRESHOLD:
        return {**base, "status": "not_in_book", "answer": IDK_ANSWER, "sources": [],
                "used_chunk_ids": [], "gated": True}

    calc = maybe_calculate(question, llm)
    reply = ask_llm(question, result.hits, calc.block() if calc else None, llm)
    if reply["status"] == "not_in_book":
        return {**base, "status": "not_in_book", "answer": IDK_ANSWER, "sources": [],
                "used_chunk_ids": [], "gated": False}

    by_id = {h.chunk.id: h.chunk for h in result.hits}
    used = [by_id[i] for i in reply["used_chunk_ids"]]
    answer = clean_answer(reply["answer"])
    extra = []
    if calc:
        # The working shown to the user is always the one Python computed.
        answer += f"\n\nWorking (computed in Python with the book's formula):\n{calc.working}"
        extra = calc.sources
        # The LLM tends to add loosely related chunks here ("gradient boosting"
        # for a gradient-descent step); keep only chunks on the formula's page.
        formula_pages = {s["page"] for s in calc.sources}
        used = [c for c in used if c.page in formula_pages]
        base["calculation"] = {"tool": calc.tool, "args": calc.args, "result": calc.result}
    sources = dedupe_sources(extra + [source_of(c) for c in used])
    return {**base, "status": reply["status"], "answer": answer, "sources": sources,
            "used_chunk_ids": reply["used_chunk_ids"], "gated": False}
