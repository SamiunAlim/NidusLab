"""Evaluate the real pipeline (retrieval + LLM + calculator) on eval/questions.json.

Run:  python -m scripts.evaluate                 (main set, 29 questions)
      python -m scripts.evaluate --with-heldout  (+ eval/heldout_questions.json)
      python -m scripts.evaluate 6 7 12 18       (only these ids -> *_partial)

A per-minute rate limit is waited out (the same question is asked again), so
a run is complete; if the provider's DAILY limit is reached the run stops and
is saved as *_aborted (runs are never mixed).

Each answer is checked automatically on three things:
  status   - expected answered / not_in_book / false_premise
  keywords - every keyword group must appear in the answer (any alternative)
  sources  - at least one returned source matches an expected page (+ label);
             for "not in the book" the sources must be empty
A question passes only if all three checks pass. Results are printed and
saved to a NEW numbered file for every run, eval/results_runN.json and .md
(a run on selected ids: results_runN_partial.*). Old runs are never
overwritten. Failures are then reviewed
by hand (see TEST_REPORT.md): an automatic keyword check can be too strict
or too lenient.

Free-tier rate limits (Groq: 8000 tokens/minute, ~1500 per question) are
respected by pausing between questions that call the LLM.
"""

import json
import re
import sys
import time
import unicodedata
from datetime import datetime

from app import llm
from app.config import ROOT
from app.ingest import load_or_build
from app.qa import answer_question

PAUSE = 25               # seconds between LLM questions: stays under ~5 requests/minute (a question can use 2 calls)
RATE_LIMIT_WAIT = 60     # if still rate-limited, wait this long and ask the same question again
RATE_LIMIT_RETRIES = 3
CATEGORIES = ["text", "table", "figure", "calculation", "not_in_book"]
CATEGORY_TITLES = {"text": "Text", "table": "Tables", "figure": "Figures",
                   "calculation": "Calculations", "not_in_book": "Not in the book / false premise",
                   "heldout": "Held-out yes/no (not in the main set)"}


def normalise(text: str) -> str:
    """Lowercase, strip accents (naïve -> naive), unify dashes and spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    for dash in "‐‑‒–—−":
        text = text.replace(dash, "-")
    return " ".join(text.replace(" ", " ").replace(" ", " ").lower().split())


def check_keywords(answer: str, groups: list[list[str]]) -> list[str]:
    """Return the keyword groups that are missing from the answer."""
    a = normalise(answer)
    return [" | ".join(g) for g in groups if not any(normalise(k) in a for k in g)]


def check_sources(sources: list[dict], expected: list[dict]) -> bool:
    if not expected:
        return sources == []
    return any(s["page"] == e["page"] and (not e.get("label") or s["label"] == e["label"])
               for s in sources for e in expected)


class DailyLimitReached(Exception):
    """The provider's daily quota is used up: the run must stop, not continue."""


def ask_with_patience(question: str, retriever) -> tuple[dict, float, int]:
    """Answer one question. A per-minute rate limit is waited out (60 s, up to
    RATE_LIMIT_RETRIES times) so that a run is complete; a daily limit stops the run.
    Returns (output, seconds of answering without the waits, number of waits)."""
    for waits in range(RATE_LIMIT_RETRIES + 1):
        started = time.perf_counter()
        try:
            return answer_question(question, retriever), time.perf_counter() - started, waits
        except llm.LLMRateLimited as exc:
            if exc.is_daily_limit:
                raise DailyLimitReached(exc.detail)
            if waits == RATE_LIMIT_RETRIES:
                raise
            print(f"    rate-limited (per minute), waiting {RATE_LIMIT_WAIT} s: {exc.detail[:120]}")
            time.sleep(RATE_LIMIT_WAIT)


def evaluate_one(q: dict, retriever) -> dict:
    before = dict(llm.USAGE)
    waits = 0
    try:
        out, seconds, waits = ask_with_patience(q["question"], retriever)
        error = None
    except DailyLimitReached:
        raise
    except llm.LLMError as exc:
        out, error = {"status": "error", "answer": "", "sources": [], "best_dense": None, "gated": False}, str(exc)
        seconds = 0.0
    missing = check_keywords(out["answer"], q["keywords"])
    allowed = q["status"] if isinstance(q["status"], list) else [q["status"]]
    status_ok = out["status"] in allowed
    sources_ok = check_sources(out["sources"], q["expected_sources"])
    return {
        "id": q["id"], "category": q["category"], "mr_x": q.get("mr_x", False),
        "question": q["question"], "expected": q["expected"],
        "expected_status": q["status"], "status": out["status"],
        "answer": out["answer"], "sources": out["sources"],
        "best_dense": out.get("best_dense"), "gated": out.get("gated"),
        "calculation": out.get("calculation"), "error": error,
        "status_ok": status_ok, "keywords_missing": missing, "sources_ok": sources_ok,
        "passed": status_ok and not missing and sources_ok and error is None,
        "seconds": round(seconds, 2), "rate_limit_waits": waits,
        "llm_calls": llm.USAGE["calls"] - before["calls"],
        "tokens": (llm.USAGE["prompt_tokens"] - before["prompt_tokens"])
                  + (llm.USAGE["completion_tokens"] - before["completion_tokens"]),
    }


def fmt_sources(sources: list[dict]) -> str:
    return "; ".join(f"p.{s['page']} {s['label'] or s['type']}" for s in sources) or "[]"


def why_failed(r: dict) -> str:
    reasons = []
    if r["error"]:
        reasons.append(f"error: {r['error'][:80]}")
    if not r["status_ok"]:
        reasons.append(f"status {r['status']} (expected {r['expected_status']})")
    if r["keywords_missing"]:
        reasons.append("missing: " + ", ".join(r["keywords_missing"]))
    if not r["sources_ok"]:
        reasons.append("wrong/missing source")
    return "; ".join(reasons)


def summary(results: list[dict]) -> list[tuple[str, int, int]]:
    """Score per category; 'Overall' covers the main set only (held-out is reported apart)."""
    rows = []
    for cat in CATEGORIES:
        rs = [r for r in results if r["category"] == cat]
        if rs:
            rows.append((CATEGORY_TITLES[cat], sum(r["passed"] for r in rs), len(rs)))
    main_set = [r for r in results if r["category"] != "heldout"]
    if main_set:
        rows.append(("Overall (main set)", sum(r["passed"] for r in main_set), len(main_set)))
    held = [r for r in results if r["category"] == "heldout"]
    if held:
        rows.append(("Held-out yes/no", sum(r["passed"] for r in held), len(held)))
    return rows


def write_markdown(results: list[dict], path) -> None:
    lines = [f"# Evaluation results", "",
             f"Generated by `python -m scripts.evaluate` on {datetime.now():%Y-%m-%d %H:%M}, "
             f"LLM: {llm.provider()} / {llm.model_name()} "
             f"(served by the provider as: {', '.join(sorted(llm.SERVED_MODELS)) or 'unknown'}).", "",
             "A question passes only if status, keywords and sources are all correct "
             "(automatic check; failures are reviewed by hand in TEST_REPORT.md).", "",
             "| Category | Passed | Total | Accuracy |", "|---|---|---|---|"]
    for name, p, n in summary(results):
        lines.append(f"| {name} | {p} | {n} | {p / n:.0%} |")
    calls = sum(r["llm_calls"] for r in results)
    tokens = sum(r["tokens"] for r in results)
    secs = [r["seconds"] for r in results]
    lines += ["", f"Speed/cost: {calls} LLM calls, {tokens:,} tokens in total "
                  f"(~{tokens / max(len(results), 1):,.0f} per question); answer time "
                  f"avg {sum(secs) / len(secs):.1f} s, max {max(secs):.1f} s "
                  f"(free tier, so $0).", ""]
    for cat in CATEGORIES + ["heldout"]:
        rs = [r for r in results if r["category"] == cat]
        if not rs:
            continue
        lines += [f"## {CATEGORY_TITLES[cat]}", "",
                  "| # | Question | Expected | Got (answer, sources) | Result |", "|---|---|---|---|---|"]
        for r in rs:
            ans = r["answer"].split("\n\nWorking")[0].replace("\n", " ").replace("|", "\\|")
            got = f"{ans} — **sources:** {fmt_sources(r['sources'])} (status {r['status']}, cos {r['best_dense']})"
            res = "PASS" if r["passed"] else f"FAIL ({why_failed(r)})"
            star = " ★" if r["mr_x"] else ""
            lines.append(f"| {r['id']}{star} | {r['question']} | {r['expected']} | {got} | {res} |")
        lines.append("")
    lines.append("★ = one of Mr. X's four example questions from the assessment.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def next_run_name(out_dir, partial: bool) -> str:
    """'results_runN' with N one higher than any existing run; old runs are never overwritten."""
    numbers = [int(m.group(1)) for f in out_dir.glob("results_run*.json")
               if (m := re.match(r"results_run(\d+)", f.stem))]
    n = max(numbers, default=0) + 1
    return f"results_run{n}" + ("_partial" if partial else "")


def load_questions(args: list[str]) -> tuple[list[dict], bool]:
    """Main set (+ held-out set with --with-heldout), optionally only some ids.
    Returns (questions, partial)."""
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
    if "--with-heldout" in args:
        questions += json.loads((ROOT / "eval" / "heldout_questions.json").read_text(encoding="utf-8"))["questions"]
    ids = [int(a) for a in args if a.isdigit()]
    if ids:
        questions = [q for q in questions if q["id"] in ids]
    return questions, bool(ids)


def save(results: list[dict], name: str) -> None:
    out_dir = ROOT / "eval"
    (out_dir / f"{name}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(results, out_dir / f"{name}.md")
    print(f"\nSaved {out_dir / (name + '.json')} and {out_dir / (name + '.md')}")


def main() -> None:
    questions, partial = load_questions(sys.argv[1:])
    retriever = load_or_build()
    name = next_run_name(ROOT / "eval", partial)
    print(f"{name}: {len(questions)} questions with {llm.provider()} / {llm.model_name()}\n")

    results = []
    for i, q in enumerate(questions):
        try:
            r = evaluate_one(q, retriever)
        except DailyLimitReached as exc:
            print(f"\nSTOPPED: the provider's daily limit is reached ({str(exc)[:200]}).")
            print("The run is incomplete and saved as *_aborted; do not mix it with other runs.")
            save(results, name + "_aborted")
            sys.exit(2)
        results.append(r)
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"#{r['id']:>3} {r['category']:12} {mark}  {r['seconds']:5.1f}s  {fmt_sources(r['sources'])}"
              + ("" if r["passed"] else f"   <- {why_failed(r)}"), flush=True)
        if r["llm_calls"] and i < len(questions) - 1:
            time.sleep(PAUSE)

    print()
    for title, p, n in summary(results):
        print(f"{title:38} {p:>2}/{n:<2} {p / n:6.0%}")
    save(results, name)


if __name__ == "__main__":
    main()
