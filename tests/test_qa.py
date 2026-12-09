"""QA logic with a fake retriever and a fake LLM (no model download, no API key)."""

import pytest
import requests

from app import llm as llm_mod
from app.chunking import Chunk
from app.llm import LLMBadOutput, LLMError
from app.qa import IDK_ANSWER, answer_question
from app.retriever import Hit, SearchResult

TREE = Chunk(id="c134", text="Figure 7.1.1. A two-level decision tree ...", type="figure",
             section="7.1 Decision Trees", page=33, label="Figure 7.1.1")
TREE_TEXT = Chunk(id="c132", text="Definition 7.1.1 (Decision tree) ...", type="text",
                  section="7.1 Decision Trees", page=33)


class FakeRetriever:
    def __init__(self, best_dense=0.8, chunks=(TREE, TREE_TEXT)):
        self.result = SearchResult([Hit(c, 0.03, best_dense) for c in chunks], best_dense)

    def search(self, question, k=6):
        return self.result


class FakeLLM:
    """Returns the queued replies one by one; an Exception in the queue is raised."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, system, user):
        self.calls.append(user)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_gate_blocks_far_questions_without_llm():
    llm = FakeLLM()
    out = answer_question("What is the capital of France?", FakeRetriever(best_dense=0.44), llm)
    assert out["answer"] == IDK_ANSWER and out["sources"] == [] and not llm.calls


def test_sources_come_from_metadata_not_llm_text():
    llm = FakeLLM({"status": "answered", "answer": "Reject (page 99).", "used_chunk_ids": ["c134", "c134"]})
    out = answer_question("Loan tree?", FakeRetriever(), llm)
    assert out["sources"] == [{"section": "7.1 Decision Trees", "page": 33, "type": "figure",
                               "label": "Figure 7.1.1"}]


def test_not_in_book_has_empty_sources():
    llm = FakeLLM({"status": "not_in_book", "answer": "", "used_chunk_ids": ["c134"]})
    out = answer_question("Default learning rate of XGBoost?", FakeRetriever(best_dense=0.66), llm)
    assert out["answer"] == IDK_ANSWER and out["sources"] == []


def test_false_premise_keeps_sources():
    llm = FakeLLM({"status": "false_premise", "answer": "No: only lasso does.", "used_chunk_ids": ["c132"]})
    out = answer_question("Does ridge set weights to zero?", FakeRetriever(), llm)
    assert out["status"] == "false_premise" and out["sources"][0]["page"] == 33


def test_unknown_ids_trigger_one_retry():
    llm = FakeLLM({"status": "answered", "answer": "x", "used_chunk_ids": ["c999"]},
                  {"status": "answered", "answer": "x", "used_chunk_ids": ["c134"]})
    out = answer_question("q", FakeRetriever(), llm)
    assert len(llm.calls) == 2 and "c999" in llm.calls[1]
    assert out["sources"][0]["label"] == "Figure 7.1.1"


def test_unknown_ids_twice_are_dropped_safely():
    bad = {"status": "answered", "answer": "x", "used_chunk_ids": ["c999"]}
    out = answer_question("q", FakeRetriever(), FakeLLM(bad, dict(bad)))
    assert out["sources"][0]["label"] == "Figure 7.1.1"  # fallback: best retrieved chunk


def test_invalid_json_twice_raises():
    llm = FakeLLM(LLMBadOutput("bad"), LLMBadOutput("bad"))
    with pytest.raises(LLMError):
        answer_question("q", FakeRetriever(), llm)


def test_invalid_json_then_good_reply():
    llm = FakeLLM(LLMBadOutput("bad"), {"status": "answered", "answer": "ok", "used_chunk_ids": ["c132"]})
    assert answer_question("q", FakeRetriever(), llm)["answer"] == "ok"


# ----------------------------------------------------------- llm.py (HTTP mocked)

class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload


def test_groq_request_and_parse(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, body=json, auth=headers["Authorization"])
        return FakeResponse(200, {"choices": [{"message": {"content": '{"status": "answered"}'}}]})

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    assert llm_mod.chat_json("sys", "user") == {"status": "answered"}
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["temperature"] == 0 and seen["auth"] == "Bearer test-key"


def test_network_error_is_retried_twice_then_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(llm_mod, "RETRY_WAIT", 0)
    calls = []

    def fake_post(*a, **k):
        calls.append(1)
        raise requests.ConnectionError("down")

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    with pytest.raises(LLMError) as err:
        llm_mod.chat_json("sys", "user")
    assert len(calls) == 3 and "test-key" not in str(err.value)
    assert not isinstance(err.value, llm_mod.LLMRateLimited)


def test_rate_limit_waits_at_most_20s_then_raises_rate_limited(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    sleeps, calls = [], []
    monkeypatch.setattr(llm_mod.time, "sleep", sleeps.append)

    def fake_post(*a, **k):
        calls.append(1)
        r = FakeResponse(429, text="rate limit")
        r.headers = {"retry-after": "15"}
        return r

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    with pytest.raises(llm_mod.LLMRateLimited, match="busy"):
        llm_mod.chat_json("sys", "user")
    assert len(calls) == 3 and sleeps == [15.0, 5.0] and sum(sleeps) <= 20


def test_rate_limit_then_success(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    replies = [FakeResponse(429, text="rate limit"),
               FakeResponse(200, {"choices": [{"message": {"content": '{"ok": true}'}}]})]
    replies[0].headers = {"retry-after": "3"}
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **k: replies.pop(0))
    assert llm_mod.chat_json("sys", "user") == {"ok": True}


def test_missing_key_raises(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        llm_mod.chat_json("sys", "user")


def test_gemini_request_and_parse(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, body=json, headers=headers)
        return FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": '{"a": 1}'}]}}]})

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    assert llm_mod.chat_json("sys", "user") == {"a": 1}
    assert seen["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert "g-key" not in seen["url"] and seen["headers"]["x-goog-api-key"] == "g-key"


@pytest.mark.parametrize("raw,clean", [
    ("No, ridge does not (see c61 and Table 3.5.1 in c64).", "No, ridge does not (see Table 3.5.1)."),
    ("Lasso drives weights to zero (see c63).", "Lasso drives weights to zero."),
    ("As chunk c12 says, it is k-NN.", "As says, it is k-NN."),
    ("Reject (Figure 7.1.1).", "Reject (Figure 7.1.1)."),
])
def test_clean_answer_removes_chunk_ids(raw, clean):
    from app.qa import clean_answer
    assert clean_answer(raw) == clean


def test_calculation_is_done_in_python_and_cited():
    calc_chunk = Chunk(id="c52", text="Worked Example: Reading a fitted model ...", type="text",
                       section="3.2 Fitting by Least Squares", page=16)
    llm = FakeLLM({"tool": "house_price", "args": {"area_m2": 70, "age_years": 5}},
                  {"status": "answered", "answer": "The price is about $179,500.", "used_chunk_ids": ["c52"]})
    out = answer_question("House-price model: 70 m², 5 years old. Price?",
                          FakeRetriever(chunks=(calc_chunk,)), llm)
    assert "CALCULATION RESULT" in llm.calls[1] and "179.5" in llm.calls[1]
    assert "40 + 2.1 × 70 − 1.5 × 5" in out["answer"]          # Python working appended
    assert out["sources"][0] == {"section": "3.2 Fitting by Least Squares", "page": 16,
                                 "type": "formula", "label": ""}


def test_calculation_drops_unrelated_llm_sources():
    gd = Chunk(id="c39", text="Definition 2.3.2 (Gradient descent) ...", type="formula",
               section="2.3 Optimisation", page=13)
    boost = Chunk(id="c143", text="Definition 7.2.2 (Gradient boosting) ...", type="text",
                  section="7.2 Ensemble Methods", page=35)
    llm = FakeLLM({"tool": "gradient_descent_step", "args": {"weight": 1, "learning_rate": 0.1, "gradient": 4}},
                  {"status": "answered", "answer": "0.6", "used_chunk_ids": ["c39", "c143"]})
    out = answer_question("weight 1.0, learning rate 0.1, gradient 4: new weight?",
                          FakeRetriever(chunks=(gd, boost)), llm)
    assert [s["page"] for s in out["sources"]] == [13]


@pytest.mark.parametrize("detail,daily", [
    ('HTTP 429: {"error":{"message":"Rate limit reached ... on tokens per day (TPD): Limit 200000"}}', True),
    ('HTTP 429: {"error":{"code":429,"details":[{"quotaId":"GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}}', True),
    ('HTTP 429: {"error":{"message":"Rate limit reached ... on tokens per minute (TPM): Limit 8000"}}', False),
    ('HTTP 429: {"error":{"details":[{"quotaId":"GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}}', False),
])
def test_daily_limit_detection_groq_and_gemini(detail, daily):
    assert llm_mod.LLMRateLimited("busy", detail=detail).is_daily_limit is daily
