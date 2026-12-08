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


def test_server_error_is_retried_once_then_raises(monkeypatch):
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
    assert len(calls) == 2 and "test-key" not in str(err.value)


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
