"""API tests with FastAPI's TestClient, a fake retriever and a fake LLM."""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.chunking import Chunk
from app.llm import BLOCKED_MESSAGE, LLMError, LLMNoAnswer, LLMRateLimited
from app.pdf_extract import PDFReadError
from app.retriever import Hit, SearchResult

TREE = Chunk(id="c134", text="Figure 7.1.1. A two-level decision tree for loan approval ...", type="figure",
             section="7.1 Decision Trees", page=33, label="Figure 7.1.1")


class FakeRetriever:
    chunks = [TREE]

    def __init__(self, best_dense=0.82):
        self.best_dense = best_dense

    def search(self, question, k=6):
        return SearchResult([Hit(TREE, 0.03, self.best_dense)], self.best_dense)


def make_client(monkeypatch, retriever=None, llm=None, load_error=None):
    def fake_load():
        if load_error:
            raise load_error
        return retriever or FakeRetriever()

    monkeypatch.setattr(main, "load_or_build", fake_load)
    client = TestClient(main.app)
    client.__enter__()                     # runs the lifespan (startup)
    if llm is not None:
        main.app.state.llm = llm
    return client


def answered(system, user):
    return {"status": "answered", "answer": "Reject: debt ratio is above the threshold.",
            "used_chunk_ids": ["c134"]}


@pytest.mark.parametrize("body", [{"question": ""}, {"question": "   "}, {}, {"question": "x" * 1001}])
def test_bad_question_gives_422(monkeypatch, body):
    r = make_client(monkeypatch, llm=answered).post("/ask", json=body)
    assert r.status_code == 422 and "question" in r.json()["detail"]


def test_empty_question_message_is_clear(monkeypatch):
    r = make_client(monkeypatch, llm=answered).post("/ask", json={"question": "  "})
    assert r.json() == {"detail": "question: question must not be empty"}


def test_contract_shape(monkeypatch):
    r = make_client(monkeypatch, llm=answered).post("/ask", json={"question": "Loan tree: approve?"})
    assert r.status_code == 200
    data = r.json()
    assert set(data) == {"answer", "sources"}
    assert data["sources"] == [{"section": "7.1 Decision Trees", "page": 33,
                                "type": "figure", "label": "Figure 7.1.1"}]


def test_not_in_book_has_empty_sources(monkeypatch):
    called = []
    r = make_client(monkeypatch, retriever=FakeRetriever(best_dense=0.4),
                    llm=lambda s, u: called.append(1)).post("/ask", json={"question": "Capital of France?"})
    assert r.status_code == 200 and r.json()["sources"] == [] and "don't know" in r.json()["answer"]
    assert not called


def test_llm_not_in_book_has_empty_sources(monkeypatch):
    llm = lambda s, u: {"status": "not_in_book", "answer": "", "used_chunk_ids": []}
    r = make_client(monkeypatch, llm=llm).post("/ask", json={"question": "XGBoost default learning rate?"})
    assert r.json()["sources"] == []


def test_llm_error_gives_502(monkeypatch):
    def broken(s, u):
        raise LLMError("groq request failed (HTTP 401)")
    r = make_client(monkeypatch, llm=broken).post("/ask", json={"question": "Loan tree?"})
    assert r.status_code == 502
    assert r.json()["detail"].startswith("The language model is not available right now")


def test_rate_limit_gives_503(monkeypatch):
    def limited(s, u):
        raise LLMRateLimited("The language model is busy (rate limit), please retry in a minute.")
    r = make_client(monkeypatch, llm=limited).post("/ask", json={"question": "Loan tree?"})
    assert r.status_code == 503 and "busy" in r.json()["detail"]


def test_unreadable_pdf_gives_503(monkeypatch):
    client = make_client(monkeypatch, llm=answered, load_error=PDFReadError("PDF not found: x.pdf"))
    r = client.post("/ask", json={"question": "What is dropout?"})
    assert r.status_code == 503 and "PDF not found" in r.json()["detail"]
    h = client.get("/health").json()
    assert h["index_loaded"] is False and "PDF not found" in h["index_error"]


def test_health(monkeypatch):
    h = make_client(monkeypatch).get("/health").json()
    assert h["index_loaded"] is True and h["chunks"] == 1 and h["llm_provider"] in ("groq", "gemini")


def test_unexpected_error_is_json_not_traceback(monkeypatch):
    def crash(s, u):
        raise RuntimeError("boom")
    client = make_client(monkeypatch, llm=crash)
    client_noraise = TestClient(main.app, raise_server_exceptions=False)
    main.app.state.llm = crash
    r = client_noraise.post("/ask", json={"question": "Loan tree?"})
    assert r.status_code == 500 and r.json() == {"detail": "Internal error: RuntimeError"}


def test_web_page_and_figures(monkeypatch):
    client = make_client(monkeypatch)
    assert "Ask" in client.get("/").text
    r = client.get("/figures/figure_7_1_1.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


def test_invalid_json_body_gives_clear_422(monkeypatch):
    r = make_client(monkeypatch, llm=answered).post(
        "/ask", content="not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and "valid JSON" in r.json()["detail"]


def test_no_answer_from_llm_gives_only_the_polite_message(monkeypatch):
    def blocked(s, u):
        raise LLMNoAnswer(BLOCKED_MESSAGE, detail="blockReason=PROHIBITED_CONTENT")
    r = make_client(monkeypatch, llm=blocked).post("/ask", json={"question": "Loan tree?"})
    assert r.status_code == 502 and r.json() == {"detail": BLOCKED_MESSAGE}


def test_missing_value_gives_200_with_the_models_source(monkeypatch):
    llm = lambda s, u: {"tool": "house_price", "args": {"area_m2": 70, "age_years": 5}}
    r = make_client(monkeypatch, llm=llm).post("/ask", json={"question": "House-price model:70m^2"})
    assert r.status_code == 200 and "but not the age" in r.json()["answer"]
    assert r.json()["sources"] == [{"section": "3.2 Fitting by Least Squares", "page": 16, "type": "formula", "label": ""}]
