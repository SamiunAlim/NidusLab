"""Step 7 - FastAPI app.

    POST /ask     {"question": "..."} -> {"answer": "...", "sources": [...]}
    GET  /health  index status, number of chunks, LLM provider
    GET  /        small web page (bonus); figures served at /figures

Run:  uvicorn app.main:app --reload

Errors are always JSON with a clear "detail", never a traceback:
    422  empty / too long / missing question
    502  the LLM failed (bad key, provider down, unusable, blocked or empty output)
    503  the LLM is rate-limited, or the PDF / index could not be loaded
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app import llm
from app.config import FIGURES_DIR, ROOT
from app.ingest import load_or_build
from app.llm import LLMError, LLMNoAnswer, LLMRateLimited
from app.qa import answer_question

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("pdf_chatbot")
MAX_QUESTION_CHARS = 1000


# ------------------------------------------------------------------ models

class AskRequest(BaseModel):
    question: str = Field(..., description="Your question about the book (1-1000 characters).")

    @field_validator("question")
    @classmethod
    def not_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be empty")
        if len(v) > MAX_QUESTION_CHARS:
            raise ValueError(f"question must be at most {MAX_QUESTION_CHARS} characters")
        return v


class Source(BaseModel):
    section: str
    page: int = Field(..., ge=1, description="PDF page number (1-based), not the printed page number")
    type: Literal["text", "table", "figure", "formula"]
    label: str = Field("", description="Table/figure number, or empty")


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]


# ------------------------------------------------------------- app + state

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load (or build) the index once at startup. A failure is kept, not raised,
    so /health and /ask can explain it with a 503 instead of the server dying."""
    app.state.retriever, app.state.startup_error = None, None
    app.state.llm = llm.chat_json
    try:
        app.state.retriever = load_or_build()
    except Exception as exc:  # PDFReadError, corrupt index, model download failure, ...
        log.exception("index could not be loaded")
        app.state.startup_error = f"{type(exc).__name__}: {exc}"
    yield


app = FastAPI(title="Machine Learning Essentials - PDF chatbot", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """422 with a short, readable message instead of pydantic's raw error list."""
    msgs = []
    for err in exc.errors():
        if err.get("type") == "json_invalid":
            msgs.append('request body must be valid JSON, e.g. {"question": "What is overfitting?"}')
            continue
        field =".".join(str(p) for p in err.get("loc", []) if p != "body") or "body"
        msg = err.get("msg", "invalid").removeprefix("Value error, ")
        msgs.append(f"{field}: {msg}")
    return JSONResponse(status_code=422, content={"detail": "; ".join(msgs)})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    log.exception("unexpected error")
    return JSONResponse(status_code=500, content={"detail": f"Internal error: {type(exc).__name__}"})


# ---------------------------------------------------------------- endpoints

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request) -> AskResponse:
    """Answer a question using only the book. `sources` is empty when the book has no answer."""
    state = request.app.state
    if state.retriever is None:
        raise HTTPException(503, f"The book index is not available: {state.startup_error}")
    started = time.perf_counter()
    try:
        out = answer_question(req.question, state.retriever, llm=state.llm)
    except LLMRateLimited as exc:
        log.warning("LLM rate-limited: %s", getattr(exc, "detail", "") or exc)
        raise HTTPException(503, str(exc))
    except LLMNoAnswer as exc:
        log.warning("LLM gave no answer (502): %s", exc.detail)
        raise HTTPException(502, str(exc))      # already a polite, complete sentence
    except LLMError as exc:
        log.warning("LLM error (502): %s", exc)  # shows the reason in the server terminal
        raise HTTPException(502, f"The language model is not available right now: {exc}")
    log.info("ask %.1fs status=%s cos=%.3f", time.perf_counter() - started,
             out["status"], out["best_dense"])
    return AskResponse(answer=out["answer"], sources=out["sources"])


@app.get("/health")
def health(request: Request) -> dict:
    state = request.app.state
    r = state.retriever
    return {
        "status": "ok" if r is not None and llm.is_configured() else "degraded",
        "index_loaded": r is not None,
        "chunks": len(r.chunks) if r is not None else 0,
        "index_error": state.startup_error,
        "llm_provider": llm.provider(),
        "llm_model": llm.model_name(),
        "llm_configured": llm.is_configured(),
    }


# ------------------------------------------------------- bonus: web page

@app.get("/", include_in_schema=False)
def index_page():
    return FileResponse(ROOT / "static" / "index.html")


if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=FIGURES_DIR), name="figures")
