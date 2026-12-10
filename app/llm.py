"""Step 5a - Minimal LLM client (plain REST with `requests`, no SDK).

Provider is chosen with the environment variable LLM_PROVIDER:
  groq   (default) OpenAI-compatible chat API, model GROQ_MODEL
  gemini           Google generateContent API, model GEMINI_MODEL
Both are asked for JSON output at temperature 0. Keys come only from the
environment (.env); they are never logged or put into error messages.
"""

from __future__ import annotations

import json
import logging
import os
import time

import requests

import app.config  # noqa: F401  (loads .env into the environment)

log = logging.getLogger("pdf_chatbot.llm")
TIMEOUT = 45        # seconds per HTTP call
RETRY_WAIT = 2.0        # default seconds before a retry
MAX_RETRIES = 2         # retries after the first attempt
MAX_TOTAL_WAIT = 20.0   # never wait more than this in total across retries
RATE_LIMIT_MESSAGE = "The language model is busy (rate limit), please retry in a minute."
NO_ANSWER_MESSAGE = ("Sorry, the language model returned no answer to this question. "
                     "Please try again, or ask it in a little more detail.")
BLOCKED_MESSAGE = ("Sorry, the language model's content filter did not accept this question, so I could not answer it. "
                   "Please ask it in more detail, for example by naming the model, table or topic in the book.")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


# Simple cost / speed tracking: totals since the process started.
USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
# Models the provider says it really used (it can differ from the one requested).
SERVED_MODELS: set[str] = set()


def _count(prompt_tokens: int, completion_tokens: int) -> None:
    USAGE["calls"] += 1
    USAGE["prompt_tokens"] += int(prompt_tokens or 0)
    USAGE["completion_tokens"] += int(completion_tokens or 0)


class LLMError(Exception):
    """The language model could not be reached or gave no usable answer."""


class LLMBadOutput(LLMError):
    """The model answered, but not with valid JSON."""


class LLMNoAnswer(LLMError):
    """HTTP 200 but no text: blocked by the provider's filter, cut off or empty.

    The message is polite and meant for the user; `detail` keeps the reason
    (blockReason / finishReason) for logs only.
    """

    def __init__(self, message: str = NO_ANSWER_MESSAGE, detail: str = ""):
        super().__init__(message)
        self.detail = detail


class LLMRateLimited(LLMError):
    """Still rate-limited (HTTP 429) after the retries; the API answers 503.

    `detail` keeps the provider's original message (for logs only), e.g. to
    tell a tokens-per-minute limit from a tokens-per-day limit.
    """

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.detail = detail

    @property
    def is_daily_limit(self) -> bool:
        d = self.detail.lower()
        # Groq: "tokens per day (TPD)"; Gemini: quotaId "...PerDay..." / "requests_per_day"
        return any(k in d for k in ("per day", "(tpd)", "(rpd)", "perday", "per_day"))


def provider() -> str:
    return os.getenv("LLM_PROVIDER", "groq").strip().lower()


def model_name() -> str:
    if provider() == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    return os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


def is_configured() -> bool:
    key = "GEMINI_API_KEY" if provider() == "gemini" else "GROQ_API_KEY"
    return provider() in ("groq", "gemini") and bool(os.getenv(key, "").strip())


def _api_key(name: str) -> str:
    key = os.getenv(name, "").strip()
    if not key:
        raise LLMError(f"{name} is not set (copy .env.example to .env and add your key)")
    return key


def _wait_seconds(response) -> float:
    """How long the server asks us to wait: retry-after for 429, else RETRY_WAIT."""
    if response is not None and response.status_code == 429:
        try:
            return float(response.headers.get("retry-after", RETRY_WAIT))
        except ValueError:
            return RETRY_WAIT
    return RETRY_WAIT


def _post(url: str, headers: dict, body: dict) -> dict:
    """POST with a timeout; retry at most MAX_RETRIES times on network errors,
    429 (rate limit) and 5xx, waiting at most MAX_TOTAL_WAIT seconds in total.

    Free tiers have a tokens-per-minute limit (Groq: 8000; one question uses
    ~1500). If we are still rate-limited after the retries, LLMRateLimited is
    raised so the API can answer 503 "busy, retry in a minute" quickly instead
    of making the user wait.
    """
    last, detail, waited, rate_limited = "", "", 0.0, False
    for attempt in range(MAX_RETRIES + 1):
        r = None
        try:
            r = requests.post(url, headers=headers, json=body, timeout=TIMEOUT)
        except requests.RequestException as exc:
            last, rate_limited = f"network error: {type(exc).__name__}", False
        else:
            if r.status_code == 200:
                return r.json()
            last, rate_limited = f"HTTP {r.status_code}: {r.text[:200]}", r.status_code == 429
            detail = f"HTTP {r.status_code}: {r.text[:1500]}"  # full enough to see which quota
            if r.status_code not in (429, 500, 502, 503, 504):
                break  # e.g. 401 bad key, 400 bad request: retrying will not help
        if attempt == MAX_RETRIES:
            break
        if rate_limited and waited >= MAX_TOTAL_WAIT:
            break  # wait budget used up
        wait = max(0.0, min(_wait_seconds(r), MAX_TOTAL_WAIT - waited))
        time.sleep(wait)
        waited += wait
    if rate_limited:
        raise LLMRateLimited(RATE_LIMIT_MESSAGE, detail=detail)
    raise LLMError(f"{provider()} request failed ({last})")


def _call_groq(system: str, user: str) -> str:
    body = {
        "model": model_name(),
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    headers = {"Authorization": f"Bearer {_api_key('GROQ_API_KEY')}"}
    data = _post(GROQ_URL, headers, body)
    u = data.get("usage") or {}
    _count(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
    SERVED_MODELS.add(data.get("model") or model_name())
    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LLMError("groq returned an unexpected response shape")
    if not (text or "").strip():
        raise LLMNoAnswer(detail=f"finish_reason={data['choices'][0].get('finish_reason')}")
    return text


def _gemini_text(data: dict) -> str:
    """The answer text of a Gemini reply, or LLMNoAnswer with the real reason.

    A reply without text is HTTP 200 and looks like one of these:
      {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}     prompt blocked, no candidates
      {"candidates": [{"finishReason": "SAFETY"}]}                  answer blocked
      {"candidates": [{"finishReason": "MAX_TOKENS"}]}              all tokens used for thinking
    """
    candidate = (data.get("candidates") or [{}])[0] or {}
    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if text.strip():
        return text
    block = (data.get("promptFeedback") or {}).get("blockReason")
    finish = candidate.get("finishReason")
    usage = data.get("usageMetadata") or {}
    detail = (f"blockReason={block}, finishReason={finish}, "
              f"thinking tokens={usage.get('thoughtsTokenCount', 0)}, model={data.get('modelVersion')}")
    blocked = bool(block) or finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION")
    raise LLMNoAnswer(BLOCKED_MESSAGE if blocked else NO_ANSWER_MESSAGE, detail)


def _call_gemini(system: str, user: str) -> str:
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    headers = {"x-goog-api-key": _api_key("GEMINI_API_KEY")}
    data = _post(GEMINI_URL.format(model=model_name()), headers, body)
    u = data.get("usageMetadata") or {}
    _count(u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0))
    SERVED_MODELS.add(data.get("modelVersion") or model_name())
    return _gemini_text(data)


def chat_json(system: str, user: str) -> dict:
    """Send one system + user message, return the model's JSON object.

    A reply without any text is requested once more, then LLMNoAnswer is raised.
    """
    calls = {"gemini": _call_gemini, "groq": _call_groq}
    if provider() not in calls:
        raise LLMError(f"unknown LLM_PROVIDER '{provider()}' (use groq or gemini)")
    call = calls[provider()]
    started = time.perf_counter()
    try:
        try:
            raw = call(system, user)
        except LLMNoAnswer as exc:
            log.warning("empty LLM reply, asking once more: %s", exc.detail)
            raw = call(system, user)
    finally:
        USAGE["seconds"] += time.perf_counter() - started
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise LLMBadOutput("the model did not return valid JSON")
    if not isinstance(data, dict):
        raise LLMBadOutput("the model returned JSON that is not an object")
    return data
