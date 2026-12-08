# PDF chatbot for *Machine Learning Essentials*

A FastAPI service that answers questions **only** from
`data/Machine_Learning_Essentials.pdf` and cites the section, page and
table/figure it used.

> Draft: the full README (setup, API, design choices, limitations) is
> completed in Step 8.

## Models and providers

| Part | Choice | Why |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` (sentence-transformers, CPU) | small, fast, good retrieval quality |
| LLM (default) | Groq, `openai/gpt-oss-120b` | free tier, fast, JSON mode, reasons well over tables/figures |
| LLM (alternative) | Gemini, `gemini-2.5-flash` (`LLM_PROVIDER=gemini`) | second free provider |

**Note on the Groq model:** the task suggested `llama-3.3-70b-versatile`, but
it was **no longer available on Groq** when this was built (the API answered
`404 model_not_found`). The models listed by the API were checked and
`openai/gpt-oss-120b` was chosen instead. Any Groq chat model can be used by
setting `GROQ_MODEL` in `.env`.

**Rate limits:** Groq's free tier allows 8,000 tokens per minute per model; one
question uses about 1,500 tokens. On HTTP 429 the client retries at most 2
times and never waits more than 20 seconds in total; if it is still
rate-limited, `/ask` returns **503** "The language model is busy (rate limit),
please retry in a minute."

## "I don't know" gate

Before calling the LLM, the best dense cosine similarity between the question
and any chunk is checked. Scores measured with `python -m scripts.check_retrieval`
on `eval/questions.json`:

| Questions | Best cosine |
|---|---|
| not in the book (Attention paper, PyTorch install, capital of France, XGBoost default) | 0.441, 0.504, 0.491, 0.658 |
| real questions (lowest: Mr. X's house-price question) | 0.711 – 0.871 |

The gap between 0.658 and 0.711 is small and was measured on only a few
questions, while reviewers will word their questions differently. The gate is
therefore set **conservatively at 0.60** (`IDK_THRESHOLD`), below every real
question with a clear margin, so a real question is never blocked. Questions in
the 0.60 – 0.71 zone go to the LLM, which is the main judge of "not in the
book" (it correctly rejected the XGBoost question at 0.658). False-premise
questions are about topics the book covers, so they score high (0.77 – 0.85)
and are never stopped by the gate; the LLM detects the false premise.
