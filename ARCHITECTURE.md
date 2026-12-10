# Architecture

Two pipelines: **ingestion** turns the PDF into searchable chunks once;
**question answering** runs for every `POST /ask`.

## 1. Ingestion: PDF → chunks → indexes

`python -m scripts.ingest` (the API also runs it at startup if the files are missing)

```mermaid
flowchart TD
    PDF["data/Machine_Learning_Essentials.pdf<br/>48 pages"] --> EX
    EX["<b>Structured extraction</b> — app/pdf_extract.py<br/>pdfplumber; fonts tell headings, captions, body apart.<br/>Text blocks, 15 tables, 18 figure regions, 4 equations,<br/>each with section, PDF page, label and caption"]
    EX --> CROP["<b>Figure crops</b> — scripts/crop_figures.py<br/>each figure region rendered to PNG (pypdfium2)"]
    CROP --> DESC["<b>Figure descriptions</b> — data/figure_descriptions.json<br/>vision model describes what is drawn<br/>(committed, so no vision call at runtime)"]
    EX --> ATT
    DESC --> ATT["<b>Attach descriptions</b> — app/figures.py<br/>figure text = caption + description + words printed inside"]
    ATT --> CH["<b>Chunking</b> — app/chunking.py<br/>tables, figures, worked examples, definitions, formulas = 1 chunk each;<br/>other text merged per section + page up to ~180 words;<br/>sentences split by page breaks are glued back → 205 chunks"]
    CH --> EMB["<b>Dense index</b> — app/embeddings.py<br/>bge-small-en-v1.5 (384-d, normalised)<br/>→ FAISS IndexFlatIP = cosine"]
    CH --> KW["<b>Keyword index</b> — app/retriever.py<br/>TF-IDF, 1-2 grams, keeps tokens like 3.5.1 and 0.45"]
    CH --> JS[("chunks.json<br/>text + metadata")]
    EMB --> F[("index.faiss")]
    KW --> P[("tfidf.pkl")]
```

| Step | Why |
|---|---|
| Font-based extraction | The book uses consistent fonts (body 10 pt, headings bold ~14 pt, captions bold 9 pt), so structure can be read reliably without OCR. |
| Custom table detector | Tables are "booktabs" style (no vertical lines); pdfplumber's `find_tables()` found none, so columns are found from vertical white-space. Each table is stored as Markdown **plus one sentence per row**, so a row can be found by search and read by the LLM. |
| Figure descriptions | A chart or tree has almost no text; a written description of what is drawn makes it searchable and lets the LLM reason over it. |
| Atomic chunks | A table, figure, worked example, definition or formula loses its meaning when cut, so it is never split. |
| Two indexes | Dense search finds paraphrases; TF-IDF finds exact terms (ridge, lasso, Table 3.5.1, 0.45). |

## 2. Question answering: question → answer + sources

`POST /ask {"question": "..."}` — app/main.py → app/qa.py

```mermaid
flowchart TD
    Q["POST /ask<br/>{question}"] --> V{"<b>Validation</b><br/>pydantic: stripped, 1-1000 chars"}
    V -- "empty / too long / not JSON" --> E422["422 + clear message"]
    V --> R["<b>Hybrid retrieval</b> — app/retriever.py<br/>dense top-30 + TF-IDF top-30,<br/>reciprocal rank fusion (k=60) → top 6;<br/>a named label (Table 3.5.1) is forced first"]
    R --> G{"<b>Gate</b><br/>best dense cosine < 0.60 ?"}
    G -- yes --> IDK["'I don't know — the book does not cover this.'<br/>sources = [] (no LLM call)"]
    G -- no --> N{"numbers in the question?<br/>(not just Table/Figure refs)"}
    N -- yes --> PICK["<b>Tool picker</b> (LLM call 1)<br/>chooses a book formula, copies numbers → JSON<br/>no arithmetic"]
    PICK --> CALC["<b>Calculator</b> — app/calculator.py<br/>every number must be written in the question;<br/>validates args, computes in Python,<br/>writes the working, cites the formula's page"]
    N -- no --> LLM
    PICK -- "no tool fits" --> LLM
    CALC -- "required value missing" --> MISS["'I need both ... You gave ... but not ...'<br/>+ the formula's source (no more LLM calls)"]
    CALC --> LLM["<b>Answer LLM</b> (Groq gpt-oss-120b or Gemini 2.5 Flash,<br/>JSON mode, T=0)<br/>context = 6 numbered chunks (without exercises) with id/section/page/type/label<br/>+ trusted CALCULATION RESULT if any<br/>→ {status, answer, used_chunk_ids}"]
    LLM --> CHK{"valid JSON, known status and ids,<br/>only real table/figure labels?"}
    CHK -- "no (once)" --> LLM
    CHK --> ST{"status"}
    ST -- not_in_book --> IDK
    ST -- "answered / false_premise" --> SRC["<b>Sources from metadata</b><br/>section/page/type/label of used_chunk_ids<br/>(+ formula source), de-duplicated;<br/>chunk ids removed from the answer text;<br/>Python working appended for calculations"]
    SRC --> OUT["200 {answer, sources}"]
    LLM -- "provider error" --> E502["502 'language model not available'<br/>or a polite 'no answer' message"]
    LLM -- "429 after 2 retries / 20 s" --> E503["503 'busy, retry in a minute'"]
```

| Step | Why |
|---|---|
| Hybrid retrieval + RRF | Combines two rankings whose scores are not comparable, using ranks only. |
| Gate at 0.60 | Cheap, obvious "not in the book" cases need no LLM call. Set below every real test question with margin (real ≥ 0.711, off-topic ≤ 0.658); the LLM decides the rest. |
| Tool picker + Python calculator | LLMs make arithmetic mistakes; the book's formulas are computed exactly and the working is shown. |
| Numbers checked against the question | The LLM may only copy numbers. A value that is not in the question is never taken from the book's examples; the user is asked for it. |
| JSON with `used_chunk_ids` | The model never writes citations itself; pages and labels always come from our metadata, so they cannot be invented. |
| Statuses | `not_in_book` → honest "I don't know" with no sources; `false_premise` → says what the book really says. The status is used inside the pipeline only; the API returns just `answer` and `sources`. |
| Two LLM providers | Same JSON prompt for both, chosen with `LLM_PROVIDER`. Free tiers have daily limits (Groq: 200,000 tokens/day), so a second provider keeps the service usable. Plain REST calls, no SDK or framework. |
| Rate-limit handling | At most 2 retries and 20 s of waiting per request, then a clear 503. A reviewer gets a fast answer or a clear "retry" message, never a hanging request. |

## 3. Evaluation

`python -m scripts.evaluate --with-heldout` sends `eval/questions.json` (29) and
`eval/heldout_questions.json` (5) through the same `answer_question()` the API
uses. It checks status, required keywords and source pages, pauses 25 s between
questions, waits and retries on per-minute rate limits, and stops (saving the
run as `_aborted`) on a daily limit, so runs are never mixed. Every run goes to
a new numbered file (`eval/results_runN.json` + `.md`).

## Files

| File | Role |
|---|---|
| `app/pdf_extract.py` | PDF → `Element`s (text / table / figure) with section, page, label, caption, equations |
| `app/figures.py` | attaches figure descriptions to figure elements |
| `app/chunking.py` | elements → chunks (structure-aware, never split) |
| `app/embeddings.py` | bge-small sentence embeddings |
| `app/retriever.py` | FAISS + TF-IDF hybrid search, label forcing |
| `app/ingest.py` | builds / loads all generated files |
| `app/llm.py` | Groq / Gemini REST client, JSON mode, retries, usage counters |
| `app/calculator.py` | book formulas in Python + tool picker; says which value is missing |
| `app/numbers_in_text.py` | finds the numbers written in the question, to check the tool arguments |
| `app/labels.py` | checks table/figure numbers in the answer text against the context |
| `app/qa.py` | gate, prompt, answer validation, sources |
| `app/main.py` | FastAPI app, validation, error mapping, web page |
| `static/index.html` | small web page (bonus): question box, answer, sources, figure image |
| `scripts/evaluate.py` | runs the test questions through the real pipeline, one results file per run |
| `scripts/check_retrieval.py` | checks that the right chunk is in the top 6 for each test question |
