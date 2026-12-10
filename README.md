# PDF chatbot for *Machine Learning Essentials*

A small FastAPI service that answers questions **only** from
`data/Machine_Learning_Essentials.pdf` (48 pages, 9 chapters + appendix,
15 tables, 18 figures). Every answer cites the section, PDF page and
table/figure it used; calculations use the book's own formulas and are computed
in Python; if the book has no answer it says *"I don't know"* and returns no
sources.

```
POST /ask
{"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}

{"answer": "No. According to Figure 7.1.1, the path is: root question income = above 40k -> yes -> right branch; debt ratio = 0.5 > 0.45 -> yes branch -> leaf Reject.",
 "sources": [{"section": "7.1 Decision Trees", "page": 33, "type": "figure", "label": "Figure 7.1.1"}]}
```

`page` is the **PDF page** (1–48), not the printed page number. `type` is one of
`text`, `table`, `figure`, `formula`; `label` is the table/figure number or `""`.

How it works: see [ARCHITECTURE.md](ARCHITECTURE.md). Test results: see
[TEST_REPORT.md](TEST_REPORT.md). AI usage: see [AI_USAGE.md](AI_USAGE.md).

## Setup and run

Requires Python 3.11+ (developed on 3.13, Windows 10). About 1.5 GB of free
memory is needed (PyTorch + the embedding model).

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (cmd / PowerShell)
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements.txt

cp .env.example .env          # Windows: copy .env.example .env
# edit .env and set ONE of:
#   GROQ_API_KEY=...                         (free key: https://console.groq.com)
#   LLM_PROVIDER=gemini and GEMINI_API_KEY=... (free key: https://aistudio.google.com)

python -m scripts.ingest      # optional: builds data/processed/* (the API also builds it on first start)
uvicorn app.main:app --reload
```

- Web page (bonus): <http://localhost:8000> — question box, answer, sources, and
  the matching figure image next to the answer.
- Interactive API docs: <http://localhost:8000/docs>
- Health check: `curl http://localhost:8000/health`

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Which algorithms are slow to scale to big data?"}'
```

The first start downloads the embedding model (~130 MB) and builds the index
(~1 minute). Generated files in `data/processed/` are git-ignored.

### Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq` or `gemini` |
| `GROQ_API_KEY` | – | Groq key (required for `groq`) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | any Groq chat model |
| `GEMINI_API_KEY` | – | Gemini key (required for `gemini`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | any Gemini model |
| `IDK_THRESHOLD` | `0.60` | "I don't know" gate (see below) |

The key is read only from the environment; `.env` is git-ignored and never committed.

### Errors

| Situation | Response |
|---|---|
| empty / whitespace / missing question, > 1000 characters, body not JSON | **422** with a clear `detail` |
| LLM failure (bad key, provider down, unusable output twice) | **502** `The language model is not available right now: ...` |
| LLM reply blocked by the provider's content filter, cut off or empty (twice) | **502** with a polite sentence, e.g. `Sorry, the language model returned no answer to this question. ...`; the reason is in the server log |
| still rate-limited after 2 retries (max 20 s waiting) | **503** `The language model is busy (rate limit), please retry in a minute.` |
| PDF or index missing / unreadable | **503** `The book index is not available: ...` (the server still starts; `/health` shows the reason) |
| anything unexpected | **500** JSON `{"detail": "Internal error: <type>"}`, never a traceback |

### Tests and evaluation

```bash
pytest                          # 147 unit/API tests, no API key needed (fake LLM)
python -m scripts.check_retrieval   # is the right chunk in the top 6? (+ similarity scores)
python -m scripts.evaluate --with-heldout   # 29 + 5 questions through the real pipeline (~15 min, needs a key)
python -m scripts.ask "What does dropout do?"   # one question from the command line
```

The evaluation pauses 25 s between questions to stay under free-tier rate
limits. Each run is saved to its own file (`eval/results_runN.*`); old runs
are never overwritten. Do not run the server and the evaluation at the same
time on a machine with little memory (see "What does not work well yet").

## Main design choices

### Reading the PDF (`app/pdf_extract.py`)

The book is a born-digital PDF with consistent fonts, so structure is read
from font size and weight (body 10 pt, section headings bold ~14.3 pt, captions
bold 9 pt) with **pdfplumber**. Every element (text block, table, figure)
keeps its **chapter, section, PDF page, label and caption**. Text blocks are
classified as definition / term / paragraph / worked example / key idea /
summary. Figures and tables are assigned to the section in their number
(Figure 3.4.1 belongs to 3.4 even though it is printed after the 3.5 heading).

### Tables

The tables are "booktabs" style: horizontal rules only, no vertical lines.
pdfplumber's `find_tables()` found **none** of them, so a custom detector
takes the region between the thick top and bottom rules, finds columns from
vertical white-space "rivers", re-joins wrapped cells and assigns header
phrases by overlap. Rows and columns are kept. Each table becomes one chunk
with three parts:

1. caption (`Table A.1.1. A practical guide ...`)
2. the table as Markdown (the LLM reads rows/columns)
3. **one sentence per row** (`Table A.1.1, Kernel SVM: Scales to big data = slow; ...`)
   so keyword and dense search can find a single row.

14 of 15 tables are extracted cleanly (see limitations for Table 5.3.1).

### Figures

Each figure region is cropped to a PNG (`scripts/crop_figures.py`,
pypdfium2, 2×). A vision model wrote a description of **what is drawn**
(axes, curves, values, tree branches) for each of the 18 figures; the
descriptions were checked against the PDF and are stored in
`data/figure_descriptions.json`. A figure chunk is:
caption + "What the figure shows: <description>" + "Text printed inside the
figure: <words drawn in it>". This makes figures searchable and lets the LLM
reason over them (e.g. follow the loan tree's branches).

**Descriptions say only what is drawn.** After testing, all 18 descriptions
were reviewed again. Six of them (5.3.1, 8.1.1, 2.2.1, 6.1.1, 8.2.1, 2.3.1)
contained conclusions that are neither visible in the figure nor stated in
its caption, for example "k-NN is the stronger classifier" or a parameter
count worked out by the vision model. These sentences were removed, because
they would let the chatbot "answer" from the description instead of reasoning
from what the book shows.

**Why Figure 7.1.1 keeps its rules.** The loan decision tree is described as
if/then paths ("income > 40k and debt ratio > 0.45 → Reject"). This is not a
conclusion: every branch, threshold and leaf in those rules is drawn in the
figure. Writing a drawn tree as rules is simply turning the picture into
searchable text. It adds no information that is not in the figure. The rules
list every path of the tree, not the case of one applicant, so the chatbot
must still pick the path that matches the values in the question.

The descriptions are committed, so the chatbot never calls a vision model at
runtime; `scripts/describe_figures.py` can regenerate them with Gemini
(`GEMINI_API_KEY`). The web page shows the cropped figure next to the answer.

### Formulas

The book has 4 numbered display formulas (2.2.1 Bayes, 2.3.1 gradient
descent, 3.1.1 linear model, 4.1.1 sigmoid). Each is merged into the block
that introduces it and kept as one `formula` chunk. pdfplumber reads the two
stacked fractions (2.2.1, 4.1.1) in a broken order, so they are rewritten in
one line by a small, documented manual table (`FORMULA_FIXES`).

### Chunking (`app/chunking.py`) and chunk size

- **Never split:** every table, figure, worked example, definition box and
  formula block is its own chunk.
- **Other text** (terms, paragraphs, key ideas, summaries) is merged with its
  neighbours in the **same section and page** up to about **180 words
  (~250 tokens)**; a unit is never cut.
- Sentences split by a page break, a figure or a bullet list are glued back
  (a fragment starting in lowercase after an unfinished sentence).
- Front matter: only the preface is kept (title page and contents would only
  add noise).

**Why ~180 words:** the book is built from short, self-contained definitions
of about 40–120 words. Small chunks give precise retrieval and precise
citations (section + page); 180 words keeps 2–3 related definitions together
for context and stays far below the embedding model's 512-token limit. The
same-page rule keeps the cited page exact. Result: **205 chunks** (168 text,
4 formula, 15 table, 18 figure; text chunks average 67 words). Each chunk is
embedded as `[section | page N | label] text`, so the metadata also helps
search.

### Search (`app/retriever.py`)

- **Dense:** `BAAI/bge-small-en-v1.5` (384-d, CPU), normalised vectors in a
  FAISS `IndexFlatIP` (cosine). Queries get bge's retrieval instruction prefix.
- **Keyword:** scikit-learn TF-IDF on word 1–2 grams, with a token pattern
  that keeps `3.5.1` and `0.45` whole — exact terms matter in this book
  (ridge vs lasso, table numbers, thresholds).
- **Fusion:** reciprocal rank fusion (k = 60) of the top 30 of each → top 6.
- If the question names `Table X.Y.Z`, `Figure X.Y.Z` or an equation number,
  that chunk is always included first.

The right chunk is in the top 6 for **all 25** answerable test questions
(`python -m scripts.check_retrieval`).

### Answering and "I don't know" (`app/qa.py`)

The LLM gets the 6 numbered chunks (id, section, page, type, label) and must
return JSON `{"status": "answered" | "not_in_book" | "false_premise",
"answer": "...", "used_chunk_ids": [...]}`. Rules: answer only from the
context, never from general knowledge; `not_in_book` if the context does not
answer it (a topic only *named* in the book, like XGBoost's settings, counts as
not in the book); `false_premise` when the question assumes something the book
contradicts, saying what the book really says; follow trees and tables step by
step and always give the evidence.

**Sources are built from our chunk metadata for `used_chunk_ids`**, never
from text the model writes, so section, page and label cannot be invented.
Table and figure numbers inside the answer *text* are checked too
(`app/labels.py`): a table that is not one of the answer's sources leads to one
retry, and an invented number is then removed. End-of-chapter exercises are cut from the context
unless the question is about one: they are questions, not facts.
Invalid JSON, unknown status or unknown chunk ids → one retry with the problem
stated; then a safe fallback or a 502. Chunk ids the model writes into the
answer text are removed.

**The gate.** Before calling the LLM, the best dense cosine between the
question and any chunk is checked. Measured on `eval/questions.json`:

| Questions | Best cosine |
|---|---|
| not in the book: capital of France / Attention paper / PyTorch install / XGBoost default | 0.441 / 0.491 / 0.504 / 0.658 |
| real questions (lowest: Mr. X's house-price question) | 0.711 – 0.871 |
| false-premise questions | 0.769 – 0.846 |

The gap between 0.658 and 0.711 is small and measured on few questions, while
reviewers will word their questions differently. The gate is therefore set
**conservatively at 0.60**, below every real question with a clear margin, so
a real question is never blocked; questions in the 0.60–0.71 zone go to the
LLM, which is the main judge (it correctly answered "not in the book" for
XGBoost at 0.658). False-premise questions are about topics the book covers,
so they score high and are never stopped by the gate.

### Calculations (`app/calculator.py`)

The LLM never does arithmetic. If a question contains numbers (other than
table/figure references), one LLM call only **chooses a tool and copies the
numbers** into JSON (`{"tool": "house_price", "args": {"area_m2": 70,
"age_years": 5}}`). **Arguments may only come from the question:** Python looks
up every number in the question text (`app/numbers_in_text.py`; it also reads
`10%`, `40k`, `1 in 100` and number words) and drops any number that is not
written there. If a required value is missing, nothing is computed and the
answer says which one, e.g. *"To use the book's house-price model (section 3.2,
p.16) I need both the area in m² and the age in years. You gave the area
(70 m²) but not the age."* Otherwise the arguments are validated (types,
ranges, `10` → 10 % for probabilities), the result and a step-by-step working are computed in
Python, and the answer LLM gets them as a trusted "CALCULATION RESULT". The
working shown to the user is always the Python one (appended by the code), and
the formula's page is added to `sources`.

| Tool | Book source | Formula |
|---|---|---|
| `house_price(area_m2, age_years)` | 3.2, p.16 (worked example) | 40 + 2.1·area − 1.5·age (thousand $) |
| `bayes_posterior(prior, sensitivity=0.95, false_positive_rate=0.05)` | 2.2, p.11 (eq. 2.2.1 + medical test) | TP / (TP + FP) per 10 000 people |
| `sigmoid(z)` | 4.1, p.20 (eq. 4.1.1) | 1 / (1 + e^−z) |
| `odds_multiplier(weight, units=1)` | 4.2, p.21 (credit example) | e^(weight·units) |
| `softmax(scores)` | 4.3, p.22 | e^sᵢ / Σ e^sⱼ |
| `classification_metrics(tp, fp, fn, tn, predicted_positive, actual_positive, total)` | 5.3, p.26 (Table 5.3.2) | precision, recall, F1, accuracy, specificity; FP/FN derived in Python from "flagged" and "actual" counts |
| `gradient_descent_step(weight, learning_rate, gradient)` | 2.3, p.13 (eq. 2.3.1) | w − η·g |
| `linear_prediction(intercept, weights, values)` | 3.1, p.15 (eq. 3.1.1) | b + Σ wᵢxᵢ |

Every formula is unit-tested against the book's own worked examples
(e.g. 100 m², 20 years → 220; 1 % prior → 16 %; softmax 66/24/10 %).

## Models and providers

| Part | Choice | Why |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` (sentence-transformers, CPU) | small, fast, good retrieval quality |
| LLM (default) | Groq, `openai/gpt-oss-120b` | free tier, fast (~1 s per answer), JSON mode, reasons well over tables and trees |
| LLM (alternative, used for the final evaluation) | Gemini, `gemini-2.5-flash` (`LLM_PROVIDER=gemini`) | second free provider; used for runs 5–7 after Groq's daily limit was reached |

Both providers are called with plain REST requests (no SDK, no LangChain),
JSON output and temperature 0. Switching is one line in `.env`.

**Note on the Groq model:** the task suggested `llama-3.3-70b-versatile`, but
it was **no longer available on Groq** when this was built (the API answered
`404 model_not_found`). The models listed by the API were checked and
`openai/gpt-oss-120b` was chosen. Any Groq chat model can be set with
`GROQ_MODEL`.

**Rate limits and cost:** Groq's free tier allows 8,000 tokens per minute and
**200,000 tokens per day** per model. One question uses about 2,000 tokens
(two LLM calls for a calculation), so a day allows roughly 100 questions.
Gemini's free-tier limits are only shown in Google AI Studio after signing
in, so they could not be checked here. On HTTP 429 the client retries at most
2 times and never waits more than 20 seconds in total; if it is still
rate-limited, `/ask` returns 503. Cost is $0 on both free tiers; token use and
time are counted (`app/llm.py: USAGE`) and reported by the evaluation.

## Results

29 test questions (5 text, 6 table, 6 figure, 6 calculation, 6 not in the
book / false premise) plus 5 held-out yes/no questions that were never used
for tuning. Each answer is checked automatically for status, keywords and
sources, and then read by hand. Full details, all seven runs and the mistakes:
[TEST_REPORT.md](TEST_REPORT.md).

Final result (run 7, Gemini, one complete run with the final code):

| Category | Automatic | Hand-reviewed |
|---|---|---|
| Text | 5/5 | 5/5 |
| Tables | 5/6 | 6/6 |
| Figures | 6/6 | 6/6 |
| Calculations | 6/6 | 6/6 |
| Not in the book / false premise | 5/6 | 6/6 |
| **Main set** | **27/29** | **29/29** |
| **Held-out** | **5/5** | **5/5** |

- Two automatic failures, both correct when read by hand. Mr. X's "Does ridge
  regression set weights to exactly zero?" is answered correctly ("No …",
  Table 3.5.1), but its status is `answered` instead of the expected
  `false_premise`. "Why does lasso never set any weight to exactly zero?" is
  corrected properly, but without the expected words "feature selection".
- Three bugs found by testing by hand after run 5 (a missing number filled in
  from the book, a blocked question, an invented table number) are fixed; see
  "Bugs found by manual testing on localhost" in the test report.
- The program asks for `gemini-2.5-flash`, but Google's replies in runs 6 and 7
  say the model was `gemini-3.5-flash-lite`.
- Earlier runs with Groq: 28/29 (run 1), 28/29 (run 2), 17/29 (run 3, where 11
  questions hit the rate limit). Run 4 stopped on Groq's daily limit and
  was not counted.
- The sets are small, so these numbers are indicative, not a guarantee.
- Speed: Groq ~1 s per question; Gemini ~2 s per question (run 7). Cost: $0.

## What does not work well yet

- **Table 5.3.1 (confusion matrix)** has no rules and a rotated "Actual"
  label, so it is only partly structured. Questions about it rely on the
  surrounding text (5.3, p.25–26), which defines TP/FP/FN/TN.
- **`FORMULA_FIXES` is manual** for the two stacked-fraction formulas
  (2.2.1, 4.1.1). A different PDF would need a real formula parser or OCR.
- **Figure understanding depends on the vision-model descriptions.** If a
  description misses a detail, the chatbot cannot answer it. Numbers read from
  plots are approximate (e.g. "about epoch 76" for early stopping, Leaky ReLU
  "about −0.4 at z = −4").
- **The gate threshold (0.60) was tuned on a small set** (4 off-topic
  questions). An off-topic question that happens to share many words with the
  book passes the gate; then only the LLM's judgement protects against an
  answer from general knowledge.
- **Free-tier rate limits can slow or stop answers.** Groq allows 200,000
  tokens per day (about 100 questions); when it is used up, every `/ask`
  returns 503 until the next day (the final evaluation switched to Gemini for
  this reason). Bursts of questions also hit the per-minute limit (11 of 29
  questions in run 3).
- **The status label is not always consistent.** For a yes/no question whose
  answer is "no", the model sometimes returns `answered` and sometimes
  `false_premise`. The answer text is correct either way, and the API does not
  return the status, but it is why Mr. X's ridge question fails the automatic
  check.
- **Softmax and F1 formulas are not printed in the book**; the calculator uses
  the standard definitions, which reproduce the book's worked examples.
- **The calculator checks numbers, not their meaning.** An argument must be
  written in the question, but if the LLM put the age into the area field,
  Python would not notice.
- **Calculator coverage:** only the 8 formulas above. A calculation the book
  describes but which has no tool (e.g. Naïve Bayes spam example, k-NN vote)
  is answered by the LLM from the text, so its arithmetic is not guaranteed.
- **Citations of chunks that span a page break** give the first page only
  (e.g. Definition 7.2.1 starts on p.34 and ends on p.35).
- **The LLM sometimes adds its own explanation** to a correct answer (test #5
  in runs 1 and 3); the prompt forbids outside knowledge, but this is not
  enforced in code.
- **Gemini's thinking tokens are not counted** in the token statistics, so the
  reported token use for Gemini is too low.
- **Memory:** PyTorch + the model need ~600 MB. On my laptop (about 1.2 GB of
  free RAM), running the server and the tests at the same time ran out of
  memory, and OpenBLAS crashed with one thread per core, so threads are capped
  at 4 in `app/__init__.py`.
- The LLM is not fully deterministic in wording even at temperature 0;
  repeated runs can differ slightly.
