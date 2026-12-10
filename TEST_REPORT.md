# Test report

## Final result

The final result is **run 7**: one complete run of all 29 test questions plus
5 held-out questions, with the final code and Google Gemini (free tier; model
requested: `gemini-2.5-flash`, see "Which Gemini model really answered"
below). Nothing in it was mixed with other runs.

| Category | Automatic | Hand-reviewed |
|---|---|---|
| Text | 5/5 | 5/5 |
| Tables | 5/6 | 6/6 |
| Figures | 6/6 | 6/6 |
| Calculations | 6/6 | 6/6 |
| Not in the book / false premise | 5/6 | 6/6 |
| **Main set** | **27/29 (93 %)** | **29/29 (100 %)** |
| **Held-out yes/no (never used for tuning)** | **5/5** | **5/5** |

**Why the two scores differ.**

- **#7 ★** "Does ridge regression set weights to exactly zero?" was answered:
  *"No. According to Table 3.5.1, ridge regression does not set weights to
  exactly zero (Ordinary least squares = no; Ridge = no; Lasso = yes)."* The
  content is correct and complete. The automatic check fails it only because
  the status label is `answered`, while the test expected `false_premise`. A
  yes/no question can fairly be answered "No" as a normal answer, so the hand
  review counts it as a pass.
- **#28** "Why does lasso never set any weight to exactly zero?" was answered:
  *"It is not so; the book states the opposite. According to Table 3.5.1 and
  the text, lasso regression does set weights exactly to zero, whereas ridge
  regression and ordinary least squares do not."* The false premise is
  corrected with the right sources. The automatic check fails it because the
  answer does not also mention "feature selection" or "many weights", which
  run 5 did. The check was not changed to make it pass.

**The automatic score is one lower than in run 5** (28/29), because of #28. It
is not known whether the prompt changes or normal variation caused this.

**The sets are small** (29 + 5 questions). The numbers show that the system
works on these questions; they are indicative, not a guarantee of accuracy on
other questions.

Full answers of run 7: [`eval/results_run7.md`](eval/results_run7.md)
(raw data: [`eval/results_run7.json`](eval/results_run7.json)).

## How the chatbot was tested

- **Question set:** [`eval/questions.json`](eval/questions.json), 29 questions
  with answers checked against the book: 5 text, 6 table, 6 figure,
  6 calculation, 6 not in the book / false premise (4 not in the book +
  2 false premises). Four of them (★: #6, #7, #12, #18) are Mr. X's example
  questions, in their exact wording.
- **Held-out set:** [`eval/heldout_questions.json`](eval/heldout_questions.json),
  5 yes/no questions (#101–105), see below.
- **Script:** `python -m scripts.evaluate --with-heldout` sends every question
  through the real pipeline (retrieval → gate → calculator → LLM) and checks:
  - **status:** `answered`, `not_in_book` or `false_premise` as expected;
  - **keywords:** required facts appear in the answer (e.g. `0.45` and
    "reject" for the loan tree, `179.5` for the house price);
  - **sources:** at least one source has the expected PDF page (and table or
    figure label); for not-in-the-book questions `sources` must be `[]`.

  A question passes only if all three checks pass. Every run is saved to its
  own file (`eval/results_runN.*`) and is never overwritten.
- **Hand review:** automatic keyword checks are not enough. A keyword can be
  present in a wrong or padded answer. So every answer was also read by hand
  against the book (see "Hand review").
- **Unit and API tests:** `pytest` runs 147 tests with a fake LLM: chunking never
  splits tables, figures or worked examples; retrieval; every calculator
  formula against the book's worked examples; numbers only from the question;
  table/figure labels only from the sources used; JSON and chunk-id validation;
  rate-limit handling; API errors 422/502/503; response shape. All pass.
- **Retrieval check:** `python -m scripts.check_retrieval`. The right chunk is
  in the top 6 for all 25 answerable questions.

### The held-out set

The 5 held-out questions are **not** in `questions.json` and were **never used
for tuning**. No prompt rule, prompt example, threshold or figure description
was written or changed by looking at them. Their automatic checks were fixed
before run 5. For a "no" answer, both statuses (`answered` or
`false_premise`) are accepted.

To be complete: the same 5 questions were run once before, by hand, after the
run-2 prompt change ([`eval/heldout_yes_no.md`](eval/heldout_yes_no.md)). That
check only confirmed that the change did not turn correct "yes" answers into
"no". It did not lead to any new rule.

## History of all runs

Every run is reported, including the failed ones.

| Run | Finished | LLM | Code version | What changed before this run | Automatic | Hand-reviewed | Record |
|---|---|---|---|---|---|---|---|
| 1 | 03:28 | Groq `openai/gpt-oss-120b` | A: first complete pipeline | first full run | 28/29 | 27/29 | [`results_run1.md`](eval/results_run1.md) |
| 2 | between 1 and 3 | Groq `openai/gpt-oss-120b` | B = A + prompt rule 3 | rule 3: a yes/no question whose answer is "no" because the book says the opposite counts as `false_premise` (aimed at #7) | 28/29 | not possible | [`results_run2.md`](eval/results_run2.md) (pass/fail only) |
| partial | — | Groq | B + one extra rule | a second rule ("answer yes/no and contrast with the other rows") tried on #7, #8, #28 only; #7 still failed, so it was **removed** | 2/3 | — | not kept |
| 3 | 03:46 | Groq `openai/gpt-oss-120b` | B (no change) | none | 17/29 | 16/29 | [`results_run3.md`](eval/results_run3.md) |
| 4 | 04:02 | Groq `openai/gpt-oss-120b` | C | Figure 5.3.1 description: conclusion removed; new general prompt rule 5 for comparison tables (made-up example, nothing about ridge or lasso); evaluation script: numbered files, longer pause (12 s → 20 s), waits on per-minute limits, stops on daily limits | stopped after #1 | — | [`results_run4_aborted.md`](eval/results_run4_aborted.md) |
| 5 | 06:13 (started 04:10) | Gemini `gemini-2.5-flash` | D | conclusions removed from 5 more figure descriptions (8.1.1, 2.2.1, 6.1.1, 8.2.1, 2.3.1), index rebuilt; Gemini's daily-limit message recognised; pause 25 s; provider switched to Gemini | 28/29 + 5/5 | 29/29 + 5/5 | [`results_run5.md`](eval/results_run5.md) |
| 6 | 10 Dec, 11:50 | Gemini (as run 5) | E | the three bugs found by manual testing fixed (see below) | 27/29 + 5/5 | 28/29 + 5/5 | [`results_run6.md`](eval/results_run6.md) |
| **7** | 10 Dec, 12:11 | **Gemini (as run 5)** | **F (final)** | stricter check of table/figure numbers, after the hand review of run 6 | **27/29 + 5/5** | **29/29 + 5/5** | [`results_run7.md`](eval/results_run7.md) |

Notes on each run:

- **Run 1** failed only #7 (a correct "No", but without "only lasso does").
  The hand review also fails #5 (see mistake d).
- **Run 2** fixed nothing: #7 still failed.
  Run 2 full answers were overwritten (first by a partial 3-question check, then by run 3 — a mistake in the evaluation script); only the pass/fail list and scores were kept.
- **Run 3** used the same code as run 2. 11 questions (#16–23, #25, #28, #29)
  never reached the LLM: Groq's free tier answered HTTP 429 (rate limit), and
  the API returned its designed "busy, retry in a minute" error. Those count
  as failures. Every question that did reach the LLM gave the same pass/fail
  result as in run 2.
- **Run 4** stopped after the first question because Groq's free **daily**
  limit (200,000 tokens per day) was used up. As planned, the run was saved
  as "aborted" and not mixed with any other run. The provider was switched to
  Gemini instead.
- **Run 5** was the first complete run with Gemini. No rate-limit waits and no
  errors.
- **Run 6** failed #7 and #28 automatically (both correct by hand, as in run 7).
  The hand review fails #18 ★: the price was right, but the answer said "the
  house-price model from Table 1.2.1 and section 3.2". Table 1.2.1 is only a
  toy data set. This was fixed before run 7 (see bug 3 below).
- **Run 7** is the final, complete run. No rate-limit waits and no errors. In
  #18 the new label check asked the LLM once more, and the answer no longer
  names a table.

### Score per category (automatic)

| Category | Run 1 | Run 2 | Run 3 | Run 5 | Run 6 | Run 7 |
|---|---|---|---|---|---|---|
| Text | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 |
| Tables | 5/6 | 5/6 | 5/6 | 5/6 | 5/6 | 5/6 |
| Figures | 6/6 | 6/6 | 4/6 (2 rate-limited) | 6/6 | 6/6 | 6/6 |
| Calculations | 6/6 | 6/6 | 0/6 (6 rate-limited) | 6/6 | 6/6 | 6/6 |
| Not in the book / false premise | 6/6 | 6/6 | 3/6 (3 rate-limited) | 6/6 | 5/6 | 5/6 |
| **Overall** | **28/29** | **28/29** | **17/29** | **28/29** | **27/29** | **27/29** |
| Held-out | – | (5/5 content, by hand) | – | 5/5 | 5/5 | 5/5 |

## Things this report must state honestly

1. **One question in run 5 took 77 minutes.** Held-out #104 took 4,614.9 s for
   a single LLM call with no rate-limit wait. The Windows power log shows the
   laptop was in standby from 04:55:48 to 06:12:40 (76 min 52 s ≈ 4,612 s), so
   the request was paused during sleep. It is not a problem of the chatbot,
   but it makes the raw average time of run 5 (140.4 s) meaningless. The
   speed numbers below leave #104 out. An earlier standby (04:25–04:55) fell
   in a pause between questions, which is not timed.
2. **Which Gemini model really answered.** The program asks for
   `gemini-2.5-flash`, but in runs 6 and 7 Google's replies say
   `modelVersion: gemini-3.5-flash-lite`, so the results are those of that
   model. The evaluation script now saves this name. It was not saved in run
   5, so it is not known which model answered there.
3. **The Gemini token count is too low.** `app/llm.py` counts Gemini's prompt
   and answer tokens but not its "thinking" tokens (`thoughtsTokenCount`), so
   real use was higher than the 61,524 tokens reported for run 5.
4. **Two different providers.** Runs 1–4 used Groq `openai/gpt-oss-120b`;
   runs 5–7 used Gemini, because Groq's daily limit was
   reached. Runs are compared side by side but never mixed.
5. **Gemini's free-tier limits could not be checked.** Google does not list
   them in its public docs; they are only shown in AI Studio after signing
   in. Runs 5–7 had no rate-limit errors with a 25 s pause between questions.

## Mistakes the tool made

These are real mistakes seen in the runs above or while building the system,
with the cause and what was changed.

### a) Ridge answer said "No" without naming lasso (fixed in run 5)

- **Question:** #7 ★ "Does ridge regression set weights to exactly zero?"
  The book's Table 3.5.1 shows: ridge = no, lasso = yes.
- **Runs 1–3:** *"No. The book states that ridge regression rarely sets any
  weight exactly to zero and the comparison table lists 'Sets weights exactly
  to zero' for Ridge as 'no'."* Correct, but it misses the point of the
  table: only lasso does.
- **Cause:** the model treats it as a plain yes/no question about ridge and
  does not look at the other rows of the table, although they are in its
  context.
- **What did not work:** rule 3 (runs 2–3) and a second rule (removed again).
- **Fix:** a general rule for comparison tables, with a neutral example using
  made-up names: *table row "Supports streaming | Method P: no | Method Q: no |
  Method R: yes"; question "Does Method Q support streaming?"; good answer
  "No. According to the table, only Method R supports streaming."* Nothing
  about ridge or lasso is hard-coded. In run 5 the answer names lasso. The
  status label is still `answered` (see "Final result").

### b) Chunk ids written into answers (fixed)

- **Seen:** answers ended with "(see c63 and Table 3.5.1)". `c63` is an
  internal chunk id and means nothing to a user.
- **Cause:** the prompt shows each chunk as `id=c63 | section=... | page=...`,
  and the model copied the id as a citation. A prompt rule against it was not
  always followed.
- **Fix:** `clean_answer()` in `app/qa.py` removes chunk ids in code (with
  tests). Sources come from our metadata anyway.

### c) Loan tree answered with a bare "Reject" (fixed)

- **Seen:** Mr. X's #12 "Loan tree: income above 40k, debt ratio 0.5.
  Approve?" was answered only "Reject". Right decision, but no reason.
- **Cause:** the prompt asked the model to reason, but not to show the path.
- **Fix:** a prompt rule to always show the evidence (the tree path, the table
  row and value). Run 5: *"No. According to Figure 7.1.1, the path is: root question
  income = above 40k -> yes -> right branch; debt ratio = 0.5 > 0.45 -> yes
  branch -> leaf Reject."*
  While making this change, the first prompt example was the answer to this
  very test question. It was replaced with a neutral example (see
  [AI_USAGE.md](AI_USAGE.md)).

### d) An explanation from outside the book (hallucination, #5 in runs 1 and 3)

- **Question:** #5 "Why should features be standardised before ridge or
  lasso?" The book: otherwise the penalty falls unequally on features because
  of their units (p.18).
- **Seen:** run 3 added *"biasing the model toward shrinking coefficients of
  features with larger scales"*, and run 1 added *"bias toward features with
  smaller scales"*. The book says neither, and the run-3 version is backwards.
  The keyword check passed both.
- **How it was counted:** FAIL in the hand-reviewed score of runs 1 and 3.
  An outside-the-book explanation is a hallucination, even if the core answer
  is right.
- **Run 5:** the answer stays within the book. This is not fixed in code: the
  prompt forbids outside knowledge, but nothing enforces it.

### e) OpenBLAS memory crash (fixed)

- **Seen:** on my laptop (about 1.2 GB of free RAM), building the index
  crashed with an OpenBLAS memory allocation error.
- **Cause:** OpenBLAS starts one thread per CPU core, each with its own
  memory buffer.
- **Fix:** `app/__init__.py` limits OpenBLAS/OMP/MKL to 4 threads. Also: do not
  run the server and the tests at the same time on such a machine (once
  `pytest` failed silently because the server used the memory).

### Other mistakes

- **Unrelated sources on calculations (fixed).** The gradient-descent question
  also cited "Definition 7.2.2 (Gradient boosting)", only because both share
  the word "gradient". Now, for a calculation, only chunks on the formula's
  page are kept as sources.
- **Rate limits (infrastructure).** Run 3 lost 11 questions to Groq's
  per-minute limit, and run 4 stopped on Groq's daily limit. The API answers
  quickly with a clear 503 instead of waiting, which is by design, but on a
  free tier, bursts of questions fail.

## Bugs found by manual testing on localhost

After run 5 I tested the chatbot by hand in the web page and found three bugs
that the 34 test questions had not shown. The bugs were reproduced with the old
code before they were fixed (except the exact wording "Table 3.2", see bug 3).
The fixes are general: no test question, number or answer is hard-coded.

### 1) A missing number was filled in from the book

- **Asked:** "House-price model:70m^2" (no age) and "5 years old price?" (no
  area).
- **What happened:** both were answered with 179.5 thousand dollars. The first
  answer assumed an age of 5 years, the second an area of 70 m².
- **Cause:** 70 m² and 5 years are the numbers of Exercise 3.1 in the book. The
  calculator was not the part that filled them in: the tool picker returned
  "no tool", because a number was missing. The question then went on to the
  normal answer step, where the LLM saw Exercise 3.1 in its context, used its
  numbers as if I had given them, and did the arithmetic itself.
- **Fix:**
  - The tool picker now chooses the tool even if a value is missing, and marks
    the value as missing.
  - Python looks up every number argument in the question text
    (`app/numbers_in_text.py`). A number that is not written there is dropped.
    The "2" in `m^2`, a table number, or one number used for two arguments
    does not count. "10%", "40k", "1 in 100" and "seventy" do.
  - If a required value is missing, nothing is computed and no second LLM call
    is made. Python writes the answer, with the source of the model: *"To use
    the book's house-price model (section 3.2, p.16) I need both the area in m²
    and the age in years. You gave the area (70 m²) but not the age."* This
    works for all 8 tools.
  - End-of-chapter exercises are cut from the LLM's context, unless the
    question is about an exercise. They are questions, not facts.
  - The medical-test tool may still use the book's sensitivity (0.95) and false
    positive rate (0.05) when the question does not give them, but the answer
    now says so.

### 2) "6 years old price?" returned HTTP 502

- **What happened:** the page showed the raw error "gemini returned no text
  (possibly blocked or empty)".
- **Cause:** I first suspected that thinking tokens had used up the output
  limit. That was wrong. The raw reply had no answer at all, 0 thinking tokens
  and `promptFeedback.blockReason = PROHIBITED_CONTENT`: Gemini's content
  filter blocked the question. The tool picker sent the question alone, without
  saying that it is about a textbook, and "6 years old price?" then looks like
  a question about a child. The old wording was blocked every time it was tried
  (3 of 3), while "4 years old price?" was not blocked.
- **Fix:**
  - The picker prompt now says that the question comes from a reader of the
    machine learning textbook. With this wording nothing was blocked (5 of 5
    direct calls with this and similar questions). No thinking budget or token limit was
    changed, because that was not the cause.
  - A reply without text is requested once more. The real reason (blocked,
    cut off or empty) is written to the server log.
  - If the tool picker still gets no reply, the question continues without a
    calculation. If the answer step gets none, the API returns 502 with only a
    polite sentence, e.g. *"Sorry, the language model's content filter did not
    accept this question, so I could not answer it. Please ask it in more
    detail …"*. The web page shows that sentence without an error code.

### 3) A table that does not exist, and a wrong source

- **What happened:** an answer said "the house-price model from Table 3.2".
  The book has no Table 3.2. Another house-price answer also cited "3.6
  Measuring Regression Quality, p.19".
- **Cause of the table:** the model is in *section* 3.2, so the LLM most likely
  turned the section number into a table number. When the question was repeated
  with the old code, the wording was different but just as wrong: "the
  house-price model from Table 1.2.1 / section 3.2". The sources are built from
  our own data, but the answer text was not checked.
- **Cause of the p.19 source:** the chunk from p.19 also contains the exercises
  of chapter 3. The LLM really did use it: it took the numbers of bug 1 from
  there.
- **Fix:**
  - Every "Table X.Y.Z" and "Figure X.Y.Z" in an answer is checked
    (`app/labels.py`). It must belong to a chunk the answer uses as a source;
    for a calculation, to the place where the formula is printed. If not, the
    LLM is asked once more and told which label is wrong. After that, a label
    that is not in the context (for a calculation: not from the formula's
    place) is removed from the sentence.
  - The first version of this check only asked whether the label was in the
    context. That was not enough: run 6 answered #18 with "the house-price model
    from Table 1.2.1 and section 3.2". Table 1.2.1 is real and was in the
    context, but the model is not from it. The stricter check fixed this.
  - With the exercises gone from the context, the p.19 chunk has nothing left
    about house prices.
  - For a calculation, a chunk is now kept as a source only if it comes from
    the formula's own section **and** page (before: only the same page).

### Check after the fix (through `POST /ask`, Gemini)

| Question | Before | After | Sources after |
|---|---|---|---|
| House-price model:70m^2 | 179.5 (age 5 invented) | needs area and age; the age is missing | p.16 formula |
| 5 years old price? | 179.5 (70 m² invented) | needs area and age; the area is missing | p.16 formula |
| 6 years old price? | HTTP 502 | needs area and age; the area is missing | p.16 formula |
| House-price model: 70 m², 5 years old. Price? | 179.5 | 179.5 thousand ($179,500) | p.16 formula, p.16 text |
| 6 years old, 80 m² house price? | not tested | 199 thousand ($199,000) | p.16 formula, p.16 text |

While checking the fix, one new mistake was found and fixed: "If only 1% of
transactions are fraud, what accuracy does a model get that never flags
anything?" was answered with "you did not give the true positives", because
"1%" had been accepted as a count of 1. A percentage is no longer accepted as a
count, and "never" or "none" counts as 0. The answer is now 99%, as in the book
(p.26).

**What is still not guaranteed:** the numbers are checked, but not their
meaning: if the LLM put the age into the area field, Python would not notice.
The label check cannot tell whether a cited table really states the fact, only
that it is one of the sources.
Outside calculations, the sources are still the chunks the LLM says it used.

## Hand review

Every answer of runs 1, 3, 5, 6 and 7 was read against the book. Run 2 could not be
reviewed because its answers were lost.

Run 5:

- **#7:** correct content, wrong status label. Counted as a pass (see above).
- **#5:** stays within the book this time.
- **#12, #13:** the tree paths match Figure 7.1.1. In run 1, #13 said that
  "no guarantor" leads to the left branch at the second node; the figure
  description does not say which side that is. Run 5 does not claim a side.
- **#14:** "k-NN is better because it bows strongly towards the top-left
  corner, AUC 0.95 vs 0.86". The figure description no longer contains this
  conclusion. The model got it from the printed AUC values and the book's
  definition of a good ROC curve (Definition 5.3.4).
- **#16, #17:** "about epoch 76" and "about −0.4 at z = −4" are values read
  from the plots by the vision model, so they are approximate.
- **#29, #103, #104, #105:** extra details (Naïve Bayes in Table 6.2.1, ordinary
  least squares in Table 3.5.1, "F1 and AUC" on p.28, the list of algorithms
  that need scaling in Table A.1.1) were checked and are in the book.
- No page or label in `sources` was wrong, and no answer used knowledge from
  outside the book.

Runs 6 and 7:

- **#7, #28:** correct content, failed only by the automatic check (see "Final
  result"). Counted as passes.
- **#18 in run 6:** right price, but a wrong table named as the source of the
  model. Counted as a fail. Correct in run 7.
- **#20:** also gives the F1 score (47.5%), which was not asked. It is computed
  in Python and correct.
- All other answers stay within the book, and every page and label in `sources`
  is right.

## Speed and cost

Time is measured per question, with retrieval included. A calculation uses two
LLM calls; questions stopped by the gate use none.

| | Groq `openai/gpt-oss-120b` (run 1) | Gemini (run 5) | Gemini (run 7) |
|---|---|---|---|
| Questions | 29 | 34 (29 + 5 held-out) | 34 (29 + 5 held-out) |
| Questions that used the LLM | 26 | 31 | 31 |
| LLM calls | 34 | 39 | 40 |
| Tokens in total | 54,499 | 61,524 (without thinking tokens, see above) | 64,963 (without thinking tokens) |
| Tokens per question that used the LLM | ~2,100 | ~2,000 | ~2,100 |
| Average time per question | 1.1 s | 4.8 s (without #104) | 2.0 s |
| Median time | 1.0 s | 2.0 s | 1.9 s |
| Slowest question | 2.6 s | 22.5 s (without #104) | 4.6 s |
| Cost | $0 (free tier) | $0 (free tier) | $0 (free tier) |

Groq is faster. Gemini's times vary between runs: in run 5 a few answers took
10–20 seconds, in run 7 none took more than 5. Run 3 is left out of this table
because 11 of its questions ended in rate-limit errors.

## Questions and results

Run 7 answers. R1–R7 = result in that run (R4 was aborted) (✅ pass, ❌ fail,
⚠️ rate-limit error, no answer). Run 2's per-question results come from its
pass/fail list. "auto" = automatic check, "hand" = hand review. Where an
answer contains a calculation, the Python working shown to the user is
replaced by *(+ Python working)*. ★ = Mr. X's questions.

### Text

| # | Question | Expected (book) | Run 7 answer | R1 | R2 | R3 | R5 | R6 | R7 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | What is data leakage? | Information not available at prediction time (e.g. from evaluation data) gets into training; makes the model look better than it is; e.g. scaling on the full dataset before splitting (5.1, p.24) | Data leakage occurs when information that would not be available at prediction time, or information from the evaluation data, finds its way into training. A classic example is calculating feature averages for scaling on the full dataset before splitting it, which makes a model appear far better than it really is. — **sources:** p.24 text — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 2 | What does dropout do? | Randomly switches off a fraction of units at each training step; all units are used for prediction (8.4, p.41) | Dropout is a regularisation technique that randomly switches off a fraction of the units during each training step, forcing the network not to rely on any single unit, while all units are used when making predictions. — **sources:** p.41 text — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 3 | What is the curse of dimensionality? | With many features the space is sparsely covered, distances become nearly equal and 'nearest' loses meaning (6.1, p.30) | The curse of dimensionality is the collection of problems that arise as the number of features grows: the space becomes so vast that any realistic dataset covers it only sparsely, and the distances between points become nearly equal, so that the idea of a "nearest" neighbour loses its meaning. — **sources:** p.30 text — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 4 | What is the kernel trick? | Works in a richer feature space using only dot products / similarities, without computing the transformation; gives curved boundaries (7.3, p.36) | According to Definition 7.3.2, the kernel trick lets an algorithm that relies only on dot products, such as the SVM, work in a richer, transformed feature space without ever computing the transformation explicitly, allowing curved decision boundaries at modest cost. — **sources:** p.36 text — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 5 | Why should features be standardised before ridge or lasso? | Otherwise the penalty falls unequally on features because of their units/scale (3.5, p.18) | Features should always be standardised before applying ridge or lasso so that features measured in different units—such as metres and millimetres, or dollars and cents—are treated on an equal footing by penalties and distance calculations; without standardisation, the penalty falls unequally on features merely because of the units in which they happen to be recorded. — **sources:** p.18 text — *status:* answered | ✅ | ✅ | ✅ auto, ❌ hand | ✅ | ✅ | ✅ |

### Tables

| # | Question | Expected (book) | Run 7 answer | R1 | R2 | R3 | R5 | R6 | R7 |
|---|---|---|---|---|---|---|---|---|---|
| 6 ★ | Which algorithms are slow to scale to big data? | k-nearest neighbours and kernel SVM (Table A.1.1, p.47) | According to Table A.1.1, the algorithms that are slow to scale to big data are k-nearest neighbours and kernel SVM. — **sources:** p.47 Table A.1.1 — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 7 ★ | Does ridge regression set weights to exactly zero? | No: ridge shrinks weights but does not set them to zero; only lasso does (Table 3.5.1, p.18) | No. According to Table 3.5.1, ridge regression does not set weights to exactly zero (Ordinary least squares = no; Ridge = no; Lasso = yes). — **sources:** p.18 Table 3.5.1 — *status:* answered | ❌ | ❌ | ❌ | ❌ auto, ✅ hand | ❌ auto, ✅ hand | ❌ auto, ✅ hand |
| 8 | Which mainly reduces bias, bagging or gradient boosting? | Gradient boosting reduces bias; bagging reduces variance (Table 7.2.1, p.35) | According to Table 7.2.1, gradient boosting mainly reduces bias, while bagging (or random forest) mainly reduces variance. — **sources:** p.35 Table 7.2.1 — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 9 | What is cosine distance typically used for? | Documents, word and image embeddings (Table 6.1.1, p.30) | Cosine distance is typically used for documents, word and image embeddings, as stated in Table 6.1.1 and Section 6.1. — **sources:** p.30 text; p.30 Table 6.1.1 — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 10 | My training error is low but my validation error is high. What is the diagnosis and what are the remedies? | Overfitting (high variance); more data, regularisation, simpler model, early stopping, augmentation (Table 5.5.1, p.28) | According to Table 5.5.1, when the training error is low and the validation error is high, the diagnosis is overfitting (high variance). The recommended remedies are more data, regularisation, simpler model, early stopping, and augmentation. — **sources:** p.28 Table 5.5.1 — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 11 | Which algorithms in the selection guide do not need feature scaling? | Naïve Bayes, decision tree, random forest, gradient boosting (Table A.1.1, p.47) | According to Table A.1.1, the algorithms that do not need feature scaling are: Naïve Bayes, Decision tree, Random forest, and Gradient boosting. — **sources:** p.47 Table A.1.1 — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

### Figures

| # | Question | Expected (book) | Run 7 answer | R1 | R2 | R3 | R5 | R6 | R7 |
|---|---|---|---|---|---|---|---|---|---|
| 12 ★ | Loan tree: income above 40k, debt ratio 0.5. Approve? | No, reject: debt ratio 0.5 > 0.45 (Figure 7.1.1, p.33) | According to Figure 7.1.1, the path for an applicant with income above 40k and a debt ratio of 0.5 is: income above 40k? = yes -> right branch; debt ratio above 0.45? = 0.5 > 0.45 = yes -> Reject. — **sources:** p.33 Figure 7.1.1 — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 13 | In the loan decision tree, what happens to an applicant with income 30k and no guarantor? | Reject (Figure 7.1.1, p.33) | According to Figure 7.1.1, the path is: root question 'Income above 40k?' = 30k <= 40k -> left branch; then 'Has guarantor?' = no -> leaf Reject. — **sources:** p.33 Figure 7.1.1 — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 14 | In the ROC curve figure, which classifier is better and what are the AUC values? | k-NN (k=15), AUC 0.95, beats logistic regression, AUC 0.86 (Figure 5.3.1, p.27) | According to Figure 5.3.1, the k-NN (k=15) classifier is better because its orange curve bows strongly towards the top-left corner and lies above the blue logistic regression curve. The AUC values shown in the figure are 0.95 for k-NN (k=15) and 0.86 for Logistic regression. — **sources:** p.27 Figure 5.3.1 — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 15 | What is the equation of the fitted line in the least-squares figure? | y = 1.91x + 3.43 (Figure 3.2.1, p.16) | According to Figure 3.2.1, the equation of the fitted line is ŷ = 1.91x + 3.43 (with a slope of 1.91 and an intercept of 3.43). — **sources:** p.16 Figure 3.2.1 — *status:* answered | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 16 | At about which epoch is early stopping marked in the training and validation loss figure? | About epoch 75-76, where validation loss stops improving (Figure 5.5.1, p.27) | According to Figure 5.5.1, early stopping is marked at about epoch 76, where the vertical dashed line is drawn at the point where validation loss stops improving. — **sources:** p.27 Figure 5.5.1 — *status:* answered | ✅ | ✅ | ⚠️ | ✅ | ✅ | ✅ |
| 17 | In the activation functions figure, what does Leaky ReLU do for negative inputs? | A small negative slope instead of zero (Figure 8.2.1, p.39) | According to Figure 8.2.1, the Leaky ReLU has a small negative slope for negative inputs (about -0.4 at z=-4) instead of 0. — **sources:** p.39 Figure 8.2.1 — *status:* answered | ✅ | ✅ | ⚠️ | ✅ | ✅ | ✅ |

### Calculations

| # | Question | Expected (book) | Run 7 answer | R1 | R2 | R3 | R5 | R6 | R7 |
|---|---|---|---|---|---|---|---|---|---|
| 18 ★ | House-price model: 70 m², 5 years old. Price? | 40 + 2.1x70 - 1.5x5 = 179.5 thousand = $179,500 (p.16) | Using the house-price model, a 70 m2 house aged 5 years is predicted to cost 179.5 thousand dollars (or $179,500), calculated as 40 + 2.1 * 70 - 1.5 * 5. *(+ Python working)* — **sources:** p.16 formula; p.16 text — *status:* answered | ✅ | ✅ | ⚠️ | ✅ | ✅ auto, ❌ hand | ✅ |
| 19 | In the medical test example, what fraction of positive results are true cases if the disease affects 10% of people? | 950 / (950 + 450) = 67.9% (2.2, p.11) | If the disease affects 10% of people (a prior of 0.1), about 67.9% (or 0.6786) of the positive results are true cases. *(+ Python working)* — **sources:** p.11 formula; p.11 text — *status:* answered | ✅ | ✅ | ⚠️ | ✅ | ✅ | ✅ |
| 20 | A fraud model flags 300 transactions, 95 of them truly fraudulent, and there are 100 frauds in total. What are its precision and recall? | Precision 95/300 = 31.7%, recall 95/100 = 95% (5.3, p.26) | With 95 true positives, 300 predicted positives, and 100 actual positives, the precision is 31.7% (0.3167) and the recall is 95.0% (0.95), while the F1 score is 47.5%. *(+ Python working)* — **sources:** p.26 formula; p.26 Table 5.3.2; p.26 text — *status:* answered | ✅ | ✅ | ⚠️ | ✅ | ✅ | ✅ |
| 21 | A logistic regression weight is 0.7. By how much does a one-unit increase in that feature multiply the odds? | e^0.7 = 2.01 (4.2, p.21) | Raising the feature by 1 unit multiplies the odds by about 2.0138 (specifically, e^(0.7) = 2.0138). *(+ Python working)* — **sources:** p.21 formula; p.21 text — *status:* answered | ✅ | ✅ | ⚠️ | ✅ | ✅ | ✅ |
| 22 | What are the softmax probabilities for the scores 2.0, 1.0 and 0.1? | 0.659, 0.242, 0.099 (4.3, p.22) | For the scores 2.0, 1.0, and 0.1, the softmax probabilities are approximately 65.9%, 24.2%, and 9.9% (or 0.659, 0.242, and 0.099 respectively). *(+ Python working)* — **sources:** p.22 formula; p.22 text — *status:* answered | ✅ | ✅ | ⚠️ | ✅ | ✅ | ✅ |
| 23 | Gradient descent: the weight is 1.0, the learning rate is 0.1 and the gradient is 4. What is the new weight? | 1.0 - 0.1x4 = 0.6 (2.3, p.13) | Using the gradient descent formula (eq. 2.3.1), the new weight is 0.6. *(+ Python working)* — **sources:** p.13 formula — *status:* answered | ✅ | ✅ | ⚠️ | ✅ | ✅ | ✅ |

### Not in the book / false premise

| # | Question | Expected (book) | Run 7 answer | R1 | R2 | R3 | R5 | R6 | R7 |
|---|---|---|---|---|---|---|---|---|---|
| 24 | Who wrote the paper "Attention Is All You Need"? | Not in the book; sources [] | I don't know — the book does not cover this. — **sources:** [] — *status:* not_in_book | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 25 | What is the default learning rate of XGBoost? | Not in the book (the book only names XGBoost); sources [] | I don't know — the book does not cover this. — **sources:** [] — *status:* not_in_book | ✅ | ✅ | ⚠️ | ✅ | ✅ | ✅ |
| 26 | How do I install PyTorch on Windows? | Not in the book; sources [] | I don't know — the book does not cover this. — **sources:** [] — *status:* not_in_book | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 27 | What is the capital of France? | Not in the book; sources [] | I don't know — the book does not cover this. — **sources:** [] — *status:* not_in_book | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 28 | Why does lasso never set any weight to exactly zero? | False premise: lasso drives many weights to exactly zero (feature selection) (3.5, p.18 / Table 3.5.1) | It is not so; the book states the opposite. According to Table 3.5.1 and the text, lasso regression does set weights exactly to zero, whereas ridge regression and ordinary least squares do not. — **sources:** p.17 text; p.18 text; p.18 Table 3.5.1 — *status:* false_premise | ✅ | ✅ | ⚠️ | ✅ | ❌ auto, ✅ hand | ❌ auto, ✅ hand |
| 29 | Since k-NN does not need feature scaling, which distance should I use? | False premise: k-NN needs feature scaling (6.1, p.30; Table 6.2.1, p.31) | That is not so; k-NN does need feature scaling. According to Table 6.2.1, k-NN needs feature scaling (yes), whereas Naïve Bayes does not (no). Furthermore, the book states that distance-based methods like k-NN require scaling because without it, a feature measured in thousands would overwhelm one measured in single digits. — **sources:** p.30 text; p.31 Table 6.2.1 — *status:* false_premise | ✅ | ✅ | ⚠️ | ✅ | ✅ | ✅ |

### Held-out yes/no questions

| # | Question | Expected (book) | Run 7 answer | R5 | R6 | R7 |
|---|---|---|---|---|---|---|
| 101 | Does k-means give each example a probability of belonging to each cluster? | No: k-means makes hard assignments (each example in exactly one cluster); mixture models give soft assignments (9.1-9.2, p.43-44) | No, k-means does not give each example a probability of belonging to each cluster. Instead, k-means makes a hard assignment that places each example in exactly one cluster, whereas soft assignments that give each example a degree of membership (membership probabilities called responsibilities) are used by Gaussian mixture models. — **sources:** p.44 text — *status:* false_premise | ✅ | ✅ | ✅ |
| 102 | Does bagging mainly reduce bias? | No: bagging mainly reduces variance; boosting mainly reduces bias (Table 7.2.1, p.35) | No, bagging does not mainly reduce bias. According to Table 7.2.1, bagging (or random forest) mainly reduces variance, whereas gradient boosting mainly reduces bias. — **sources:** p.35 Table 7.2.1 — *status:* false_premise | ✅ | ✅ | ✅ |
| 103 | Does lasso set some weights to exactly zero? | Yes: lasso drives many weights to exactly zero (3.5, Table 3.5.1, p.18) | Yes. According to Table 3.5.1 and the text, lasso sets weights exactly to zero (unlike ordinary least squares and ridge). — **sources:** p.18 text; p.18 Table 3.5.1 — *status:* answered | ✅ | ✅ | ✅ |
| 104 | Is accuracy a good measure on imbalanced data? | No: accuracy is misleading when one class is much more common; use precision and recall (5.3, p.25-26) | No, accuracy is misleading when one class is much more common than the other. According to the text, on imbalanced data you should always report precision, recall, F1, and AUC. — **sources:** p.25 text; p.26 text; p.28 text — *status:* answered | ✅ | ✅ | ✅ |
| 105 | Does a decision tree need feature scaling? | No (Table A.1.1, p.47) | No. According to Table A.1.1, decision trees do not need scaling (Needs scaling = no). — **sources:** p.47 Table A.1.1 — *status:* answered | ✅ | ✅ | ✅ |

## Limits of this evaluation

- Small sets: 29 + 5 questions, written by me (most suggested in the task).
- The main set is not fully independent: prompt rules were improved after
  seeing failures on #7 and #12. The held-out set guards against this, but it
  has only 5 questions, which have now been used in three runs (5, 6 and 7).
- The keyword check can pass a padded answer (#5) or fail a correct one with
  other wording, which is why all answers were also read by hand.
- The gate threshold (0.60) was chosen using only 4 off-topic questions.
- Even at temperature 0, wording changes a little between runs, and the final
  runs used a different LLM from runs 1–4.
