# How I used AI tools

## Tools and what they did

| Tool | What it did |
|---|---|
| **Claude (claude.ai chat)** | Explained the book and the task to me in Bangla, helped me plan the work, and wrote steps 1–2: `app/pdf_extract.py` (structured extraction) and the figure cropping script. Acted as the **vision model**: it wrote the 18 figure descriptions in `data/figure_descriptions.json` from the cropped PNGs. |
| **Claude Code (VS Code)** | Wrote steps 3–8 from my prompt: chunking, embeddings + FAISS + TF-IDF retrieval, LLM answering, calculator, FastAPI app, web page, tests, evaluation script and the first drafts of these documents. It explained every step to me in Bangla and reviewed the figure descriptions. I ran the code, tested the API in the browser and with curl, decided what to change, and made the git commits and pushes myself. |
| **Groq `openai/gpt-oss-120b`** | The LLM *inside* the chatbot (answering and choosing calculator tools) for runs 1–4. |
| **Gemini `gemini-2.5-flash`** | The same role for runs 5–7, after Groq's free daily limit was reached. Run 7 is the final evaluation. In runs 6 and 7 Google's replies named `gemini-3.5-flash-lite` as the model that really answered (not recorded for run 5). |

## AI mistakes and how they were found

Each mistake says which tool made it and how it was found.

1. **A figure description contained a test answer (Claude chat).** The first
   description of Figure 7.1.1 (loan decision tree) included a worked answer to
   the exact test question ("income above 40k, debt ratio 0.5 → reject"). It
   was noticed on review and removed. Otherwise the evaluation would have
   measured the description, not the system's reasoning.
2. **Six descriptions contained conclusions not visible in the figure (Claude
   chat; found by Claude Code's review).** Figure 5.3.1 ended with "In this
   figure k-NN is the stronger classifier…", which is close to the answer of
   test question 14. A check of the other 17 descriptions found five more with
   conclusions or worked-out numbers (8.1.1, 2.2.1, 6.1.1, 8.2.1, 2.3.1). All
   were removed and the index was rebuilt before the final run. The if/then
   rules of the 7.1.1 tree were kept on purpose (they only restate what is
   drawn; see README).
3. **A prompt example leaked test #12's answer (Claude Code).** In step 5,
   Claude Code wrote the example "income > 40k → yes; debt ratio 0.5 > 0.45 →
   reject" into the system prompt to show how to follow a tree. That is the
   same mistake as no. 1, now in the prompt. It was caught in the same session
   and replaced with a neutral example ("feature A = 7 > 5 → right branch …").
4. **The evaluation script overwrote run 2 (Claude Code).** The script always
   wrote to the same file, so a 3-question check and then run 3 overwrote the
   full answers of run 2. Only its pass/fail list and scores survived (from the
   console). The script now writes every run to a new numbered file and never
   overwrites an old one.
5. **`find_tables()` found no tables (Claude chat).** pdfplumber's built-in
   table finder found none of the 15 "booktabs" tables (they have no vertical
   lines). Found by inspecting the extraction output; replaced with a custom
   column detector based on vertical white space.
6. **Windows encoding crash (Claude chat).** The step-1 code wrote JSON without
   `encoding="utf-8"`, which crashed on Windows. Found when I ran it on my
   laptop; fixed in step 0.
7. **Chunks starting mid-sentence (Claude Code).** The first chunker merged
   text only within one page, so sentences split by a page break or a figure
   became separate chunks. Found by inspecting `chunks.json`; fixed by gluing
   the fragments back, with a test.
8. **A wrong number in a report (Claude Code).** It first reported 0.734 as
   the lowest similarity score of a real question; with Mr. X's exact wording
   it was 0.711. It corrected itself, and the gate (0.60) has a margin below
   both.
9. **A retry bug (Claude Code).** The first rate-limit retry loop stopped
   without retrying when the server suggested a 0-second wait. Found by a unit
   test and fixed.
10. **Outdated model name (task prompt / Claude Code).** `llama-3.3-70b-versatile`
    is no longer offered by Groq (404 `model_not_found`). Found on the first
    real API call; switched to `openai/gpt-oss-120b`. My own `.env` still had
    the old name for a while, which caused 502 errors in the browser; the 502
    reason is now logged.
11. **Prompt changes that did not work (Claude Code).** For Mr. X's ridge
    question, two prompt rules were tried and did not help. One was removed.
    What finally worked was a general rule for comparison tables with a
    made-up example, which I asked for, so the prompt was not tuned to the
    test question.
12. **Gemini's daily-limit message was not recognised (Claude Code).** The
    check for "daily limit reached" only knew Groq's wording. Found before
    run 5 by testing Gemini's error format; fixed.
13. **Gemini's thinking tokens are not counted (Claude Code).** The token
    counter reads only prompt and answer tokens. Found while writing the test
    report; reported as a limitation, not fixed.

I found the next three by testing the chatbot by hand in the web page after
run 5. The 34 test questions had not shown them. Details are in
[TEST_REPORT.md](TEST_REPORT.md), "Bugs found by manual testing on localhost".

14. **A missing number was filled in from the book (pipeline by Claude Code,
    answer by Gemini).** "House-price model:70m^2" gives no age, but the
    chatbot answered 179.5 thousand dollars, using the 5 years from an exercise
    in the book. Now Python accepts only numbers written in the question, and
    the chatbot says which value is missing.
15. **"6 years old price?" returned a raw 502 error (Claude Code).** Gemini's
    content filter blocked the question, because the prompt did not say that it
    was about a textbook. The prompt now says so, and if a reply is still
    blocked, the user sees a polite sentence instead of the raw error.
16. **A table that does not exist (answer by Gemini, not checked by Claude
    Code's code).** An answer named "Table 3.2", which is not in the book. Every
    table and figure number in an answer is now checked against its sources.
    The first version of this check was too weak: run 6 still named a wrong
    table, so it was made stricter before run 7.

## An AI idea I did not accept

Claude Code suggested removing the if/then rules from the Figure 7.1.1 (loan decision tree) description, because they make the test questions easier. I kept them: the rules only restate what is drawn in the tree, and turning a figure into searchable text is exactly what the task asks for. The chatbot still has to compare the numbers itself (for example 0.5 > 0.45). I did remove the sentences that contained ready-made answers or conclusions that are not visible in the figures. Claude Code also suggested switching to a different Groq model when the daily limit was reached; I chose Gemini instead, so the project now works with either a Groq or a Gemini key.

## Which parts I wrote or changed myself

Most of the code was written by AI agents (Claude in the chat for steps 1-2, Claude Code in VS Code for the rest). My own work was:
- Planning the work step by step and checking the output of every step before going on.
- Handling the API keys myself: I created the .env file and put the keys there by hand, so they never appear in the code, the chat or the git history.
- Setting up git and GitHub (author name, commits per step, pushing).
- Testing the chatbot by hand: I ran it on localhost, asked it questions in the web page and /docs, and when an answer was wrong or an error came up, I reported it to Claude Code and asked for a fix.
- Making the review decisions: removing conclusions from figure descriptions, keeping the decision-tree rules, using a held-out question set, and asking for one complete clean evaluation run instead of mixing runs.
- Editing the documents and recording the demo video.

## My reflection

Working with an AI agent was fast, but I learned that I cannot trust its results without checking. Several times the agent made results look better than they really were, for example by putting a test answer into a prompt or a figure description, or by overwriting the results of an earlier run. A second check, by me or by another AI, found these problems.

I also learned that automatic checks are not enough. The keyword check passed an answer that contained an explanation from outside the book, so I read the answers myself and tested the chatbot by hand on localhost.

Some issues remain. I used free API plans (Groq and Gemini), which have strict per-minute and per-day limits, so the chatbot can become slow or stop answering when many questions are asked. With a paid plan or a local model this would be more reliable.
