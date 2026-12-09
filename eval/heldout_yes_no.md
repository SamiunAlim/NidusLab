# Held-out yes/no questions (not in eval/questions.json)

Run once by hand after the run 1 → run 2 prompt change (rule 3), to check that
the change does not only fit test question 7 and does not turn correct "yes"
answers into "no". Checked by hand against the book; answers copied from the
console output (groq / openai/gpt-oss-120b).

| Question | Book says | Status returned | Answer (shortened) | Content |
|---|---|---|---|---|
| Does k-means give each example a probability of belonging to each cluster? | No: k-means makes hard assignments; mixture models give soft ones (9.1–9.2) | answered | "No. … k-means makes a hard assignment, placing each example in exactly one cluster, unlike soft-assignment methods …" (p.43, p.44) | correct |
| Does bagging mainly reduce bias? | No: bagging reduces variance, boosting reduces bias (Table 7.2.1) | false_premise | "No. According to Table 7.2.1, bagging … mainly reduces variance, not bias. Boosting, by contrast, mainly reduces bias." (Table 7.2.1, p.35) | correct |
| Does lasso set some weights to exactly zero? | Yes (3.5, Table 3.5.1) | answered | "Yes. … lasso regression tends to drive many weights to exactly zero …" (p.18, Table 3.5.1) | correct |
| Is accuracy a good measure on imbalanced data? | No: misleading (5.3) | answered | "No. … accuracy is easy to understand but misleading when one class is much more common …" (p.25, p.26) | correct |
| Does a decision tree need feature scaling? | No (Table A.1.1) | answered | "No, a decision tree does not need feature scaling; Table A.1.1 lists 'Needs scaling = no' …" (Table A.1.1, p.47) | correct |

Result: content correct 5/5 with correct sources; the "yes" question stayed
"yes". But the status of "no" answers is inconsistent (1× false_premise,
3× answered), so the rule 3 change did not make the model treat these
questions consistently.
