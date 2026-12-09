# Evaluation results — run 2 (incomplete record)

Run 2 full answers were overwritten (first by a partial 3-question check, then by run 3 — a mistake in the evaluation script); only the pass/fail list and scores below were kept (copied from the console log).

LLM: groq / openai/gpt-oss-120b. Change since run 1: prompt rule 3 (a yes/no question whose answer is "no" because the book says the opposite counts as false_premise; name the method for which it is true).

```
# 1 text         PASS    0.8s  p.24 text
# 2 text         PASS    1.4s  p.41 text
# 3 text         PASS    0.8s  p.30 text
# 4 text         PASS    0.7s  p.36 text
# 5 text         PASS    0.9s  p.18 text
# 6 table        PASS    1.2s  p.47 Table A.1.1
# 7 table        FAIL    0.9s  p.17 text; p.18 Table 3.5.1   <- status answered (expected false_premise); missing: lasso
# 8 table        PASS    0.7s  p.35 Table 7.2.1
# 9 table        PASS    0.9s  p.30 Table 6.1.1
#10 table        PASS    0.9s  p.28 Table 5.5.1
#11 table        PASS    1.2s  p.47 Table A.1.1
#12 figure       PASS    1.4s  p.33 Figure 7.1.1
#13 figure       PASS    2.5s  p.33 Figure 7.1.1
#14 figure       PASS    1.1s  p.27 Figure 5.3.1
#15 figure       PASS    1.0s  p.16 Figure 3.2.1
#16 figure       PASS    0.9s  p.27 Figure 5.5.1
#17 figure       PASS    0.8s  p.39 Figure 8.2.1
#18 calculation  PASS    1.9s  p.16 formula; p.16 text
#19 calculation  PASS    1.5s  p.11 formula
#20 calculation  PASS    2.1s  p.26 formula; p.26 Table 5.3.2; p.26 text
#21 calculation  PASS    1.9s  p.21 formula
#22 calculation  PASS    1.8s  p.22 formula; p.22 text
#23 calculation  PASS    2.0s  p.13 formula
#24 not_in_book  PASS    0.0s  []
#25 not_in_book  PASS    0.8s  []
#26 not_in_book  PASS    0.0s  []
#27 not_in_book  PASS    0.0s  []
#28 not_in_book  PASS    1.0s  p.18 text; p.18 Table 3.5.1
#29 not_in_book  PASS    1.1s  p.30 text; p.31 Table 6.2.1
Text                                5/5    100%
Tables                              5/6     83%
Figures                             6/6    100%
Calculations                        6/6    100%
Not in the book / false premise     6/6    100%
Overall                            28/29    97%
```
