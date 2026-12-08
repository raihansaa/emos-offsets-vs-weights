
# A24 — does T rank beyond recognisability? Recorded 15 October 2026 BEFORE A23's round 1 is scored

Approved by the authors on 15 October 2026, as drafted, before it was frozen and before any
score involving REC existed. `src/tds_a23.py score-a24` refuses to run until this text is
copied to `outputs/final/A24_protocol.md`.

## Why

A23's P2 sets the intended-category recognizer (REC) against the rating read-outs head to
head. It does not ask what a reviewer will ask first: whether a target-specific read-out
carries any within-target ranking information beyond the recognizer's p(target | clip). This
entry registers one statistic for that question before any score involving REC exists.

Like A23, it is post-hoc: T, INT and the labels were scored under A21 and A22. Chronology,
stated exactly: A23 was frozen on 15 Oct 2026; its `predict --part rec`, `--part swap` and
`--part small` and P4's `nl` have all run and written their predictions; no A23 statistic has
been computed on a real label, and nothing involving REC has been scored. Read so far: the
penalties REC chose (from intended labels alone) and P4's selection tables (inner scores on
training folds only). The A24 step was added to `src/tds_a23.py` before A23's round-1 hashes
were taken; it passed the self-test (two new checks: its resampler reproduces A22's
fold-stratified bootstrap, and its partial correlation equals the correlation of rank
residuals) and a dry run on synthetic labels.

## What is fixed

| component | decision |
|---|---|
| statistic | inside each scoring group, the partial Spearman correlation of the human score y with T's prediction, controlling for REC's score: rho(y, T \| REC) = (r_yT - r_yR r_TR) / sqrt((1 - r_yR^2)(1 - r_TR^2)), every r the Pearson correlation of average ranks. Beside it rho(y, REC \| T), and the same pair with INT in place of T |
| pairing | T (or INT) and REC from the same encoder; REC is A23's score, p(target \| clip), with p(neutral) + p(calm) for RAVDESS neutral and calm clips |
| groups | VoiceMOS: each target emotion over the 2,731 evaluation utterances, A21's eligibility (at least 30 utterances, more than five distinct labels); all systems, and without sys010 beside it. RAVDESS and CREMA-D: each emotion inside each outer fold, A22's eligibility (at least 10 clips, more than five distinct rates) |
| aggregation | VoiceMOS: the mean over eligible emotions. External: the mean over eligible emotions inside a fold, then over folds |
| predictions | T and INT as registered under A21 and A22, REC as written by A23's round 1; nothing is refitted |
| uncertainty | the registered resamples: VoiceMOS A21's hierarchical bootstrap (systems, then utterances), external A22's actor bootstrap stratified by fold; B = 4000, `RandomState(0)`, 95% percentile intervals. Encoder mean: the mean of the two encoders' values inside each replicate |
| undefined | a group whose partial is undefined (a zero denominator or an undefined correlation) is counted and left out, never replaced |
| code and order | `src/tds_a23.py score-a24`, once, after A23's round-1 hashes stand in the log and A23's `score` has run; it refuses a second run and any file changed since those hashes |

## Reading rule, fixed now

- **T ranks beyond recognisability** on a corpus if and only if the encoder-mean
  rho(y, T | REC) has its 95% interval above zero (VoiceMOS: all systems; external:
  fold-wise).
- If it does not on VoiceMOS, the letter says that target-specific slopes are not shown to
  add within-target ranking information beyond recognition confidence, beside A23's
  recognizer rule.
- rho(y, REC | T) is reported whichever way it falls; if both partials are above zero, the
  two carry complementary information. INT's pair is reported beside T's.
- Nothing here changes an A20-A23 endpoint, rule or the A22 branch.

## What it cannot establish

- A partial rank correlation removes REC's monotone linear association with the ranks; it
  does not exclude every way in which recognition could account for T.
- REC is one recognizer, multinomial logistic regression on the A21 features. A stronger
  recognizer could explain more.
- Post-hoc on data whose labels were inspected or scored before: it can show plausibility,
  not confirm. A confirmatory claim needs fresh data.

## Execution

```powershell
cd C:\Users\Raihan\Desktop\vmc
python -I src\tds_a23.py hash        # A23 round 1 -> outputs\final\HASHES_A23_R1.md, appended to the log
python -I src\tds_a23.py score       # A23 round 1, once
python -I src\tds_a23.py score-a24   # this entry, once -> outputs\final\results\A24_RESULTS.md
```
