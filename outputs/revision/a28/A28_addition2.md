# A28 addition 2 — the SD of the intercept-removed pooled RAVDESS contrast, drafted 29 October 2026 BEFORE anything under it runs

Status: FROZEN on 29 October 2026 at 04:40. Approved by Md Raihan on 29 October 2026 with the message "approval of A28 addition 2, which would add an SD to the RAVDESS intercept check. add". Written and frozen by the AI assistant at that instruction. Nothing under this addition had run when it was frozen.

## Why

A review of the revised letter (29 October) asked for the corrected pooled RAVDESS contrast to be reported numerically,
with its paired bootstrap SD. The letter currently says only that subtracting the training intercept "made the pooled
RAVDESS contrast positive". The archived value is +0.1174 [+0.0513, +0.1994] (`outputs/final/results/r1_p1.csv`, line 22,
from A23). Its replicate array was never saved, and A28 did not replay it.

What was subtracted is confirmed from the code. `tds_a23.training_intercepts` subtracts, from each held-out prediction of
U+E, T and INT, the mean outer-training recognition rate of the clip's intended emotion; for U it subtracts the mean over
all clips. Only the outer-training labels of each fold are used, and nothing is refitted.

## What runs

The three RAVDESS rows of `r1_p1.csv` with support "registered" and view "pooled, training intercept removed", for INT −
(U+E): WavLM (line 20), HuBERT (line 21) and the encoder mean (line 22).

The replay is A23's `score_external` for RAVDESS, exactly:
- **Rows.** The included clips of `labels_ravdess.csv`.
- **Columns, in A23's order.** The eight linear read-outs; the same columns standardized inside each test fold × emotion;
  the eight columns minus `training_intercepts`; then REC-I for each encoder.
- **Bootstrap.** `tds_external.per_group` and `tds_external.actor_boot`, with the pooled grouping (at least 30 clips, more
  than five distinct rates), `RandomState(0)` and B = 4,000. This is the same actor stream A28 already replayed exactly
  for the pooled RAVDESS row.
- **Contrast.** `tds_external.paired` for each encoder, then the mean over the two encoders inside each replicate.

The gate, outputs and SD definition are A28's. Observed value, interval ends and fraction above zero must match the
archive within 1e-12, and the valid replicate count must match exactly. The SD has ddof = 1. The replicate arrays are
saved.

## Label reads and code

- RAVDESS recognition rates (`y` of `outputs/tds/phase3/labels/labels_ravdess.csv`), already read by A22, A23 and
  A28's score. No VoiceMOS label is read.
- A new script, `src/tds_a28_add2.py`, with `dryrun` (synthetic rates), `hash` and a single locked `score`, so that the
  hashed `src/tds_a28.py` stays unchanged. The outcome is appended to the amendment log.

## What it can change in the letter

If the gate passes, Section IV can say: "subtracting ... changed the pooled RAVDESS contrast from −0.203 (0.047) to
+0.117 ([SD])". If the gate fails, the letter keeps the qualitative sentence. No other number or claim changes.
