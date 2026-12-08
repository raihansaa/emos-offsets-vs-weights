# A28 addition 5 — the recognizer on the development partition, and SDs for the recognizer, nonlinear and swap comparisons, drafted 29 October 2026 BEFORE anything under it runs

Status: FROZEN on 29 October 2026 at 23:41. Approved by Md Raihan on 29 October 2026 in reply to the draft
(`A28_addition5_draft.md`) and three questions:
- "Approve Parts 1 + 2 (Recommended)";
- for where the numbers go: "In Section IV's text (Recommended)";
- for the nested cross-validation: "Draft it". That becomes a separate draft, A28 addition 6, which does not run under
  this addition.

Part 3 (REC-L selected by R_target) is therefore not part of this addition. Written and frozen by the AI assistant at
that instruction. Before freezing, the assistant fixed the exact code paths (below) after reading the original scorers.
Nothing under this addition had run, and no development REC-L value or new SD had been computed or seen, when it was
frozen.

## Why

Section IV reports three comparisons in words only, which a reader cannot review: "INT − REC-L led to the same three
conclusions", the T read-out swap (A23.1) and the retuned shared nonlinear read-out (A23 P4). Their estimates and 95%
intervals are archived, but A28 replayed none of them, so there are no SDs. REC-L was never run on the development
partition: A25 (15 October) predates A26 (20 October), and A26 re-ran nothing from A20 to A25.

## Status of the analysis

Post hoc. Part 1 replays archived estimates and adds SDs; Part 2 is a new computation specified after the primary
results were scored. The letter's rule applies: a comparison whose 95% percentile interval includes zero "did not
establish a difference".

## What runs

### Part 1: SDs for archived comparisons (evaluation and acted-corpus labels; no development label)

- **VoiceMOS evaluation, all systems, on one stream.** A28's columns (`tds_a28.cols_a25`) are combined with A23 P4's
  `NL-(U+E)` and `NL-INT` columns (`outputs/final/preds/nl4_voicemos_{enc}.csv`), using `tds_phase1.metrics` and
  `tds_phase1.boot` at RandomState(0), B = 4,000. Quantities:
  - INT − REC-L (A25.1), per encoder and encoder mean;
  - REC-L's own R_target per encoder (A25 absolute rows);
  - its encoder mean, which has no archived row and is the mean of the two encoders' replicate values;
  - T − NL4-(U+E) and INT − NL4-(U+E) (A23 P4).
- **The swap statistic on VoiceMOS** (A23.1): the T-swap block (`tswap_voicemos_{enc}.csv`, emotion order Neutral,
  Angry, Happy, Sad, Surprise), with `tds_external.per_group` at minimum 30 and `tds_a23.swap_stat`. The resamples are
  `tds_a23.vm_resamples` at RandomState(0), the stream `boot` consumes. Per encoder, plus the encoder mean.
- **Acted corpora, fold-wise, on one stream.** `cols_a25` with the P4 columns and the T-swap block, using
  `tds_external.by_fold` and `fold_boot` at RandomState(0). Quantities:
  - INT − REC-L and T and INT against NL4-(U+E), each by `fold_paired`;
  - REC-L's R_target by `fold_mean`, as `tds_a23.absolute_rows` takes it;
  - S as the mean over folds of `swap_stat`, as `tds_a23.score_external` takes it.
- **Gate (`score`).** Every replayed row equals its archived row within 1e-12 (`tds_a28.gate`: estimate, interval ends,
  share above zero and replicate count). The archived rows are in `a25_scores.csv`, `r2_nonlinear.csv` and
  `r1_swap.csv`. The encoder-mean A25.1 T − REC-L arrays of the same draws must equal A28's saved ones. If any gate
  fails, Part 1 reports nothing.

### Part 2: REC-L on the development partition (new; the ninth development-label read)

- **`predict`, before any held-out label.** A25.1's VoiceMOS REC-L path (`tds_a25.predict_recl`) is rerun:
  - the training features and pipeline are `tds_a23.vm_features` and `tds_phase2.Pipeline`;
  - the training listeners' category rates are `tds_a25.vm_cat`;
  - the cross-entropy selection (`tds_a25.select_binary` on A21's five folds) must return the recorded C
    (`recl_voicemos_{enc}_selection.csv`);
  - the refit (`soft_binary`, `binary_proba`) must reproduce A25.1's evaluation predictions within 1e-9.

  Only then is it applied to A26's development dump at A21's layer (`outputs/final/a26/frozen_feats/{enc}_dev.npy`),
  read at the intended emotion, and written to `outputs/revision/a28/addition5/preds/`.
- **`score`.** On A26's development rows, using `tds_phase1.metrics` and `boot` at RandomState(0) with A26's SSL
  columns alongside:
  - REC-L's R_target (per encoder and encoder mean), T − REC-L and INT − REC-L;
  - for all 13 systems (letter) and without sys012 (repository).

  The SSL R_target must equal A26's archived values within 1e-12, and the SSL INT − (U+E) arrays must equal A28's saved
  ones.
- **Dry run.** Synthetic labels: seeds 39 (evaluation), 40 (development), 41 (RAVDESS) and 42 (CREMA-D). It checks:
  - negative controls, Part 1: the synthetic INT − REC-L estimates and T − REC-L arrays must not return the archive;
  - Part 2: adding the REC-L columns leaves the SSL estimates and draws as the SSL columns alone give them.

## What it can change in the letter

If the gates pass, every value is reported as it comes out, in Section IV's text:
- INT − REC-L (SD) on the three sets replaces "led to the same three conclusions";
- REC-L on the development partition, labeled post hoc, with the partition's status phrase;
- the swap statistic and T − NL4-(U+E) (estimate, SD) replace the words-only clause.

Pages are left to Md Raihan.

## Label reads and code

- Training labels and the training listeners' category rates (`predict`).
- Evaluation and acted-corpus labels (`score`, Part 1).
- Development labels, checked against A26's SHA-256 (`score`, Part 2). This is the **ninth read**, before the human
  audit; the auditor's read would then be the tenth.
- `src/tds_a28_add5.py` (`freeze`, `predict`, `dryrun`, `hash`, one locked `score` with `--before-audit` recorded). It
  imports the hashed modules without editing them. Outputs go to `outputs/revision/a28/addition5/`, and the outcome is
  appended to the amendment log (CRLF, append-only).

## Choices

1. Part 2 now, before the human audit: "Approve Parts 1 + 2".
2. Part 3 (REC-L selected by R_target): not included.
3. Part 4 (nested system-held-out CV): drafted separately as A28 addition 6; nothing of it runs under this addition.
4. The numbers go in Section IV's text.
