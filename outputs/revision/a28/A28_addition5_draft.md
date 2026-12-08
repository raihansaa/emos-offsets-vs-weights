# A28 addition 5 — the recognizer on the development partition, and SDs for the recognizer, nonlinear and swap comparisons, drafted 29 October 2026 BEFORE anything under it runs

Status: DRAFT, not frozen. Written by the AI assistant on 29 October 2026 from two reviews Md Raihan pasted. They ask
for "the complete REC-L comparison, including the development partition and direct INT comparisons", a "compact
numerical comparison" for the retuned nonlinear read-out, and, as options, REC-L selected by training-fold R_target
and a nested system-held-out cross-validation. Nothing under this addition runs before Md Raihan approves it and it is
frozen. Open choices are at the end.

## Why

Section IV reports three things in words only, which a reader cannot review:
- "INT − REC-L led to the same three conclusions";
- "each emotion's T read-out ranked that emotion's clips better than the other emotions' read-outs did" (A23.1);
- "a retuned shared nonlinear read-out had a lower R_target than T on all three corpora" (A23 P4).

Their estimates and 95% intervals are archived (`outputs/final/results/a25_scores.csv`, `r1_swap.csv`,
`r2_nonlinear.csv`), but A28 replayed none of them, so there are no SDs. For orientation, archived estimates:
T − NL4-(U+E) was +0.348 on VoiceMOS evaluation, +0.223 on RAVDESS and +0.148 on CREMA-D. INT − REC-L was +0.017 on
VoiceMOS evaluation. The swap statistic was +0.662, +0.397 and +0.486. All of these are encoder means, and every
interval except INT − REC-L on VoiceMOS lies above zero.

REC-L was never run on the development partition. A25 (15 October) predates A26 (20 October), and A26 re-ran nothing
from A20 to A25.

## Status of the analysis

Post hoc. Part 1 replays archived estimates and adds SDs; Parts 2 to 4 are new computations specified after the primary
results were scored. The letter's rule applies: a comparison whose 95% percentile interval includes zero "did not
establish a difference".

## What runs

### Part 1: SDs for archived comparisons (replay; evaluation and acted-corpus labels, no development label)

- **INT − REC-L and REC-L's own R_target.** On A28's draws and columns (`tds_a28.cols_a25`; `tds_phase1.boot` and
  `tds_external.fold_boot` at RandomState(0), B = 4,000), as A28 replayed T − REC-L: VoiceMOS evaluation (all systems),
  RAVDESS and CREMA-D (fold-wise), per encoder and encoder mean.
- **T − NL4-(U+E) and INT − NL4-(U+E)** (A23 P4): A23's columns (`outputs/final/preds/nl4_*` with the linear read-outs)
  and A23's bootstrap calls, on the same three views.
- **The T read-out swap statistic S** (A23.1): A23's rebuilt T read-outs and its bootstrap, on the same three views.
- **Gate:** every replayed estimate, interval and replicate count equals its archived row within 1e-12, and the T − REC-L
  arrays of the same draws equal A28's saved ones. A part whose gate fails reports nothing.

### Part 2: REC-L on the development partition (new; the ninth development-label read)

- **Read-out.** A25.1's VoiceMOS REC-L (`tds_a25.predict_recl`, VoiceMOS branch): one soft-target binary logistic
  regression per category on A21's features and pipeline, with the C that A25.1 selected by held-out cross-entropy on
  the training folds (`outputs/final/a25/preds/recl_voicemos_{wavlm,hubert}_selection.csv`); nothing is selected anew.
  It is refit on all 12,746 training rows and applied to A26's development features
  (`outputs/final/a26/frozen_feats/{wavlm,hubert}_dev.npy`, A21's layer per encoder), read at the intended emotion.
- **Gates before any development label is read.** The refit reproduces A25.1's evaluation predictions within 1e-9.
  The development predictions are written and hashed.
- **Score.** REC-L's R_target, T − REC-L and INT − REC-L on the development partition (all 13 systems; without sys012
  for the repository), per encoder and encoder mean. A26's draws are used (`tds_phase1.boot`, RandomState(0)), with A26's
  SSL columns alongside: their R_target must equal A26's archived values within 1e-12 and their INT − (U+E) arrays must
  equal A28's saved ones.

### Part 3 (option): REC-L selected by training-fold R_target

A sensitivity check of the selection objective; the original REC-L stays the baseline. The same soft-target model and
C grid, with C chosen by mean held-out R_target over A21's five training folds (first maximum, as for the read-outs)
instead of cross-entropy. On the acted corpora, the inner folds are A22's. Scored with the same draws on VoiceMOS
evaluation, the development partition (inside Part 2's single development read) and the acted corpora (fold-wise):
REC-L′'s R_target, T − REC-L′ and INT − REC-L′.

### Part 4 (option, separate addition): nested system-held-out cross-validation on the training data

Outlined only; if chosen, it gets its own draft with the fold layout fixed before anything runs. Outer folds would hold
out whole training systems. Inner grouped folds would redo every selection the read-outs make (layer, scaling and
penalties) on the remaining systems, with every statistic refitted on those systems. Held-out-system R_target would be
reported for U+E, T, INT and REC-L. It reads training labels only, but the design was developed on these systems, so it
is a within-training transfer check, not an independent test. Runtime is not yet estimated and is likely hours of CPU,
so it would not start without a go-ahead.

## What it can change in the letter

If the gates pass, every value is reported as it comes out:
- Section IV: "INT − REC-L led to the same three conclusions" becomes INT − REC-L (SD) on the three sets.
- Section IV: REC-L on the development partition, labeled post hoc, with the development partition's status phrase.
- Section IV: the words-only swap and nonlinear clause becomes numbers (estimate, SD). Alternatively, if Md Raihan
  prefers, the numbers go in a repository table with one sentence in the letter.
- Pages are left to Md Raihan.

## Label reads and code

- Training labels and training listeners' category rates (Parts 2 and 3), as A25.1 used them.
- Evaluation labels and acted-corpus labels (Parts 1 to 3).
- Development labels, checked against A26's SHA-256 (Parts 2 and 3, one read). This is the **ninth read**, before the
  human audit; the auditor's read would be the tenth.
- A new script, `src/tds_a28_add5.py`, with `freeze`, `predict`, `dryrun`, `hash` and one locked `score`. It imports
  the hashed modules without editing them. Outputs go to `outputs/revision/a28/addition5/`, and the outcome is
  appended to the amendment log.

## Open choices (first option is the default)

1. **Part 2 (REC-L on development):** now, before the human audit (ninth development-label read); or not at all.
2. **Part 3 (REC-L selected by R_target):** not now; or include it.
3. **Part 4 (nested system-held-out CV):** not now; or draft it as a separate addition.
4. **Where the Part 1 numbers go:** in Section IV's text; or a repository table with one sentence in the letter.
