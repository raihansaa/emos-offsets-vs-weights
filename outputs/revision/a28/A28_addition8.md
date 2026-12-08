# A28 addition 8 — the shared nonlinear read-out against U+E, on the development partition too, and a null-based test for the cue-pair differences, recorded 30 October 2026 BEFORE anything under it runs

Status: FROZEN on 30 October 2026 at 11:56. Approved by Md Raihan on 30 October 2026 in three answers to the draft's
open choices (`outputs/revision/a28/A28_addition8_draft.md`): "Include Part A (Recommended)", "Include Part B" and
"Include Part C". Drafted by the AI assistant from a second combined review Md Raihan pasted. The development labels
are read for the eleventh time, before the human audit, as the second answer accepted.

## Why

- **Nonlinear against U+E.** A23 P4 scored NL-(U+E) − (U+E) (`outputs/final/results/r2_nonlinear.csv`, encoder
  means): −0.0022 [−0.0265, +0.0254] on VoiceMOS evaluation, −0.1168 [−0.2303, −0.0533] on RAVDESS and +0.0198
  [+0.0132, +0.0273] on CREMA-D. These have no SDs. NL-(U+E) is f(z) + a_e: one hidden layer of 32 GELU units on
  A21's components, with per-emotion offsets solved as the mean training residual. On RAVDESS the saved arrays cannot
  give the SD, because the two saved contrasts are paired over different emotion groups.
- **Development.** The nonlinear check covers the evaluation set and the acted corpora only, and the fitted networks
  were not saved.
- **Cue-pair inference.** The letter withdrew its Bonferroni claim, because a bootstrap sign count is not a null-based
  test.

## Status of the analysis

Post hoc. Part A replays archived estimates and adds SDs. Parts B and C are new computations specified after the
primary results were scored.

## What runs

### Part A: NL-(U+E) − (U+E) with SDs (replay; evaluation and acted-corpus labels)

- Addition 5's Part 1 columns: A25's columns (`tds_a28.cols_a25`) and A23 P4's `nl4_*` columns. VoiceMOS evaluation
  uses `tds_phase1.boot` at `RandomState(0)`; the acted corpora use `tds_external.fold_boot` at `RandomState(0)` with
  fold-paired contrasts (`tds_external.fold_paired`). Per encoder and encoder mean.
- **Gates:** each replayed estimate, 95% interval, fraction above zero and valid-replicate count equals its
  `NL4-(U+E) - U+E` row of `r2_nonlinear.csv` within 1e-12 (`tds_a28.gate`). The encoder-mean T − NL4-(U+E) arrays
  of the same draws equal addition 5's saved arrays within 1e-12.

### Part B: NL-(U+E) on the development partition (new; the eleventh development-label read)

- **Predict.** A23 P4's selected weight decay and step count per encoder: the rows "chosen" of
  `outputs/final/preds/nl4_voicemos_{enc}_selection.csv`, 0.1 and 1,000 for both encoders. The network is refit once on
  the 12,746 training rows with A21's pipeline, `tds_phase2.nl_predict` with seed 0, on the GPU (`cuda`) as P4 ran. It
  predicts the evaluation and development rows in one call, the development rows from A26's features
  (`outputs/final/a26/frozen_feats/{enc}_dev.npy`, A21's layer).
- **Gate before any development prediction is written:** the refit's evaluation predictions equal P4's saved ones
  (`nl4_voicemos_{enc}.csv`, column `NL-(U+E)`, stored in float32) within 1e-5. Otherwise Part B stops and reports
  nothing.
- **Score:** NL-(U+E) − (U+E) and T − NL-(U+E) on all 13 development systems with A26's draws (`tds_phase1.boot`,
  `RandomState(0)`, with A26's SSL columns), per encoder and encoder mean. Gate: the SSL INT − (U+E) array returns
  A28's saved array.

### Part C: a null-based test for the 80 cue-pair differences (training rows)

- **Statistic,** for each of the eight prespecified cues and each of the ten emotion pairs (a, b): Spearman(a) −
  Spearman(b). The residuals are A25.2's tie-exact ones: the cue and EMOS centered within system × emotion, rounded to
  12 decimals, with groups under two clips left out. **Gate:** each observed correlation equals A28 addition 4's
  `cue_panel_sd.csv` within 1e-12.
- **Null.** H0 is the same residual association in both emotions. Within each system, the emotion labels a and b are
  permuted among that system's residual pairs, which keeps each system's counts, and both correlations are recomputed.
  N = 20,000 permutations per pair, shared by the eight cues, at `RandomState(0)`; pairs in `itertools.combinations`
  order, systems in sorted order.
- **p value:** two-sided, (k + 1)/(N + 1), where k counts permutations with |difference| ≥ |observed|. Bonferroni and
  Holm over the 80.
- **Reported:** the pairs that pass, and per cue whether an opposite-signed pair (both per-emotion intervals excluding
  zero, A28 addition 4) passes Bonferroni.
- **Caveat, stated with any claim:** utterances are treated as exchangeable within a system, so speaker or sentence
  clustering inside a system is ignored, and the test may be liberal.
- **Dry run:** Part C on synthetic EMOS drawn independently of the audio, with the same N. The share of the 80 p values
  at or below 0.05 is reported as a calibration note, expected near 5%.

## What it can change in the letter

- Part A: one clause in Section IV giving NL-(U+E) − (U+E) on the three sets (estimate, SD). If an interval includes
  zero, the clause says the comparison did not establish a difference; it never says "the same".
- Part B: the development value joins that clause, with the partition's status phrase.
- Part C: if an opposite-signed pair passes Bonferroni, one sentence names the test, its result and its caveat.
  Otherwise the cue sentence stays descriptive.

## Label reads and code

- Training EMOS (Part C); evaluation and acted-corpus labels (Part A); development labels, checked against A26's
  SHA-256 (Part B). This is the **eleventh** development-label read, before the human audit; the auditor's would be the
  twelfth.
- `src/tds_a28_add8.py` with these steps:
  - `freeze`;
  - `predict` (Part B on the GPU; no held-out label);
  - `dryrun` (synthetic labels; Parts A and B at B = 4,000, Part C at N = 20,000);
  - `hash`;
  - one locked `score`.

  It imports the hashed modules without editing them. Outputs go to `outputs/revision/a28/addition8/`, and the outcome
  is appended to the amendment log.
