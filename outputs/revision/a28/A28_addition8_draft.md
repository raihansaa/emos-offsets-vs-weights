# A28 addition 8 — the shared nonlinear read-out against U+E, with two options, drafted 30 October 2026 BEFORE anything under it runs

Status: DRAFT, not frozen. Written by the AI assistant on 30 October 2026 from a second combined review Md Raihan pasted
("Compare the nonlinear model directly with U+E"; "Add a development result for the nonlinear model"; "establish a valid
null-based or confidence-interval procedure for the paired correlation differences"). Nothing under this addition runs
before Md Raihan approves it and it is frozen. Open choices are at the end.

## Why

- **Nonlinear against U+E.** Section IV compares T with the shared nonlinear read-out NL-(U+E) (f(z) + a_e, one hidden
  layer of 32 GELU units, offsets solved). The review asks for the direct NL-(U+E) − (U+E) contrast with its
  uncertainty. A23 P4 scored it (`outputs/final/results/r2_nonlinear.csv`, encoder means): −0.0022 [−0.0265, +0.0254] on
  VoiceMOS evaluation, −0.1168 [−0.2303, −0.0533] on RAVDESS and +0.0198 [+0.0132, +0.0273] on CREMA-D. Those values
  have no SDs. The saved arrays give them exactly for evaluation and CREMA-D, as (INT − U+E) − (INT − NL), but not for
  RAVDESS: there the two saved contrasts are paired over different emotion groups, and the difference comes to −0.103,
  not −0.117.
- **Development.** The nonlinear check covers the evaluation set and the acted corpora only. The fitted networks were
  not saved, so a development result needs a refit.
- **Cue-pair inference.** The letter withdrew its Bonferroni claim, because a bootstrap sign count is not by itself a
  null-based test. A valid test would have to generate the null distribution.

## Status of the analysis

Post hoc. Part A replays archived estimates and adds SDs. Parts B and C are new computations specified after the
primary results were scored.

## What runs

### Part A: NL-(U+E) − (U+E) with SDs (replay; evaluation and acted-corpus labels, no development label)

- Addition 5's Part 1 machinery: A25's columns and A23 P4's `nl4_*` columns on the original draws (`tds_phase1.boot`
  at `RandomState(0)` on VoiceMOS evaluation; `tds_external.fold_boot` at `RandomState(0)`, fold-paired, on the acted
  corpora), per encoder and encoder mean.
- **Gates:** each replayed estimate, 95% interval, fraction above zero and valid-replicate count equals its
  `NL4-(U+E) - U+E` row of `r2_nonlinear.csv` within 1e-12. Addition 5's saved T − NL4-(U+E) arrays come back.

### Part B (option): NL-(U+E) on the development partition (new; the eleventh development-label read)

- **Predict.** A23 P4's selected weight decay and step count per encoder (`outputs/final/preds/nl4_voicemos_{enc}_selection.csv`,
  rows "chosen"). The network is refit once on the 12,746 training rows with `tds_phase2.nl_predict` (seed 0, on the
  GPU, as P4 ran) and applied to A26's development features.
- **Gate before any development row is predicted:** the refit reproduces P4's saved evaluation predictions within
  1e-5. If GPU arithmetic prevents that, Part B stops and reports nothing.
- **Score:** NL-(U+E) − (U+E) and T − NL-(U+E) on all 13 development systems with A26's draws. Gates: A26's SSL
  INT − (U+E) array returns A28's.

### Part C (option): a null-based test for the 80 cue-pair differences (training rows only)

- For each prespecified cue and each of the ten emotion pairs (a, b), the statistic is the difference of the two
  within-emotion Spearman correlations, on residuals centered within system × emotion (A25.2's tie-exact rules).
- **Null distribution:** within each system, the residual pairs (cue, EMOS) of emotions a and b are exchangeable under
  H0 (the same residual association in both emotions). Their emotion labels are permuted within system, N = 20,000
  times per pair, at `RandomState(0)`.
- Two-sided p = (k + 1)/(N + 1), with Bonferroni and Holm over the 80.
- **Caveat stated with the result:** utterances are treated as exchangeable within a system, so speaker or sentence
  clustering inside a system is ignored, and the test may be liberal.
- Runtime: estimated under an hour of CPU after a timing run on one pair.

## What it can change in the letter

- Part A: one clause in Section IV giving NL-(U+E) − (U+E) on the three sets (estimate, SD). If an interval includes
  zero, the clause says the comparison did not establish a difference; it never says "the same".
- Part B: the development value joins that clause, with the partition's status phrase.
- Part C: if any opposite-signed pair passes, one sentence restores a corrected claim, naming the test and its caveat.
  Otherwise the letter stays descriptive.

## Label reads and code

- Evaluation and acted-corpus labels (Parts A and B); training EMOS (Part C).
- Development labels (Part B only): the eleventh read, before the human audit; the auditor's would be the twelfth.
- `src/tds_a28_add8.py` with `freeze`, `predict` (Part B), `dryrun` (synthetic labels; Part C on synthetic EMOS),
  `hash` and one locked `score`.

## Open choices (first option is the default)

1. **Part A:** include; or leave the NL-(U+E) − (U+E) contrast out of the letter.
2. **Part B:** not now; or include (the eleventh development-label read).
3. **Part C:** not now, with the cue sentence staying descriptive; or include.
