# A28 addition 10 — how often the acted-corpus bootstrap dropped a fold, recorded 26 November 2026 BEFORE anything under it runs

Status: FROZEN on 26 November 2026 at 01:55. Approved by Md Raihan on 26 November 2026 with "Approve and run
(Recommended)", which keeps both open choices of the draft as drafted
(`outputs/revision/a28/A28_addition10_draft.md`). Drafted by the AI assistant after the Codex code review of 26
November (`outputs/revision/checks/codex_review_2026-11-26/`, finding A3). It reads the RAVDESS and CREMA-D listener
labels once more; no VoiceMOS label.

## Why

On the acted corpora R_target is computed inside each outer fold and then averaged over folds.
`tds_external.fold_mean` and `fold_paired` take that average with `nanmean`. If a bootstrap replicate resamples a fold
so that no emotion in it is eligible (at least 10 clips and more than five distinct rates), the fold leaves that
replicate's mean. The scorer counts undefined correlations among eligible emotions (0 in A22) and does not count such
folds, so how often it happened is unknown. It cannot happen in the full sample. A RAVDESS fold has four actors, so
a replicate draws one actor four times with probability 1/64 per fold; whether that leaves no eligible emotion
depends on the labels.

## What runs

- **Part 1, the count (reads the labels).** For each corpus, `tds_external.fold_boot` is called exactly as
  `tds_a28.replay_acted` calls it: A22's prediction columns, the emotion grouping with at least 10 clips,
  `RandomState(0)` and B = 4,000. Its eligibility array (replicate × fold × emotion) gives
  - the fold × replicate cells with no eligible emotion, per fold and in total;
  - the replicates with at least one such fold;
  - for context, the number of eligible emotions per fold × replicate (minimum and median) beside the full-sample
    number per fold.
- **Part 2, the effect on the SDs (no further label read).** Only for a corpus in which at least one fold was dropped.
  For every saved fold-wise replicate array of that corpus (A22's `R_target` view and the `fold-wise` views in
  `a28/results/` and in additions 4, 5, 7 and 8), per encoder and for the encoder mean: the SD over all 4,000
  replicates as reported, the SD over the replicates in which no fold was dropped, and their difference (ddof = 1).
- **Gates:**
  - the regenerated INT − (U+E) replicates equal A28's saved arrays `A22|{corpus}|R_target|...` within 1e-12, per
    encoder and for the encoder mean, which shows that the labels and the draws are the registered ones;
  - the full-sample contrasts equal `outputs/tds/phase5/contrasts.csv` within 1e-12;
  - the dry run on synthetic labels (seeds 54 and 55) must reproduce neither.
- **Limits.** The within-actor and swap views and the pooled bootstrap are not covered: they use other statistics or
  have no folds. That additions 4, 5, 7 and 8 used the same draws rests on their own protocols and replay gates; this
  addition does not rederive it.

## What it can change

No estimate and no SD in the letter changes. The outcome goes into the amendment log and the review's `README.md`.
If any fold was dropped, the record gives the counts and the conditional SDs, and whether the letter should mention
them is the authors' decision.

## Label reads and code

- RAVDESS and CREMA-D labels, once. No VoiceMOS evaluation or development label, so the development count stays at
  eleven.
- `src/tds_a28_add10.py` with `freeze`, `dryrun`, `hash` and one locked `score`, run before the human audit, which the
  outcome records. Outputs go to `outputs/revision/a28/addition10/`.

## Choices settled at approval

1. Part 2 runs only where a fold was dropped.
2. Part 2 covers the fold-wise arrays of A28 and of additions 4, 5, 7 and 8.
