# A28 addition 7 — SDs for the transcript-prior control and for the swap's two parts, with two options, drafted 30 October 2026 BEFORE anything under it runs

Status: DRAFT, not frozen. Written by the AI assistant on 30 October 2026 from a combined review Md Raihan pasted. It
asks to "restore numerical results for the transcript-prior control" with "verified bootstrap SDs or intervals" and
"Do not derive SDs from the earlier percentile intervals"; to report what the other emotions' T read-outs achieve in
the read-out swap; and, as options, the swap on the development partition and REC-L "tuned using training-fold
R_target". Nothing under this addition runs before Md Raihan approves it and it is frozen. Open choices are at the end.

## Why

- **Transcript prior.** Section IV now gives the archived estimates of A27 Block 3A (encoder means): INT − (U+E) in
  within-emotion partial Spearman correlation, prior held fixed, +0.312 on the 2,630 covered evaluation utterances and
  +0.193 on the 2,624 covered development utterances, against +0.353 and +0.222 unadjusted on the same utterances
  (`outputs/final/a27/results/b3a_con.csv`). Their 95% intervals are archived and exclude zero, but A28 replayed none
  of Block 3A, so there are no SDs, and the letter reports every other value as estimate (SD).
- **Swap parts.** S = 0.662 (0.067) on VoiceMOS evaluation splits exactly, in A23.1's saved matrix
  (`outputs/final/results/r1_swap_matrix.csv`), into 0.644 for the own read-outs (T's R_target) and −0.018 for the
  other emotions' read-outs; Section IV now gives both. The second has no SD. On the acted corpora S is a mean over
  folds, so the saved fold-averaged matrix does not split it exactly (RAVDESS encoder mean: 0.379 from the matrix
  against 0.397);
  the split must be computed fold by fold.

## Status of the analysis

Post hoc. Part 1 replays archived estimates and adds SDs. Parts 2 to 4 are computations specified after the primary
results were scored. The letter's rule applies: a comparison whose 95% percentile interval includes zero "did not
establish a difference".

## What runs

### Part 1: SDs for A27 Block 3A (replay; evaluation and development labels)

- `tds_a27.block3a`'s loop, run with A27's own helpers (`prior`, `transcripts`, `by_emotion`, `hier_draws`,
  `weights`, `codes`) on the covered utterances of each partition, B = 4,000, `RandomState(0)` per partition as A27
  ran it, with the replicate arrays kept: the unadjusted R_target contrast and the partial-Spearman contrast, INT − (U+E),
  per encoder and encoder mean.
- **Gate:** each replayed estimate and 95% interval equals its row of `b3a_con.csv` within 1e-12, and the coverage
  counts equal `b3a_cov.csv`. A partition whose gate fails reports nothing.
- **Reported:** the SDs of the four encoder-mean values the letter quotes (and per encoder in the repository).

### Part 2: SDs for the swap's two parts (evaluation and acted-corpus labels, no development label)

- On addition 5's streams: VoiceMOS evaluation on `tds_a23.vm_resamples` at `RandomState(0)`; the acted corpora on
  addition 5's fold-wise stream. Per replicate and per encoder, with `tds_a23.swap_stat`'s rows (eligible targets with a
  finite diagonal): own = mean of the diagonal, other = mean over those rows of the finite off-diagonal means. On the
  acted corpora, own and other are averaged over folds with `nanmean`, as S is.
- **Gate:** own − other reproduces addition 5's saved S array (`addition5/results/bootstrap_contrasts.npz`, key
  `A23.1|{place}|swap|{who}|S`) within 1e-12 in every replicate, and the full-sample VoiceMOS own value equals T's
  R_target in `metrics_revision.csv` within 1e-12.
- **Reported:** own and other (estimate, SD) on VoiceMOS evaluation, RAVDESS and CREMA-D, encoder mean.

### Part 3 (option): the swap on the development partition (new; within Part 1's development read)

- A21's T heads, refit on the 12,746 training rows with A21's selected penalties (as A26 refit T), each applied to
  every development utterance with A26's features (`outputs/final/a26/frozen_feats/{wavlm,hubert}_dev.npy`).
- **Gate before any development label is read:** each utterance's own-emotion column equals A26's T development
  prediction within 1e-9; the predictions are written and hashed.
- **Score:** S, own and other on all 13 development systems with A26's draws, per encoder and encoder mean.

### Part 4 (option): REC-L selected by training-fold R_target

As offered in addition 5 (its Part 3, not chosen then): the same soft-target REC-L and C grid, with C chosen by mean
held-out R_target over A21's five training folds (first maximum) instead of cross-entropy; on the acted corpora, A22's
inner folds. T − REC-L′ and INT − REC-L′ on VoiceMOS evaluation, the acted corpora (fold-wise) and, if Part 1 runs,
the development partition within the same read. The original REC-L stays the baseline in Table III.

## What it can change in the letter

If the gates pass, every value is reported as it comes out:
- Section IV, transcript prior: the four values get their SDs.
- Section IV, swap: the own and other values get SDs; with Part 3, the clause "this check was not run on the
  development partition" is replaced by the development result.
- Part 4: one sentence in Section II-C or IV replaces "we did not test how this difference in selection affects the
  comparison".
- Pages are left to Md Raihan.

## Label reads and code

- Evaluation labels (Parts 1 to 4) and acted-corpus labels (Parts 2 and 4).
- Development labels, checked against A26's SHA-256 (Part 1, with Parts 3 and 4 inside the same read if chosen). This
  is the **tenth read**, before the human audit; the auditor's read would be the eleventh.
- A new script, `src/tds_a28_add7.py`, with `freeze`, `predict` (Part 3 and Part 4 predictions, label-free), `dryrun`
  (synthetic labels), `hash` and one locked `score`. It imports the hashed modules without editing them. Outputs go to
  `outputs/revision/a28/addition7/`, and the outcome is appended to the amendment log.
- Runtime: Parts 1 to 3 take minutes; Part 4 adds about the time of A25.1's REC-L selection (minutes).

## Open choices (first option is the default)

1. **Part 1 (transcript-prior SDs):** run now, before the human audit (the tenth development-label read); or do not
   run it, and the letter gives the four point values with "both archived intervals excluding zero".
2. **Part 2 (SDs for the swap's own and other parts):** include; or leave the split as point values.
3. **Part 3 (swap on development):** not now; or include it in Part 1's read.
4. **Part 4 (REC-L selected by R_target):** not now; or include it.
