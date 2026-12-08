# A28 addition 7 — SDs for the transcript-prior control and the swap's two parts, the swap on the development partition, and REC-L selected by R_target, recorded 30 October 2026 BEFORE anything under it runs

Status: FROZEN on 30 October 2026 at 10:59. Approved by Md Raihan on 30 October 2026 in four answers to the draft's
open choices (`outputs/revision/a28/A28_addition7_draft.md`): "Run Part 1 now (Recommended)", "Include Part 2
(Recommended)", "Include in Part 1's read (Recommended)" (Part 3) and "Include Part 4". Drafted by the AI assistant
from a combined review Md Raihan pasted. The development labels are read for the tenth time, before the human audit,
as the first answer accepted.

## Why

- **Transcript prior.** Section IV gives the archived A27 Block 3A estimates (encoder means). INT − (U+E) in
  within-emotion partial Spearman correlation, prior held fixed, is +0.312 on the 2,630 covered evaluation utterances
  and +0.193 on the 2,624 covered development utterances. Unadjusted on the same utterances, it is +0.353 and +0.222
  (`outputs/final/a27/results/b3a_con.csv`). A28 replayed none of Block 3A, so these values have no SDs, and the review
  forbids deriving SDs from the percentile intervals.
- **Swap parts.** On VoiceMOS evaluation, S = 0.662 (0.067) splits exactly into 0.644 for the own read-outs (T's
  R_target) and −0.018 for the other emotions' read-outs (`outputs/final/results/r1_swap_matrix.csv`). The second
  value has no SD. On the acted corpora S is a mean over folds, so the split must be computed fold by fold.
- **Swap on development.** Section IV says the check was not run on the development partition.
- **REC-L's selection objective.** REC-L chose C by held-out cross-entropy, the read-outs by held-out R_target. Section
  II-C says we did not test how this difference affects the comparison.

## Status of the analysis

Post hoc. Part 1 replays archived estimates and adds SDs. Parts 2 to 4 are computations specified after the primary
results were scored. The letter's rule applies: a comparison whose 95% percentile interval includes zero "did not
establish a difference".

## What runs

### Part 1: SDs for A27 Block 3A (replay; evaluation and development labels)

- `tds_a27.block3a`'s computation, run with A27's own helpers (`train_info`, `transcripts`, `prior`, `voicemos`,
  `codes`, `weights`, `by_emotion`, `hier_draws`) on the covered utterances of each partition. B = 4,000,
  `RandomState(0)` per partition, as A27 ran it, with the replicate arrays kept. The statistics are the unadjusted
  R_target contrast and the partial-Spearman contrast, INT − (U+E), per encoder and encoder mean.
- **Gates:** the coverage counts (utterances, covered utterances, held-out and covered pairs) equal
  `b3a_cov.csv`. Each replayed estimate, 95% interval, fraction above zero and valid-replicate count equals its row of
  `b3a_con.csv` within 1e-12 (`tds_a28.gate`). A row whose gate fails reports nothing.

### Part 2: SDs for the swap's two parts (evaluation and acted-corpus labels)

- The parts follow `tds_a23.swap_stat`'s rows: eligible targets with a finite diagonal and at least one finite
  off-diagonal cell. Own is the mean of their diagonal; other is the mean over those rows of their finite off-diagonal
  means. S = own − other.
- **VoiceMOS evaluation:** A23.1's T swap columns (`outputs/final/preds/tswap_voicemos_{enc}.csv`),
  `tds_external.per_group` with at least 30 utterances. Resampled with `tds_a23.vm_resamples` at `RandomState(0)`, as
  addition 5 ran S.
- **Acted corpora:** the same parts inside each outer fold (`tds_external.by_fold` and `fold_boot` at
  `RandomState(0)`, as addition 5), then averaged over folds with `nanmean`, as S is.
- **Gates:** own − other reproduces addition 5's saved S arrays (`addition5/results/bootstrap_contrasts.npz`, keys
  `A23.1|{place}|swap|{who}|S`) within 1e-12 in every replicate, and its full-sample value reproduces addition 5's
  estimate. On VoiceMOS evaluation, the own part's full-sample value and replicate array equal T's R_target from
  `tds_phase1.metrics` and `tds_phase1.boot` on the same seed within 1e-12 (a structural check; the dry run tests it
  on synthetic labels).

### Part 3: the swap on the development partition (new; within Part 1's development read)

- **Predict, label-free.** A21's T heads are refit on the 12,746 training rows with A21's selected penalties
  (`outputs/tds/phase2/linear_selected.csv`) and A21's pipeline, as `tds_a23.predict_swap` rebuilt them. Every head
  is applied to every development utterance with A26's features (`outputs/final/a26/frozen_feats/{enc}_dev.npy`,
  A21's layer).
- **Gates before any development label is read:**
  - the rebuilt heads reproduce A23.1's evaluation swap file (all five columns) within 1e-9;
  - each development utterance's own-emotion column equals A26's T development prediction within 1e-9.

  The predictions are written and hashed.
- **Score:** S, own and other on all 13 development systems, per encoder and encoder mean. Resampled with
  `tds_a23.vm_resamples` at `RandomState(0)`, which consumes the stream as `tds_phase1.boot` does, so the draws are
  A26's.
- **Gates:** `tds_phase1.boot` on A26's SSL columns at the same seed returns A28's saved INT − (U+E) array for the
  development partition. The own part equals T's R_target from that run, in every replicate, within 1e-12.

### Part 4: REC-L selected by training-fold R_target (REC-L′)

- **Predict.** A25.1's REC-L model and C grid (`tds_a25.soft_binary` on VoiceMOS, `soft_multinomial` on the acted
  corpora; C in {1e-4, ..., 100}), with C chosen by mean held-out R_target (`tds_phase1.r_target_1`), first maximum
  in grid order, instead of cross-entropy:
  - VoiceMOS: over A21's five system-grouped training folds, with training EMOS;
  - acted corpora: inside each outer-training set over A22's inner folds (the other outer folds), with those
    training actors' recognition rates, as A22's nested selection does.

  The held-out actors' rates are never used to predict them. Then REC-L′ is refit on all training rows (each
  outer-training set on the acted corpora) and read at the intended emotion. On RAVDESS, neutral and calm targets sum
  the two probabilities (`tds_a23.rec_score`). Development predictions use A26's features.
- **Gate before any prediction of held-out rows:** with C fixed at A25.1's recorded value, the same code reproduces
  A25.1's evaluation predictions (VoiceMOS) and its held-out predictions in every outer fold (acted corpora) within
  1e-9. If R_target selects the recorded C, REC-L′ equals REC-L, and the report says so.
- **Score:** REC-L′'s R_target, T − REC-L′ and INT − REC-L′, per encoder and encoder mean.
  - VoiceMOS evaluation: `tds_phase1.boot` with A25's columns. Gate: T − REC-L returns A28's saved array.
  - Development partition: `tds_phase1.boot` with A26's SSL columns and addition 5's development REC-L. Gates: the SSL
    INT − (U+E) array returns A28's, and T − REC-L returns addition 5's.
  - Acted corpora, fold-wise: `tds_external.fold_boot` with A25's columns. Gate: T − REC-L returns A28's array.

  The original REC-L stays the baseline in Table III.

## What it can change in the letter

If the gates pass, every value is reported as it comes out:
- Section IV, transcript prior: the four values get their SDs.
- Section IV, swap: the own and other parts get SDs. The clause "this check was not run on the development partition"
  is replaced by the development result (post hoc, with the partition's status phrase).
- Section II-C: "we did not test how this difference in selection affects the comparison" is replaced by one sentence
  on REC-L′, whichever way it falls.
- Pages are left to Md Raihan.

## Label reads and code

- Training EMOS and training category rates (Part 4, VoiceMOS predictions).
- The acted corpora's training-actor rates inside each outer fold (Part 4 predictions; A22's nested design).
- Evaluation labels and acted-corpus labels (scoring, Parts 1, 2 and 4).
- Development labels, checked against A26's SHA-256 (Parts 1, 3 and 4, read once in the scoring run). This is the
  **tenth read**, before the human audit; the auditor's read would be the eleventh.
- A new script, `src/tds_a28_add7.py`, with these steps:
  - `freeze`;
  - `predict` (Parts 3 and 4; no held-out label);
  - `dryrun` (synthetic labels, B = 4,000, seeds 43 to 46);
  - `hash`;
  - one locked `score`.

  It imports the hashed modules without editing them. Outputs go to `outputs/revision/a28/addition7/`, and the
  outcome is appended to the amendment log.
