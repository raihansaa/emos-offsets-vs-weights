# A28 — revision-time reporting quantities after Paula's review, recorded 29 October 2026 BEFORE anything under it runs

Status: FROZEN on 29 October 2026 at 01:09. Approved by Md Raihan on 29 October 2026 ("approve A28, do the label-free prep now") as drafted in `outputs/revision/A28_draft.md`, with every open choice at its default. Written and frozen by the AI assistant at that instruction. The label-free steps run now; `score` waits for the human audit.

## What this entry is

Paula's review of 23 October 2026 (35 notes) and her follow-up message ask for two changes. Results should be reported as "mean (standard deviation)" rather than as confidence intervals. The letter should also show ordinary utterance-level correlation and MAE/RMSE on the 1–5 EMOS scale (note 16). `VoiceMOS_SPL_Revision_Checklist_v2.md` (Stages 2 and 3) turns these into computations.

This entry fixes those computations before they run. It is not a new hypothesis test. It re-summarises archived results, with an SD in place of the interval, and adds the conventional metrics. Nothing in A20 to A27 is re-run for a new decision, re-tuned or reinterpreted. The A21 and A26 decisions stand on their archived intervals.

## Choices, settled at approval

1. **Timing.** `predict`, `dryrun` and `hash` run now. `score` runs after the human audit (v2 Stage 1). It refuses while `outputs/revision/audit/independent_human_audit.md` reads "Status: NOT STARTED", unless it is given `--before-audit`; any such override is recorded in the outcome entry.
2. **Development labels.** The sixth read of `dev_with_labels.csv` is approved, at `score` only. The human auditor's own read is logged separately.
3. **Which SDs.** An SD is written for every replayed row: each encoder and the encoder mean of every contrast listed under Part 2. The letter draws on the 22 values of `outputs/revision/results/letter_values.csv` and on the per-encoder rows of the two without-dominant-system VoiceMOS contrasts.
4. **SDs for the practical metrics.** Yes.
5. **Clipping.** No clipped variant is computed.
6. **SD unit.** The paired-bootstrap SD. If Paula prefers an SD across outer folds for the acted corpora, that needs a dated addition. (The per-fold values are already saved in `outputs/tds/phase5/per_fold.csv`.)

## Exactly what runs

### Part 1 — U on the development partition (no held-out label)

A26 fixed U+E, T and INT, so the 16 metric cases of Part 3 lack U's development predictions.
- Each encoder's state comes from `tds_a26.fitted`: A21's pipeline (`outputs/tds/phase2/pipeline.json`) and the four linear read-outs, refitted on the 12,746 training rows.
- U is predicted on A26's development features (`outputs/final/a26/frozen_feats/`) at A21's training-selected penalty: WavLM α = 1, HuBERT α = 10⁴ (`outputs/tds/phase2/linear_selected.csv`).
- Checks before use: the same state reproduces A21's saved evaluation predictions of U, U+E, T and INT, and A26's saved development predictions of U+E, T and INT, each to within 1e-9.

### Part 2 — bootstrap SDs by exact replay

No replicate array was saved, so every listed contrast's original bootstrap is rerun: the same function, the same rows in the same order, the same prediction columns in the same order, `RandomState(0)` and B = 4,000.

| archived rows | rows | prediction columns, in order | function |
|---|---|---|---|
| A21, `outputs/tds/phase2/contrasts.csv` | the 2,731 evaluation rows in `eval_rows.csv` order; all systems, and without sys010 (a fresh stream) | per encoder, the eight columns of `outputs/tds/phase2/preds/{encoder}_preds.csv` | `tds_phase1.boot` |
| A26, `outputs/final/a26/contrasts.csv`, and A27's development macro-cell rows, `outputs/final/a27/results/b2_con.csv` | the 2,731 development rows in `dev_rows.csv` order; all systems, and without sys012 | per encoder, U+E, T and INT of `outputs/final/a26/preds/` | `tds_phase1.boot` |
| A25.1, VoiceMOS rows of `outputs/final/results/a25_scores.csv` | the evaluation rows, all systems | per encoder U, U+E, T and INT; per encoder REC-I and REC-L; the four eGeMAPS read-outs | `tds_phase1.boot` |
| A22, `outputs/tds/phase5/contrasts.csv` | the included clips of `outputs/tds/phase3/labels/labels_{corpus}.csv` | per encoder U, U+E, T, INT, NL-U, NL-(U+E), NL-T and NL-INT; then the emotion2vec+ target posterior | `tds_external.fold_boot` inside folds; `tds_external.actor_boot` pooled |
| A23, `outputs/final/results/r1_within.csv` | the same clips | per encoder U, U+E, T and INT | `tds_a23.within_actor_boot` |
| A25.1, acted rows of `a25_scores.csv` | the same clips | as for A25.1 VoiceMOS, per corpus | `tds_external.fold_boot` |

Contrasts replayed, for each encoder and the encoder mean (the mean is formed inside each replicate):
- A21: R_target INT − (U+E), T − (U+E) and INT − T, for all systems and without sys010; macro-cell INT − (U+E), all systems.
- A26: R_target INT − (U+E), T − (U+E) and INT − T, for all systems and without sys012.
- A27: macro-cell INT − (U+E), development, all systems.
- A25.1: T − REC-L on VoiceMOS (R_target, all systems) and on RAVDESS and CREMA-D (inside folds).
- A22: INT − (U+E) inside folds on RAVDESS and CREMA-D, and pooled on RAVDESS.
- A23: INT − (U+E) within actor, on RAVDESS and CREMA-D.

**Replay gate.** For every replayed row, the recomputed observed value, the bootstrap mean (where archived), the 2.5% and 97.5% points and the fraction above zero must lie within 1e-12 of the archived row, and the number of valid replicates must be equal. If any row fails, the run stops and no SD is reported.

Per row:
- the archived full-sample estimate, unchanged;
- the SD of the valid replicate contrasts, ddof = 1;
- the bootstrap mean;
- the asymmetry, (hi95 − estimate) / (estimate − lo95).

All replicate contrasts are saved in `bootstrap_contrasts.npz`.

**Mixture diagnostic (v2 Stage 2).** Each replicate's encoder-mean INT − (U+E) contrast is joined to the number of times that replicate drew the dominant system. The run reports the mean and SD of the contrast for replicates with 0, 1 and 2 or more draws. This covers sys010 on the evaluation set (all systems) and sys012 on the development partition (all systems). The draw counts come from the resample generator and must equal `outputs/revision/results/draw_counts_*.csv`. This describes the bootstrap distribution. It is not a test.

### Part 3 — conventional metrics (v2 Stage 3B)

There are 16 cases: two partitions × two encoders × U, U+E, T and INT, all on the same utterances. Evaluation predictions come from `outputs/tds/phase2/preds/`. Development predictions are A26's plus Part 1's U. Each case gets:
- `R_target`, as in A21 and A26 (`tds_phase1.metrics`);
- pooled utterance SRCC, the Spearman correlation (average ranks) between reference EMOS and prediction over the whole partition (`tds_phase1.metrics`);
- MAE and RMSE in EMOS points, on the raw stored predictions with no clipping and no calibration.

The run also reports:
- encoder means of each metric;
- the bootstrap SD of each metric, and of its paired difference INT − (U+E), from the all-systems stream of Part 2. The resamples come from `tds_a23.vm_resamples`, which consumes the stream exactly as `boot` does.

Checks:
- every R_target already archived (`outputs/tds/phase2/scores.csv`, `outputs/final/a26/scores.csv`) is reproduced within 1e-12;
- the per-replicate R_target from the generator equals `boot`'s within 1e-12;
- the pooled SRCC, MAE and RMSE agree with an independent `scipy` and `numpy` computation within 1e-12.

REC-L predicts a category probability, so it gets no error metric. Outputs: `metrics_revision.csv` and `metrics_contrasts_revision.csv`.

Stated now, before any value is seen: the penalties were selected by training-fold R_target, not by error. HuBERT's U+E sits at the top of its grid, and its within-emotion prediction SD is 0.001 EMOS (`outputs/revision/freeze/prediction_scale.csv`). Its MAE and RMSE will therefore be close to those of an emotion-mean predictor. The error metrics are secondary and may rank the read-outs differently from R_target. Status line for the letter: "computed during revision, after the primary within-target contrast, using the original frozen predictions and penalties selected by training-fold R_target".

## Label reads

- Training: `eMOS_mean` of `outputs/spl/probe_feats/train_rows.csv`, for Part 1's refit (as A26).
- At `score` only:
  - evaluation: `eMOS_mean` of `outputs/spl/probe_feats/eval_rows.csv`, the column A21 scored;
  - development: `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv`, columns wavID and eMOS only, after its SHA-256 is checked against A26's pin. This is the file's sixth read;
  - acted corpora: column `y` of the included clips of `outputs/tds/phase3/labels/labels_{ravdess,cremad}.csv`.

## Dry run

`dryrun` reads no real held-out label. It runs every computation of Parts 2 and 3 at B = 4,000 on synthetic labels:
- VoiceMOS evaluation and development: drawn with replacement from the training EMOS means, `RandomState(28)` and `RandomState(29)`.
- RAVDESS and CREMA-D: k/10 with k ~ Binomial(10, 0.6), `RandomState(30)` and `RandomState(31)`.

Requirements:
- the replay gate must reject the synthetic replay of every row (a negative control: synthetic labels cannot return the archived intervals);
- the generator-against-`boot` check and the metric cross-checks must pass.

## Order

1. This entry is appended to the amendment log in CRLF.
2. `predict` (Part 1), with its checks.
3. `dryrun`.
4. `hash`: SHA-256 of this protocol, `src/tds_a28.py`, the original modules it imports, every row, prediction, feature and archived-result file it reads, the development label file (bytes only; it must equal A26's pin), and the Part 1 and dry-run outputs. The hashes are appended to the log.
5. `score`, once, after the human audit, behind a lock file. It refuses if any hashed file has changed. It runs the replay gate, then Part 2, then Part 3, and appends the outcome to the log.

## What this entry cannot change

- No estimate, interval or verdict of A20 to A27 changes.
- Nothing is selected, refitted or tuned on evaluation or development labels. Part 1's refit uses A21's training-selected penalty.
- The SDs are sampling SDs of fixed-model contrasts, equivalent to bootstrap standard errors. They are not across-run SDs. An SD is not a test, and "two SDs from zero" is never written.
