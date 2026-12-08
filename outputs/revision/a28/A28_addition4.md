# A28 addition 4 — eGeMAPSv02 numbers for the letter, drafted 29 October 2026 BEFORE anything under it runs

Status: FROZEN on 29 October 2026 at 20:19. Approved by Md Raihan on 29 October 2026 in reply to the draft
(`A28_addition4_draft.md`) and two questions: "Approve, run all (Recommended)" for the approval, and "do all" for the
mechanism scope. Choices 2 and 4 were not asked separately and take the draft's first option (see "Choices"). Written
and frozen by the AI assistant at that instruction. Before freezing, the assistant changed the draft in four ways:
- the `feats` step became `predict`, which writes the development features and predictions, label-free, before
  anything is hashed (as A26 did);
- Part 3 computes all 88 functionals in one pass, the eight cues being a subset;
- the dry run's checks are spelled out;
- that INT and T coincide is recorded as a note, not a gate.

Nothing under this addition had run, and no eGeMAPS development value or cue-panel SD had been computed or seen, when
it was frozen.

## Why

Md Raihan asked to keep the eGeMAPS check and give its numbers: "the INT minus U+E difference with its bootstrap SD
for eGeMAPS on evaluation, development, CREMA-D and RAVDESS, as one row group in the main table, marked post hoc", the
RAVDESS interval reported as is, one name (eGeMAPSv02), and within-emotion feature correlations as measured evidence
for emotion-dependent weights. The letter had reported the check in words only, which a reader cannot review, and the
numbers do not exist in the letter's format:

- A25 (15 October) saved each eGeMAPS contrast's estimate and 95% interval but not its replicates, and A28 did not
  record these contrasts, so there is no SD.
- eGeMAPS was never run on the development partition. A25 predates A26 (20 October), and A26 re-ran nothing from A20
  to A25.
- The prespecified A25.2 cue panel (eight eGeMAPSv02 cues, within-emotion Spearman with EMOS on the training rows)
  shows associations that change sign across emotions. It has no uncertainty.

Archived values, for orientation (A25 outcome, intervals not SDs): INT − (U+E) +0.274 [+0.087, +0.337] on the
VoiceMOS evaluation set, +0.085 [+0.064, +0.110] on CREMA-D, +0.039 [−0.015, +0.077] on RAVDESS. On VoiceMOS, INT's
selected penalties (λ_w = 500, λ_δ = 100, so λ_w = Kλ_δ with K = 5) are the T limit, so INT and T coincide there.

## Status of the analysis

Post hoc. Part 1 replays archived estimates and adds their SDs; Parts 2 and 3 are new computations specified after the
primary results were scored. Nothing here has a decision rule beyond the letter's: a comparison whose 95% percentile
interval includes zero "did not establish a difference". The letter labels all of it post hoc.

## What runs

### Part 1: SDs for A25.2's archived eGeMAPS contrasts (replay)

- **Rows and predictions.** Exactly as A28 replays A25.1: `tds_a28.cols_a25(name, rows)`, whose columns already
  include A25.2's eGeMAPS read-outs (`outputs/final/a25/preds/egemaps_{voicemos,ravdess,cremad}_linear.csv`).
- **Draws.** A25's calls, unchanged: on the evaluation rows `tds_phase1.boot(..., RandomState(0))`, B = 4,000, with
  all systems and without sys010; on the acted corpora `tds_external.fold_boot(..., RandomState(0))`, fold-wise. These
  are the draws behind A25's intervals.
- **Contrasts.** On eGeMAPS: INT − (U+E) (the letter's), T − (U+E), INT − T. Views: VoiceMOS R_target with all systems
  (letter) and without sys010 (repository); RAVDESS and CREMA-D fold-wise (letter).
- **Reported.** Each replicate array's SD (ddof = 1), mean and 95% percentile interval. The arrays are saved so the
  SDs can be rechecked without labels.

### Part 2: eGeMAPS on the development partition (new)

- **Rows.** A26's 2,731 development rows (`outputs/final/a26/dev_rows.csv`), in that order.
- **Features (`predict`, audio only).** `tds_a25.egemaps_extractor()`, which pins `opensmile` 2.6.0 and the 88
  eGeMAPSv02 functional names and order. Input: the SV56-normalized 16 kHz waveforms A26's features read
  (`work/wav16k.npy` with `work/wav16k_index.csv`; all 2,731 development clips are in it), one `process_signal` call
  per whole clip. Any non-finite value stops the run; clips without voiced frames are counted and kept, as in A25.2.
- **Read-outs (`predict`, training labels only).** A25.2's VoiceMOS path (`tds_a25.predict_egemaps`): the selection is
  rerun on the training rows with A25.2's final grids and must return the recorded choice; U, U+E, T and INT are refit
  on all 12,746 training rows, each feature z-scored with the training rows' statistics (`tds_a25.vm_linear_predict`
  with `tds_a25.Standardise`), and applied to the development rows. The predictions are written and hashed before any
  held-out label is read.
- **Score.** R_target with A26's eligibility. Quantities: each read-out's R_target, INT − (U+E) (letter), T − (U+E),
  INT − T, and each read-out's eGeMAPS − SSL difference (encoder mean; repository). Views: all 13 systems (letter) and
  without sys012 (repository). Draws: `tds_phase1.boot(..., RandomState(0))`, B = 4,000, on the same rows as A26, with
  A26's SSL predictions as further columns, so the draws are those behind A26's and A28's development SDs.

### Part 3: uncertainty for the cue panel (mechanism evidence)

- **Statistic.** The tie-exact A25.2 cue panel (A25 correction 1, `tds_a25_cuecheck.cue_panel`) for all 88 functionals:
  for each intended emotion and functional, the Spearman correlation of feature and EMOS residuals after each
  (system, emotion) mean is removed, on A21's 12,746 training rows. Residuals are rounded to 12 decimals before ranking;
  groups under two clips are left out; NA with fewer than three groups or a constant residual. The eight prespecified
  cues (F0 mean, F0 variability, alpha ratio, loudness 20th to 80th percentile range, spectral flux, jitter, shimmer,
  HNR) are a subset of the 88.
- **Draws.** A21's two-stage design on the training rows (`tds_a23.vm_resamples`: systems, then utterances within each
  drawn system), RandomState(0), B = 4,000. Each drawn copy of a system is its own group, so a system drawn twice is
  centered as two groups. The panel is recomputed in every replicate.
- **Reported.** Per functional and emotion: SD (ddof = 1), 95% percentile interval, valid replicates (undefined ones
  counted, left out). The full 88 × 5 table goes to the repository, with the eight cues' replicate arrays.
- **Letter summary, fixed now, on the eight cues only.** (a) The number of cues, of eight, with two emotions whose
  intervals both exclude zero on opposite sides. (b) The cue with the largest spread between its highest and lowest
  within-emotion correlation, given as those two values with SDs. On the archived estimates (A25 outcome, seen on
  15 October) (b) is spectral flux, +0.191 for happy and −0.267 for sad; the SDs are not known. If (a) is zero, the
  letter says so. The all-88 table is never quoted in the letter; its count of functionals with opposite-signed
  intervals is repository-only, post hoc and uncorrected for multiple comparisons.
- **Reading.** Descriptive associations in the training data; not evidence of which cues listeners use.

## Gates

If a gate fails, nothing from that part is reported and the letter keeps its current text for it.

1. **Part 1 (`score`).** Every replayed estimate, interval end, share above zero and replicate count equals the
   archived A25.2 row in `outputs/final/results/a25_scores.csv` within 1e-12 (`tds_a28.gate`). In the same run, the
   encoder-mean A25.1 T − REC-L replicate arrays of the same draws equal the ones A28 saved
   (`outputs/revision/a28/results/bootstrap_contrasts.npz`, keys `A25.1|evaluation|R_target, all systems|encoder
   mean|T - REC-L`, `A25.1|ravdess|fold-wise|...` and `A25.1|cremad|fold-wise|...`) within 1e-12.
2. **Part 2 (`predict`).** Five evaluation clips (RandomState(0)) re-extracted reproduce A25's stored eGeMAPS values
   within 1e-9; the VoiceMOS selection returns A25.2's recorded choice; the refit reproduces A25.2's hashed evaluation
   predictions (`outputs/final/a25/preds/egemaps_voicemos_linear.csv`) within 1e-9. If any fails, no development
   feature or prediction is written.
3. **Part 2 (`score`).** The SSL read-outs' development R_target equals A26's archived values (`scores.csv`) within
   1e-12, and their encoder-mean INT − (U+E) replicate arrays equal A28's saved ones
   (`A26|development|R_target, all systems|encoder mean|INT - U+E` and `...|R_target, no sys012|...`) within 1e-12.
4. **Part 3.** The 88-column panel equals `tds_a25_cuecheck.cue_panel` on the eight cues for the same labels within
   1e-12 (both runs), and the full-sample panel equals `outputs/final/results/a25_cue_panel_tie_exact.csv` in all 40
   VoiceMOS cells within 1e-12 (`score`).
5. **Dry run.** Every step of `score` runs first at B = 4,000 on synthetic labels (seeds 34 evaluation, 35
   development, 36 RAVDESS, 37 CREMA-D, 38 training rows; VoiceMOS labels drawn from the training EMOS, acted rates
   binomial tenths), before any real held-out label is read. Its checks:
   - negative controls: no synthetic Part 1 INT − (U+E) estimate returns its archived row; the synthetic T − REC-L
     arrays are not A28's; the synthetic cue panel is not the archived one;
   - Part 2: adding the eGeMAPS columns leaves the SSL estimates and draws exactly as `tds_phase1.metrics` and `boot`
     give them on the SSL columns alone;
   - Part 3: the gate 4 comparison with `tds_a25_cuecheck.cue_panel`.

## What it can change in the letter

If the gates pass, every value is reported as it comes out, including a development contrast that is small, negative
or has an interval including zero:

- **Table I:** a row group "eGeMAPSv02 read-outs (post hoc)" with INT − (U+E) (SD) for the evaluation set (all 14
  systems), the development partition (all 13 systems), CREMA-D inside folds and RAVDESS inside folds. Generated by
  `src/tds_rev_tables.py` from this addition's outputs.
- **Section II-C:** the eGeMAPSv02 sentence (88 functionals, z-scored with training-row statistics, no dimensionality
  reduction) returns.
- **Section IV:** one sentence on the eGeMAPSv02 result, pointing to Table I, with RAVDESS reported as is; one sentence
  with the cue-panel summary, labeled post hoc and descriptive. "eGeMAPSv02" in both sections.
- Every computed value is archived whatever it shows.

## Label reads and code

- **Training labels** (Parts 2 and 3), as every read-out uses them.
- **Evaluation labels** through `tds_phase1.load_rows(eval_labels=True)` (Part 1). This set is previously inspected.
- **Acted-corpus labels** (Part 1), as A28 read them.
- **Development labels,** `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv`, checked against A26's SHA-256
  (Part 2). This is the **eighth read**, before the human audit, logged in the amendment log. The auditor's read would
  then be the ninth.
- **A new script, `src/tds_a28_add4.py`,** with `freeze`, `predict`, `dryrun`, `hash` and one locked `score` that
  records whether it ran before the human audit. It imports the hashed `tds_a28.py`, `tds_a25.py` and `tds_a26.py`, and
  `tds_a25_cuecheck.py`, without editing them. `freeze`, `predict`, `dryrun` and `hash` read no evaluation,
  development or acted-corpus label.
- Outputs go to `outputs/revision/a28/addition4/{feats,preds,dryrun,results}`. The outcome is appended to the
  amendment log (CRLF, append-only).

## Space

The eGeMAPS text and table rows need about 12 lines; page 4 has about 7 free (references [1] and [2] sit at its foot).
About 5 lines must come out elsewhere. A candidate is the "Further post-hoc checks are in the repository" sentence
(the T read-out swap and the nonlinear read-out), which reports two checks in words only. This is a letter decision,
made with Md Raihan when the numbers exist.

## Choices

1. **Development run:** now, before the human audit (the eighth development-label read). Answered: "Approve, run all".
2. **Exclusion views** (without sys010 and without sys012): repository only (draft default; not asked).
3. **Mechanism scope:** "do all": the eight prespecified cues with SDs for the letter summary, and all 88 functionals
   with SDs for the repository.
4. **Letter summary of the cue panel:** the count and the widest-spread cue, as fixed above (draft default; not asked).
