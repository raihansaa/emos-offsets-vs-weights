# A28 addition 4 — eGeMAPSv02 numbers for the letter, drafted 29 October 2026 BEFORE anything under it runs

Status: DRAFT, not frozen. Written by the AI assistant on 29 October 2026 after Md Raihan asked to keep the eGeMAPS check
and give its numbers: "the INT minus U+E difference with its bootstrap SD for eGeMAPS on evaluation, development, CREMA-D
and RAVDESS, as one row group in the main table, marked post hoc", the RAVDESS interval reported as is, one name
(eGeMAPSv02), and within-emotion feature correlations as measured evidence for emotion-dependent weights. Nothing under
this addition runs before Md Raihan approves it and it is frozen. Open choices are at the end.

## Why

The letter reported the eGeMAPS check in words only, which a reader cannot review. The numbers do not exist in the
letter's format:

- A25 (15 October) saved each eGeMAPS contrast's estimate and 95% interval but not its replicates, and A28 did not
  record these contrasts, so there is no SD.
- eGeMAPS was never run on the development partition. A25 predates A26 (20 October), and A26 re-ran nothing from A20
  to A25.
- The prespecified A25.2 cue panel (8 eGeMAPSv02 cues, within-emotion Spearman with EMOS on the training rows) shows
  associations that change sign across emotions. It has no uncertainty.

Archived values, for orientation (A25 outcome, intervals not SDs): INT − (U+E) +0.274 [+0.087, +0.337] on the
VoiceMOS evaluation set, +0.085 [+0.064, +0.110] on CREMA-D, +0.039 [−0.015, +0.077] on RAVDESS. On VoiceMOS, INT's
selected penalties (λ_w = 500, λ_δ = 100, so λ_w = Kλ_δ with K = 5) are the T limit, so INT and T coincide there.

## Status of the analysis

Post hoc. Part 1 replays archived estimates and adds their SDs; Parts 2 and 3 are new computations specified after the
primary results were scored. Nothing here has a decision rule beyond the letter's: a comparison whose 95% percentile
interval includes zero "did not establish a difference". The letter labels all of it post hoc.

## What runs

### Part 1: SDs for A25.2's archived eGeMAPS contrasts (replay)

- **Rows and predictions.** Exactly as A28 replays A25.1: `tds_a28.cols_a25(name, rows)`, whose columns already include
  A25.2's eGeMAPS read-outs (`outputs/final/a25/preds/egemaps_{voicemos,ravdess,cremad}_linear.csv`).
- **Draws.** A28's calls, unchanged: VoiceMOS evaluation `tds_phase1.boot(..., RandomState(0))`, B = 4,000; acted
  corpora `tds_external.fold_boot(..., RandomState(0))`, fold-wise. These are the draws behind A25's intervals.
- **Contrasts.** On eGeMAPS: INT − (U+E) (the letter's), T − (U+E), INT − T. Views: VoiceMOS R_target with all systems
  (letter) and without sys010 (archive); RAVDESS and CREMA-D fold-wise (letter).
- **Reported.** Each replicate array's SD (ddof = 1), its mean and 95% percentile interval; the arrays are saved
  (`bootstrap_contrasts.npz`) so the SDs can be rechecked without labels.

### Part 2: eGeMAPS on the development partition (new)

- **Rows.** A26's 2,731 development rows (`outputs/final/a26/dev_rows.csv`), in that order.
- **Features (audio only).** `tds_a25.egemaps_extractor()`, which pins `opensmile` 2.6.0 and the 88 eGeMAPSv02
  functional names and order. Input: the SV56-normalized 16 kHz waveforms A26's features read (`work/wav16k.npy` with
  `work/wav16k_index.csv`; all 2,731 development clips are in it), one `process_signal` call per whole clip. Any
  non-finite value stops the run; clips without voiced frames are counted and kept, as in A25.2.
- **Read-outs.** U, U+E, T and INT refit on all 12,746 training rows with the penalties A25.2 recorded
  (`outputs/final/a25/selection/egemaps_chosen_all.csv`; nothing is selected anew), each feature z-scored with the
  training rows' statistics (`tds_a25.vm_linear_predict` with `tds_a25.Standardise`), then applied to the development
  rows.
- **Score.** R_target with A26's eligibility. Contrasts INT − (U+E) (letter), T − (U+E) and INT − T. Views: all 13
  systems (letter) and without sys012 (archive). Draws: A26's `tds_phase1.boot(..., RandomState(0))`, B = 4,000, on the
  same rows, so they are the draws behind A26's and A28's development SDs.
- **Archive only.** The paired eGeMAPS − SSL difference of each read-out's R_target, as A25.2 reported for the
  evaluation set.

### Part 3: uncertainty for the cue panel (mechanism evidence)

- **Statistic.** The tie-exact A25.2 cue panel (A25 correction 1): for each intended emotion and each of the eight
  prespecified cues (F0 mean, F0 variability, alpha ratio, loudness 20th to 80th percentile range, spectral flux,
  jitter, shimmer, HNR), the Spearman correlation of cue and EMOS residuals after each (system, emotion) mean is removed,
  on A21's 12,746 training rows. Residuals rounded to 12 decimals before ranking; groups under two clips left out; NA
  with fewer than three groups or a constant residual.
- **Draws.** A21's two-stage design on the training rows (`tds_a23.vm_resamples`: systems, then utterances within each
  drawn system), RandomState(0), B = 4,000. Each drawn copy of a system is its own group, so a system drawn twice is
  centered as two groups. The panel is recomputed in every replicate.
- **Reported.** Per cue and emotion: SD (ddof = 1), 95% percentile interval, valid replicates (undefined ones counted,
  left out). The full 8 × 5 table goes to the repository.
- **Letter summary, fixed now.** (a) The number of cues, of eight, with two emotions whose intervals both exclude zero
  on opposite sides. (b) The cue with the largest spread between its highest and lowest within-emotion correlation,
  given as those two values with SDs. On the archived estimates (A25 outcome, seen on 15 October) (b) is spectral flux,
  +0.191 for happy and −0.267 for sad; the SDs are not known. If (a) is zero, the letter says so.
- **Reading.** Descriptive associations in the training data; not evidence of which cues listeners use.

## Gates

If a gate fails, nothing from that part is reported and the letter keeps its current text for it.

1. **Part 1.** Every replayed estimate, interval and replicate count equals the archived A25.2 row in
   `outputs/final/results/a25_scores.csv` within 1e-12. In the same run, the A25.1 T − REC-L replicate arrays A28
   saved (keys `A25.1|...|T - REC-L` in `outputs/revision/a28/results/bootstrap_contrasts.npz`) come back within
   1e-12, which ties the draws to A28's.
2. **Part 2, features.** Re-extracting five evaluation clips (RandomState(0)) reproduces A25's stored eGeMAPS values
   within 1e-9.
3. **Part 2, read-outs.** The refit reproduces A25.2's hashed evaluation predictions
   (`outputs/final/a25/preds/egemaps_voicemos_linear.csv`) within 1e-9 before any development row is predicted.
4. **Part 2, score.** In the same run, the SSL read-outs' development R_target equals A26's archived values within
   1e-12, and the SSL INT − (U+E) replicate array equals A28's saved one
   (`A26|development|R_target, all systems|encoder mean|INT - U+E`) within 1e-12.
5. **Part 3.** The full-sample panel equals `outputs/final/results/a25_cue_panel_tie_exact.csv` within 1e-12 in every
   cell.
6. **Dry run.** Every step runs first on synthetic labels (A28's `synthetic_labels`, new seeds 34 and 35), before any
   real label is read. Gates 1, 4 and 5 then compare with values recomputed on the same synthetic labels, and as a
   negative control the synthetic values must not reproduce the archive.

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
- **A new script, `src/tds_a28_add4.py`,** with `freeze`, `feats` (audio only), `dryrun`, `hash` and one locked
  `score` that records whether it ran before the human audit. It imports the hashed `tds_a28.py`, `tds_a25.py` and
  `tds_a26.py` without editing them.
- Outputs go to `outputs/revision/a28/addition4/{feats,dryrun,results}`. The outcome is appended to the amendment log
  (CRLF, append-only).

## Space

The eGeMAPS text and table rows need about 12 lines; page 4 now has about 7 free (references [1] and [2] sit at its
foot). About 5 lines must come out elsewhere. A candidate is the "Further post-hoc checks are in the repository"
sentence (the T read-out swap and the nonlinear read-out), which reports two checks in words only. This is a letter
decision, made with Md Raihan when the numbers exist.

## Open choices (first option is the default)

1. **Development run:** now, before the human audit (the eighth development-label read), as A28 and additions 2 and 3
   were scored before it; or wait for the audit, with the development row marked "not run".
2. **Exclusion views** (without sys010 and without sys012): repository only; or also in Table I.
3. **Mechanism scope:** the eight prespecified A25.2 cues with SDs; or all 88 functionals as well (repository only,
   post hoc, with many comparisons).
4. **Letter summary of the cue panel:** the count and the widest-spread cue, as fixed above; or the full 8 × 5 panel in
   the repository with no number in the letter.
