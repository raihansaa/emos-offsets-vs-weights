# A28 addition 3 — a per-emotion breakdown of the primary contrast for a Figure 2, drafted 29 October 2026 BEFORE anything under it runs

Status: FROZEN on 29 October 2026 at 15:05. Approved by Md Raihan on 29 October 2026 with the message "add figure 2", in reply to the draft and its four open choices. The message did not answer the choices, so each is set to the first option the draft listed (see "Choices"). Written and frozen by the AI assistant at that instruction. Before freezing, the assistant corrected one sentence of the draft: the new script imports only the hashed `tds_a28.py`, not `tds_a28_add2.py`. It also wrote out how the dry run checks the gates. Nothing under this addition had run, and no per-emotion VoiceMOS value had been computed or seen, when it was frozen.

## Why

The revision plan (`VoiceMOS_SPL_Revision7_Combined_Editorial_and_Figure_Plan.md`, Section 4) asks for a Figure 2. It
would show whether the mean gain of INT over U+E is shared across intended emotions or concentrated in some of them, by
plotting within-emotion Spearman correlations of U+E and INT per emotion on both VoiceMOS partitions. No such values
exist. The only archived per-emotion file, `outputs/final/results/r1_per_emotion.csv`, covers RAVDESS and CREMA-D.
Computing them reads VoiceMOS labels.

## Status of the analysis

Post hoc and descriptive. It is specified after the primary results were scored. It has no decision rule and tests
nothing. The letter calls it post hoc, and the aggregate contrast and its SD stay in Table I.

## What runs

- **Rows.** The 2,731 evaluation and 2,731 development rows exactly as A21 and A26 scored them (A28's `vm_rows`).
- **Predictions.** U+E and INT for each encoder, read as A28 Part 3 reads them (`cols_part3`): A21's
  `outputs/tds/phase2/preds/{wavlm,hubert}_preds.csv` and A26's `outputs/final/a26/preds/{wavlm,hubert}_dev_preds.csv`,
  unrounded float64. Nothing is refitted.
- **Statistic.** For partition s, emotion e, encoder m and model M: r is the Spearman correlation (average ranks,
  `tds_phase1.rank_corr`) between EMOS and prediction among the partition's utterances with intended emotion e.
  Eligibility is R_target's: at least 30 utterances and more than five distinct label values. The plotted value is the
  mean of the two encoders' correlations; predictions are never averaged. Δ = INT − U+E of those encoder means.
- **Emotion order, fixed now.** Angry, Happy, Neutral, Sad, Surprise, the release's labels in alphabetical order. Never
  sorted by result.
- **Uncertainty (repository only).** A28 Part 3's resample generator (`tds_a23.vm_resamples`: systems, then utterances
  within each drawn system, each drawn copy its own cluster), `RandomState(0)`, B = 4,000. These are the same replicates
  as A28's R_target replay. In each replicate: per-emotion r for both models and encoders, the encoder mean inside the
  replicate, then Δ per emotion. Reported per emotion: Δ's bootstrap SD (ddof = 1), the 95% percentile interval and the
  number of valid replicates. An emotion that is ineligible or undefined in a replicate is counted and left out of that
  emotion's summary, never set to zero. Constant predictions give an undefined correlation, which is counted and
  reported.
- **Dominant-system exclusions (repository only).** The same values without sys010 (evaluation) and without sys012
  (development), each with its own bootstrap, as A21 and A26 did for the aggregate.
- **Encoder-specific values** are archived next to the encoder means.

## Gates

If any gate fails, nothing is reported and the letter is unchanged.

1. Every full-sample per-emotion r agrees with an independent `scipy.stats.spearmanr` computation within 1e-12.
2. The mean over the five emotions of the full-sample encoder-mean Δ reproduces the archived full-precision primary
   contrast within 1e-12: evaluation 0.34825475681311729 (`outputs/tds/phase2/contrasts.csv`, line 44) and development
   0.23077122654182131 (`outputs/final/a26/contrasts.csv`, line 8); likewise the archived values without sys010 and
   without sys012.
3. In every replicate where all five emotions are eligible and defined, the mean over emotions of the per-emotion Δ
   reproduces A28's saved replicate array within 1e-12 (`outputs/revision/a28/results/bootstrap_contrasts.npz`, keys
   `A21|evaluation|R_target, all systems|encoder mean|INT - U+E`, `A21|evaluation|R_target, no sys010|...`,
   `A26|development|R_target, all systems|...` and `A26|development|R_target, no sys012|...`). This ties the breakdown
   to the reported SDs replicate by replicate.
4. A dry run on synthetic labels (A28's `synthetic_labels` scheme, new seeds 32 and 33) exercises every step and draws
   the figure before any real label is read, so the layout is fixed before the values exist. In the dry run, gates 2
   and 3 compare against `tds_phase1.metrics` and `tds_phase1.boot` recomputed on the same synthetic labels, because the
   archive holds real-label values. As a negative control, the synthetic values must not reproduce the archive.

## Figure, fixed before any value is seen

- One column (3.5 in), a horizontal paired-dot plot drawn by `outputs/revision/letter/make_fig2.py` from the CSV this
  addition writes. For each emotion, in the fixed order, two rows: evaluation and development, labeled.
- U+E is an open circle and INT a filled square, so shape and color both differ. A thin grey segment joins U+E and INT
  for the same emotion and partition; it is not an interval.
- x axis: within-emotion Spearman correlation, −1 to 1, the same for both partitions, with a vertical line at 0.
- No whiskers, significance marks or causal labels. Vector PDF with embedded fonts; the script and the CSV it plots are
  archived.
- Caption, from the plan: "Within-emotion Spearman correlations for U+E and INT on the VoiceMOS evaluation and
  development partitions (post hoc). Points average the encoder-specific correlations; connecting lines show the change
  from U+E to INT and are not uncertainty intervals. Per-emotion uncertainty and sample counts are in the repository."

## What it can change in the letter

If the gates pass: Figure 2, and one sentence in Section III that describes the pattern over all five emotions in both
partitions, including any small or negative difference, and calls it post hoc and descriptive. Every computed value is
archived whatever it shows.

## Label reads and code

- **Evaluation labels** through `tds_phase1.load_rows(eval_labels=True)`. This set is previously inspected; its labels
  were read by earlier analyses, including A21 and A28.
- **Development labels**, `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv`, checked against A26's SHA-256.
  This is the **seventh read**, logged in the amendment log.
- **A new script, `src/tds_a28_add3.py`,** with `freeze`, `dryrun`, `hash` and one locked `score`. `score` refuses to
  run twice and records whether it ran before the human audit. It imports the hashed `tds_a28.py` without editing it.
- Outputs go to `outputs/revision/a28/addition3/{dryrun,results}`. The outcome is appended to the amendment log (CRLF,
  append-only).

## Space

Under the IEEEtran defaults, page 4 has room for a one-column figure, which moves more references to page 5. Under
SPL's 1-inch margin requirement, the letter is already about 25 to 30 lines too long, and a Figure 2 adds about 2.5 in
of column height. The margin question is still open.

## Choices

Each is set to the first option the draft listed, because the approving message did not answer them:

1. **When:** now, before the human audit, as A28 and addition 2 were. `score` runs with `--before-audit`, which the
   outcome records.
2. **Axis:** −1 to 1.
3. **Uncertainty and exclusions:** computed, for the repository.
4. **Placement:** Figure 2 in the letter.
