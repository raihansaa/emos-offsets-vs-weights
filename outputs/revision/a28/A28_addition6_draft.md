# A28 addition 6 — nested system-held-out cross-validation on the training systems, drafted 29 October 2026 BEFORE anything under it runs

Status: DRAFT, not frozen. Written by the AI assistant on 29 October 2026 after Md Raihan answered "Draft it" to the
question whether to draft Part 4 of addition 5 as a separate addition. Nothing under this addition runs before he
approves it and it is frozen. It would be a CPU job of likely hours, so after a short timing run he starts the full run
himself or tells the assistant to. Open choices are at the end.

## Why

A review asked whether the effect "survives genuinely held-out synthesis systems". The VoiceMOS evaluation and
development partitions share most systems with training, and their evidence on systems absent from training rests on
sys010 and sys012. A21's five system-grouped training folds selected the layer, the scaling and every penalty, so their
held-out scores are tuning results, not a validation. A nested design gives a held-out-system estimate in which every
choice is made without the held-out systems.

## Transcripts (added 30 October 2026, from a second pasted review)

The review asked for outer folds that hold out transcripts as well as systems. It proposed removing from the outer
training rows every utterance whose transcript occurs in the held-out systems. A label-free count
(`outputs/revision/checks/transcript_disjoint_feasibility.py`, `TRANSCRIPT_DISJOINT_FEASIBILITY.md`) shows this is
impossible here. The 12,746 training rows contain only 34 distinct transcripts, and each of the ten systems speaks all
34, so that removal leaves no training row in any fold.

A crossed design is feasible. Systems are split into A21's five folds and transcripts into five groups. Each of the 25
blocks tests on the rows of its held-out systems that use its held-out transcripts (434 to 627 rows; every emotion has
at least 79). It trains on the rows outside both (7,710 to 8,459 rows, 60% to 66% of the training data). Choice 6
below adds it.

## Status of the analysis

Post hoc, and a within-training transfer check, not an independent test. The ten training systems are the data on
which the method was developed, and the outer folds below are A21's selection folds. It reads training labels only; no
evaluation, development or acted-corpus label.

## What runs

- **Rows.** A21's 12,746 training rows from ten systems, with their listener-mean EMOS and intended emotions.
- **Outer folds (choice 1).** A21's five system-grouped folds (`tds_phase2.train_frame`, `GroupKFold(5)`), two whole
  systems each.
- **Inside each outer fold, on the other eight systems only.** Everything A21 selected is selected again (choice 2):
  - the layer and the scaling, with U+E, over A21's candidates;
  - then each read-out's penalties over its own A21 grid;
  - both by mean held-out R_target over inner system-grouped folds of the eight systems (four folds of two systems;
    first maximum, as in A21).

  The PCA (256 components), its centering and scaling, and the final standardization are refitted on the eight systems.
  REC-L (choice 3) chooses C by inner cross-entropy, as A25.1 does. Each read-out is then refit on the eight systems and
  predicts the two held-out systems.
- **Statistic.** R_target on each outer fold's held-out systems, with A21's eligibility (at least 30 utterances and more
  than five distinct labels per emotion). The reported value is the mean over the five outer folds, as the acted
  corpora's within-fold statistic is taken. Read-outs: U, U+E, T, INT and REC-L, per encoder and encoder mean.
  Contrasts: INT − (U+E), T − (U+E), INT − T, T − REC-L and INT − REC-L. Per-fold values and the selected settings are
  archived.
- **Uncertainty (choice 4).** Each outer fold has only two held-out systems, so systems cannot be resampled inside a
  fold. The proposal is a fold-stratified bootstrap of utterances within each held-out system (B = 4,000,
  RandomState(0)), conditional on the held-out systems, with the per-fold spread shown beside it.

## Gates

- With the inner selection switched off and A21's choices imposed, the pipeline reproduces A21's training-fold held-out
  R_target (`outputs/tds/phase2/linear_selection.csv`) within 1e-9 on every fold.
- A dry run on synthetic labels at small B exercises every step, and a timing run on one outer fold estimates the full
  runtime before anything is scored.

## What it can change in the letter

At most one sentence in Section IV, labeled post hoc and as a within-training check, giving INT − (U+E) on held-out
training systems (estimate, SD), with details in the repository. If the result is small, negative or has an interval
including zero, that is reported as is.

## Code

`src/tds_a28_add6.py` (`freeze`, `dryrun`, `time`, `hash`, one locked `score`), reusing the hashed fitting code
(`tds_phase1.Fitted`, `tds_phase2.Pipeline` and grids, `tds_a25` REC-L) without editing it. Outputs go to
`outputs/revision/a28/addition6/`; the outcome is appended to the amendment log.

## Open choices (first option is the default)

1. **Outer folds:** A21's five two-system folds; or leave one system out (ten folds; more refits).
2. **What is reselected inside:** layer, scaling and penalties; or penalties only, with A21's layer and scaling (faster,
   but those were chosen with the held-out systems in view).
3. **REC-L:** included; or left out.
4. **Uncertainty:** the fold-stratified bootstrap of utterances within held-out systems; or the per-fold spread only.
5. **Running:** after the timing run, Md Raihan starts the full run; or the assistant starts it after the timing run.
6. **Transcripts:** systems held out only, as above; or the crossed design. In the crossed design, each of A21's five
   system folds is crossed with five transcript groups, giving 25 blocks. Each block's training rows exclude both its
   held-out systems and its held-out transcripts, and inner selection uses system-grouped folds of those rows. This
   roughly quintuples the refits.
