# A28 addition 6 — nested held-out-system and held-out-transcript cross-validation on the training data, recorded 30 October 2026 BEFORE anything under it runs

Status: FROZEN on 30 October 2026 at 12:02. Approved by Md Raihan on 30 October 2026 with "Approve, crossed design",
offered as follows: freeze with the crossed design and the draft's other defaults; the assistant runs a timing run
first, then Md Raihan starts the full run. Drafted by the AI assistant on 29 October (`A28_addition6_draft.md`) and
extended on 30 October from a second pasted review. That review asked for folds that hold out transcripts as well as
systems, and for every selection to be nested inside each outer training partition.

## Why

The VoiceMOS evaluation and development partitions share most systems, speakers and transcripts with training. Their
evidence on systems absent from training rests mainly on sys010 and sys012. A21's five system-grouped training folds
selected the layer, the scaling and every penalty, so their held-out scores are tuning results, not a validation. This
addition gives held-out estimates in which every choice is made without the held-out systems and without the
held-out transcripts.

The design that removes from training every transcript of the held-out systems is impossible here
(`outputs/revision/checks/TRANSCRIPT_DISJOINT_FEASIBILITY.md`). The training rows contain 34 transcripts, and all ten
systems speak all 34. The crossed design below is feasible.

## Status of the analysis

Post hoc, and a within-training transfer check, not an independent test. The ten training systems and their 34
transcripts are the data on which the method was developed. It reads training labels only (EMOS and the listeners'
category rates); no evaluation, development or acted-corpus label.

## What runs

- **Rows:** A21's 12,746 training rows (`tds_phase2.train_frame`), with listener-mean EMOS and intended emotions.
  Transcripts are normalized by `tds_a27.transcripts`.
- **Outer blocks.** A21's five system folds (`tds_phase2.train_frame`, two whole systems each) are crossed with five
  transcript groups (`GroupKFold(5)` over the sorted 34 normalized transcripts), giving 25 blocks.
  - Block (i, k) tests on the rows of fold i's two systems whose transcript is in group k.
  - It trains on the rows of the other eight systems whose transcript is not in group k.
  - The feasibility check found test blocks of 434 to 627 rows, with at least 79 per emotion, and training sets of
    7,710 to 8,459 rows.
- **Inside each block, on its training rows only.** Inner folds are `GroupKFold(4)` by system over the eight training
  systems. Every selection A21 made is made again, with A21's code and grids:
  - the layer and the scaling, by U+E's mean inner held-out R_target over A21's 28 candidates (`tds_phase2.LAYERS` x
    `PRESCALE`, first maximum), as `tds_phase2.run_select`;
  - each linear read-out's penalties (U, U+E, T, INT) over A21's grids (`tds_phase2.candidates`,
    `tds_phase1.choose`, first maximum), as `tds_phase2.run_fit`;
  - REC-L's C by inner soft binary cross-entropy (`tds_a25.select_binary`), as A25.1.

  The PCA (256 components), its centering and scaling and the final standardization are refitted inside every inner
  fold and on the block's training rows. Each read-out is refit on the block's training rows and predicts the block's
  test rows; REC-L is read at the intended emotion.
- **Statistic.** On each block's test rows, R_target uses A21's eligibility (`tds_external.per_group`, at least 30
  utterances and more than five distinct labels per emotion). Contrasts are paired over the emotions defined for both
  read-outs: INT − (U+E), T − (U+E), INT − T, T − REC-L and INT − REC-L. The reported value is the mean over the 25
  blocks, per encoder and encoder mean. Per-block values, the selections and the spread over blocks are archived.
- **Uncertainty.** A bootstrap of utterances within each held-out system of each block, stratified by block and system:
  B = 4,000 at `RandomState(0)`, consumed in block order and then system order. The same draws serve both encoders and
  every read-out, and the block mean is formed inside each replicate. It is conditional on the held-out systems and
  transcripts and treats utterances within a system as exchangeable. The SD over the 25 blocks is reported beside it.

## Gates (training labels only; each reproduces an archived value)

1. With all 12,746 rows, A21's five folds and the selection code above:
   - the layer-and-scaling scores equal `outputs/tds/phase2/pipeline_selection.csv` (each candidate's best lambda and
     its score) within 1e-9;
   - the chosen layers and scalings equal `pipeline.json`.
2. With A21's layers and scalings imposed:
   - every training-fold held-out R_target equals `outputs/tds/phase2/linear_selection.csv` (fold, candidate) within
     1e-9;
   - the chosen penalties equal `linear_selected.csv`.
3. `tds_a25.select_binary` on all rows with A21's folds returns A25.1's recorded C for each encoder.

## Dry run and timing

On synthetic training EMOS (drawn from the training values, independent of the audio; seed 52) and synthetic category
rates (`tds_a25.vm_cat` in its dry mode), block (0, 0) runs every step for both encoders, at B = 200 for the
bootstrap. The time it takes, times 25 plus the bootstrap, is the runtime estimate reported to Md Raihan before he
starts `score`.

## What it can change in the letter

At most one sentence in Section IV, labeled post hoc and as a within-training check, giving INT − (U+E) on held-out
systems and transcripts (estimate, SD), with the rest in the repository. A small, negative or uncertain result is
reported as is.

## Code

`src/tds_a28_add6.py` with these steps:
- `freeze`;
- `gate`;
- `dryrun` (the timing run);
- `hash`;
- one locked `score`, which Md Raihan starts.

It reuses the hashed fitting code (`tds_phase1`, `tds_phase2`, `tds_a25`, `tds_external`, `tds_a27`) without editing
it. Outputs go to `outputs/revision/a28/addition6/`; the outcome is appended to the amendment log.
