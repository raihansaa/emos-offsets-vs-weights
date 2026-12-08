# A28 addition 9 — per-cell uncertainty for Fig. 2, the cross-application matrix, drafted 30 October 2026 BEFORE anything under it runs

Status: DRAFT, not frozen. Written by the AI assistant on 30 October 2026 from a pasted review. It asks: "For each of
the 25 cells, calculate and save the full-sample estimate, paired bootstrap SD, and percentile interval", and to add to
Fig. 2's caption, "once the supporting results are actually available", that per-cell SDs, intervals and sample counts
are in the repository. Nothing under this addition runs before Md Raihan approves it and it is frozen.

## Why

Fig. 2 shows A23.1's 5 × 5 matrix (`outputs/final/results/r1_swap_matrix.csv`, encoder mean) as point estimates, and
Section IV quotes four of its cells (0.32, 0.28, −0.30, −0.24) as post-hoc point estimates. No per-cell uncertainty
exists: A23.1 and addition 7 saved replicate arrays only for S and for its own and other parts.

## What runs (evaluation labels only; no development label)

- **Data:** A23.1's T swap columns on VoiceMOS evaluation (`outputs/final/preds/tswap_voicemos_{enc}.csv`), every
  read-out applied to every utterance, with the official evaluation EMOS.
- **Cell:** the Spearman correlation of read-out j's predictions with EMOS on the utterances of intended emotion i.
  It uses `tds_external.per_group` with at least 30 utterances, as A23.1 did, per encoder and as the encoder mean.
- **Bootstrap:** A21's draws, `tds_a23.vm_resamples` at `RandomState(0)` with B = 4,000, as addition 7 ran the
  swap's parts. The same replicates serve every cell and both encoders, and the encoder mean is formed inside each
  replicate. Reported per cell: SD (ddof = 1), 95% percentile interval and valid replicates. The utterance count of
  each row emotion (all five are eligible) is counted label-free from the evaluation rows.
- **Gates:**
  - every full-sample cell equals `r1_swap_matrix.csv` within 1e-12, per encoder;
  - in every replicate, the diagonal mean and the off-diagonal mean equal addition 7's saved own and other arrays
    (`addition7/results/bootstrap_contrasts.npz`) within 1e-12, which shows the draws are the same;
  - a dry run on synthetic labels must not reproduce either.
- **No paired claims.** No difference between cells is computed or claimed. If the letter later compares two
  read-outs, that needs the paired difference, not two separate intervals.

## What it can change in the letter

Fig. 2's caption gains "Per-cell bootstrap SDs, 95% percentile intervals and sample counts are in the repository."
Section IV's four quoted cells stay post-hoc point estimates. If any of them has an interval including zero, the text
says so.

## Label reads and code

- Evaluation labels only; no development read, so the count stays at eleven.
- `src/tds_a28_add9.py` with `freeze`, `dryrun`, `hash` and one locked `score`; minutes of CPU. Outputs go to
  `outputs/revision/a28/addition9/`, and the outcome is appended to the amendment log.
