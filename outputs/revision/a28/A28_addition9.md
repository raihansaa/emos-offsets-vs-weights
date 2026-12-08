# A28 addition 9 — per-cell uncertainty for Fig. 2, the cross-application matrix, recorded 30 October 2026 BEFORE anything under it runs

Status: FROZEN on 30 October 2026 at 14:12. Approved by Md Raihan on 30 October 2026 with "Approve and run
(Recommended)", the only open choice of the draft (`outputs/revision/a28/A28_addition9_draft.md`). Drafted by the AI
assistant from a pasted review. It reads the evaluation labels only; no development label.

## Why

Fig. 2 shows A23.1's 5 × 5 matrix (`outputs/final/results/r1_swap_matrix.csv`, encoder mean) as point estimates, and
Section IV quotes four of its cells (0.32, 0.28, −0.30, −0.24) as post-hoc point estimates. No per-cell uncertainty
exists: A23.1 and addition 7 saved replicate arrays only for S and for its own and other parts.

## What runs

- **Data:** A23.1's T swap columns on VoiceMOS evaluation (`outputs/final/preds/tswap_voicemos_{enc}.csv`), every
  read-out applied to every utterance, with the official evaluation EMOS (`tds_a28.real_labels`).
- **Cell:** the Spearman correlation of read-out j's predictions with EMOS on the utterances of intended emotion i.
  It uses `tds_external.per_group` with at least 30 utterances, as A23.1 did, per encoder and as the encoder mean.
- **Bootstrap:** A21's draws, `tds_a23.vm_resamples` at `RandomState(0)` with B = 4,000, as addition 7 ran the
  swap's parts. The same replicates serve every cell and both encoders, and the encoder mean is formed inside each
  replicate. Reported per cell: SD (ddof = 1), 95% percentile interval (`spl_audit.interval`) and valid replicates.
  The utterance count of each row emotion is counted label-free from the evaluation rows.
- **Gates:**
  - every full-sample cell equals `r1_swap_matrix.csv` within 1e-12, per encoder;
  - in every replicate, the own and other parts (addition 7's definition, `tds_a28_add7.swap_parts`) equal addition 7's
    saved arrays (`addition7/results/bootstrap_contrasts.npz`, keys `A28.7|evaluation|swap|{who}|own` and `other`)
    within 1e-12, which shows the draws are the same;
  - the dry run on synthetic labels (seed 53) must reproduce neither.
- **No paired claims.** No difference between cells is computed or claimed.

## What it can change in the letter

Fig. 2's caption gains "Per-cell bootstrap SDs, 95% percentile intervals and sample counts are in the repository."
Section IV's four quoted cells stay post-hoc point estimates. If any of them has an interval including zero, the text
says so.

## Label reads and code

- Evaluation labels only; no development read, so the count stays at eleven.
- `src/tds_a28_add9.py` with `freeze`, `dryrun`, `hash` and one locked `score`. Outputs go to
  `outputs/revision/a28/addition9/`, and the outcome is appended to the amendment log.
