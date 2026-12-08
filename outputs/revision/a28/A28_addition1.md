# A28 addition 1 — the unseen-system rows of A27 block 1, recorded 29 October 2026 BEFORE A28's hashes and score

Status: FROZEN on 29 October 2026 at 01:26. Approved by Md Raihan on 29 October 2026; asked "Add the unseen-system rows (A28 addition 1) before hashing?", he chose "Approve addition 1". Written and frozen by the AI assistant at that instruction. No label had been read under A28 when it was frozen.

## Why

Paula's PDF note "And more thatn uncertanty I will add STD" (page 9, xref 501) replies to her note on Table IV (xref 486). That
note asks to "report the key system-by-emotion result and the uncertainty for unseen systems in the text". In her later message she
confirmed the SD is the bootstrap standard deviation (`outputs/revision/inputs/paula_message_sd_and_claims.txt`).

A28 already replays the system-by-emotion (macro-cell) rows. The unseen-system values are A27's block 1
(`outputs/final/a27/results/b1_con.csv`, 18 rows), which A28's frozen list does not replay.

## What is added to Part 2

All 18 rows of `b1_con.csv`. For each partition, they cover the subsets "all unseen systems", the dominant system alone (sys010,
sys012) and "other unseen systems", with each encoder and the encoder mean of R_target INT − (U+E).

The replay is A27's `block1`, exactly:
- **Rows.** The partition's rows in `eval_rows.csv` or `dev_rows.csv` order, with codes computed on the whole partition, restricted
  to the subset's systems. The unseen systems are those absent from the training rows (`train_rows.csv`).
- **Columns.** U+E, T and INT per encoder, as A27's `voicemos(part)` builds them.
- **Bootstrap.** `tds_phase1.boot`, with a fresh `RandomState(0)` for each subset and B = 4,000.
- **Weights.** Each encoder, then the encoder mean, as A27's `weights` builds them.

The gate, the per-row outputs and the saved replicate arrays are the same as in A28.

Letter rows: the encoder means of "all unseen systems" and of the dominant system alone, in both partitions.

## What does not change

Everything else in A28 stays as frozen, and no label is read beyond A28's own. The B = 4,000 dry run is rerun with these rows before
`hash`, and `hash` covers this entry.
