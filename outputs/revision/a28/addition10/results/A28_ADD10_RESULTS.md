## A28 addition 10 outcome -- 2026-11-26 02:07

`src/tds_a28_add10.py score` ran once (271 s; before the human audit: True). It read the RAVDESS and CREMA-D labels only. Every check passed.

- [PASS] ravdess: the 36 saved fold-wise arrays each hold 4000 replicates
- [PASS] cremad: the 36 saved fold-wise arrays each hold 4000 replicates
- [PASS] ravdess: the full-sample INT - (U+E) contrasts equal A22's (outputs/tds/phase5/contrasts.csv): max |difference| 6.9e-17
- [PASS] ravdess: every regenerated replicate equals A28's saved array, per encoder and encoder mean: max |difference| 0.0e+00
- [INFO] ravdess: 0 of 24,000 fold x replicate cells had no eligible emotion; 0 of 4,000 replicates dropped at least one fold (91 s)
- [INFO] ravdess: no fold was dropped, so Part 2 does not run for it
- [PASS] cremad: the full-sample INT - (U+E) contrasts equal A22's (outputs/tds/phase5/contrasts.csv): max |difference| 8.3e-17
- [PASS] cremad: every regenerated replicate equals A28's saved array, per encoder and encoder mean: max |difference| 0.0e+00
- [INFO] cremad: 0 of 28,000 fold x replicate cells had no eligible emotion; 0 of 4,000 replicates dropped at least one fold (179 s)
- [INFO] cremad: no fold was dropped, so Part 2 does not run for it

Post hoc diagnostic; no estimate and no reported SD changes. B = 4,000.

Part 1. Eligible emotions (at least 10 clips, more than five distinct rates) per fold, in the full sample and over the 4,000 replicates, and the replicates in which the fold had none.

| corpus | fold | actors | clips | eligible, full sample | minimum over replicates | median | replicates with none |
|---|---|---|---|---|---|---|---|
| ravdess | 0 | 4 | 240 | 6 | 1 | 6 | 0 |
| ravdess | 1 | 4 | 240 | 7 | 1 | 7 | 0 |
| ravdess | 2 | 4 | 240 | 6 | 2 | 6 | 0 |
| ravdess | 3 | 4 | 240 | 7 | 1 | 7 | 0 |
| ravdess | 4 | 4 | 240 | 7 | 2 | 7 | 0 |
| ravdess | 5 | 4 | 240 | 6 | 2 | 6 | 0 |
| cremad | 0 | 13 | 1054 | 6 | 6 | 6 | 0 |
| cremad | 1 | 13 | 1065 | 6 | 6 | 6 | 0 |
| cremad | 2 | 13 | 1065 | 6 | 6 | 6 | 0 |
| cremad | 3 | 13 | 1063 | 6 | 6 | 6 | 0 |
| cremad | 4 | 13 | 1059 | 6 | 6 | 6 | 0 |
| cremad | 5 | 13 | 1057 | 6 | 6 | 6 | 0 |
| cremad | 6 | 13 | 1064 | 6 | 6 | 6 | 0 |

Part 2 did not run: no fold was dropped in either corpus.

