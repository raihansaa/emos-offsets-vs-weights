## A28 outcome -- 2026-10-29 02:32

`src/tds_a28.py score` ran once (527 s; before the human audit: True). Every check passed.

- [PASS] evaluation: R_target, SRCC, MAE and RMSE agree with an independent scipy/numpy computation: max |difference| 1.8e-15
- [PASS] evaluation: the resample generator reproduces boot's R_target in all 4000 replicates (8 shared columns): max |difference| 0.0e+00
- [PASS] evaluation: per-replicate sys010 draw counts equal Stage 0's label-free counts: 4000 replicates
- [PASS] evaluation: every archived R_target of the four read-outs is reproduced: max |difference| 5.6e-17
- [PASS] development: R_target, SRCC, MAE and RMSE agree with an independent scipy/numpy computation: max |difference| 1.1e-15
- [PASS] development: the resample generator reproduces boot's R_target in all 4000 replicates (6 shared columns): max |difference| 0.0e+00
- [PASS] development: per-replicate sys012 draw counts equal Stage 0's label-free counts: 4000 replicates
- [PASS] development: every archived R_target of the four read-outs is reproduced: max |difference| 5.6e-17
- [PASS] replay gate: every replayed row returns its archived interval: 84 of 84 rows; worst |difference| 9.9e-17

Rows the letter uses: full-sample estimate (paired bootstrap SD), with the archived interval kept for the record.

| analysis | place | view | who | contrast | estimate | bootstrap SD | archived 95% |
|---|---|---|---|---|---|---|---|
| A21 | evaluation | R_target, all systems | wavlm | INT - U+E | +0.3414 | 0.1192 | [+0.0646, +0.4441] |
| A21 | evaluation | R_target, all systems | hubert | INT - U+E | +0.3551 | 0.1086 | [+0.1123, +0.4491] |
| A21 | evaluation | R_target, all systems | encoder mean | INT - U+E | +0.3483 | 0.1130 | [+0.0949, +0.4454] |
| A21 | evaluation | R_target, all systems | encoder mean | T - U+E | +0.3462 | 0.1112 | [+0.0988, +0.4417] |
| A21 | evaluation | R_target, all systems | encoder mean | INT - T | +0.0021 | 0.0026 | [-0.0051, +0.0052] |
| A21 | evaluation | macro-cell SRCC, all systems | encoder mean | INT - U+E | +0.3037 | 0.0426 | [+0.2091, +0.3751] |
| A21 | evaluation | R_target, no sys010 | wavlm | INT - U+E | +0.1347 | 0.0597 | [+0.0291, +0.2663] |
| A21 | evaluation | R_target, no sys010 | hubert | INT - U+E | +0.1570 | 0.0450 | [+0.0923, +0.2719] |
| A21 | evaluation | R_target, no sys010 | encoder mean | INT - U+E | +0.1459 | 0.0477 | [+0.0707, +0.2590] |
| A25.1 | evaluation | R_target, all systems | encoder mean | T - REC-L | +0.0147 | 0.0320 | [-0.0152, +0.1032] |
| A27 | evaluation | R_target, all unseen systems | encoder mean | INT - U+E | +0.4465 | 0.2156 | [-0.1917, +0.4879] |
| A27 | evaluation | R_target, sys010 alone | encoder mean | INT - U+E | +0.4548 | 0.0248 | [+0.4044, +0.5019] |
| A26 | development | R_target, all systems | wavlm | INT - U+E | +0.2078 | 0.0420 | [+0.1582, +0.3259] |
| A26 | development | R_target, all systems | hubert | INT - U+E | +0.2538 | 0.0365 | [+0.1883, +0.3291] |
| A26 | development | R_target, all systems | encoder mean | INT - U+E | +0.2308 | 0.0360 | [+0.1782, +0.3197] |
| A26 | development | R_target, all systems | encoder mean | T - U+E | +0.2319 | 0.0347 | [+0.1786, +0.3150] |
| A26 | development | R_target, all systems | encoder mean | INT - T | -0.0012 | 0.0034 | [-0.0030, +0.0091] |
| A27 | development | macro-cell SRCC, all systems | encoder mean | INT - U+E | +0.3343 | 0.0421 | [+0.2489, +0.4132] |
| A26 | development | R_target, no sys012 | wavlm | INT - U+E | +0.2357 | 0.0475 | [+0.1686, +0.3537] |
| A26 | development | R_target, no sys012 | hubert | INT - U+E | +0.2356 | 0.0435 | [+0.1719, +0.3426] |
| A26 | development | R_target, no sys012 | encoder mean | INT - U+E | +0.2356 | 0.0435 | [+0.1741, +0.3426] |
| A27 | development | R_target, all unseen systems | encoder mean | INT - U+E | +0.2211 | 0.1054 | [+0.1670, +0.5419] |
| A27 | development | R_target, sys012 alone | encoder mean | INT - U+E | +0.2059 | 0.0274 | [+0.1515, +0.2594] |
| A22 | ravdess | R_target | encoder mean | INT - U+E | +0.1117 | 0.0291 | [+0.0423, +0.1511] |
| A22 | ravdess | R_target pooled out-of-fold | encoder mean | INT - U+E | -0.2026 | 0.0470 | [-0.2842, -0.0982] |
| A23 | ravdess | within actor | encoder mean | INT - U+E | +0.0381 | 0.0198 | [+0.0021, +0.0787] |
| A25.1 | ravdess | fold-wise | encoder mean | T - REC-L | -0.1005 | 0.0432 | [-0.1737, -0.0127] |
| A22 | cremad | R_target | encoder mean | INT - U+E | +0.1664 | 0.0105 | [+0.1459, +0.1871] |
| A23 | cremad | within actor | encoder mean | INT - U+E | +0.1676 | 0.0107 | [+0.1469, +0.1890] |
| A25.1 | cremad | fold-wise | encoder mean | T - REC-L | -0.0464 | 0.0066 | [-0.0595, -0.0334] |

Conventional metrics, encoder means (bootstrap SD): `outputs/revision/a28/results/metrics_revision.csv`; mixture by dominant-system draws: `mixture.csv`.

