## A28 addition 2 outcome -- 2026-10-29 04:44

`src/tds_a28_add2.py score` ran once (11 s; before the human audit: True). Every check passed.

- [PASS] same actor stream: the raw pooled INT - U+E returns A28's score replay of the A22 pooled RAVDESS row (observed values and all 4,000 replicates, three rows): max |difference| 1.1e-16
- [PASS] replay gate: every replayed row returns its archived interval: 3 of 3 rows; worst |difference| 8.3e-17

Full-sample estimate (paired bootstrap SD), with the archived interval kept for the record.

| corpus | view | who | contrast | estimate | bootstrap SD | archived 95% | source |
|---|---|---|---|---|---|---|---|
| ravdess | pooled, training intercept removed | wavlm | INT - U+E | +0.0958 | 0.0446 | [+0.0146, +0.1868] | `outputs/final/results/r1_p1.csv:20` |
| ravdess | pooled, training intercept removed | hubert | INT - U+E | +0.1389 | 0.0403 | [+0.0683, +0.2242] | `outputs/final/results/r1_p1.csv:21` |
| ravdess | pooled, training intercept removed | encoder mean | INT - U+E | +0.1174 | 0.0384 | [+0.0513, +0.1994] | `outputs/final/results/r1_p1.csv:22` |

