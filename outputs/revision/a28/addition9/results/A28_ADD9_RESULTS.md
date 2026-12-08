## A28 addition 9 outcome -- 2026-10-30 14:12

`src/tds_a28_add9.py score` ran once (13 s; before the human audit: True). It read the evaluation labels only. Every check passed.

- [PASS] the full-sample cells equal A23.1's matrix (r1_swap_matrix.csv), per encoder: max |difference| 8.3e-17
- [PASS] the own part of every replicate is addition 7's (wavlm): max |difference| 0.0e+00
- [PASS] the other part of every replicate is addition 7's (wavlm): max |difference| 0.0e+00
- [PASS] the own part of every replicate is addition 7's (hubert): max |difference| 0.0e+00
- [PASS] the other part of every replicate is addition 7's (hubert): max |difference| 0.0e+00
- [PASS] the own part of every replicate is addition 7's (encoder mean): max |difference| 0.0e+00
- [PASS] the other part of every replicate is addition 7's (encoder mean): max |difference| 0.0e+00

Post hoc. Full-sample estimate (bootstrap SD) and 95% percentile interval, B = 4,000.

Encoder mean, estimate (bootstrap SD) [95% percentile]; rows: the utterances' intended emotion, columns: the emotion the T read-out was fitted for.

| utterances (n) | Neutral | Angry | Happy | Sad | Surprise |
|---|---|---|---|---|---|
| Neutral (414) | +0.537 (0.148) [+0.054, +0.677] | -0.234 (0.105) [-0.323, +0.082] | +0.063 (0.137) [-0.134, +0.466] | +0.030 (0.093) [-0.088, +0.302] | -0.165 (0.147) [-0.324, +0.243] |
| Angry (572) | -0.330 (0.087) [-0.468, -0.096] | +0.671 (0.073) [+0.450, +0.758] | -0.034 (0.108) [-0.229, +0.202] | +0.004 (0.085) [-0.157, +0.192] | +0.318 (0.091) [+0.167, +0.528] |
| Happy (592) | +0.114 (0.117) [-0.106, +0.394] | -0.286 (0.102) [-0.415, -0.013] | +0.670 (0.054) [+0.579, +0.783] | -0.243 (0.078) [-0.406, -0.096] | +0.280 (0.092) [+0.095, +0.472] |
| Sad (577) | +0.191 (0.116) [-0.085, +0.425] | +0.100 (0.132) [-0.059, +0.446] | -0.303 (0.140) [-0.458, +0.085] | +0.633 (0.063) [+0.515, +0.756] | -0.264 (0.110) [-0.385, +0.042] |
| Surprise (576) | -0.103 (0.162) [-0.476, +0.205] | +0.179 (0.126) [-0.004, +0.479] | +0.382 (0.139) [+0.150, +0.679] | -0.055 (0.174) [-0.304, +0.390] | +0.711 (0.073) [+0.561, +0.823] |

