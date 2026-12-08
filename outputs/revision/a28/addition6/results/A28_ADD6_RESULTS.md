## A28 addition 6 outcome -- 2026-11-25 21:58

`src/tds_a28_add6.py score` ran once (10097 s; before the human audit: True). It read the training EMOS and category rates only. 0 constant-category events in REC-L's selection.

Post hoc; a within-training check. Mean over the 25 blocks (held-out systems x held-out transcripts), with the bootstrap SD of that mean (utterances within held-out systems) and the SD over blocks.

| who | quantity | estimate (bootstrap SD) | 95% percentile | SD over blocks |
|---|---|---:|---|---:|
| wavlm | U | +0.2729 (0.0078) | [+0.2553, +0.2855] | 0.1868 |
| hubert | U | +0.2965 (0.0080) | [+0.2785, +0.3097] | 0.1943 |
| encoder mean | U | +0.2847 (0.0070) | [+0.2687, +0.2964] | 0.1878 |
| wavlm | U+E | +0.2988 (0.0077) | [+0.2813, +0.3113] | 0.1749 |
| hubert | U+E | +0.3111 (0.0078) | [+0.2932, +0.3239] | 0.1733 |
| encoder mean | U+E | +0.3050 (0.0069) | [+0.2886, +0.3162] | 0.1712 |
| wavlm | T | +0.5147 (0.0066) | [+0.4976, +0.5236] | 0.1069 |
| hubert | T | +0.5115 (0.0070) | [+0.4938, +0.5208] | 0.0943 |
| encoder mean | T | +0.5131 (0.0059) | [+0.4974, +0.5202] | 0.0982 |
| wavlm | INT | +0.5128 (0.0067) | [+0.4957, +0.5217] | 0.1015 |
| hubert | INT | +0.5084 (0.0070) | [+0.4906, +0.5177] | 0.0811 |
| encoder mean | INT | +0.5106 (0.0059) | [+0.4951, +0.5177] | 0.0886 |
| wavlm | REC-L | +0.5367 (0.0067) | [+0.5194, +0.5454] | 0.0633 |
| hubert | REC-L | +0.5331 (0.0067) | [+0.5160, +0.5418] | 0.0630 |
| encoder mean | REC-L | +0.5349 (0.0060) | [+0.5185, +0.5425] | 0.0582 |
| wavlm | INT - U+E | +0.2139 (0.0087) | [+0.1950, +0.2291] | 0.0972 |
| hubert | INT - U+E | +0.1973 (0.0090) | [+0.1785, +0.2140] | 0.1164 |
| encoder mean | INT - U+E | +0.2056 (0.0076) | [+0.1891, +0.2192] | 0.1022 |
| wavlm | T - U+E | +0.2158 (0.0085) | [+0.1977, +0.2307] | 0.0878 |
| hubert | T - U+E | +0.2004 (0.0087) | [+0.1820, +0.2160] | 0.1021 |
| encoder mean | T - U+E | +0.2081 (0.0073) | [+0.1922, +0.2208] | 0.0903 |
| wavlm | INT - T | -0.0019 (0.0012) | [-0.0043, +0.0004] | 0.0137 |
| hubert | INT - T | -0.0031 (0.0014) | [-0.0058, -0.0004] | 0.0203 |
| encoder mean | INT - T | -0.0025 (0.0010) | [-0.0045, -0.0006] | 0.0155 |
| wavlm | T - REC-L | -0.0220 (0.0057) | [-0.0328, -0.0107] | 0.0679 |
| hubert | T - REC-L | -0.0217 (0.0056) | [-0.0325, -0.0108] | 0.0535 |
| encoder mean | T - REC-L | -0.0218 (0.0046) | [-0.0308, -0.0126] | 0.0574 |
| wavlm | INT - REC-L | -0.0239 (0.0055) | [-0.0343, -0.0131] | 0.0601 |
| hubert | INT - REC-L | -0.0248 (0.0053) | [-0.0350, -0.0144] | 0.0453 |
| encoder mean | INT - REC-L | -0.0243 (0.0044) | [-0.0327, -0.0156] | 0.0474 |

Selections per block and encoder: `results/selections.csv`.

