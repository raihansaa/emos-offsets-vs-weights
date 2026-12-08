## A28 addition 8 outcome -- 2026-10-30 12:34

`src/tds_a28_add8.py score` ran once (1029 s; before the human audit: True). It read the evaluation labels, the acted-corpus labels, the training EMOS and, for the eleventh time, the development labels. Every check passed.

- [PASS] Part A, evaluation: `A23|evaluation|R_target, all systems|encoder mean|T - NL4-(U+E)` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 0.0e+00
- [INFO] Part A, evaluation: 0 undefined correlations
- [PASS] Part A, ravdess: `A23|ravdess|fold-wise|encoder mean|T - NL4-(U+E)` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 0.0e+00
- [PASS] Part A, cremad: `A23|cremad|fold-wise|encoder mean|T - NL4-(U+E)` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 0.0e+00
- [PASS] Part A: evaluation, wavlm, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:11: max |difference| 9.8e-17, 4000 valid
- [PASS] Part A: evaluation, hubert, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:12: max |difference| 6.2e-17, 4000 valid
- [PASS] Part A: evaluation, encoder mean, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:13: max |difference| 8.0e-17, 4000 valid
- [PASS] Part A: ravdess, wavlm, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:33: max |difference| 6.3e-17, 4000 valid
- [PASS] Part A: ravdess, hubert, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:34: max |difference| 5.6e-17, 4000 valid
- [PASS] Part A: ravdess, encoder mean, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:35: max |difference| 5.6e-17, 4000 valid
- [PASS] Part A: cremad, wavlm, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:55: max |difference| 9.0e-17, 4000 valid
- [PASS] Part A: cremad, hubert, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:56: max |difference| 1.4e-17, 4000 valid
- [PASS] Part A: cremad, encoder mean, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:57: max |difference| 8.7e-17, 4000 valid
- [PASS] Part B, A26's draws: `A26|development|R_target, all systems|encoder mean|INT - U+E` of outputs/revision/a28/results/bootstrap_contrasts.npz comes back: max |difference| 5.6e-17
- [INFO] Part B, development: 0 undefined correlations
- [PASS] Part C: the observed within-emotion correlations are addition 4's cue panel: max |difference| 9.0e-17
- [PASS] Part C: the rank correlation equals scipy's spearmanr
- [INFO] Part C: 53 of 80 pairs pass Bonferroni and 56 pass Holm; cues with an opposite-signed pair passing Bonferroni: 6 (F0 mean, F0 variability, alpha ratio, jitter, loudness 20-80th pct range, spectral flux)

Post hoc. Full-sample estimate (paired bootstrap SD) and 95% percentile interval, B = 4,000; Part C's p values are (k + 1)/(N + 1) against the within-system permutation null.

Part A, NL4-(U+E) - (U+E) with its bootstrap SD:

| set | who | estimate (SD) | 95% percentile | gate |
|---|---|---:|---|---|
| evaluation | wavlm | -0.0051 (0.0142) | [-0.0311, +0.0247] | pass |
| evaluation | hubert | +0.0006 (0.0166) | [-0.0281, +0.0377] | pass |
| evaluation | encoder mean | -0.0022 (0.0134) | [-0.0265, +0.0254] | pass |
| ravdess | wavlm | -0.0614 (0.0436) | [-0.1803, +0.0054] | pass |
| ravdess | hubert | -0.1722 (0.0675) | [-0.3321, -0.0748] | pass |
| ravdess | encoder mean | -0.1168 (0.0456) | [-0.2303, -0.0533] | pass |
| cremad | wavlm | +0.0204 (0.0045) | [+0.0122, +0.0293] | pass |
| cremad | hubert | +0.0192 (0.0045) | [+0.0111, +0.0288] | pass |
| cremad | encoder mean | +0.0198 (0.0036) | [+0.0132, +0.0273] | pass |

Part B, the development partition (P4's network refit, A26's draws):

| who | quantity | estimate (SD) | 95% percentile |
|---|---|---:|---|
| wavlm | NL4-(U+E) | +0.3647 (0.1093) | [+0.1469, +0.5515] |
| hubert | NL4-(U+E) | +0.3377 (0.1165) | [+0.1215, +0.5440] |
| encoder mean | NL4-(U+E) | +0.3512 (0.1124) | [+0.1334, +0.5460] |
| wavlm | NL4-(U+E) - U+E | +0.0053 (0.0200) | [-0.0130, +0.0585] |
| hubert | NL4-(U+E) - U+E | +0.0311 (0.0123) | [+0.0004, +0.0504] |
| encoder mean | NL4-(U+E) - U+E | +0.0182 (0.0112) | [+0.0028, +0.0466] |
| wavlm | T - NL4-(U+E) | +0.2046 (0.0326) | [+0.1525, +0.2808] |
| hubert | T - NL4-(U+E) | +0.2228 (0.0339) | [+0.1651, +0.2941] |
| encoder mean | T - NL4-(U+E) | +0.2137 (0.0316) | [+0.1618, +0.2847] |

Part C, the 80 cue-pair differences against the within-system permutation null (N = 20000), sorted by p:

| cue | pair | difference | p | Bonferroni | Holm | opposite signs |
|---|---|---:|---:|---|---|---|
| F0 mean | Neutral − Angry | -0.2108 | 0.00005 | yes | yes | yes |
| F0 variability | Neutral − Angry | +0.1284 | 0.00005 | yes | yes | no |
| shimmer | Neutral − Angry | +0.1294 | 0.00005 | yes | yes | no |
| HNR | Neutral − Angry | -0.1259 | 0.00005 | yes | yes | no |
| F0 mean | Neutral − Happy | -0.4093 | 0.00005 | yes | yes | yes |
| F0 variability | Neutral − Happy | +0.1160 | 0.00005 | yes | yes | no |
| alpha ratio | Neutral − Happy | -0.1501 | 0.00005 | yes | yes | no |
| loudness 20-80th pct range | Neutral − Happy | -0.1335 | 0.00005 | yes | yes | no |
| spectral flux | Neutral − Happy | -0.2372 | 0.00005 | yes | yes | no |
| HNR | Neutral − Happy | -0.2297 | 0.00005 | yes | yes | no |
| F0 variability | Neutral − Sad | +0.2078 | 0.00005 | yes | yes | yes |
| alpha ratio | Neutral − Sad | +0.2102 | 0.00005 | yes | yes | no |
| loudness 20-80th pct range | Neutral − Sad | +0.1503 | 0.00005 | yes | yes | no |
| spectral flux | Neutral − Sad | +0.2211 | 0.00005 | yes | yes | no |
| jitter | Neutral − Sad | +0.1668 | 0.00005 | yes | yes | no |
| shimmer | Neutral − Sad | +0.2274 | 0.00005 | yes | yes | no |
| HNR | Neutral − Sad | -0.2085 | 0.00005 | yes | yes | no |
| F0 mean | Neutral − Surprise | -0.3382 | 0.00005 | yes | yes | yes |
| spectral flux | Neutral − Surprise | -0.1639 | 0.00005 | yes | yes | no |
| jitter | Neutral − Surprise | -0.1733 | 0.00005 | yes | yes | no |
| shimmer | Neutral − Surprise | +0.1651 | 0.00005 | yes | yes | no |
| HNR | Neutral − Surprise | -0.2286 | 0.00005 | yes | yes | no |
| F0 mean | Angry − Happy | -0.1984 | 0.00005 | yes | yes | no |
| alpha ratio | Angry − Happy | -0.2053 | 0.00005 | yes | yes | no |
| F0 mean | Angry − Sad | +0.1181 | 0.00005 | yes | yes | no |
| alpha ratio | Angry − Sad | +0.1551 | 0.00005 | yes | yes | no |
| loudness 20-80th pct range | Angry − Sad | +0.1723 | 0.00005 | yes | yes | no |
| spectral flux | Angry − Sad | +0.3426 | 0.00005 | yes | yes | no |
| jitter | Angry − Sad | +0.1899 | 0.00005 | yes | yes | no |
| F0 mean | Angry − Surprise | -0.1273 | 0.00005 | yes | yes | no |
| jitter | Angry − Surprise | -0.1502 | 0.00005 | yes | yes | no |
| F0 mean | Happy − Sad | +0.3166 | 0.00005 | yes | yes | no |
| alpha ratio | Happy − Sad | +0.3604 | 0.00005 | yes | yes | yes |
| loudness 20-80th pct range | Happy − Sad | +0.2838 | 0.00005 | yes | yes | yes |
| spectral flux | Happy − Sad | +0.4583 | 0.00005 | yes | yes | yes |
| jitter | Happy − Sad | +0.2382 | 0.00005 | yes | yes | no |
| shimmer | Happy − Sad | +0.1632 | 0.00005 | yes | yes | no |
| alpha ratio | Happy − Surprise | +0.2099 | 0.00005 | yes | yes | no |
| loudness 20-80th pct range | Happy − Surprise | +0.1407 | 0.00005 | yes | yes | no |
| F0 mean | Sad − Surprise | -0.2455 | 0.00005 | yes | yes | no |
| F0 variability | Sad − Surprise | -0.1729 | 0.00005 | yes | yes | no |
| alpha ratio | Sad − Surprise | -0.1505 | 0.00005 | yes | yes | no |
| loudness 20-80th pct range | Sad − Surprise | -0.1431 | 0.00005 | yes | yes | no |
| spectral flux | Sad − Surprise | -0.3850 | 0.00005 | yes | yes | yes |
| jitter | Sad − Surprise | -0.3401 | 0.00005 | yes | yes | yes |
| spectral flux | Neutral − Angry | -0.1215 | 0.00010 | yes | yes | no |
| loudness 20-80th pct range | Angry − Happy | -0.1115 | 0.00010 | yes | yes | no |
| spectral flux | Angry − Happy | -0.1157 | 0.00015 | yes | yes | no |
| HNR | Angry − Happy | -0.1038 | 0.00020 | yes | yes | no |
| HNR | Angry − Surprise | -0.1027 | 0.00030 | yes | yes | no |
| shimmer | Angry − Sad | +0.0980 | 0.00035 | yes | yes | no |
| jitter | Happy − Surprise | -0.1019 | 0.00035 | yes | yes | no |
| shimmer | Happy − Surprise | +0.1010 | 0.00055 | yes | yes | no |
| F0 mean | Neutral − Sad | -0.0927 | 0.00085 | no | yes | no |
| F0 variability | Angry − Surprise | -0.0935 | 0.00120 | no | yes | no |
| F0 variability | Happy − Sad | +0.0918 | 0.00145 | no | yes | no |
| HNR | Angry − Sad | -0.0827 | 0.00340 | no | no | no |
| F0 variability | Angry − Sad | +0.0793 | 0.00450 | no | no | no |
| F0 variability | Happy − Surprise | -0.0811 | 0.00460 | no | no | no |
| F0 mean | Happy − Surprise | +0.0711 | 0.00870 | no | no | no |
| spectral flux | Happy − Surprise | +0.0734 | 0.00930 | no | no | no |
| jitter | Neutral − Happy | -0.0714 | 0.01010 | no | no | no |
| shimmer | Neutral − Happy | +0.0642 | 0.02055 | no | no | no |
| shimmer | Angry − Happy | -0.0652 | 0.02215 | no | no | no |
| shimmer | Sad − Surprise | -0.0623 | 0.02340 | no | no | no |
| alpha ratio | Neutral − Surprise | +0.0597 | 0.03135 | no | no | no |
| alpha ratio | Neutral − Angry | +0.0551 | 0.04565 | no | no | no |
| jitter | Angry − Happy | -0.0483 | 0.09345 | no | no | no |
| spectral flux | Angry − Surprise | -0.0423 | 0.13119 | no | no | no |
| F0 variability | Neutral − Surprise | +0.0349 | 0.19589 | no | no | no |
| shimmer | Angry − Surprise | +0.0358 | 0.20374 | no | no | no |
| loudness 20-80th pct range | Angry − Surprise | +0.0292 | 0.30448 | no | no | no |
| jitter | Neutral − Angry | -0.0231 | 0.40608 | no | no | no |
| loudness 20-80th pct range | Neutral − Angry | -0.0220 | 0.43923 | no | no | no |
| HNR | Happy − Sad | +0.0211 | 0.45243 | no | no | no |
| HNR | Sad − Surprise | -0.0201 | 0.47678 | no | no | no |
| F0 variability | Angry − Happy | -0.0124 | 0.66447 | no | no | no |
| loudness 20-80th pct range | Neutral − Surprise | +0.0072 | 0.79346 | no | no | no |
| alpha ratio | Angry − Surprise | +0.0046 | 0.87301 | no | no | no |
| HNR | Happy − Surprise | +0.0010 | 0.96815 | no | no | no |

