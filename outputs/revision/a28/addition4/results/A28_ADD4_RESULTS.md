## A28 addition 4 outcome -- 2026-10-29 20:45

`src/tds_a28_add4.py score` ran once (667 s; before the human audit: True). It read the training labels, the evaluation labels, the acted-corpus labels and, for the eighth time, the development labels. Every check passed.

- [INFO] evaluation: the eGeMAPS INT and T predictions are identical (INT's selected penalties are the T limit)
- [PASS] Part 1, evaluation: the draws are A28's (`A25.1|evaluation|R_target, all systems|encoder mean|T - REC-L` comes back): max |difference| 0.0e+00
- [INFO] Part 1, evaluation, all systems: 0 undefined correlations
- [INFO] Part 1, evaluation, no sys010: 0 undefined correlations
- [PASS] Part 1, ravdess: the draws are A28's (`A25.1|ravdess|fold-wise|encoder mean|T - REC-L` comes back): max |difference| 0.0e+00
- [PASS] Part 1, cremad: the draws are A28's (`A25.1|cremad|fold-wise|encoder mean|T - REC-L` comes back): max |difference| 0.0e+00
- [PASS] Part 1: evaluation, R_target, all systems, eGeMAPS INT - U+E returns its archived row outputs/final/results/a25_scores.csv:30: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, eGeMAPS T - U+E returns its archived row outputs/final/results/a25_scores.csv:31: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, eGeMAPS INT - T returns its archived row outputs/final/results/a25_scores.csv:32: max |difference| 0.0e+00, 4000 valid
- [PASS] Part 1: evaluation, R_target, no sys010, eGeMAPS INT - U+E returns its archived row outputs/final/results/a25_scores.csv:102: max |difference| 8.3e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, no sys010, eGeMAPS T - U+E returns its archived row outputs/final/results/a25_scores.csv:103: max |difference| 8.3e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, no sys010, eGeMAPS INT - T returns its archived row outputs/final/results/a25_scores.csv:104: max |difference| 0.0e+00, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, eGeMAPS INT - U+E returns its archived row outputs/final/results/a25_scores.csv:174: max |difference| 9.7e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, eGeMAPS T - U+E returns its archived row outputs/final/results/a25_scores.csv:175: max |difference| 8.4e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, eGeMAPS INT - T returns its archived row outputs/final/results/a25_scores.csv:176: max |difference| 8.7e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, eGeMAPS INT - U+E returns its archived row outputs/final/results/a25_scores.csv:246: max |difference| 0.0e+00, 4000 valid
- [PASS] Part 1: cremad, fold-wise, eGeMAPS T - U+E returns its archived row outputs/final/results/a25_scores.csv:247: max |difference| 6.9e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, eGeMAPS INT - T returns its archived row outputs/final/results/a25_scores.csv:248: max |difference| 6.5e-17, 4000 valid
- [PASS] Part 1: on VoiceMOS the eGeMAPS INT - T is exactly 0 in every replicate
- [PASS] Part 2: the SSL read-outs' development R_target equals A26's archived values: max |difference| 5.6e-17
- [PASS] Part 2, all systems: the draws are A28's (`A26|development|R_target, all systems|encoder mean|INT - U+E` comes back): max |difference| 5.6e-17
- [INFO] Part 2, all systems: 0 undefined correlations
- [PASS] Part 2, no sys012: the draws are A28's (`A26|development|R_target, no sys012|encoder mean|INT - U+E` comes back): max |difference| 5.6e-17
- [INFO] Part 2, no sys012: 0 undefined correlations
- [PASS] Part 3: the 88-column panel equals tds_a25_cuecheck.cue_panel on the eight cues (same labels): max |difference| 0.0e+00
- [PASS] Part 3: the full-sample panel returns the archived tie-exact panel in every cell: 40 cells, max |difference| 9.0e-17

Post hoc. Full-sample estimate (paired bootstrap SD) and 95% percentile interval, B = 4,000.

Part 1, archived eGeMAPS contrasts with their bootstrap SD (the letter uses INT − U+E):

| set | view | contrast | estimate (SD) | 95% percentile | valid | gate |
|---|---|---|---:|---|---:|---|
| evaluation | R_target, all systems | INT - U+E | +0.2745 (0.0678) | [+0.0866, +0.3371] | 4000 | pass |
| evaluation | R_target, all systems | T - U+E | +0.2745 (0.0678) | [+0.0866, +0.3371] | 4000 | pass |
| evaluation | R_target, all systems | INT - T | +0.0000 (0.0000) | [+0.0000, +0.0000] | 4000 | pass |
| evaluation | R_target, no sys010 | INT - U+E | +0.1623 (0.0647) | [+0.0544, +0.3077] | 4000 | pass |
| evaluation | R_target, no sys010 | T - U+E | +0.1623 (0.0647) | [+0.0544, +0.3077] | 4000 | pass |
| evaluation | R_target, no sys010 | INT - T | +0.0000 (0.0000) | [+0.0000, +0.0000] | 4000 | pass |
| ravdess | fold-wise | INT - U+E | +0.0395 (0.0234) | [-0.0150, +0.0774] | 4000 | pass |
| ravdess | fold-wise | T - U+E | +0.0390 (0.0202) | [-0.0061, +0.0739] | 4000 | pass |
| ravdess | fold-wise | INT - T | +0.0005 (0.0078) | [-0.0173, +0.0117] | 4000 | pass |
| cremad | fold-wise | INT - U+E | +0.0851 (0.0118) | [+0.0641, +0.1096] | 4000 | pass |
| cremad | fold-wise | T - U+E | +0.0862 (0.0112) | [+0.0663, +0.1098] | 4000 | pass |
| cremad | fold-wise | INT - T | -0.0011 (0.0016) | [-0.0039, +0.0022] | 4000 | pass |

Part 2, the development partition (eGeMAPS read-outs refit with A25.2's recorded penalties):

| view | quantity | estimate (SD) | 95% percentile | valid |
|---|---|---:|---|---:|
| R_target, all systems | egemaps: U | +0.1650 (0.1122) | [+0.0210, +0.4170] | 4000 |
| R_target, all systems | egemaps: U+E | +0.2806 (0.0814) | [+0.1086, +0.4092] | 4000 |
| R_target, all systems | egemaps: T | +0.4471 (0.0711) | [+0.2605, +0.5308] | 4000 |
| R_target, all systems | egemaps: INT | +0.4471 (0.0711) | [+0.2605, +0.5308] | 4000 |
| R_target, all systems | egemaps: INT - U+E | +0.1665 (0.0388) | [+0.0861, +0.2356] | 4000 |
| R_target, all systems | egemaps: T - U+E | +0.1665 (0.0388) | [+0.0861, +0.2356] | 4000 |
| R_target, all systems | egemaps: INT - T | +0.0000 (0.0000) | [+0.0000, +0.0000] | 4000 |
| R_target, all systems | egemaps vs SSL encoder mean: U+E (eGeMAPS) - U+E (SSL) | -0.0524 (0.0484) | [-0.1666, +0.0140] | 4000 |
| R_target, all systems | egemaps vs SSL encoder mean: T (eGeMAPS) - T (SSL) | -0.1178 (0.0533) | [-0.2625, -0.0828] | 4000 |
| R_target, all systems | egemaps vs SSL encoder mean: INT (eGeMAPS) - INT (SSL) | -0.1167 (0.0557) | [-0.2654, -0.0815] | 4000 |
| R_target, no sys012 | egemaps: U | +0.3530 (0.0814) | [+0.1320, +0.4500] | 4000 |
| R_target, no sys012 | egemaps: U+E | +0.3487 (0.0791) | [+0.1318, +0.4368] | 4000 |
| R_target, no sys012 | egemaps: T | +0.4835 (0.0566) | [+0.3281, +0.5469] | 4000 |
| R_target, no sys012 | egemaps: INT | +0.4835 (0.0566) | [+0.3281, +0.5469] | 4000 |
| R_target, no sys012 | egemaps: INT - U+E | +0.1349 (0.0462) | [+0.0681, +0.2492] | 4000 |
| R_target, no sys012 | egemaps: T - U+E | +0.1349 (0.0462) | [+0.0681, +0.2492] | 4000 |
| R_target, no sys012 | egemaps: INT - T | +0.0000 (0.0000) | [+0.0000, +0.0000] | 4000 |
| R_target, no sys012 | egemaps vs SSL encoder mean: U+E (eGeMAPS) - U+E (SSL) | -0.1117 (0.0385) | [-0.1935, -0.0419] | 4000 |
| R_target, no sys012 | egemaps vs SSL encoder mean: T (eGeMAPS) - T (SSL) | -0.2083 (0.0338) | [-0.2859, -0.1504] | 4000 |
| R_target, no sys012 | egemaps vs SSL encoder mean: INT (eGeMAPS) - INT (SSL) | -0.2125 (0.0338) | [-0.2891, -0.1546] | 4000 |

Part 3, the prespecified cue panel on the training rows, rho (bootstrap SD); * interval excludes zero:

| cue | Neutral | Angry | Happy | Sad | Surprise |
|---|---:|---:|---:|---:|---:|
| F0 mean | -0.1206 (0.036)* | +0.0903 (0.038)* | +0.2887 (0.061)* | -0.0279 (0.074) | +0.2176 (0.043)* |
| F0 variability | +0.0725 (0.029)* | -0.0559 (0.040) | -0.0435 (0.054) | -0.1352 (0.057)* | +0.0376 (0.034) |
| loudness 20-80th pct range | -0.0105 (0.035) | +0.0115 (0.049) | +0.1230 (0.032)* | -0.1608 (0.046)* | -0.0177 (0.044) |
| spectral flux | -0.0461 (0.048) | +0.0754 (0.041) | +0.1911 (0.060)* | -0.2672 (0.063)* | +0.1177 (0.041)* |
| jitter | -0.0427 (0.048) | -0.0196 (0.043) | +0.0287 (0.047) | -0.2095 (0.066)* | +0.1306 (0.035)* |
| shimmer | +0.0477 (0.071) | -0.0816 (0.038)* | -0.0164 (0.056) | -0.1797 (0.060)* | -0.1174 (0.045)* |
| HNR | -0.0722 (0.042) | +0.0537 (0.046) | +0.1575 (0.046)* | +0.1363 (0.073) | +0.1564 (0.049)* |
| alpha ratio | +0.0143 (0.041) | -0.0408 (0.040) | +0.1644 (0.048)* | -0.1959 (0.047)* | -0.0454 (0.038) |

Letter summary, by the rules fixed in the addition:

- (a) cues, of eight, with two emotions whose intervals both exclude zero on opposite sides: 6 (F0 mean, F0 variability, loudness 20-80th pct range, spectral flux, jitter, alpha ratio);
- (b) widest spread: spectral flux, +0.1911 (0.060) for happy and -0.2672 (0.063) for sad (intervals: above zero, below zero);
- repository only: 32 of 88 functionals have two emotions whose intervals exclude zero on opposite sides (post hoc, uncorrected).

