## A28 addition 3 outcome -- 2026-10-29 15:17

`src/tds_a28_add3.py score` ran once (25 s; before the human audit: True). It read the evaluation labels and, for the seventh time, the development labels. Every check passed.

- [PASS] evaluation, all systems: every per-emotion correlation agrees with scipy.stats.spearmanr: 5 eligible emotions, max |difference| 1.1e-16
- [PASS] evaluation, all systems: the mean over the five emotions of the encoder-mean INT - U+E returns the aggregate contrast (outputs/tds/phase2/contrasts.csv:44): 0.34825475681311729 against 0.34825475681311729
- [PASS] evaluation, all systems: in every replicate with all five emotions eligible and defined, their mean returns A28's saved array `A21|evaluation|R_target, all systems|encoder mean|INT - U+E`: 3969 of 4000 replicates, max |difference| 2.2e-16
- [PASS] evaluation, all systems: in all 4,000 replicates, the per-emotion values averaged as R_target averages them return A28's saved array `A21|evaluation|R_target, all systems|encoder mean|INT - U+E`: max |difference| 1.1e-16
- [INFO] evaluation, all systems: 31 emotion x replicate cells ineligible, 0 undefined correlations among the eligible ones
- [PASS] evaluation, no sys010: every per-emotion correlation agrees with scipy.stats.spearmanr: 5 eligible emotions, max |difference| 2.2e-16
- [PASS] evaluation, no sys010: the mean over the five emotions of the encoder-mean INT - U+E returns the aggregate contrast (outputs/tds/phase2/contrasts.csv:92): 0.14586545420831779 against 0.14586545420831751
- [PASS] evaluation, no sys010: in every replicate with all five emotions eligible and defined, their mean returns A28's saved array `A21|evaluation|R_target, no sys010|encoder mean|INT - U+E`: 3869 of 4000 replicates, max |difference| 2.2e-16
- [PASS] evaluation, no sys010: in all 4,000 replicates, the per-emotion values averaged as R_target averages them return A28's saved array `A21|evaluation|R_target, no sys010|encoder mean|INT - U+E`: max |difference| 1.1e-16
- [INFO] evaluation, no sys010: 131 emotion x replicate cells ineligible, 0 undefined correlations among the eligible ones
- [PASS] development, all systems: every per-emotion correlation agrees with scipy.stats.spearmanr: 5 eligible emotions, max |difference| 1.1e-16
- [PASS] development, all systems: the mean over the five emotions of the encoder-mean INT - U+E returns the aggregate contrast (outputs/final/a26/contrasts.csv:8): 0.23077122654182122 against 0.23077122654182131
- [PASS] development, all systems: in every replicate with all five emotions eligible and defined, their mean returns A28's saved array `A26|development|R_target, all systems|encoder mean|INT - U+E`: 3992 of 4000 replicates, max |difference| 2.2e-16
- [PASS] development, all systems: in all 4,000 replicates, the per-emotion values averaged as R_target averages them return A28's saved array `A26|development|R_target, all systems|encoder mean|INT - U+E`: max |difference| 1.1e-16
- [INFO] development, all systems: 8 emotion x replicate cells ineligible, 0 undefined correlations among the eligible ones
- [PASS] development, no sys012: every per-emotion correlation agrees with scipy.stats.spearmanr: 5 eligible emotions, max |difference| 1.7e-16
- [PASS] development, no sys012: the mean over the five emotions of the encoder-mean INT - U+E returns the aggregate contrast (outputs/final/a26/contrasts.csv:17): 0.23562876546725672 against 0.23562876546725681
- [PASS] development, no sys012: in every replicate with all five emotions eligible and defined, their mean returns A28's saved array `A26|development|R_target, no sys012|encoder mean|INT - U+E`: 3962 of 4000 replicates, max |difference| 2.2e-16
- [PASS] development, no sys012: in all 4,000 replicates, the per-emotion values averaged as R_target averages them return A28's saved array `A26|development|R_target, no sys012|encoder mean|INT - U+E`: max |difference| 1.1e-16
- [INFO] development, no sys012: 38 emotion x replicate cells ineligible, 0 undefined correlations among the eligible ones

Post hoc and descriptive. Encoder-mean within-emotion Spearman correlations and INT − U+E, full-sample estimate (paired bootstrap SD) and 95% percentile interval, in the order fixed before the run.

| partition | emotion | utterances | systems | U+E | INT | INT − U+E (SD) | 95% percentile | valid |
|---|---|---:|---:|---:|---:|---:|---|---:|
| evaluation | Angry | 572 | 11 | +0.4067 | +0.6699 | +0.2632 (0.0834) | [+0.0821, +0.3887] | 4000 |
| evaluation | Happy | 592 | 14 | +0.3999 | +0.6709 | +0.2710 (0.0777) | [+0.0997, +0.3874] | 4000 |
| evaluation | Neutral | 414 | 7 | -0.0245 | +0.5447 | +0.5692 (0.2679) | [-0.1322, +0.6844] | 3969 |
| evaluation | Sad | 577 | 11 | +0.1724 | +0.6357 | +0.4633 (0.1385) | [+0.1449, +0.6511] | 4000 |
| evaluation | Surprise | 576 | 11 | +0.5363 | +0.7109 | +0.1745 (0.0936) | [-0.0120, +0.3391] | 4000 |
| development | Angry | 570 | 10 | +0.3883 | +0.6508 | +0.2626 (0.0811) | [+0.1147, +0.4248] | 4000 |
| development | Happy | 590 | 13 | +0.4439 | +0.6012 | +0.1573 (0.0607) | [+0.0745, +0.3098] | 4000 |
| development | Neutral | 427 | 10 | +0.0564 | +0.2714 | +0.2150 (0.1035) | [+0.1269, +0.5137] | 3992 |
| development | Sad | 571 | 10 | +0.2580 | +0.5614 | +0.3035 (0.0975) | [+0.1203, +0.5160] | 4000 |
| development | Surprise | 573 | 10 | +0.5185 | +0.7340 | +0.2155 (0.0714) | [+0.0644, +0.3404] | 4000 |

Without the dominant system (sys010, sys012):

| partition | emotion | utterances | systems | U+E | INT | INT − U+E (SD) | 95% percentile | valid |
|---|---|---:|---:|---:|---:|---:|---|---:|
| evaluation, no sys010 | Angry | 272 | 10 | +0.4962 | +0.6441 | +0.1479 (0.0685) | [+0.0617, +0.3251] | 3999 |
| evaluation, no sys010 | Happy | 292 | 13 | +0.5576 | +0.7324 | +0.1748 (0.0693) | [+0.0741, +0.3436] | 4000 |
| evaluation, no sys010 | Neutral | 114 | 6 | +0.3715 | +0.4347 | +0.0632 (0.1530) | [-0.2376, +0.3778] | 3870 |
| evaluation, no sys010 | Sad | 277 | 10 | +0.4067 | +0.6866 | +0.2799 (0.1124) | [+0.0903, +0.5326] | 4000 |
| evaluation, no sys010 | Surprise | 276 | 10 | +0.7345 | +0.7980 | +0.0635 (0.0658) | [-0.0334, +0.2239] | 4000 |
| development, no sys012 | Angry | 270 | 9 | +0.5694 | +0.7680 | +0.1986 (0.0865) | [+0.0834, +0.4254] | 4000 |
| development, no sys012 | Happy | 290 | 12 | +0.5596 | +0.7486 | +0.1890 (0.0633) | [+0.1104, +0.3579] | 4000 |
| development, no sys012 | Neutral | 127 | 9 | +0.1254 | +0.4797 | +0.3543 (0.1046) | [+0.1798, +0.5974] | 3962 |
| development, no sys012 | Sad | 271 | 9 | +0.4733 | +0.7681 | +0.2948 (0.1348) | [+0.0785, +0.6016] | 4000 |
| development, no sys012 | Surprise | 273 | 9 | +0.5741 | +0.7156 | +0.1415 (0.0632) | [+0.0355, +0.2815] | 4000 |

