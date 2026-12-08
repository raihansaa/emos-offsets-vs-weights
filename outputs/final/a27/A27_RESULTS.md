# A27 -- post-hoc diagnostics on saved predictions

Generated once by `src/tds_a27.py score`. Do not edit; do not rerun. Post hoc throughout: every label read here had been scored before (the evaluation set by A21, the development partition by A26, the acted corpora by A22). Nothing was refitted, retuned or reselected.

## Block 1: unseen systems, INT - (U+E) in R_target

| partition | subset | systems | utterances | n_Neutral | n_Angry | n_Happy | n_Sad | n_Surprise | eligible emotions |
|---|---|---|---|---|---|---|---|---|---|
| evaluation | all unseen systems | sys001, sys002, sys008, sys010 | 1601 | 382 | 300 | 319 | 300 | 300 | Neutral, Angry, Happy, Sad, Surprise |
| evaluation | sys010 alone | sys010 | 1500 | 300 | 300 | 300 | 300 | 300 | Neutral, Angry, Happy, Sad, Surprise |
| evaluation | other unseen systems | sys001, sys002, sys008 | 101 | 82 | 0 | 19 | 0 | 0 | Neutral |
| development | all unseen systems | sys001, sys002, sys008, sys012 | 1607 | 390 | 300 | 317 | 300 | 300 | Neutral, Angry, Happy, Sad, Surprise |
| development | sys012 alone | sys012 | 1500 | 300 | 300 | 300 | 300 | 300 | Neutral, Angry, Happy, Sad, Surprise |
| development | other unseen systems | sys001, sys002, sys008 | 107 | 90 | 0 | 17 | 0 | 0 | Neutral |

| partition | subset | WavLM | HuBERT | encoder mean | note |
|---|---|---|---|---|---|
| evaluation | all unseen systems | +0.4433 [-0.3448, +0.4903] | +0.4498 [-0.0957, +0.4936] | +0.4465 [-0.1917, +0.4879] | 4 systems resampled; undefined correlations 0 |
| evaluation | sys010 alone | +0.4621 [+0.4040, +0.5150] | +0.4476 [+0.3923, +0.5021] | +0.4548 [+0.4044, +0.5019] | one system: the system draw is fixed, utterances are resampled; undefined correlations 0 |
| evaluation | other unseen systems | -0.0235 [-0.5805, +0.5121] | +0.0642 [-0.2186, +0.3885] | +0.0204 [-0.3431, +0.4018] | 3 systems resampled; undefined correlations 0 |
| development | all unseen systems | +0.1944 [+0.1362, +0.5676] | +0.2479 [+0.1818, +0.5612] | +0.2211 [+0.1670, +0.5419] | 4 systems resampled; undefined correlations 0 |
| development | sys012 alone | +0.1889 [+0.1305, +0.2469] | +0.2229 [+0.1606, +0.2854] | +0.2059 [+0.1515, +0.2594] | one system: the system draw is fixed, utterances are resampled; undefined correlations 0 |
| development | other unseen systems | +0.3722 [+0.1160, +0.6866] | +0.4376 [+0.1661, +0.6538] | +0.4049 [+0.1711, +0.6277] | 3 systems resampled; undefined correlations 0 |

R_target of each read-out:

| partition | subset | encoder | U+E | T | INT |
|---|---|---|---|---|---|
| evaluation | all unseen systems | wavlm | +0.0930 | +0.5311 | +0.5363 |
| evaluation | all unseen systems | hubert | +0.0835 | +0.5311 | +0.5333 |
| evaluation | sys010 alone | wavlm | +0.0964 | +0.5542 | +0.5585 |
| evaluation | sys010 alone | hubert | +0.0971 | +0.5435 | +0.5447 |
| evaluation | other unseen systems | wavlm | +0.1170 | +0.1010 | +0.0936 |
| evaluation | other unseen systems | hubert | +0.1820 | +0.2371 | +0.2462 |
| development | all unseen systems | wavlm | +0.0306 | +0.2270 | +0.2250 |
| development | all unseen systems | hubert | -0.0166 | +0.2313 | +0.2313 |
| development | other unseen systems | wavlm | -0.1405 | +0.1864 | +0.2317 |
| development | other unseen systems | hubert | -0.0922 | +0.3110 | +0.3453 |
| development | sys012 alone | wavlm | +0.0206 | +0.2111 | +0.2095 |
| development | sys012 alone | hubert | -0.0139 | +0.2102 | +0.2090 |

## Block 2: system x emotion cells and per-system macro-cell scores

| partition | system | in training | speech | dominant | utterances | observed cells | eligible cells | utterances retained | undefined correlations | macro wavlm->U+E | macro wavlm->T | macro wavlm->INT | macro hubert->U+E | macro hubert->T | macro hubert->INT |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| evaluation | sys001 | False | natural | False | 36 | 2 | 1 | 29 | 0 | +0.1099 | +0.3320 | +0.3426 | +0.2552 | +0.3253 | +0.3396 |
| evaluation | sys002 | False | synthetic | False | 36 | 2 | 1 | 29 | 0 | +0.3370 | -0.2228 | -0.2580 | +0.0250 | +0.0785 | +0.0371 |
| evaluation | sys003 | True | synthetic | False | 120 | 4 | 4 | 120 | 0 | +0.1124 | +0.3870 | +0.3961 | +0.1446 | +0.3889 | +0.3840 |
| evaluation | sys004 | True | synthetic | False | 121 | 4 | 4 | 121 | 0 | +0.1501 | +0.4089 | +0.3997 | +0.1354 | +0.3951 | +0.3994 |
| evaluation | sys005 | True | synthetic | False | 123 | 4 | 4 | 123 | 0 | +0.1255 | +0.2779 | +0.2748 | +0.0300 | +0.2961 | +0.2826 |
| evaluation | sys006 | True | natural | False | 121 | 4 | 4 | 121 | 0 | +0.1437 | +0.4783 | +0.4825 | +0.0167 | +0.5326 | +0.5400 |
| evaluation | sys007 | True | synthetic | False | 153 | 5 | 5 | 153 | 0 | +0.1956 | +0.5275 | +0.5277 | +0.2314 | +0.5466 | +0.5489 |
| evaluation | sys008 | False | synthetic | False | 29 | 2 | 1 | 24 | 0 | -0.2522 | +0.0836 | +0.1337 | +0.0109 | +0.2165 | +0.2452 |
| evaluation | sys009 | True | synthetic | False | 122 | 5 | 4 | 121 | 0 | +0.1544 | +0.4312 | +0.4328 | +0.1804 | +0.4581 | +0.4621 |
| evaluation | sys010 | False | synthetic | True | 1500 | 5 | 5 | 1500 | 0 | +0.0964 | +0.5542 | +0.5585 | +0.0971 | +0.5435 | +0.5447 |
| evaluation | sys011 | True | synthetic | False | 6 | 4 | 0 | 0 |  |  |  |  |  |  |  |
| evaluation | sys013 | True | synthetic | False | 121 | 4 | 4 | 121 | 0 | +0.1697 | +0.4714 | +0.4796 | +0.0528 | +0.3768 | +0.3798 |
| evaluation | sys014 | True | synthetic | False | 121 | 4 | 4 | 121 | 0 | +0.1105 | +0.5895 | +0.5887 | +0.0871 | +0.5248 | +0.5368 |
| evaluation | sys015 | True | synthetic | False | 122 | 5 | 4 | 121 | 0 | +0.1975 | +0.4211 | +0.4255 | +0.2207 | +0.3693 | +0.3638 |
| development | sys001 | False | natural | False | 38 | 2 | 1 | 32 | 0 | -0.4027 | +0.1246 | +0.2170 | -0.1907 | +0.2685 | +0.3084 |
| development | sys002 | False | synthetic | False | 38 | 2 | 1 | 32 | 0 | -0.1518 | +0.1112 | +0.1247 | -0.0667 | +0.2536 | +0.2691 |
| development | sys003 | True | synthetic | False | 122 | 5 | 4 | 121 | 0 | +0.2577 | +0.5587 | +0.5733 | +0.1605 | +0.5492 | +0.5517 |
| development | sys004 | True | synthetic | False | 122 | 5 | 4 | 121 | 0 | +0.0546 | +0.4982 | +0.5033 | +0.1460 | +0.4831 | +0.4901 |
| development | sys005 | True | synthetic | False | 121 | 5 | 4 | 120 | 0 | +0.1358 | +0.3693 | +0.3718 | +0.1286 | +0.3317 | +0.3379 |
| development | sys006 | True | natural | False | 120 | 4 | 4 | 120 | 0 | +0.2111 | +0.6277 | +0.6274 | +0.2187 | +0.5494 | +0.5471 |
| development | sys007 | True | synthetic | False | 150 | 5 | 5 | 150 | 0 | +0.1375 | +0.5854 | +0.5815 | +0.1943 | +0.5639 | +0.5617 |
| development | sys008 | False | synthetic | False | 31 | 2 | 1 | 26 | 0 | +0.2240 | +0.5712 | +0.5873 | +0.1784 | +0.5376 | +0.5458 |
| development | sys009 | True | synthetic | False | 122 | 5 | 4 | 121 | 0 | -0.0748 | +0.4796 | +0.4841 | +0.0082 | +0.5711 | +0.5759 |
| development | sys012 | False | synthetic | True | 1500 | 5 | 5 | 1500 | 0 | +0.0206 | +0.2111 | +0.2095 | -0.0139 | +0.2102 | +0.2090 |
| development | sys013 | True | synthetic | False | 123 | 5 | 4 | 120 | 0 | +0.0546 | +0.4232 | +0.4223 | +0.1036 | +0.4734 | +0.4675 |
| development | sys014 | True | synthetic | False | 121 | 4 | 4 | 121 | 0 | +0.1831 | +0.3468 | +0.3473 | +0.1251 | +0.3146 | +0.3200 |
| development | sys015 | True | synthetic | False | 123 | 4 | 4 | 123 | 0 | +0.2647 | +0.4984 | +0.4942 | +0.2603 | +0.5051 | +0.5021 |

INT - (U+E), macro system x emotion SRCC:

| partition | view | WavLM | HuBERT | encoder mean |
|---|---|---|---|---|
| evaluation | system sys001 | +0.2327 [-0.2822, +0.6734] | +0.0845 [-0.3791, +0.5359] | +0.1586 [-0.2779, +0.5629] |
| evaluation | system sys002 | -0.5950 [-1.0393, -0.1578] | +0.0121 [-0.5954, +0.6333] | -0.2914 [-0.7091, +0.1287] |
| evaluation | system sys003 | +0.2837 [+0.0458, +0.4950] | +0.2394 [-0.0008, +0.4567] | +0.2616 [+0.0530, +0.4444] |
| evaluation | system sys004 | +0.2495 [+0.0277, +0.4605] | +0.2640 [+0.0581, +0.4565] | +0.2568 [+0.0749, +0.4227] |
| evaluation | system sys005 | +0.1493 [-0.0724, +0.3719] | +0.2525 [+0.0329, +0.4643] | +0.2009 [+0.0090, +0.3814] |
| evaluation | system sys006 | +0.3388 [+0.0953, +0.5656] | +0.5233 [+0.3037, +0.7151] | +0.4311 [+0.2203, +0.6251] |
| evaluation | system sys007 | +0.3321 [+0.1381, +0.5165] | +0.3176 [+0.1453, +0.4765] | +0.3248 [+0.1639, +0.4707] |
| evaluation | system sys008 | +0.3859 [-0.2118, +0.9480] | +0.2343 [-0.3426, +0.8160] | +0.3101 [-0.1584, +0.7876] |
| evaluation | system sys009 | +0.2784 [+0.0569, +0.4871] | +0.2817 [+0.0570, +0.4941] | +0.2800 [+0.0835, +0.4640] |
| evaluation | system sys010 | +0.4621 [+0.4040, +0.5150] | +0.4476 [+0.3923, +0.5021] | +0.4548 [+0.4044, +0.5019] |
| evaluation | system sys013 | +0.3099 [+0.0860, +0.5226] | +0.3270 [+0.0851, +0.5378] | +0.3184 [+0.1176, +0.4908] |
| evaluation | system sys014 | +0.4782 [+0.2442, +0.6751] | +0.4497 [+0.2078, +0.6673] | +0.4640 [+0.2522, +0.6480] |
| evaluation | system sys015 | +0.2280 [+0.0238, +0.4233] | +0.1431 [-0.0573, +0.3318] | +0.1855 [+0.0145, +0.3525] |
| evaluation | all systems (macro-cell, 45 cells) | +0.2946 [+0.1859, +0.3751] | +0.3129 [+0.2135, +0.3907] | +0.3037 [+0.2091, +0.3751] |
| evaluation | no sys010 (macro-cell, 40 cells) | +0.2737 [+0.1590, +0.3597] | +0.2960 [+0.1925, +0.3854] | +0.2849 [+0.1883, +0.3638] |
| development | system sys001 | +0.6196 [+0.0629, +1.0677] | +0.4991 [+0.2013, +0.7371] | +0.5594 [+0.1856, +0.8570] |
| development | system sys002 | +0.2765 [-0.1520, +0.6737] | +0.3358 [-0.1937, +0.8185] | +0.3061 [-0.1157, +0.6822] |
| development | system sys003 | +0.3157 [+0.1092, +0.4972] | +0.3912 [+0.1721, +0.5926] | +0.3534 [+0.1621, +0.5232] |
| development | system sys004 | +0.4486 [+0.2383, +0.6326] | +0.3441 [+0.1022, +0.5619] | +0.3963 [+0.2015, +0.5646] |
| development | system sys005 | +0.2360 [+0.0230, +0.4349] | +0.2093 [-0.0152, +0.4240] | +0.2227 [+0.0284, +0.4028] |
| development | system sys006 | +0.4164 [+0.2120, +0.6025] | +0.3284 [+0.1176, +0.5286] | +0.3724 [+0.1882, +0.5411] |
| development | system sys007 | +0.4439 [+0.2615, +0.6068] | +0.3674 [+0.1931, +0.5195] | +0.4057 [+0.2391, +0.5460] |
| development | system sys008 | +0.3633 [-0.1870, +0.8660] | +0.3674 [-0.0445, +0.7531] | +0.3654 [-0.0602, +0.7387] |
| development | system sys009 | +0.5589 [+0.3246, +0.7635] | +0.5676 [+0.3364, +0.7718] | +0.5633 [+0.3537, +0.7378] |
| development | system sys012 | +0.1889 [+0.1305, +0.2469] | +0.2229 [+0.1606, +0.2854] | +0.2059 [+0.1515, +0.2594] |
| development | system sys013 | +0.3678 [+0.1614, +0.5441] | +0.3639 [+0.1300, +0.5909] | +0.3658 [+0.1758, +0.5512] |
| development | system sys014 | +0.1642 [-0.0329, +0.3510] | +0.1949 [+0.0096, +0.3700] | +0.1796 [+0.0071, +0.3428] |
| development | system sys015 | +0.2294 [+0.0141, +0.4320] | +0.2417 [+0.0452, +0.4311] | +0.2356 [+0.0501, +0.4139] |
| development | all systems (macro-cell, 45 cells) | +0.3416 [+0.2435, +0.4318] | +0.3271 [+0.2405, +0.4094] | +0.3343 [+0.2489, +0.4132] |
| development | no sys012 (macro-cell, 40 cells) | +0.3607 [+0.2531, +0.4502] | +0.3401 [+0.2418, +0.4257] | +0.3504 [+0.2514, +0.4311] |

The evaluation-set views reproduce A21's macro-cell contrasts (largest difference 8.3e-17).

## Block 3A: transcript x emotion prior from training (VoiceMOS)

| partition | utterances | covered utterances | held-out pairs | covered pairs | covered n_Neutral | covered n_Angry | covered n_Happy | covered n_Sad | covered n_Surprise | eligible emotions | undefined correlations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| evaluation | 2731 | 2630 | 186 | 150 | 332 | 572 | 573 | 577 | 576 | 5 | 0 |
| development | 2731 | 2624 | 188 | 150 | 337 | 570 | 573 | 571 | 573 | 5 | 0 |

| partition | statistic | WavLM | HuBERT | encoder mean |
|---|---|---|---|---|
| evaluation | R_target on the covered subset (unadjusted) | +0.3549 [+0.1153, +0.4501] | +0.3518 [+0.1015, +0.4446] | +0.3533 [+0.1164, +0.4460] |
| evaluation | difference in partial Spearman, prior held fixed | +0.3141 [+0.0462, +0.4081] | +0.3105 [+0.0523, +0.4031] | +0.3123 [+0.0544, +0.4038] |
| development | R_target on the covered subset (unadjusted) | +0.2057 [+0.1507, +0.3036] | +0.2387 [+0.1634, +0.3115] | +0.2222 [+0.1627, +0.3017] |
| development | difference in partial Spearman, prior held fixed | +0.1770 [+0.0982, +0.2644] | +0.2091 [+0.1012, +0.2720] | +0.1931 [+0.1066, +0.2633] |

## Block 3B: sentence cells inside the acted-corpus folds

| corpus | cells observed | cells eligible | clips | clips retained | actors | actors retained | emotions with an eligible cell |
|---|---|---|---|---|---|---|---|
| ravdess | 96 | 76 | 1440 | 1216 | 24 | 24 | calm, happy, sad, angry, fearful, disgust, surprised |
| cremad | 504 | 499 | 7427 | 7362 | 91 | 91 | neutral, happy, sad, angry, fearful, disgust |

| corpus | statistic | WavLM | HuBERT | encoder mean |
|---|---|---|---|---|
| ravdess | sentence cells inside folds | +0.1281 [+0.0009, +0.1867] | +0.0898 [-0.0369, +0.1562] | +0.1090 [-0.0057, +0.1597] |
| ravdess | within emotion inside folds, same retained clips | +0.1195 [+0.0328, +0.1725] | +0.1007 [+0.0185, +0.1579] | +0.1101 [+0.0425, +0.1504] |
| cremad | sentence cells inside folds | +0.0941 [+0.0588, +0.1322] | +0.1023 [+0.0632, +0.1316] | +0.0982 [+0.0653, +0.1276] |
| cremad | within emotion inside folds, same retained clips | +0.1643 [+0.1420, +0.1871] | +0.1648 [+0.1432, +0.1854] | +0.1646 [+0.1445, +0.1850] |
| ravdess | A22 primary, all clips (record) | +0.1220 [+0.0373, +0.1720] | +0.1014 [+0.0189, +0.1578] | +0.1117 [+0.0423, +0.1511] |
| cremad | A22 primary, all clips (record) | +0.1664 [+0.1439, +0.1894] | +0.1664 [+0.1446, +0.1874] | +0.1664 [+0.1459, +0.1871] |

## Plurality ties behind the 37.3% figure (evaluation set)

- utterances: 2731
- first-in-order agreement: 0.37275723178322956
- ties at the top: 504
- ties involving the target: 308
- agreement counting every tied target as a hit: 0.44635664591724644
- agreement counting every tie as a miss: 0.33357744415964846
- tie rule: numpy argmax over Neutral, Angry, Happy, Sad, Surprise: the first maximum wins
