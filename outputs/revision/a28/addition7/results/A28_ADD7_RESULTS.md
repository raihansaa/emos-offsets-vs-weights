## A28 addition 7 outcome -- 2026-10-30 11:17

`src/tds_a28_add7.py score` ran once (399 s; before the human audit: True). It read the evaluation labels, the acted-corpus labels and, for the tenth time, the development labels. Every check passed.

- [PASS] Part 1, evaluation: the coverage counts are A27's: utterances 2731, covered utterances 2630, held-out pairs 186, covered pairs 150
- [INFO] Part 1, evaluation: 0 undefined correlations
- [PASS] Part 1, development: the coverage counts are A27's: utterances 2731, covered utterances 2624, held-out pairs 188, covered pairs 150
- [INFO] Part 1, development: 0 undefined correlations
- [PASS] Part 1: evaluation, R_target on the covered subset (unadjusted), wavlm returns its archived row outputs/final/a27/results/b3a_con.csv:2: max |difference| 8.3e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target on the covered subset (unadjusted), hubert returns its archived row outputs/final/a27/results/b3a_con.csv:3: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target on the covered subset (unadjusted), encoder mean returns its archived row outputs/final/a27/results/b3a_con.csv:4: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, difference in partial Spearman, prior held fixed, wavlm returns its archived row outputs/final/a27/results/b3a_con.csv:5: max |difference| 9.0e-17, 4000 valid
- [PASS] Part 1: evaluation, difference in partial Spearman, prior held fixed, hubert returns its archived row outputs/final/a27/results/b3a_con.csv:6: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, difference in partial Spearman, prior held fixed, encoder mean returns its archived row outputs/final/a27/results/b3a_con.csv:7: max |difference| 6.9e-18, 4000 valid
- [PASS] Part 1: development, R_target on the covered subset (unadjusted), wavlm returns its archived row outputs/final/a27/results/b3a_con.csv:8: max |difference| 8.3e-17, 4000 valid
- [PASS] Part 1: development, R_target on the covered subset (unadjusted), hubert returns its archived row outputs/final/a27/results/b3a_con.csv:9: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: development, R_target on the covered subset (unadjusted), encoder mean returns its archived row outputs/final/a27/results/b3a_con.csv:10: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: development, difference in partial Spearman, prior held fixed, wavlm returns its archived row outputs/final/a27/results/b3a_con.csv:11: max |difference| 8.3e-17, 4000 valid
- [PASS] Part 1: development, difference in partial Spearman, prior held fixed, hubert returns its archived row outputs/final/a27/results/b3a_con.csv:12: max |difference| 9.7e-17, 4000 valid
- [PASS] Part 1: development, difference in partial Spearman, prior held fixed, encoder mean returns its archived row outputs/final/a27/results/b3a_con.csv:13: max |difference| 8.3e-17, 4000 valid
- [PASS] Part 2, evaluation: the own part equals T's R_target from tds_phase1 on the same draws: max |difference| 0.0e+00
- [PASS] Part 2, evaluation: the own part is T's R_target in metrics_revision.csv: max |difference| 0.0e+00
- [PASS] Part 2, evaluation, wavlm: `A23.1|evaluation|swap|wavlm|S` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 3.3e-16
- [PASS] Part 2, evaluation, wavlm: the full-sample S is addition 5's: |difference| 1.1e-16
- [PASS] Part 2, evaluation, hubert: `A23.1|evaluation|swap|hubert|S` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 2.2e-16
- [PASS] Part 2, evaluation, hubert: the full-sample S is addition 5's: |difference| 0.0e+00
- [PASS] Part 2, evaluation, encoder mean: `A23.1|evaluation|swap|encoder mean|S` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 2.2e-16
- [PASS] Part 2, evaluation, encoder mean: the full-sample S is addition 5's: |difference| 1.1e-16
- [PASS] Part 2, ravdess, wavlm: `A23.1|ravdess|swap|wavlm|S` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 2.2e-16
- [PASS] Part 2, ravdess, wavlm: the full-sample S is addition 5's: |difference| 1.1e-16
- [PASS] Part 2, ravdess, hubert: `A23.1|ravdess|swap|hubert|S` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 2.2e-16
- [PASS] Part 2, ravdess, hubert: the full-sample S is addition 5's: |difference| 1.1e-16
- [PASS] Part 2, ravdess, encoder mean: `A23.1|ravdess|swap|encoder mean|S` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 2.2e-16
- [PASS] Part 2, ravdess, encoder mean: the full-sample S is addition 5's: |difference| 5.6e-17
- [PASS] Part 2, cremad, wavlm: `A23.1|cremad|swap|wavlm|S` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 2.2e-16
- [PASS] Part 2, cremad, wavlm: the full-sample S is addition 5's: |difference| 1.1e-16
- [PASS] Part 2, cremad, hubert: `A23.1|cremad|swap|hubert|S` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 2.2e-16
- [PASS] Part 2, cremad, hubert: the full-sample S is addition 5's: |difference| 0.0e+00
- [PASS] Part 2, cremad, encoder mean: `A23.1|cremad|swap|encoder mean|S` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 2.2e-16
- [PASS] Part 2, cremad, encoder mean: the full-sample S is addition 5's: |difference| 5.6e-17
- [PASS] Part 3, A26's draws: `A26|development|R_target, all systems|encoder mean|INT - U+E` of outputs/revision/a28/results/bootstrap_contrasts.npz comes back: max |difference| 5.6e-17
- [PASS] Part 3: the own part equals T's R_target from tds_phase1 on A26's draws: max |difference| 0.0e+00
- [INFO] Part 3: A26's T and the rebuilt own column give the same development R_target within 0.0e+00
- [PASS] Part 4, evaluation: `A25.1|evaluation|R_target, all systems|encoder mean|T - REC-L` of outputs/revision/a28/results/bootstrap_contrasts.npz comes back: max |difference| 0.0e+00
- [INFO] Part 4, evaluation: 0 undefined correlations
- [PASS] Part 4, development, A26's draws: `A26|development|R_target, all systems|encoder mean|INT - U+E` of outputs/revision/a28/results/bootstrap_contrasts.npz comes back: max |difference| 5.6e-17
- [PASS] Part 4, development, addition 5's REC-L: `A28.5|development|R_target, all systems|encoder mean|T - REC-L` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 0.0e+00
- [INFO] Part 4, development: 0 undefined correlations
- [PASS] Part 4, ravdess: `A25.1|ravdess|fold-wise|encoder mean|T - REC-L` of outputs/revision/a28/results/bootstrap_contrasts.npz comes back: max |difference| 0.0e+00
- [PASS] Part 4, cremad: `A25.1|cremad|fold-wise|encoder mean|T - REC-L` of outputs/revision/a28/results/bootstrap_contrasts.npz comes back: max |difference| 0.0e+00

Post hoc. Full-sample estimate (paired bootstrap SD) and 95% percentile interval, B = 4,000.

Part 1, A27 Block 3A with its bootstrap SD (INT - (U+E)):

| partition | statistic | who | estimate (SD) | 95% percentile | gate |
|---|---|---|---:|---|---|
| evaluation | R_target on the covered subset (unadjusted) | wavlm | +0.3549 (0.1052) | [+0.1153, +0.4501] | pass |
| evaluation | R_target on the covered subset (unadjusted) | hubert | +0.3518 (0.1061) | [+0.1015, +0.4446] | pass |
| evaluation | R_target on the covered subset (unadjusted) | encoder mean | +0.3533 (0.1048) | [+0.1164, +0.4460] | pass |
| evaluation | difference in partial Spearman, prior held fixed | wavlm | +0.3141 (0.1129) | [+0.0462, +0.4081] | pass |
| evaluation | difference in partial Spearman, prior held fixed | hubert | +0.3105 (0.1123) | [+0.0523, +0.4031] | pass |
| evaluation | difference in partial Spearman, prior held fixed | encoder mean | +0.3123 (0.1115) | [+0.0544, +0.4038] | pass |
| development | R_target on the covered subset (unadjusted) | wavlm | +0.2057 (0.0386) | [+0.1507, +0.3036] | pass |
| development | R_target on the covered subset (unadjusted) | hubert | +0.2387 (0.0380) | [+0.1634, +0.3115] | pass |
| development | R_target on the covered subset (unadjusted) | encoder mean | +0.2222 (0.0353) | [+0.1627, +0.3017] | pass |
| development | difference in partial Spearman, prior held fixed | wavlm | +0.1770 (0.0409) | [+0.0982, +0.2644] | pass |
| development | difference in partial Spearman, prior held fixed | hubert | +0.2091 (0.0428) | [+0.1012, +0.2720] | pass |
| development | difference in partial Spearman, prior held fixed | encoder mean | +0.1931 (0.0389) | [+0.1066, +0.2633] | pass |

Parts 2 and 3, the T read-out swap split into own and other read-outs (S = own - other):

| set | who | quantity | estimate (SD) | 95% percentile |
|---|---|---|---:|---|
| evaluation | wavlm | own | +0.6434 (0.0509) | [+0.5007, +0.7111] |
| evaluation | wavlm | other | -0.0279 (0.0582) | [-0.0877, +0.1310] |
| evaluation | wavlm | S | +0.6714 (0.0732) | [+0.4457, +0.7335] |
| evaluation | hubert | own | +0.6452 (0.0458) | [+0.5373, +0.7162] |
| evaluation | hubert | other | -0.0075 (0.0626) | [-0.0703, +0.1620] |
| evaluation | hubert | S | +0.6527 (0.0629) | [+0.4615, +0.7057] |
| evaluation | encoder mean | own | +0.6443 (0.0473) | [+0.5199, +0.7121] |
| evaluation | encoder mean | other | -0.0177 (0.0601) | [-0.0792, +0.1452] |
| evaluation | encoder mean | S | +0.6620 (0.0674) | [+0.4579, +0.7188] |
| ravdess | wavlm | own | +0.4121 (0.0334) | [+0.3291, +0.4555] |
| ravdess | wavlm | other | +0.0224 (0.0147) | [-0.0087, +0.0503] |
| ravdess | wavlm | S | +0.3897 (0.0337) | [+0.3072, +0.4320] |
| ravdess | hubert | own | +0.4202 (0.0379) | [+0.3213, +0.4644] |
| ravdess | hubert | other | +0.0157 (0.0133) | [-0.0147, +0.0380] |
| ravdess | hubert | S | +0.4045 (0.0357) | [+0.3177, +0.4471] |
| ravdess | encoder mean | own | +0.4161 (0.0336) | [+0.3286, +0.4548] |
| ravdess | encoder mean | other | +0.0190 (0.0120) | [-0.0070, +0.0397] |
| ravdess | encoder mean | S | +0.3971 (0.0322) | [+0.3151, +0.4335] |
| cremad | wavlm | own | +0.5092 (0.0093) | [+0.4854, +0.5213] |
| cremad | wavlm | other | +0.0149 (0.0066) | [-0.0002, +0.0256] |
| cremad | wavlm | S | +0.4944 (0.0108) | [+0.4694, +0.5121] |
| cremad | hubert | own | +0.5087 (0.0103) | [+0.4822, +0.5225] |
| cremad | hubert | other | +0.0307 (0.0069) | [+0.0143, +0.0414] |
| cremad | hubert | S | +0.4781 (0.0112) | [+0.4532, +0.4968] |
| cremad | encoder mean | own | +0.5090 (0.0089) | [+0.4856, +0.5201] |
| cremad | encoder mean | other | +0.0228 (0.0061) | [+0.0082, +0.0323] |
| cremad | encoder mean | S | +0.4862 (0.0099) | [+0.4640, +0.5026] |
| development | wavlm | own | +0.5694 (0.0993) | [+0.3671, +0.7344] |
| development | wavlm | other | +0.0081 (0.0348) | [-0.0632, +0.0829] |
| development | wavlm | S | +0.5612 (0.0931) | [+0.3893, +0.7385] |
| development | hubert | own | +0.5605 (0.1049) | [+0.3600, +0.7318] |
| development | hubert | other | -0.0143 (0.0382) | [-0.0631, +0.0886] |
| development | hubert | S | +0.5748 (0.0854) | [+0.4012, +0.7196] |
| development | encoder mean | own | +0.5649 (0.1018) | [+0.3641, +0.7324] |
| development | encoder mean | other | -0.0031 (0.0352) | [-0.0575, +0.0848] |
| development | encoder mean | S | +0.5680 (0.0888) | [+0.3956, +0.7269] |

Part 4, REC-L' (C chosen by held-out R_target):

| set | who | quantity | estimate (SD) | 95% percentile |
|---|---|---|---:|---|
| evaluation | wavlm | REC-L' | +0.6391 (0.0494) | [+0.4794, +0.6860] |
| evaluation | hubert | REC-L' | +0.6207 (0.0481) | [+0.4668, +0.6629] |
| evaluation | encoder mean | REC-L' | +0.6299 (0.0481) | [+0.4749, +0.6728] |
| evaluation | wavlm | T - REC-L' | +0.0043 (0.0285) | [-0.0327, +0.0787] |
| evaluation | hubert | T - REC-L' | +0.0245 (0.0377) | [-0.0034, +0.1322] |
| evaluation | encoder mean | T - REC-L' | +0.0144 (0.0317) | [-0.0153, +0.1024] |
| evaluation | wavlm | INT - REC-L' | +0.0071 (0.0263) | [-0.0284, +0.0761] |
| evaluation | hubert | INT - REC-L' | +0.0260 (0.0363) | [-0.0013, +0.1298] |
| evaluation | encoder mean | INT - REC-L' | +0.0165 (0.0299) | [-0.0116, +0.0985] |
| evaluation | wavlm | REC-L' - REC-L | +0.0000 (0.0000) | [+0.0000, +0.0000] |
| evaluation | hubert | REC-L' - REC-L | +0.0005 (0.0013) | [-0.0011, +0.0041] |
| evaluation | encoder mean | REC-L' - REC-L | +0.0003 (0.0007) | [-0.0006, +0.0021] |
| development | wavlm | REC-L' | +0.5445 (0.0997) | [+0.3587, +0.7125] |
| development | hubert | REC-L' | +0.5428 (0.0992) | [+0.3550, +0.7086] |
| development | encoder mean | REC-L' | +0.5436 (0.0990) | [+0.3576, +0.7079] |
| development | wavlm | T - REC-L' | +0.0248 (0.0219) | [-0.0365, +0.0547] |
| development | hubert | T - REC-L' | +0.0177 (0.0232) | [-0.0302, +0.0667] |
| development | encoder mean | T - REC-L' | +0.0213 (0.0205) | [-0.0329, +0.0546] |
| development | wavlm | INT - REC-L' | +0.0226 (0.0197) | [-0.0278, +0.0537] |
| development | hubert | INT - REC-L' | +0.0176 (0.0228) | [-0.0245, +0.0684] |
| development | encoder mean | INT - REC-L' | +0.0201 (0.0193) | [-0.0247, +0.0556] |
| development | wavlm | REC-L' - REC-L | +0.0000 (0.0000) | [+0.0000, +0.0000] |
| development | hubert | REC-L' - REC-L | -0.0019 (0.0018) | [-0.0044, +0.0031] |
| development | encoder mean | REC-L' - REC-L | -0.0010 (0.0009) | [-0.0022, +0.0015] |
| ravdess | wavlm | REC-L' | +0.5534 (0.0316) | [+0.4576, +0.5826] |
| ravdess | hubert | REC-L' | +0.5273 (0.0365) | [+0.4185, +0.5624] |
| ravdess | encoder mean | REC-L' | +0.5403 (0.0311) | [+0.4460, +0.5668] |
| ravdess | wavlm | T - REC-L' | -0.1413 (0.0402) | [-0.2052, -0.0562] |
| ravdess | hubert | T - REC-L' | -0.1071 (0.0491) | [-0.1924, -0.0052] |
| ravdess | encoder mean | T - REC-L' | -0.1242 (0.0418) | [-0.1918, -0.0379] |
| ravdess | wavlm | INT - REC-L' | -0.1383 (0.0414) | [-0.2071, -0.0521] |
| ravdess | hubert | INT - REC-L' | -0.1264 (0.0482) | [-0.2106, -0.0257] |
| ravdess | encoder mean | INT - REC-L' | -0.1324 (0.0418) | [-0.2011, -0.0454] |
| ravdess | wavlm | REC-L' - REC-L | +0.0555 (0.0184) | [+0.0144, +0.0878] |
| ravdess | hubert | REC-L' - REC-L | -0.0081 (0.0066) | [-0.0205, +0.0060] |
| ravdess | encoder mean | REC-L' - REC-L | +0.0237 (0.0106) | [+0.0001, +0.0422] |
| cremad | wavlm | REC-L' | +0.5721 (0.0087) | [+0.5500, +0.5839] |
| cremad | hubert | REC-L' | +0.5424 (0.0100) | [+0.5176, +0.5565] |
| cremad | encoder mean | REC-L' | +0.5572 (0.0088) | [+0.5345, +0.5691] |
| cremad | wavlm | T - REC-L' | -0.0629 (0.0078) | [-0.0786, -0.0481] |
| cremad | hubert | T - REC-L' | -0.0336 (0.0070) | [-0.0481, -0.0205] |
| cremad | encoder mean | T - REC-L' | -0.0483 (0.0064) | [-0.0612, -0.0358] |
| cremad | wavlm | INT - REC-L' | -0.0652 (0.0078) | [-0.0810, -0.0501] |
| cremad | hubert | INT - REC-L' | -0.0340 (0.0071) | [-0.0486, -0.0207] |
| cremad | encoder mean | INT - REC-L' | -0.0496 (0.0064) | [-0.0627, -0.0371] |
| cremad | wavlm | REC-L' - REC-L | -0.0002 (0.0012) | [-0.0024, +0.0022] |
| cremad | hubert | REC-L' - REC-L | +0.0039 (0.0014) | [+0.0012, +0.0067] |
| cremad | encoder mean | REC-L' - REC-L | +0.0019 (0.0010) | [-0.0001, +0.0040] |

