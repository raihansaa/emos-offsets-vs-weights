# A26 -- the A21 test on the VoiceMOS development partition

Generated once by `src/tds_a26.py score`. Do not edit; do not rerun.

## Result under the frozen rule

**SUPPORTED: the lower end of the paired 95% interval of the encoder-mean INT - (U+E) is above zero.**

Encoder-mean INT - (U+E) in R_target on all development utterances: +0.2308 [+0.1782, +0.3197] (fraction of replicates above zero 1.000); paired hierarchical bootstrap (systems, then utterances; B = 4000; seed 0). Undefined correlations: 0.

Counts: {"all systems": {"utterances": 2731, "systems": 13, "eligible emotions": 5}, "no sys012": {"utterances": 1231, "systems": 12, "eligible emotions": 5}}.

## Contrasts, all development systems (primary)

| contrast | observed | 95% interval | fraction of replicates > 0 |
|---|---:|---:|---:|
| encoder mean: INT - U+E | +0.2308 | [+0.1782, +0.3197] | 1.000 |
| encoder mean: T - U+E | +0.2319 | [+0.1786, +0.3150] | 1.000 |
| encoder mean: INT - T | -0.0012 | [-0.0030, +0.0091] | 0.386 |
| wavlm: INT - U+E | +0.2078 | [+0.1582, +0.3259] | 1.000 |
| wavlm: T - U+E | +0.2100 | [+0.1601, +0.3182] | 1.000 |
| wavlm: INT - T | -0.0022 | [-0.0046, +0.0110] | 0.338 |
| hubert: INT - U+E | +0.2538 | [+0.1883, +0.3291] | 1.000 |
| hubert: T - U+E | +0.2539 | [+0.1870, +0.3259] | 1.000 |
| hubert: INT - T | -0.0001 | [-0.0022, +0.0084] | 0.515 |

## Contrasts without sys012 (secondary; cannot change the result)

| contrast | observed | 95% interval | fraction of replicates > 0 |
|---|---:|---:|---:|
| encoder mean: INT - U+E | +0.2356 | [+0.1741, +0.3426] | 1.000 |
| encoder mean: T - U+E | +0.2315 | [+0.1723, +0.3371] | 1.000 |
| encoder mean: INT - T | +0.0042 | [-0.0016, +0.0109] | 0.904 |
| wavlm: INT - U+E | +0.2357 | [+0.1686, +0.3537] | 1.000 |
| wavlm: T - U+E | +0.2316 | [+0.1681, +0.3456] | 1.000 |
| wavlm: INT - T | +0.0040 | [-0.0032, +0.0137] | 0.859 |
| hubert: INT - U+E | +0.2356 | [+0.1719, +0.3426] | 1.000 |
| hubert: T - U+E | +0.2313 | [+0.1704, +0.3371] | 1.000 |
| hubert: INT - T | +0.0043 | [-0.0015, +0.0103] | 0.921 |

## R_target of each read-out

| subset | encoder | U+E | T | INT |
|---|---|---:|---:|---:|
| all systems | wavlm | 0.3594 | 0.5694 | 0.5672 |
| all systems | hubert | 0.3066 | 0.5605 | 0.5603 |
| no sys012 | wavlm | 0.4542 | 0.6858 | 0.6899 |
| no sys012 | hubert | 0.4665 | 0.6978 | 0.7021 |

Hashes: `outputs/final/a26/HASHES_A26.md`, appended to the amendment log before this run.
