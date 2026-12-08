
# A23 — post-hoc analyses for the SPL letter, recorded 15 October 2026 BEFORE any of them is run

Approved by the authors on 15 October 2026, before it was frozen. They chose to remove the
training intercept in P1.4c rather than rescale (correction 8), to tune P2's recognizer by
intended-label log-loss, and to leave A23.2 out, and accepted the rest as drafted. Before
freezing, `src/tds_a23.py` passed its self-test (twelve checks on synthetic data) and a dry
run of every step on synthetic labels (`outputs/final_dryrun/`); the dry run changed nothing
in this entry but the time P4 needs. Every step of `src/tds_a23.py` that fits or scores on
real labels refuses to run until this text is copied to `outputs/final/A23_protocol.md`.

## What this entry is

It adopts `VoiceMOS_SPL_Execution_Plan_v3_DRAFT.md` (15 Oct 2026) as the working plan for the
post-hoc analyses of the SPL letter, corrected as listed below; where the two differ, this
entry governs. `VoiceMOS_FULL_NEXT_STEPS_PLAN.md` stays the governing plan of A20-A22 and is
not edited.

**Everything here is post-hoc and exploratory.** Nothing here can change an A20-A22
endpoint, interval or the A22 branch C, and none of it may be presented as preregistered or
blind: the VoiceMOS evaluation labels were inspected long before this entry, and the RAVDESS
and CREMA-D labels were scored once under A22. Chronology, stated exactly: nothing has been
fitted or scored since the A22 outcome. The reviews of v2 and v3 read existing files only --
the selection tables hashed under A22, the organisers' result sheet, and the challenge
paper's PDF -- and counted, from the A22 label table, the included clips per CREMA-D actor
and emotion; `tds_a23.py` records that count again before any draw.

## Corrections to v3

1. **Eligibility has two parts.** Every view also requires more than five distinct label
   values. That rule, not the clip counts (each RAVDESS fold holds 16 neutral and 32 calm
   clips), is what removes RAVDESS neutral from every fold and calm from three of six.
2. **The P4 grid widens on both axes.** On CREMA-D no nonlinear read-out chose the largest
   weight decay, and many chose the shortest step budget instead
   (`outputs/tds/phase4/selection/cremad_*_nl_chosen.csv`).
3. **Verification is stated plainly.** `verify_tds_record.py --full` ran on 14 Oct 2026; its
   output is `outputs/tds/verify.log` and ends `TDS RECORD VERIFIED`.
4. **P2's logistic regression is new**, not an existing read-out family.
5. **No source control.** Identity rests on hashes: `outputs/tds/MANIFEST.md`, the snapshot
   digest `ffb32b63...`, and the hash tables this entry adds to the log.
6. **A23.2 is not adopted.** Split-half reliability for both corpora already exists (A22
   item 18, `outputs/tds/phase5/EXTERNAL_RESULTS.md`), so v3's remaining CREMA-D item is
   done. No noise ceiling is computed; none of the withdrawn ceiling figures may be quoted.
7. **P3.b needs no model run.** D's evaluation files already hold its output for every
   target index (`outputs/spl/eval_preds/spl_eval_D_s*_evalpreds.csv`, `pred_eMOS_cond_*`).
8. **P1's training-only check removes the fold intercept instead of rescaling.** A per-fold
   scale-and-shift fitted on inner out-of-fold predictions stretches the fold's offset
   together with its spread, so it cannot separate the two. Every linear read-out's
   intercept is the mean training rate it was fitted on (`RidgeFit.my`: per target emotion
   for U+E, T and INT, overall for U), so subtracting that mean removes exactly the offset
   A22 named, with training labels only and no refit.

## Fixed for every analysis

| component | decision |
|---|---|
| data | VoiceMOS: A21's training rows, its five folds grouped by training system, the 2,731 evaluation utterances. RAVDESS and CREMA-D: A22's included clips (1,440 and 7,427), labels, outer actor folds and inner folds |
| features | A21's frozen pipeline per encoder: WavLM hidden state 7 and HuBERT layer average, z-scored, PCA-256, z-scored; every statistic from the training rows at hand |
| registered read-outs | the predictions hashed under A21 and A22, reused as they are. A refit that duplicates a hashed prediction must reproduce it (largest absolute difference at most 1e-8) or the step stops |
| eligibility | VoiceMOS, A21: an emotion counts with at least 30 utterances and more than five distinct labels; a system x emotion cell with at least 20 and more than five. External, A22: inside a fold at least 10 clips and more than five distinct rates; pooled at least 30 and more than five |
| uncertainty | paired percentile bootstraps, B = 4000, `RandomState(0)`, 95% intervals. VoiceMOS: A21's hierarchical bootstrap, systems then utterances. External fold-wise views: A22's actor bootstrap stratified by fold; pooled views: A22's unstratified actor bootstrap. Seeds and resampling are those of A21/A22, so every new column is paired with the registered read-outs on identical resamples. Encoder mean: the mean of the two encoders' values inside each replicate |
| undefined correlations | counted and reported, never replaced; a contrast averages over the groups where both sides are defined (plan sec. 21) |
| code | one new file, `src/tds_a23.py`. `tds_phase1.py`, `tds_phase2.py` and `tds_external.py` are imported and never edited: their hashes stand in the record and the log |
| outputs | `outputs/final/` only. Nothing is written under `outputs/spl/` or into the A20-A22 folders; files there are read, never touched |

## P1 -- the RAVDESS pooled / fold-wise discrepancy, CREMA-D beside it

| item | definition |
|---|---|
| P1.1 support | per corpus and emotion: clips and distinct rates in each fold and pooled, and whether the emotion enters each registered view |
| P1.2 absolute scores | U, U+E, T and INT on both encoders: per-emotion Spearman inside each fold and pooled. The registered summaries are recomputed first and must equal A22's `scores.csv` and `contrasts.csv` within 1e-12. Then a **matched-support** view on E\*, the emotions eligible pooled and in every fold (on RAVDESS neither neutral nor calm), under both aggregations: absolute `R_target`, INT - (U+E) and T - (U+E). Labelled post-hoc; never called A22's endpoint |
| P1.3 scale audit, no labels | per corpus x encoder x read-out x emotion: the within-fold SD of the predictions (mean over folds), the SD of the fold means, their ratio; beside it the penalty each fold chose |
| P1.4a fold means | per emotion and read-out: fold-mean prediction against fold-mean rate over the 6 (CREMA-D 7) folds. Descriptive only |
| P1.4b test-fold standardising | predictions z-scored inside each test fold x emotion, from the predictions alone, then pooled `R_target` and the contrasts of P1.2. A diagnostic that uses test-batch statistics, not a usable rule |
| P1.4c training intercept removed | each held-out prediction minus the outer-training mean rate it was fitted on (its target emotion's for U+E, T and INT; the overall one for U); then pooled `R_target` and the contrasts of P1.2. Training labels only, no refit. Fold-wise values cannot change |
| P1.5 | closed: the A22 dry run drew every clip's rate independently, with no actor, emotion or fold structure |

## A23.4 -- CREMA-D cut to RAVDESS's shape

| component | decision |
|---|---|
| draws | 25, numbered d = 0 ... 24; every choice of draw d from `RandomState(2300 + d)`, all made before any fit |
| actors | 12 of the 48 male and 12 of the 43 female actors, without replacement, from those with at least 8 included clips in every emotion (a first count found every actor eligible; the script records it before any draw) |
| clips | for each drawn actor and emotion, 8 of the actor's included clips without replacement; sentence and level as they fall, recorded |
| folds | six outer folds of two male and two female actors: each sex sorted by ActorID and dealt round-robin to folds 0-5; inner folds are the other outer folds, as in A22 |
| fitting | A22's linear procedure unchanged on both encoders: U, U+E, T, INT; the K = 6 grids; penalties by mean inner `R_target`, first maximum; PCA and scaling from the training rows at hand |
| per draw | fold-wise and pooled `R_target` of each read-out; INT - (U+E), T - (U+E) and INT - T; the penalties; P1.3's scale ratios. No bootstrap |
| summary | the 25 values of each quantity; the share of draws whose encoder-mean INT - (U+E) is below zero pooled while above zero fold-wise. The draws overlap, so this is one sensitivity analysis, not 25 replications |
| limit | CREMA-D rates rest on 6 to 12 responses and take many more distinct values than RAVDESS's tenths. The design tests the small-fold mechanism, not the saturation that removes RAVDESS neutral and calm |

## P2 -- an intended-category recognizer

| component | decision |
|---|---|
| model | multinomial logistic regression (scikit-learn, lbfgs, at most 5,000 iterations) on the A21 features, trained on intended-emotion labels only: VoiceMOS 5 classes, RAVDESS 8, CREMA-D 6 |
| penalty | C in {1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100}, chosen by the mean inner held-out log-loss of the intended labels, first minimum in grid order. No listener label touches fitting or selection |
| inner folds | VoiceMOS: A21's five system-grouped folds. External: A22's inner folds |
| score | p(target emotion | clip); for RAVDESS neutral and calm clips p(neutral | clip) + p(calm | clip), the authors' rule adopted by A22 correction 1 |
| evaluation | as the registered read-outs. VoiceMOS: `R_target` on all systems and without sys010, and the macro system x emotion SRCC. External: fold-wise `R_target`, pooled beside it |
| contrasts | T - REC, INT - REC and REC - (U+E), per encoder and encoder mean, paired with the registered read-outs; the zero-shot emotion2vec+ posterior shown beside as context |

## P3 -- specificity and robustness

| item | definition |
|---|---|
| P3.a pooled VoiceMOS | pooled UTT-SRCC of the eight A21 read-outs on the 2,731 utterances, A21 bootstrap. Descriptive: the read-outs were selected by `R_target`, which ignores scale across emotions |
| P3.a system influence | encoder-mean INT - (U+E) on `R_target`, recomputed with each of the 14 evaluation systems left out in turn; no refit, A21 eligibility; all 14 values |
| P3.b D index swap | per trunk (WavLM `spl_eval_D_s*`, HuBERT `spl_hub_D_s*`) and seed: M(e, j), the Spearman of EMOS with D's output for index j over the utterances of target e; S, the mean over eligible e of M(e, e) minus the mean of M(e, j) over j other than e. A21 bootstrap per seed; reported as the mean of seeds, the span of the seed intervals and the number of seeds whose interval is above zero |
| A23.1 T read-out swap | T rebuilt from its recorded penalty and training rows (VoiceMOS one fit per encoder; external one per outer fold), first reproducing the hashed T predictions within 1e-8 or stopping. Then every clip of target e is scored by every T_j: M(e, j) under each corpus's registered aggregation (VoiceMOS A21 `R_target`; external A22 fold-wise); S as in P3.b; the registered bootstraps. Matrices for all three corpora; the CREMA-D 6 x 6 is the figure candidate |
| A23.3 within actor | RAVDESS and CREMA-D. Predictions and rates centred inside each actor x emotion cell of at least two clips; per target e the Spearman of the centred values over all its clips, pooled across folds; e counts with at least 30 clips and more than five distinct raw rates; the mean over e. U, U+E, T, INT; contrasts as in P1.2. Unstratified actor bootstrap in which **every drawn copy of an actor becomes a cell of its own**, since the statistic groups by actor |

## P4 -- one nonlinear retune

| component | decision |
|---|---|
| read-outs | NL-(U+E) and NL-INT only, one budget for both. NL-U and NL-T are not retuned |
| family | unchanged: one hidden layer of 32, Adam at 1e-3, full batch, seed 0, the solved per-emotion bias |
| grid | weight decay {1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10} x steps {60, 125, 250, 500, 1000, 2000}: the old grid plus two decades up and two halvings down, so every old choice remains a candidate. Training loss logged at every step snapshot |
| selection | mean inner held-out `R_target`, first maximum in grid order; inner folds as in the registered runs |
| corpora | VoiceMOS on A21's split, RAVDESS and CREMA-D on A22's folds; each held-out set scored once |

## Order, hashing and who runs what

1. **Round 1.** `predict` writes the new predictions (A23.4 draws, P2, A23.1 rebuilds); `hash`
   writes `outputs/final/HASHES_A23_R1.md` (every new prediction file, every registered file
   read, the code), appended to the log; `score` then runs once over P1, A23.4, P2, P3,
   A23.1 and A23.3, and refuses a second run.
2. **Round 2.** `nl` (P4), `hash` (round 2, appended), `score-nl` once.
3. The A23.4 draws (about an hour of CPU) and P4 (about an hour and a half of GPU) are
   handed to the authors as commands; the rest runs in minutes.
4. After both rounds: an A23 outcome in the log, `RESULTS_LEDGER.md` and `PROTOCOL_STATUS.md`
   in `outputs/final/`, and the record and its verifier extended to A23.

## Decision rules, fixed now -- v3's gates made operational

All are manuscript-level and none moves A22's branch C.

| question | rule | consequence (v3) |
|---|---|---|
| Is the RAVDESS pooled reversal explained? | P1.4c: on RAVDESS the encoder-mean pooled INT - (U+E) has its interval above zero once the training intercept is removed | yes: "fold-wise specialisation with pooled-aggregation sensitivity"; no: "mixed RAVDESS evidence under different aggregation rules". -0.2026 stays in the main table either way |
| Does the recognizer match the rating read-outs? | per corpus, encoder-mean T - REC: lower end above zero, T ahead; interval covering zero, a tie; upper end below zero, the recognizer ahead | a tie or loss on VoiceMOS, or on both external corpora: reframe as measurement / decomposition |
| Does D depend on the right index? | WavLM D: at least two of three seeds with S's interval above zero | otherwise: no claim of validated emotion-index semantics |
| Is each T read-out specific to its target? | per corpus, encoder-mean S with its interval above zero | otherwise: no specificity claim for that corpus |
| Does a tuned shared nonlinear map close the gap? | per corpus, encoder-mean T - NL-(U+E) after P4 with its interval above zero | otherwise: the claim is limited to linear shared read-outs for that corpus |
| Does one VoiceMOS system carry the effect? | the smallest leave-one-system-out INT - (U+E) at or below zero | with mixed external evidence: pause the submission |

## What it cannot establish

- Nothing here is preregistered in the sense of A20-A22: every analysis comes after their
  results, and the VoiceMOS labels were inspected long before.
- P1.4b uses test-batch statistics; P1.4c removes one named mechanism and does not show it is
  the only one.
- The A23.4 draws overlap and CREMA-D is not RAVDESS: different emotions, sentences and label
  granularity.
- The recognizer and the rating read-outs learn from different supervision; a tie or a
  win says which signal suffices, not which mechanism listeners use.
- A23.1 and P3.b show whether target-specific read-outs and indices matter; they are not
  capacity-matched training experiments.
- P4 bounds one small family on one grid; it says nothing about other nonlinear models.

## Execution

```powershell
cd C:\Users\Raihan\Desktop\vmc
python -I src\tds_a23.py selftest          # synthetic data only
python -I src\tds_a23.py dryrun            # synthetic labels, outside outputs\final
python -I src\tds_a23.py predict           # A23.4 draws (CPU, about 1 h), P2, A23.1 rebuilds
python -I src\tds_a23.py hash              # -> outputs\final\HASHES_A23_R1.md, appended to the log
python -I src\tds_a23.py score             # once
python -I src\tds_a23.py nl                # P4, GPU, about 1.5 h
python -I src\tds_a23.py hash --round 2
python -I src\tds_a23.py score-nl          # once
```
