
# A22 — Phase 3 external amendment, recorded 14 October 2026 BEFORE any listener target-recognition rate is computed

Approved by the authors on 14 October 2026, before it was frozen. They chose N = 6 for
CREMA-D (item 3) from the count audit, and accepted as drafted the per-fold primary metric
that departs from plan sec. 41 (item 11), the two outcome definitions (item 2), the branch
rules (item 15) and the rest of this entry. `tds_external.py labels`, `fit` and `score`
refuse to run until this text is copied to `outputs/tds/protocols/A22_protocol.md`.

The gate passed (A21), so Phase 3 of `VoiceMOS_FULL_NEXT_STEPS_PLAN.md` (sec. 26-46) may be
written. This entry freezes everything that plan leaves open for RAVDESS and CREMA-D before a
listener target-recognition rate exists. Chronology, stated exactly: `tds_phase3.py audio`,
`counts` and `folds`, `tds_ext_sv56.py`, and `tds_external.py cache`, `levels`, `feats`, `e2v`,
`selftest` and `dryrun` were run before this entry was written. None of them computes a hit
rate: `counts` reads a response only to decide that it exists and lies in the response
vocabulary, `folds` reads actor number and sex, `dryrun` fits and scores on synthetic labels
drawn independently of the audio, and the rest read audio only. `labels`, `fit`, `hash` and
`score` run after this entry.

## The question

> Does the target x mapping interaction found on frozen VoiceMOS features replicate on acted
> emotional speech, when the human outcome is the listener target-recognition rate instead of
> EMOS?

## The data, as audited -- counts only

| | RAVDESS | CREMA-D |
|---|---|---|
| audio | 1,440 audio-only speech clips (modality 03, channel 01), 24 actors (12 F, 12 M), 8 intended emotions; neutral at normal intensity only (96 clips), the others 192 each; 48 kHz; 5 files two-channel with sample-identical channels | 7,442 clips, 91 actors (43 F, 48 M), 6 intended emotions; levels LO / MD / HI on the IEO sentence only; 16 kHz mono |
| ratings | raw validity ratings, S5 Table of Livingstone & Russo 2018 (`external/ravdess_plos_s5/pone.0196391.s008.xlsx`, sha256 `b304b75a1a1a8928`, fetched 14 Oct 2026 from PLOS ONE, CC BY 4.0), sheet `Speech_EmoCategory`, rows `03-01-*`. S1 Table (`external/ravdess/pone.0196391.s004.xlsx`, `15cf6f2811759491`) is read for one check only | `finishedResponses.csv` and `finishedEmoResponses.csv` of the GitLab mirror `cs-cooper-lab/crema-d-mirror`, commit `d15eeed6`; AudioWAV through git-lfs |
| valid responses per clip | 10 for every clip; response codes 1-9 (the eight emotions and "None of these are correct") | 73,254 voice-only final responses; under the authors' tabulation (item 2) 4 to 12 per clip: 4: 2, 5: 9, 6: 57, 7: 316, 8: 1,155, 9: 2,663, 10: 2,890, 11: 346, 12: 4 clips |

Record: `outputs/tds/phase3/audit/` (`audio.log`, `counts.log`, `audio_inventory.csv`
`2bb26de954fb8a6c`, `counts_ravdess.csv` `4ab5c54f640552b1`, `counts_cremad.csv`
`7634c694b299fb45`), produced by `src/tds_phase3.py`.

## What is frozen

| component | decision |
|---|---|
| 1. subsets (sec. 26, 28, 34) | RAVDESS: all 1,440 clips, all eight emotions. CREMA-D: every clip except (a) the four the corpus README lists as presented to raters with audio other than the WAV -- `1076_MTI_SAD_XX` (digital silence in MP3 and WAV), `1076_MTI_NEU_XX`, `1064_TIE_SAD_XX`, `1064_IEO_DIS_MD` -- whose voice-only ratings do not describe the WAV, and (b) clips under the count minimum of item 3 |
| 2. outcome (sec. 28, 34) | **RAVDESS:** hits / 10 over the audio-only validity ratings; a hit is a response code equal to the intended emotion's code (the file name's third field, which must equal S5 `EmotionID`). "None of these are correct" is a valid response and never a hit, as in the paper's own proportion correct. Before any model is fitted the hits must equal the authors' accuracy coding (S5 `Speech_RawAccuracy`) rating by rating and the published proportion correct (S1 `PropCorr`) clip by clip; otherwise the run stops. **CREMA-D:** hits / valid responses, where a valid response is a final voice-only response of `finishedResponses.csv` (queryType 1; the authors already removed practice and repeated responses) with a letter in {A, D, F, H, N, S} whose first emotion click came within 10 s (`finishedEmoResponses.csv`, ttr <= 10,000 ms) -- the authors' own tabulation in `processFinishedResponses.R`; a hit is a response letter equal to the intended emotion's; the level suffix is ignored. The valid count per clip must equal the count audit's. Named the listener target-recognition rate, never EMOS |
| 3. count minimum (sec. 32, 36) | RAVDESS: every clip has its ten ratings; none is removed. CREMA-D: **at least 6 valid voice-only responses**, chosen by the authors from the counts alone. Over the 7,438 clips left by item 1(a) it removes 11 clips (0.15%) from 11 actors -- the extreme tail of 4 or 5 responses, under half the modal 10 -- leaving 7,427. A minimum of 7 would have removed 68 and of 8, 383 (`counts.log`); most of the latter lost responses to the 10-s latency filter, so a higher minimum would select partly on how long listeners hesitated |
| 4. outer folds (sec. 29, 35) | A fixed rule of actor number and sex, no seed. RAVDESS (odd actors male): fold = ((actor - 1) // 2) mod 6, i.e. {1, 2, 13, 14}, {3, 4, 15, 16}, ..., {11, 12, 23, 24}: two male and two female actors, 240 clips per fold. CREMA-D: males in ascending ActorID round-robin over folds 0..6, females in ascending ActorID round-robin from fold 6: six folds of 7 M + 6 F, one of 6 M + 7 F, 13 actors and 1,059-1,066 clips per fold before the removals of items 1 and 3. `folds_ravdess.csv` `24c0ea468db1b782`, `folds_cremad.csv` `8b6e1403fc3f2f71` |
| 5. inner CV (sec. 18) | inside an outer-training set, leave one of its outer folds out at a time: five inner folds of four actors (RAVDESS), six of thirteen (CREMA-D); actor-disjoint by construction |
| 6. audio (sec. 14) | the organisers' `sv56scripts/batch_normRMSE.sh`, unmodified (`sv56demo -q -sf <native rate> -lev -26`, sha256 in `sv56_manifest.json` `c0033d6a65276bf3`), applied by `src/tds_ext_sv56.py` (`ea931a2c4fc4fcfa`); the five two-channel RAVDESS files first reduced to channel 1. Then 16 kHz float32 exactly as `cache_audio.py` made the VoiceMOS cache (soundfile, channel mean, `resample_poly`); whole clips, no trimming. Level check (`level_audit_external.csv` `114ebed36a5065b5`), the crude active level `tds_audits.py` used: RAVDESS -25.55 dBFS (SD 0.28), CREMA-D -26.24 (SD 0.63), the VoiceMOS systems -25.01 to -25.89; no sample at full scale |
| 7. features (sec. 13, 15) | A21's frozen pipeline, not re-selected: WavLM Base+ hidden state 7 and HuBERT Base uniform layer average, the same local snapshots; mean and population SD over frames (1536), z-scored, PCA to 256, z-scored; every statistic from the rows of the training set at hand -- each inner-training set during selection, the outer-training set for the final fit. Extracted once by `tds_external.py feats` with `tds_frozen_feats.pooled`; hashes in `outputs/tds/phase4/feats/*_meta.json` |
| 8. read-outs (sec. 37) | U, U+E, T, INT, NL-U, NL-(U+E), NL-T, NL-INT: A20's classes, run at K = 8 (RAVDESS) and K = 6 (CREMA-D) by rebinding the module's K; `selftest` shows INT equal to T on `lambda_w = K lambda_delta` (difference 0.0) and to a dense constrained solve within 3e-14 at both K. Nonlinear seed 0 |
| 9. grids | U and T: `alpha` in {1, 10, ..., 1e6}. U+E: `lambda` in {10^j, K 10^j : j = 0..6}. INT: that `lambda_w` grid x `lambda_delta` in {1, 10, ..., 1e8, inf}, 140 points, containing T's grid on `lambda_w = K lambda_delta` and U+E's at `inf` -- Phase 2's grids with 5 replaced by K. Nonlinear: A20's (weight decay 1e-5 ... 1e-1, steps 250 ... 2000) |
| 10. selection | every read-out by its own mean inner held-out `R_target`, first maximum in grid order |
| 11. metric (sec. 19-21, 41) | **`R_target` computed inside each outer fold, then averaged over folds** (plan sec. 41's secondary, made primary -- see the next section): in a fold, Spearman with average ranks inside each intended emotion, mean over emotions; an emotion counts in a fold with at least 10 clips and more than five distinct label values. A paired contrast averages over the emotions where both read-outs are defined (sec. 21); an undefined correlation is counted and reported, never replaced by a value. `R_target` on the pooled out-of-fold predictions (sec. 41's primary; an emotion counts with at least 30 clips) is reported beside it as a secondary |
| 12. bootstrap (sec. 39) | paired actor bootstrap, B = 4,000, `RandomState(0)` for each corpus, **stratified by outer fold**: in every replicate each fold's own actors are drawn with replacement and all their clips kept, so each fold keeps its size; one set of resamples per corpus shared by every read-out and both encoders; 95% percentile intervals. The pooled secondary uses the unstratified actor bootstrap of sec. 39 |
| 13. primary (sec. 38) | four contrasts `Delta = R_target(INT) - R_target(U+E)`: RAVDESS x WavLM, RAVDESS x HuBERT, CREMA-D x WavLM, CREMA-D x HuBERT. Per corpus `Delta_c`, the mean of the two encoders, bootstrapped as the mean of the paired replicates |
| 14. replication rule (sec. 40) | **strong replication iff all four `Delta` are above zero AND, in both corpora, the lower end of `Delta_c`'s interval is above zero.** No encoder-specific interval is required |
| 15. branches (sec. 46), applied by the scorer | **C**: strong replication. **D**, transfer is heterogeneous: not C, and at least one corpus with `Delta_c`'s lower end above zero. **F**, possible nonlinear interaction but the primary linear replication failed: neither corpus as in D, and `NL-INT - NL-(U+E)` (encoder mean) with its lower end above zero in at least one corpus. **E**, does not broadly transfer: everything else. A and B were closed by A20 and A21 |
| 16. nonlinear precedence (sec. 45) | as the plan. The nonlinear family is kept as frozen; it was under-fitted on frozen VoiceMOS features (A21) and corroborates only |
| 17. secondary (sec. 37, 41, 43, 44, 33) | reported whichever way they fall, none able to change the branch, all computed inside folds unless named otherwise: T - (U+E), INT - T, (U+E) - U and the nonlinear contrasts; the pooled out-of-fold `R_target`; the common four (neutral, angry, happy, sad: the full model, rows restricted, no refit); emotion x intensity cells (RAVDESS, 15) and emotion x level cells (CREMA-D, 21), a cell counting in a fold with at least 10 clips and more than five distinct labels; per-emotion `Delta_e`; every fold's own contrast |
| 18. reliability (sec. 42) | split-half: each clip's own valid ratings halved at random (floor and ceiling of n/2), the two half hit rates correlated (Pearson) across the clips of an emotion, and of an emotion x intensity / level cell, Spearman-Brown corrected; mean and 2.5-97.5% over 1,000 splits, `RandomState(0)`. Reported, never used to rescale a model score |
| 19. context (sec. 47) | emotion2vec+ large, zero-shot: the posterior of the intended emotion's class on the same audio (`outputs/tds/phase4/e2v/`). RAVDESS calm has no class and is left out of that one number. Not in the rule, the branches, any selection or any contrast |
| 20. order and hashing (sec. 54) | `labels`, then `fit --family linear` and `fit --family nl`, then `hash`, which writes the sha256 of labels, predictions, selection tables, feature metadata and code into `outputs/tds/phase4/HASHES.md`; that file is appended to this log before `score` runs, once. `fit` computes no metric on an outer-test row; the first outer-test number anyone sees is in `outputs/tds/phase5/EXTERNAL_RESULTS.md` |

## One departure from the plan, found on synthetic labels before any real label exists

Plan sec. 41 makes `R_target` on the pooled out-of-fold predictions primary and the
per-fold average secondary. The dry run shows the pooled version is biased under the null in
a way that depends on each read-out's shrinkage, so this entry swaps the two.

The mechanism. Every read-out's prediction for a clip of emotion e in outer fold f carries an
intercept built from the training folds' labels (for U+E, T and INT, the training mean of
emotion e). Over the folds of one data set the training mean falls exactly when the held-out
fold's own mean rises, so when the folds are pooled inside an emotion those intercepts are
anti-correlated with the labels. A read-out whose within-fold spread is small -- one that
took a heavy penalty -- is dominated by its intercepts and pushed below zero; a lightly
penalised one is not. A contrast between two read-outs that chose different penalties
inherits the difference. Inside one fold the intercept is a constant within each emotion and
cannot move a rank, so the per-fold metric is immune. The VoiceMOS gate (A21) was one split,
fitted once, and is unaffected.

The evidence (`outputs/tds/phase4_dryrun/results/null_check_pooled_vs_per_fold.csv`,
`outputs/tds/phase4/dryrun_rescore.log`): on labels drawn independently of the audio, 10 of
the 16 encoder-mean contrasts have a pooled 95% interval that excludes zero -- T - (U+E) is
-0.063 on RAVDESS pooled and -0.002 inside folds -- against 0 of 16 inside folds (mean
absolute contrast 0.024 pooled, 0.004 inside folds). The dry run used a one-point nonlinear
grid to keep it short; the linear read-outs ran on their full grids. The primary contrast pits
INT against U+E, which A21 saw take the largest penalty in its grid on HuBERT, so the pooled
version could have favoured either model for a reason unrelated to the question.

The cost: a RAVDESS fold holds 32 clips per emotion (16 neutral), so each correlation inside
a fold is noisy; the mean over six folds and eight emotions carries it. The bootstrap is
stratified by fold to match.

## Choices this entry makes that the plan leaves open

Accepted by the authors on 14 October 2026, before `labels` runs:

1. The per-fold `R_target` as primary and the fold-stratified bootstrap (previous section).
2. "None of these are correct" (RAVDESS) stays in the denominator and is never a hit.
3. CREMA-D validity is the corpus authors' tabulation, including their 10-s filter, which
   removes 4,686 of the 73,254 voice-only responses; without it every clip would have 6 to 12.
4. The four README clips leave the study.
5. N = 6, already chosen by the authors.
6. The fold rules (deterministic, no seed) and inner folds equal to the outer folds.
7. The boundary between branches D, E and F, which the plan describes in words only.
8. Eligibility of 10 clips per emotion or cell inside a fold, below A21's 30 because a RAVDESS
   fold holds 16 neutral clips.
9. The reliability procedure (Pearson, Spearman-Brown, 1,000 splits).

## What it cannot establish

- Not an untouched test set: this is preregistered actor-disjoint nested cross-validation with
  outcome-blind evaluation (sec. 27).
- RAVDESS has 24 actors, so its intervals rest on 4 actors per fold and 24 in all; its rates
  take eleven values, so ties are many inside an emotion.
- The raters heard the corpora at their recorded levels; the models hear SV56-normalised audio,
  as in VoiceMOS. That removes the overall level cue on purpose and leaves other intensity cues
  (sec. 33).
- emotion2vec+ may have seen these corpora in training; its number is context.
- A positive acted-speech interaction is not surprising by itself (sec. 38).
- Two actor-disjoint corpora of one language; no claim beyond them.

## Execution

```powershell
cd C:\Users\Raihan\Desktop\vmc
python -I src\tds_external.py labels                  # CPU, < 1 min; stops on any failed check
python -I src\tds_external.py fit --family linear     # CPU, about 10 min; outer-test rows unscored
python -I src\tds_external.py fit --family nl         # GPU, about 2 h; resumable per corpus x encoder
python -I src\tds_external.py hash                    # -> outputs\tds\phase4\HASHES.md, appended here
python -I src\tds_external.py score                   # once -> outputs\tds\phase5\EXTERNAL_RESULTS.md
```
