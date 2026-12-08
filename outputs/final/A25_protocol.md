
# A25 — follow-up analyses for the SPL letter, recorded 15 October 2026 BEFORE any held-out row is predicted or scored

Approved by the authors on 15 October 2026, before it was frozen. That approval covers
decision 5, the shared-axis widening, which stands exactly as implemented, with no second
selection. Earlier the same day they had approved choices 1(a), 2(a), 3(a), 5(a) and 6(a) as
recommended, chosen 4(b), and added two implementation clarifications (all under
"Decisions").

The permitted pre-freeze steps ran before this text was frozen: `selftest`, `audit`,
`feats`, `dryrun` and `select --egemaps`. Their outcomes are recorded below. `predict`,
`hash` and `score` refuse to run until this text stands in `outputs/final/A25_protocol.md`.

The authors' standing instruction: A25 is the final bounded validation stage. Its results are
reported whichever way they fall, and nothing is tuned, re-run or added after they are seen.
A failed integrity or reproduction check stops the run and is documented.

## What this entry is

It adopts `VoiceMOS_IEEE_SPL_A25_Corrected_PreFreeze_Plan.md` (15 Oct 2026, user-supplied) as
the working plan for three bounded follow-ups, corrected as listed below; where the two
differ, this entry governs. The plan file is not edited.

- **A25.1:** a recognizer trained on listener perceptions (REC-L), against T and INT.
- **A25.2:** the A21/A22 read-outs on eGeMAPS instead of SSL features, and an eight-cue panel.
- **A25.3:** leave-one-actor-out on RAVDESS and CREMA-D, and A22's fold-wise intervals with
  the original eligibility held fixed, as a sensitivity.

**Everything here is post-hoc.** It is specified before any of its own scores exist, but on
labels that are not fresh: the VoiceMOS evaluation labels were inspected long before, and the
RAVDESS and CREMA-D labels were scored under A22-A24. Nothing here can change an A20-A24
endpoint or interval or the A22 branch C. Nothing here may be presented as preregistered,
blind or an independent replication.

## Chronology, stated exactly

Nothing has been predicted for, or scored on, a held-out row with real labels since the
A23/A24 outcome.

**The review of the plan (15 Oct) read:**

- **Code:**
  - `tds_external.py`: bootstrap, eligibility, label loaders, scoring entry point.
  - `tds_phase1.py`: `grouped`, `boot`, `load_rows`.
  - `tds_phase2.py`: `train_frame`.
  - `tds_a23.py`: row loaders, resamplers, P2.
  - `prepare_data.py`: the category rates.
- **Records:**
  - this log;
  - `PROTOCOL_STATUS.md` and `RESULTS_LEDGER.md`;
  - the tail of `outputs/tds/verify.log`;
  - P2's selection tables (inner log-loss on intended labels);
  - the D - A rows of `outputs/spl/RESULTS.md`;
  - the project report's text, searched for its bootstrap wording;
  - the Jin & Cao abstract.
- **Labels:**
  - column names and first rows of `work/utt_table.csv`, `work/eval_table.csv`,
    `eval_GT_labels.csv`, `vmc2026-track2/sets/train.csv` and A22's label files;
  - system and target counts of the evaluation table;
  - one share: rows whose five category rates sum above one, 0.618 of the 15,477 rows of
    `work/utt_table.csv` and 0.624 of the 2,731 evaluation rows.
- **Computed:**
  - sha256 of four scripts;
  - the 88 eGeMAPSv02 feature names of openSMILE 2.6.0;
  - openSMILE run on synthetic silence and white noise only.

**The pre-freeze steps (15 Oct, after the authors' decisions), with what each read:**

- **`selftest`:** synthetic data only; 25 checks, all passed.
- **`audit`:** code, the hash tables, A21's training rows with their category rates
  (recomputed from `sets/train.csv`), the S5 responses, CREMA-D's response files, and A22's
  labels (counts and rates only). No prediction was read, and nothing was scored. Its outcome
  is under A25.0.
- **`feats`:** audio only.
- **`dryrun`:** synthetic labels only, into `outputs/final_dryrun/a25/`:
  - the acted corpora from A22's and A23's dry-run worlds;
  - VoiceMOS labels drawn at random. `train_frame` reads the real training EMOS with the
    rows, and the dry run replaces them before any use.

  The real evaluation labels were never loaded.
- **`select --egemaps`:** inner selection on training folds only:
  - VoiceMOS: A21's training rows and five system folds; no evaluation label loaded.
  - RAVDESS and CREMA-D: the inner folds inside each outer-training set; no outer-test row
    predicted.

  Its selection tables are the only output of a real-label fit read before freezing.

## A25.0 — the pre-freeze audit

| item | finding |
|---|---|
| A22 resampling unit | `fold_boot` (`src/tds_external.py:747`, called at `:831`): in every replicate, each outer fold's own actors are drawn with replacement and all their clips are kept. Resampling never crosses folds. One draw per replicate serves every read-out and both encoders (one prediction matrix). `RandomState(0)`, B = 4,000 (`:74`). The pooled views use the unstratified `actor_boot` (`:684`) |
| A22 eligibility | **Re-derived inside every replicate** from the resampled labels by `per_group` (`:668`): at least 10 clips and more than five distinct rates. Every fold keeps its actor count, so the clip minimum always holds. A replicate holds a subset of the fold's distinct rates, so an eligible cell can drop out of a replicate and an ineligible one can never enter. The original mask is not held fixed |
| A22 aggregation | `fold_mean` / `fold_paired` (`:779-788`): per fold, the mean over eligible, defined cells (for a contrast, the cells defined for both read-outs), then the mean over folds. No metric groups by actor, so a duplicated actor keeps its identity |
| A21 resampling unit | `boot` (`src/tds_phase1.py:473`): systems with replacement, then utterances with replacement inside each drawn system. Each draw keeps its own cell ids (the A14 multiplicity fix). Eligibility is re-derived per replicate (`grouped`, `:449`). `RandomState(0)` (`src/tds_phase2.py:81`), B = 4,000 |
| folds | A21: `GroupKFold(5)` over the ten training systems (`src/tds_phase2.py:107`). A22: the hashed `folds_ravdess.csv` / `folds_cremad.csv`. Inner folds are the other outer folds: five of four actors on RAVDESS, six of thirteen on CREMA-D (A22 item 5) |
| registered streams | `tds_a23.vm_resamples` and `fold_resamples` consume the random streams exactly as `boot` and `fold_boot` do; A25's self-test re-checked both |
| identity | No source control (A23 correction 5), so "commit" does not apply. Current sha256, equal to the logged values: `tds_external.py` `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299`, `tds_phase1.py` `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391`, `tds_phase2.py` `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b`, `tds_a23.py` `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| record | `outputs/tds/verify.log` (15 Oct 2026 14:08): 85 checks `ok`, none failed, ends `TDS RECORD VERIFIED` |

**Audit outcome: `A22_ACTOR_BLOCKED_ELIGIBILITY_PER_REPLICATE`.** A22's intervals are already
the paired actor-within-fold calculation on the frozen predictions. They differ from the
plan's §6.1 definition only in re-deriving eligibility, and they stand as registered. A21's
VoiceMOS interval already resamples whole systems first; it stands as registered.

**`tds_a25.py audit` (`outputs/final/a25/audit/AUDIT.md`): all 21 checks passed.**

- **Identity:**
  - the four registered scripts have their logged hashes;
  - A22's and both of A23's hash tables stand in this log, and all 242 files they list are
    unchanged.
- **Constants:** B = 4,000 and seed 0; inside a fold, at least 10 clips and more than five
  distinct rates; pooled, at least 30.
- **Code paths:**
  - `fold_boot` draws each fold's own actors and re-derives eligibility in every replicate;
  - `boot` draws systems, then utterances, with a new cell id per draw.
- **VoiceMOS targets:**
  - the category rates recomputed from `sets/train.csv` equal `work/utt_table.csv` on all
    12,746 training rows (largest difference 5.6e-17);
  - 75.0% of those rows have rates summing above one;
  - no category is constant in any A21 training split, so the constant-probability fallback
    of decision 3 is never needed.
- **RAVDESS and CREMA-D targets:**
  - the response counts reproduce A22's `n_valid` and `hits` for every included clip,
    exactly;
  - every response category, including RAVDESS "None of these are correct" (4.4% of
    responses), has weight in every outer- and inner-training set.

**A25.0-b, eligibility drop in A22's fold-stratified bootstrap (labels only).** It was
computed from the registered resampler itself, scoring the labels as their own only column.

| corpus | eligible fold x emotion cells | replicates dropping at least one cell | cells dropped per replicate, mean (max) | share of eligible cell-draws dropped |
|---|---:|---:|---:|---:|
| RAVDESS | 39 | 67.2% | 1.52 (11) | 3.89% |
| CREMA-D | 42 | 0.0% | 0 (0) | 0% |

RAVDESS per emotion: the mean over its eligible folds, with the largest single fold in
brackets.

| emotion | mean share dropped | largest fold |
|---|---:|---:|
| angry | 9.3% | 17.3% |
| calm | 5.1% | 12.7% |
| fearful | 3.8% | 12.0% |
| surprised | 3.8% | 7.4% |
| happy | 3.7% | 6.9% |
| sad | 1.7% | 6.9% |
| disgust | 0.6% | 1.1% |

No ineligible cell ever enters a replicate. The fixed-eligibility version of decision 2 is
computed whatever these shares are.

## Decisions of 15 October 2026

1. **Choices 1(a), 2(a), 3(a), 5(a) and 6(a), as recommended:**
   - **1(a):** the VoiceMOS cue panel uses A21's 12,746 training rows; no evaluation label.
   - **2(a):** `alphaRatioV_sma3nz_amean` replaces mean loudness, and
     `loudness_sma3_pctlrange0-2` is labelled the 20th-80th percentile range.
   - **3(a):** leave-one-actor-out re-applies A22's eligibility rule to the surviving clips.
   - **5(a):** a VoiceMOS tie or loss against REC-L changes the practical claim only. The
     structural claim stands, and correction 6 is disclosed beside it.
   - **6(a):** the training-fold-only grid-edge audit with its one-time widening; both
     selection tables are kept.
2. **Choice 4(b), in the authors' words:** "compute the fixed-eligibility version as a
   supplementary sensitivity analysis regardless of the dropout share. Keep the original A22
   intervals unchanged and primary. Report the eligibility-drop shares and label the
   fixed-eligibility results as post-hoc sensitivity estimates. Preserve A22's handling of
   undefined correlations and never discard whole bootstrap replicates."
3. **REC-L comparability.** REC-L and A23's REC-I share features, solver, regularisation
   grid, selection rule and folds, but not the output model. On VoiceMOS, REC-L has five
   independent binary outputs because the category choices are multi-label; REC-I is a
   multinomial on intended labels. A training split in which a binary target has only one
   class gets a deterministic constant probability (its mean rate). Every such case is
   recorded in `recl_events.csv`; the audit found none.
4. **eGeMAPS selection.** The grid-edge audit and widening use training folds only, and both
   selection tables are recorded. No outer-held-out score and no VoiceMOS evaluation outcome
   is inspected when the grids are decided.
5. **Implementation clarification, made before `select` ran; approved by the authors.** It
   keeps the regularisation search spaces of U+E and INT comparable, and stands exactly as
   implemented, with no second selection.
   - **Shared axis:** the widening extends the shared axis rather than one read-out's grid, as
     A21's own widening did. INT therefore keeps containing T's grid (λ_w = Kα, λ_δ = α) and
     U+E's (λ_δ = ∞).
   - **Trigger:** a side triggers when any read-out sits on it in more than half of its fits.
     That is VoiceMOS's single selection, 4 of 6 RAVDESS folds, or 4 of 7 CREMA-D folds.
   - **Sides:** α low or high (U, T); λ_w low or high (U+E, INT); λ_δ low (INT). λ_δ = ∞ and
     the largest finite λ_δ are not edges.
   - **Extent:** each triggered side gains two decades, once.
   - **Its one consequence for the recorded choices:** in CREMA-D outer fold 2, INT chose
     λ_w = 0.1 (with λ_δ = 1). That point exists only because the λ_w axis was widened
     downward for U+E and INT together; U+E had triggered it, on its lower edge in 4 of 7
     fits. Widening per read-out would have left INT's λ_w at 1 or above, so INT would no
     longer have contained U+E's widened points.

## Corrections to the plan

1. **The audit is answered (above).** Its two-way outcome is replaced by the recorded facts.
   A25.3 does not replace the registered intervals. It reproduces them exactly, as a check,
   and adds the fixed-eligibility version beside them (decision 2).
2. **Every interval uses the registered resamplers and `RandomState(0)`.** VoiceMOS uses
   A21's hierarchical bootstrap; the acted corpora use A22's fold-stratified actor bootstrap,
   and A22's unstratified one for pooled views. That is how A23 and A24 paired every new
   column with the registered read-outs. Not adopted from §6.1: the one-stage VoiceMOS system
   bootstrap and the seed `20261025`.
3. **Undefined values follow A22, not §6.1.** An undefined correlation or partial is counted
   and left out of that replicate's mean (a contrast uses the cells defined for both sides).
   No replicate is dropped: dropping replicates makes the interval conditional on which ones
   were kept.
4. **REC-L shares P2's features, solver, C grid, selection rule and folds.** Only the
   supervision and the output model differ (decision 3). In detail:
   - the A21 features and pipeline;
   - scikit-learn lbfgs `LogisticRegression` with at most 5,000 iterations and its default
     tolerance;
   - C in {1e-4, ..., 100}, first minimum in grid order;
   - A21's five system folds for VoiceMOS, and A22's inner folds for the acted corpora (5 on
     RAVDESS, 6 on CREMA-D).

   Not adopted from §4.2: new `GroupKFold(5)` inner folds, a custom L-BFGS with gradient
   tolerance 1e-8, the λ convention, and "non-convergence is a protocol failure". The
   penalties P2 chose (C = 1e-3, 1e-1, 1e-2) correspond to λ ≈ 0.1, 0.01, 0.02 in the plan's
   convention, so the grid was never the problem; comparability with P2 is.
5. **The response distributions are re-derived.** A22's saved label files hold per-rating
   hits only. The audit checked the re-derived counts against A22's labels.
6. **The VoiceMOS half of A25.1 repeats a comparison already scored on these labels.**
   - The SPL-era configuration A was trained on listener emotion fractions and read at the
     target (`voicemos_spl_final_frozen_plan.md` sec. 2.3).
   - It was scored against D, the target-conditioned regressor, on the same 2,731 evaluation
     utterances. D - A covers zero in all three seeds: pooled SRCC +0.0162 [-0.0129, +0.0383],
     +0.0132 [-0.0147, +0.0399], +0.0092 [-0.0164, +0.0352]; macro-system -0.0190, -0.0336,
     -0.0346, each interval covering zero (`outputs/spl/RESULTS.md`).
   - `paper/spl_main.tex` says the listener-rate estimator "gives a comparable gain".
   - REC-L on frozen features is new, but a tie is the expected result. The letter discloses
     this beside any A25.1 VoiceMOS number.
7. **A24's partials include INT's pair**, so A25.1's do too.
8. **Clips with no voiced frames are counted, not dropped.** On unvoiced input, openSMILE 2.6.0
   returns 0, not NaN, for the voiced-only functionals; checked on synthetic silence and
   noise. The halt on a non-finite value stays, but it cannot catch these clips.
9. **eGeMAPS gets a reading rule** (below); the plan had none.

## Fixed for every analysis

| component | decision |
|---|---|
| data | VoiceMOS: A21's 12,746 training rows, its five system folds, the 2,731 evaluation utterances. RAVDESS and CREMA-D: A22's included clips (1,440 and 7,427), labels, outer and inner folds |
| registered read-outs | the predictions hashed under A21 and A22, and A23's intended-label recognizer (called REC-I here), reused as they are |
| reproduction first | `predict` first refits the registered WavLM linear read-outs with A25's generic code: A21 on VoiceMOS and A22 on RAVDESS. They must reproduce the hashed predictions within 1e-8, or the step stops. `score` then recomputes the registered `R_target` of U, U+E, T and INT, which must equal A21's and A22's records within 1e-12. It also recomputes A22's registered INT - (U+E) and T - (U+E) intervals, which must equal `contrasts.csv` within 1e-12; otherwise it stops |
| eligibility | A21's for VoiceMOS: an emotion counts with at least 30 utterances and more than five distinct labels; a cell with at least 20 and more than five. A22's for the acted corpora: inside a fold at least 10 clips and more than five distinct rates; pooled at least 30 and more than five. Re-derived per replicate, as registered, except in the decision-2 sensitivity |
| uncertainty | paired percentile bootstraps, B = 4,000, `RandomState(0)`, 95% intervals, on the registered resamples (correction 2). Encoder mean: the mean of the two encoders inside each replicate |
| views | VoiceMOS: `R_target` on all systems is primary; without sys010 and the macro system x emotion SRCC beside it. Acted: fold-wise `R_target` is primary; pooled beside it, labelled a diagnostic |
| code | one new file, `src/tds_a25.py` (sha256 at the time of this text: see "Pre-freeze outcome"). `tds_phase1.py`, `tds_phase2.py`, `tds_external.py` and `tds_a23.py` are imported and never edited |
| outputs | `outputs/final/a25/` (`audit/`, `feats/`, `selection/`, `preds/`) and `outputs/final/results/A25_RESULTS.md` with its `a25_*.csv` tables. Nothing is written under `outputs/spl/`, `outputs/tds/` or into A23's files |

## A25.1 — the listener-trained recognizer (REC-L)

| component | decision |
|---|---|
| features | A21's frozen pipeline per encoder: WavLM hidden state 7 and the HuBERT layer average, z-scored, PCA-256, z-scored, every statistic from the training rows at hand. This is P2's code path |
| VoiceMOS targets | the five category rates of each training row (`perceived_Neutral` ... `perceived_Surprise`, joined by `wav_id`). Listeners may pick several categories, so the rates are not normalised. No EMOS value, and no evaluation-row label of any kind, enters fitting or selection |
| VoiceMOS model | five binary logistic regressions with soft targets: each clip is a positive row of weight q and a negative row of weight 1 - q, and zero-weight rows are dropped. One `C` is shared, chosen by the mean over classes and the five folds of the held-out soft binary cross-entropy. A split where a category is constant gets its constant probability (decision 3). Score: the target category's probability |
| RAVDESS targets and model | each clip's distribution over the nine S5 response codes (`Speech_EmoCategory`, rating columns R1-R10; codes 1-8 are the eight emotions, 9 is "None of these are correct"). One multinomial regression with one row per response category, weighted by its share. Score: p(target), and p(neutral) + p(calm) for neutral and calm clips (`tds_a23.rec_score`, A22 correction 1) |
| CREMA-D targets and model | each clip's distribution over the six letters among its valid responses: A22's tabulation (voice-only final responses, letters {A, D, F, H, N, S}, first click within 10 s), at least six valid responses, the four README clips excluded. Model as for RAVDESS. Score: p(target letter) |
| selection | `C` in {1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100}; the mean inner held-out soft cross-entropy (probabilities clipped at machine epsilon); first minimum in grid order. Refit once at that `C`: on all training rows for VoiceMOS, on the outer-training set for the acted corpora |
| sparse categories | a response category with no weight in a training set is left out of that fit and scores probability 0; every case is recorded. None occurs (audit). Convergence warnings are counted and reported, as in P2 |
| order | the held-out REC-L scores are written and hashed before any is scored |
| results | per encoder and encoder mean, on the views above: `R_target` of REC-L beside U+E, T, INT and REC-I. Paired T - REC-L, INT - REC-L, REC-L - (U+E) and REC-L - REC-I. A24's statistic with REC-L in place of REC: rho(y, T \| REC-L) and rho(y, REC-L \| T), and the same pair with INT, with A24's groups, aggregation and handling of undefined values. REC-L - REC-I is descriptive; A23's T - REC stands as published and is not re-scored |

## A25.2 — eGeMAPS read-outs and the cue panel

| component | decision |
|---|---|
| extractor | `opensmile==2.6.0`, `FeatureSet.eGeMAPSv02`, `FeatureLevel.Functionals`: 88 columns, whose names and order are asserted against the pinned list (sha256 `09a99dcc...93a3d5` of the newline-joined names) |
| audio | the waveforms the SSL features used, unchanged. VoiceMOS: `work/wav16k.npy` / `wav16k_eval.npy` with their index files (`tds_frozen_feats.py`). Acted: `work/tds_ext/wav16k_{ravdess,cremad}.npy`. Both are already at the SV56 level of -26 (A21 audio row; A22 item 6). One `process_signal` call per clip at 16 kHz |
| checks | any non-finite value stops the run before any label is read; the clip and feature are recorded, and a new attempt needs a dated correction. Clips with no voiced frames (`VoicedSegmentsPerSec == 0`) are counted and kept |
| pipeline | each of the 88 columns z-scored with the statistics of the training rows at hand. No PCA and no pipeline choice |
| read-outs | U, U+E, T and INT only (no nonlinear family), from the registered classes, with the grids `select` fixed (below). VoiceMOS: A21's penalty selection (own mean held-out `R_target` over A21's five folds, first maximum), refit on all training rows. Acted: A22's linear procedure (inner folds = the other outer folds, own mean inner `R_target`, first maximum), with the standardiser in place of the PCA pipeline. `predict` reruns the selection and stops unless every choice equals the recorded one |
| contrasts | INT - (U+E) is A25.2's primary contrast. T - (U+E), INT - T and (U+E) - U are beside it. Each eGeMAPS read-out's `R_target` is shown beside its SSL counterpart, descriptively; the shared resamples make those differences paired |
| cue panel | eight functionals: F0 mean (`F0semitoneFrom27.5Hz_sma3nz_amean`), F0 variability (`..._stddevNorm`), alpha ratio (`alphaRatioV_sma3nz_amean`, decision 1), loudness 20th-80th percentile range (`loudness_sma3_pctlrange0-2`), spectral flux (`spectralFlux_sma3_amean`), jitter (`jitterLocal_sma3nz_amean`), shimmer (`shimmerLocaldB_sma3nz_amean`) and HNR (`HNRdBACF_sma3nz_amean`). Within each intended emotion: residuals of cue and outcome after subtracting their own (actor, emotion) mean (acted) or (system, emotion) mean (VoiceMOS). Groups with fewer than two clips are left out of the panel only. Then the Spearman (average ranks) of the pooled residuals; NA when fewer than three groups contribute or a residual is constant. Full tables are kept with clip and group counts. No feature or emotion is chosen by its result. Rows: A21's training rows for VoiceMOS (decision 1); all included clips for the acted corpora |
| figure | one two-panel figure: (a) the VoiceMOS panel; (b) A23.1's CREMA-D T read-out swap matrix (`outputs/final/results/r1_swap_matrix.csv`). The RAVDESS and CREMA-D panels go to the archive only |

### Pre-freeze outcome: features and the grids `select` fixed

**Features** (`feats`, audio only; `outputs/final/a25/feats/egemaps_meta.json`, which holds
every file's sha256). 24,355 clips were extracted in about 19 minutes, with no non-finite
value. Clips with no voiced frames are kept and counted:

| set | clips | no voiced frames |
|---|---:|---:|
| VoiceMOS training rows | 12,746 | 1 |
| VoiceMOS evaluation rows | 2,731 | 2 |
| RAVDESS | 1,440 | 0 |
| CREMA-D (cached) | 7,438 | 38, all of them included clips (20 sad, 12 disgust, 5 fearful, 1 happy) |

**How these clips are treated and reported.**

- **Treatment:** they stay in every eGeMAPS read-out and in the cue panel. openSMILE gives
  their voiced-only functionals the value 0, and those values are standardised like any
  other.
- **Reporting:** the A25 outcome entry repeats these counts beside the eGeMAPS results. No
  analysis excluding the clips is run, because none was registered.
- **Scope:** the SSL read-outs and REC-L do not use eGeMAPS, so these clips touch only A25.2.

**Grids** (`select --egemaps`, training folds only; `outputs/final/a25/selection/`, with the
round-1 and round-2 tables of both widened corpora).

| corpus | round-1 edge in more than half of a read-out's fits | widened | final grids | edges left after round 2 |
|---|---|---|---|---|
| VoiceMOS (K = 5) | none; no read-out on any edge | nothing | A21's: α 1 ... 1e6 (7); λ_w {10^j, 5·10^j : j = 0..6} (14); λ_δ 1 ... 1e8 and ∞ (10) | none (one round) |
| RAVDESS (K = 8) | U on α's upper edge in 6 of 6 | α high | α 1 ... 1e8 (9); λ_w {10^j, 8·10^j : j = 0..8} (18); λ_δ 1 ... 1e8 and ∞ (10) | U on the new upper α edge in 1 of 6 |
| CREMA-D (K = 6) | U on α's upper edge in 7 of 7; U+E on λ_w's lower edge in 4 of 7 | α high, λ_w low | α 1 ... 1e8 (9); λ_w {10^j, 6·10^j : j = -2..8} (22); λ_δ 1 ... 1e8 and ∞ (10) | U on the new upper α edge in 2 of 7; T at α = 1 in 1; INT at λ_δ = 1 in 1 |

Chosen in the final round, for the record:

| corpus | U (α) | U+E (λ) | T (α) | INT (λ_w, λ_δ) |
|---|---|---|---|---|
| VoiceMOS | 100 | 50 | 100 | (500, 100), which is T's point |
| RAVDESS | 1e7, and 1e8 in one fold | 8e3 to 1e5 | 1e3 to 1e4 | within one decade of T's diagonal |
| CREMA-D | 1e6 to 1e8 | 0.06 to 600 | 1 to 1e3 | λ_δ 1 to 1e3 |

U at the top of its α grid is the ridge asymptote. As α grows, U's coefficients tend to the
direction X'y, and the within-emotion ranking that `R_target` measures stops changing; A21
saw the same on whitened inputs. The edges left are each in a minority of fits, and the rule
widens once. Nothing beyond these training-fold scores was read.

The shared-axis widening (decision 5) affects one recorded choice: INT in CREMA-D outer fold
2, at λ_w = 0.1 and λ_δ = 1. In round 1 that fit sat on the old λ_w and λ_δ edges (1, 1).

**Code identity:**

- `feats`, the first `audit`, the first dry run (`outputs/final_dryrun/a25_run1/`, B = 50)
  and `select` ran with `src/tds_a25.py` sha256
  `77eda8e68045a9191b4959e41ace115f1093d86f33a2182af890adcd9c7ddb70`.
- The code this text describes is sha256
  `df62117709fcea2f67ee2811758d0bfc38f613867817e62bc7b716fb1997a603`. It adds only three
  things: the dry-run form of `score`'s reproduction check, the hashing of the step logs,
  and one message. Neither `feats` nor `select` changed.
- With it, `selftest` and `audit` passed again, and a second dry run ran
  (`outputs/final_dryrun/a25/`, B = 200, about 8 minutes, exit 0):
  - **selection:** on synthetic labels, it made the same choices as the first dry run;
  - **reproduction:** A22's dry-world WavLM linear predictions on RAVDESS came back within
    2.2e-16;
  - **REC-L:** fitted on all three corpora and both encoders with no convergence warning, no
    fallback and no empty category;
  - **eGeMAPS:** the read-outs were written after their choices were re-derived equal to the
    recorded ones;
  - **`score`:** it recomputed the registered `R_target` (largest difference 9.7e-17) and
    reproduced A22's dry-world INT - (U+E) and T - (U+E) intervals exactly at that world's
    B = 200. It then computed every A25 table with no undefined correlation, partial or
    fixed-eligibility cell. The cue panel has 152 cells and no NA (10 systems, 24 and 91
    actors).
  - **verdicts:** on labels drawn independently of the audio, every reading rule came out
    "tie" or "null", as it should.

## A25.3 — leave-one-actor-out and the fixed-eligibility sensitivity

| component | decision |
|---|---|
| deletions | each of the 24 RAVDESS and 91 CREMA-D actors in turn: that actor's held-out predictions and rates are removed from its own outer fold. No refit, no new penalty, no new fold |
| statistic | the encoder-mean and per-encoder fold-wise INT - (U+E), with A22's aggregation. A22's eligibility rule is re-applied to the clips that remain (decision 1, choice 3a); dropped and undefined cells are counted |
| report | all 115 values per encoder and encoder mean; per corpus the minimum, median, maximum, number of sign reversals, and the counts of dropped and undefined cells. Descriptive, no bootstrap |
| VoiceMOS | nothing new: A23's leave-one-system-out stands (smallest +0.1459, with sys010 left out) |
| fixed eligibility (decision 2) | A22's fold-wise INT - (U+E) and T - (U+E), per encoder and encoder mean, on the same registered bootstrap draws (`fold_resamples`, `RandomState(0)`), with each (fold, emotion) cell's original eligibility held fixed in every replicate. An undefined correlation stays undefined and leaves that replicate's mean; no replicate is discarded. Reported beside the registered intervals, which `score` first reproduces exactly from the same draws. Labelled "post-hoc sensitivity estimates", with the A25.0-b drop shares beside them. The registered A22 intervals stay primary and unchanged, and no rule attaches. It matters for RAVDESS, where cells drop in 67.2% of replicates. It is computed for CREMA-D too, where no cell ever drops, so its intervals there must equal the registered ones |

## Reading rules, fixed now

None of these moves an A20-A24 endpoint, interval or the A22 branch.

| question | rule | consequence |
|---|---|---|
| Does T outrank REC-L? | per corpus, encoder-mean T - REC-L: lower end above zero, T ahead; covering zero, a tie; upper end below zero, REC-L ahead (A23's wording) | VoiceMOS: the letter's practical claim follows the result, and the structural claim is unchanged (decision 1, choice 5a). Acted corpora: reported, no consequence, since REC-L models the same kind of response data that defines the outcome |
| Does T rank beyond listener-trained recognition? | per corpus, encoder-mean rho(y, T \| REC-L) with its interval above zero | yes or no is stated per corpus. rho(y, REC-L \| T) and the INT pair are reported whichever way they fall |
| Do the read-outs transfer to eGeMAPS? | per corpus, INT - (U+E) on eGeMAPS: interval above zero, supported; covering zero, null; below zero, reversed | a null or a reversal limits representation generality; it does not touch the SSL results |
| Does one actor carry the acted effect? | the leave-one-actor-out minimum and sign reversals | descriptive; any reversal of the encoder mean is reported in the letter |
| Does A22's per-replicate eligibility matter? | the fixed-eligibility intervals beside the registered ones | descriptive (decision 2); the registered intervals stay primary |
| Integrity | a failed label check, a failed reproduction, or leakage found in the audit | stop, document, correct the record before anything is scored |

## Order, hashing and who runs what

1. **Done before freezing** (15 Oct): `selftest`, `audit`, `feats`, `dryrun` and
   `select --egemaps`; see "Chronology" and "Pre-freeze outcome".
2. **Freeze:** the header is rewritten as an approval, then `freeze` copies the text into
   this log and `outputs/final/A25_protocol.md`.
3. **`predict`:**
   - first, the reproduction check;
   - then REC-L for three corpora x two encoders, and the eGeMAPS read-outs for three corpora
     with the recorded grids.

   Held-out rows are written but not scored.
4. **`hash`:** writes `outputs/final/a25/HASHES_A25.md`, which is appended to this log. It
   covers every new file, every registered file read, the raw label sources and the code.
5. **`score`, once:** the reproduction checks, then A25.1, A25.2 (with the cue panel) and
   A25.3, written to `outputs/final/results/A25_RESULTS.md`. A second run is refused.
6. **Afterwards:** an A25 outcome in this log, `RESULTS_LEDGER.md` and `PROTOCOL_STATUS.md`,
   and the record, verifier and snapshot extended to A25.

Everything runs on the CPU.

## What it cannot establish

- **Not fresh:** post-hoc on inspected labels. It narrows alternatives; it does not confirm.
- **VoiceMOS REC-L shares the listening trials with EMOS:** it learns from category choices
  made in the same trials as the EMOS ratings (`vmc2026-track2/README`). A tie says those
  choices suffice for ranking, not which mechanism listeners use. Its fine-tuned analogue
  was scored on these labels in September (correction 6).
- **Acted REC-L is not independent of the outcome:** it learns the same kind of response data
  that defines the outcome, from the training actors. A tie or a win is expected there and
  tests nothing structural.
- **eGeMAPS is one hand-crafted set:** SV56 removes the overall level the acted-corpus raters
  heard (A22). The cue panel is descriptive, and centring removes speaker or system means
  only.
- **The deletions and the fixed-eligibility intervals are sensitivity checks:** they do not
  form independent tests.

## Manuscript items this entry carries (not analyses)

- **Limitations the record already holds,** for the letter's list:
  - INT matches T (equal `R_target` in 19 of 26 fold fits; INT - T at or below zero on both
    corpora);
  - within actor, RAVDESS shrinks to +0.0381 [+0.0021, +0.0787];
  - on RAVDESS, T - REC is a tie;
  - rho(y, REC \| T) is above zero on both acted corpora.
- **The practice hook:** the VoiceMOS T - REC +0.2300 [+0.1628, +0.3143] travels with the
  RAVDESS tie and with correction 6.
- **References:**
  - Cao, Verma and Nenkova, "Speaker-sensitive emotion recognition via ranking: Studies on
    acted and spontaneous speech", *Computer Speech & Language* 29(1):186-202, 2015;
  - for Jin & Cao 2019, note that their ranking ground truth is the intended label (this
    log, after A21's outcome). The authors confirmed on 15 Oct that the plan's
    characterisation of their result is accurate.

## Execution

Already run, before freezing:

```powershell
cd C:\Users\Raihan\Desktop\vmc
python -I src\tds_a25.py selftest          # synthetic data only
python -I src\tds_a25.py audit             # A25.0; labels only
python -I src\tds_a25.py feats             # eGeMAPS, audio only
python -I src\tds_a25.py dryrun            # synthetic labels, outputs\final_dryrun\a25
python -I src\tds_a25.py select --egemaps  # training folds only; runs once
```

After approval:

```powershell
python -I src\tds_a25.py freeze            # once the header is rewritten as an approval
python -I src\tds_a25.py predict           # reproduction check, REC-L, eGeMAPS read-outs
python -I src\tds_a25.py hash              # -> outputs\final\a25\HASHES_A25.md, appended to the log
python -I src\tds_a25.py score             # once
```
