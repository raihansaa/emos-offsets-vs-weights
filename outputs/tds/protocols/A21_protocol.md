
# A21 — Phase 2 frozen-feature gate, recorded 14 October 2026 BEFORE it is scored

Phase 1 met the plan's "proceed" rule (A20), so Phase 2 of
`VoiceMOS_FULL_NEXT_STEPS_PLAN.md` (sec. 12-25) runs. This entry freezes what that plan
leaves open. Chronology, stated exactly: `tds_frozen_feats.py`, `tds_phase2.py select` and
`tds_phase2.py fit` were run before this entry was written; none of them loads an
evaluation label, and the last leaves the evaluation rows predicted and unscored.
`tds_phase2.py gate`, the only step that reads an evaluation label, runs after it.

## The question

> Is the target x mapping interaction present on generic speech features that nobody
> fine-tuned for the task, with emotion2vec and UTMOS removed?

## What is frozen

| component | decision |
|---|---|
| encoders | WavLM Base+ and HuBERT Base ls960, the local snapshots in `work/models/` (model sha256 `1a252e49ddf1897f...` and `411e8e7f967ba2a6...`), never fine-tuned. No emotion2vec, UTMOS, SER or quality embedding enters the features. No third encoder |
| audio | the cached 16 kHz waveforms, whole clips: no 6 s crop, no silence trimming. Already SV56-normalised at -26 (A20). One utterance per forward pass, so nothing is padded; input scaling as each checkpoint's own `preprocessor_config.json` states (WavLM none, HuBERT per-utterance standardisation); float32 |
| pooling | mean and population standard deviation over frames, concatenated: 1536 values |
| layer candidates | each of the 13 hidden states, or their uniform average: 14 |
| scaling candidates | the 1536 inputs z-scored before the PCA, or not: 2 |
| PCA | 256 components, then z-scored; every statistic from training rows, refitted inside each training fold during selection |
| pipeline choice | by **U+E alone**, held-out `R_target`, five folds grouped by training system (ten groups: nine synthetic systems and ESD as sys006; training holds no DailyTalk). INT inherits the choice, which tilts the primary comparison against it on purpose (plan sec. 17). Already run, training rows only: **WavLM hidden state 7, z-scored** (0.3589) and **HuBERT uniform layer average, z-scored** (0.3667) |
| read-outs | U, U+E, T, INT, NL-U, NL-(U+E), NL-T, NL-INT exactly as defined in A20, from the same classes; nonlinear seed 0 |
| ridge grids | U and T: `alpha` in {1, 10, ..., 1e6}. U+E: `lambda` in {1, 5, 10, 50, ..., 1e6, 5e6}. INT: that `lambda_w` grid x `lambda_delta` in {1, 10, ..., 1e6, 1e7, 1e8, inf}, which contains T's grid on `lambda_w = 5 lambda_delta` and U+E's at `inf`. Nonlinear grids as in A20 |
| penalty choice | every read-out by its own held-out `R_target` on those folds (plan sec. 18), first maximum in grid order |
| `R_target` | Spearman with average ranks inside each target emotion, mean over the five; an emotion counts with at least 30 utterances and more than five distinct labels |
| secondary metric | macro system x target-emotion SRCC, cells with at least 20 utterances and more than five distinct labels, as published |
| undefined correlations | eligibility from labels only; an undefined value is counted and never replaced. If any occurs, the run is declared not a gate result until the contrast is recomputed on the cells both models can be scored on (plan sec. 21) |
| **gate** | `Delta_bar`, the mean over the two encoders of `R_target(INT) - R_target(U+E)` on all 2,731 evaluation utterances. One hierarchical bootstrap, systems then utterances, B = 4000, `RandomState(0)`, its resamples shared by every read-out and both encoders. **Passes only if the lower end of the paired 95% percentile interval is above zero** |
| beside the gate | `R_target` without sys010, and the macro-cell metric. Reported; neither can rescue or sink the gate |
| context | the emotion2vec+ posterior of the intended emotion, zero-shot (plan sec. 47). Not in the gate, in any selection or in any contrast |

**One change made before freezing, from training-fold scores only.** The ridge grids
started as A20's. On whitened components the scatter is close to *n* times the identity,
so A20's largest penalty barely shrinks anything, and in the first pipeline selection U+E
sat on the upper edge in 39 of 56 candidates. The grids were widened two decades upward and
the selection rerun: the same two pipelines were chosen and no candidate's U+E score moved
by more than 0.0014. The first run is kept as `outputs/tds/phase2/*.phase1grid.*`.

## Reading rule: plan sec. 24-25, no reinterpretation afterwards

- Lower end above zero: the gate passes and Phase 3, the external amendment, may be written.
- Positive point estimate, interval including zero: "frozen generic-feature evidence is
  inconclusive". Not "frozen features lack the interaction". Direct frozen external
  replication stops.

## What it cannot establish

Not a blind test: these evaluation labels were inspected in earlier analyses. Ten of the
fourteen evaluation systems also appear in training and sys010 is 54.9% of the partition,
which is why the sensitivity view is reported beside the gate. One corpus.

## Execution

```powershell
cd C:\Users\Raihan\Desktop\vmc
python src\tds_frozen_feats.py --encoder wavlm    # GPU, 3.6 min; reads audio only
python src\tds_frozen_feats.py --encoder hubert   # GPU, 3.1 min
python src\tds_phase2.py select                   # CPU, 4.3 min; training rows only
python src\tds_phase2.py fit                      # GPU; evaluation rows predicted, unscored
python src\tds_phase2.py gate                     # CPU; scores once
```
