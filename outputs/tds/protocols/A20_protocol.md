
# A20 — Phase 1 additive controls, recorded 14 October 2026 BEFORE the runs

Governing document from here on: `VoiceMOS_FULL_NEXT_STEPS_PLAN.md` (6 Oct 2026). This
entry executes its Phase 1 (sec. 9-11, 61, 62) and fixes what that plan leaves open, before
any of the four new read-outs is scored.

## Scope: one question, no encoder training

> On the trained representations, does the intended emotion contribute only an additive
> score shift, or does it change the mapping from the representation to EMOS?

The published probe study cannot answer it. U has no target at all, and the offset control
(T-offset, A6) added per-emotion constants to U's already-fitted direction, so no existing
read-out fits a shared direction *jointly* with emotion offsets. `src/tds_phase1.py` adds
that model and its interaction counterpart, linear and nonlinear.

| component | decision |
|---|---|
| representations | the frozen 256-d `head` features already dumped for the nine `spl_eval_{A,C,D}_s{0,1,2}` trunks. C and D are the required pair; A is secondary and linear-only, because NL-U and NL-T exist only on C and D. The `pool` features and the HuBERT trunks are not part of this entry |
| U, T, NL-U, NL-T | unchanged. Called from the existing modules, not reimplemented; the script stops unless U and T return the published `alpha` and the predictions on disk |
| **U+E** | `y = a_e + w'h`. The intercepts are unpenalised: features and labels are centred within each emotion on the training rows, one ridge direction is fitted on the centred values, and `a_e` is recovered from the emotion means |
| **INT** | `y = a_e + (w + d_e)'h` with `sum_e d_e = 0` and penalty `lambda_w |w|^2 + lambda_delta sum_e |d_e|^2`, intercepts unpenalised as above |
| INT grid | `lambda_w` in {1, 5, 10, 50, 100, 500, 1e3, 5e3, 1e4, 5e4} x `lambda_delta` in {1, 10, 100, 1e3, 1e4, 1e5, 1e6, inf}: 80 points. It contains T's five grid points exactly (`lambda_w = 5 lambda_delta`) and U+E's whole grid (`lambda_delta = inf`) |
| U+E grid | the same ten `lambda_w` values, so INT can beat U+E only through a finite `lambda_delta`. U+E therefore searches a finer grid than U and T (five values each). That favours the null model, on purpose |
| **NL-(U+E)** | NL-U's network, optimiser, seed, weight-decay grid and step grid, plus a per-emotion output bias that is *solved*: at every full-batch step it is set to the per-emotion mean training residual, its exact least-squares value. No weight decay reaches it, and a short step budget cannot leave it half-fitted |
| **NL-INT** | NL-(U+E) with the five-dimensional one-hot target concatenated to the input, as in NL-T. NL-(U+E) is NL-INT with the target-to-hidden weights at zero |
| selection | training rows only, five folds grouped by training system, first maximum of the fold-mean held-out pooled SRCC: the rule already used for U, T, NL-U and NL-T |
| scoring | the 2,731 released evaluation utterances; paired hierarchical bootstrap, systems then utterances, B = 4000, per seed, reported under the existing convention (mean of the three seed statistics, span of the three seed intervals) |
| metrics | macro system x target-emotion SRCC on the 45 eligible cells, the metric of the published probe study, decides what Sec. V may say. `R_target` (plan sec. 19), all systems and without sys010, is reported beside it and is the one to read for the Phase 2 go/stop, since the Phase 2 gate is defined on it |
| contrasts | `INT - (U+E)` (primary), `T - (U+E)`, `INT - T`, `NL-INT - NL-(U+E)`, and the interaction `[D->INT - D->(U+E)] - [C->INT - C->(U+E)]`; `(U+E) - U` and `NL-(U+E) - NL-U` to read how much of the old gap the additive term closes |
| sensitivity | every linear read-out reselected by held-out `R_target`, the plan's Phase 2 criterion. Declared here as a sensitivity analysis, not as an alternative primary |

`linear` and `nonlinear` never load an evaluation label; only `report` does. The bootstrap
in `report` consumes the random stream exactly as `spl_audit.hier_boot` does, and `report`
stops unless the fifteen contrasts it shares with `audit_contrasts.csv` and
`readout_contrasts.csv` come back unchanged.

## Reading rule: plan sec. 11, unchanged, reported whichever way it falls

- U+E barely changes the target-aware advantage: proceed.
- U+E closes most of the linear gap: rewrite the mechanism claim, and do not call what
  remains a target x acoustics interaction unless `INT - (U+E)` is supported.
- NL-(U+E) closes the old nonlinear gap: rewrite the nonlinear wording.
- Both controlled interactions disappear: stop the cross-corpus mechanism plan.

## What it cannot establish

The read-outs are fitted on rows the trunks were trained on, so this is a matched
comparison on a held-out test set, not nested validation of the representation. The
evaluation labels were inspected in earlier analyses, so it is not a blind test. `head`
fuses the trunk with emotion2vec and UTMOS; removing that confound is Phase 2's job, not
this entry's. One corpus.

## Execution

```powershell
cd C:\Users\Raihan\Desktop\vmc
python src\tds_phase1.py selftest     # solver, nesting, scorer and bootstrap checks
python src\tds_phase1.py linear       # CPU
python src\tds_phase1.py nonlinear    # GPU, 300 selection fits + 12 final fits
python src\tds_phase1.py report       # CPU; writes outputs\tds\phase1\PHASE1_RESULTS.md
```

Nothing under `outputs/spl/` is written, so the SPL record and its verifier are untouched.
