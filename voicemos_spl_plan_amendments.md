# SPL Plan — Stage 0 Findings and Required Amendments

**Written:** 18 September 2026 · **Amends:** `voicemos_spl_final_frozen_plan.md` (left intact)
**Status:** Stage 0 complete. **Three corrections are required before any GPU time is spent.**

Reproduce everything below with:

```powershell
python src\spl_coverage_audit.py        # ~5 s, CPU
python src\spl_fixed_epoch_within.py    # ~2 s, CPU
```

Artifacts: `outputs/spl/eval_coverage.csv`, `eval_systems.csv`, `eval_utts.csv`,
`loso_fixed_epoch_within.csv`.

---

## A1 — The released evaluation set is **not** "genuinely unseen systems"

This is the single most important finding and it invalidates the plan's framing of its own
gate (§1, §5, §7, §8, §38 Contribution 2).

Ten of the fourteen evaluation systems are the **same systems** the model trains on.

| | count | share of eval |
|---|---:|---:|
| official eval utterances held locally | 2731 / 2731 | 100% |
| utterance overlap with training data | **0** | — |
| eval systems | 14 | |
| …already in the labelled training data | **10** | |
| …never trained on (sys001, sys002, sys008, sys010) | 4 | |
| eval utterances from **seen** systems | 1130 | 41.4% |
| eval utterances from **unseen** systems | 1601 | 58.6% |
| …of which **sys010 alone** | 1500 | **93.7% of the unseen subset** |
| unseen systems excluding sys010 | 101 utts, 3 systems | 3.7% |
| eval speakers also seen in training | 22 / 24 | |

So the unseen-system evidence in the released eval set is effectively **one system**
(sys010, n=1500) plus three fragments (sys001 n=36, sys002 n=36, sys008 n=29). sys011 has
**6** eval utterances and must be excluded from every per-system statistic (the project's
own `macro_within` rule requires n > 30).

**Consequences.**

1. Do not write "genuinely unseen synthesis systems" about the released eval set. The
   system IDs ship in the public distribution; a reviewer can check this in one minute.
2. The **LOSO folds remain the only genuine system-held-out evidence** in this project.
   The plan's §7 rhetoric — "Stage 2 determines whether the effect survives on genuinely
   unseen systems… if it fails to generalize, the rest changes meaning" — is backwards on
   that axis. The released eval set is a *label-independent replication on the official
   test set*, which is a real and different kind of strength (independent listening test,
   organizer-defined, comparable to the challenge leaderboard), but it is a **weaker**
   system-generalization test than the folds, not a stronger one.
3. **Pre-register the evaluation subsets now**, before the runs, exactly as §11
   pre-registers synthetic-only:

   | subset | n | systems | note |
   |---|---:|---:|---|
   | all systems (official) | 2731 | 14 | comparable to the leaderboard; 54.9% is sys010 |
   | seen systems | 1130 | 10 | new utterances, mostly seen speakers |
   | unseen systems | 1601 | 4 | **report sys010 separately** — it is 93.7% of this |
   | synthetic only | 2574 | 12 | |

4. **Rewrite the gate (§15) against the pre-registered subsets.** The decision rule cannot
   be stated on a pooled number that is 55% one system. Proposed: Case A requires
   Delta(D−C) > 0 on *all systems pooled* **and** on the *seen-system* subset **and** on
   sys010 taken alone.
5. **The §12 bootstrap must be re-specified.** Resampling 14 systems where one holds 55%
   of the utterances gives an extremely coarse interval — the record already saw this
   (§3.2: system-level CI [0.79, 0.99]). Report the utterance-level Delta bootstrap per
   subset; do **not** attempt a system-level bootstrap on the unseen subset (n=4, three of
   them with 36 utterances or fewer).

---

## A2 — The fixed-final-epoch result is already available, for free

The plan's §17 asks for 36 re-runs to remove held-out-label checkpoint selection. Part of
that answer is already on disk: `train.py` logs every read-out's within-system SRCC at
**every** epoch, and in LOSO mode the validation set is the single held-out system.

Within-system SRCC, 4 folds x 3 seeds, **epoch 12 with no selection anywhere**:

| config | epoch 12 | selected epoch | optimism |
|---|---:|---:|---:|
| C — unconditional regression | 0.3155 ± 0.0107 | 0.3443 ± 0.0032 | +0.029 |
| A — listener rate | 0.6845 ± 0.0054 | 0.6933 ± 0.0027 | +0.009 |
| D — target-conditioned regression | 0.6800 ± 0.0015 | 0.6846 ± 0.0036 | +0.005 |

| gap at fixed epoch 12 | mean ± SD | per seed | selected-epoch value |
|---|---:|---|---:|
| **D − C** | **+0.3645 ± 0.0119** | +0.3700, +0.3508, +0.3727 | +0.3402 |
| **A − C** | **+0.3690 ± 0.0089** | +0.3687, +0.3602, +0.3780 | +0.3489 |
| D − A | −0.0045 ± 0.0054 | +0.0013, −0.0094, −0.0053 | −0.0087 |

**The confirmatory claim already survives fixed-epoch scrutiny on within-system SRCC**, and
the gap is *larger* without selection — selection flatters the baseline, so every published
number so far is conservative. D and A remain indistinguishable, in every seed.

**What the 36 re-runs actually buy** (and it is not the headline):

- fixed-epoch **pooled** SRCC and **20-cell** SRCC — not recoverable, because only
  best-epoch predictions were dumped and only the selected epoch was checkpointed;
- **clean final-epoch trunks** for the Stage 3 probes — the only way to get them.

So: if the probe study stays in the paper, the 36 runs are unavoidable. If it is cut, the
paper can ship on the table above plus the existing pooled/20-cell numbers with the §5.3
disclosure. **Decide the probe study before spending 35 GPU-hours.**

---

## A3 — Naming collision with the existing experiment record

The plan's "Stage 1 / Stage 2" mean different things from the same words in
`FAIR_SUPERVISION_EXPERIMENT.md` and in every script, tag, CSV and log on disk:

| | existing record | SPL plan |
|---|---|---|
| Stage 1 | the lambda sweep (§4) | clean LOSO re-runs (§17) |
| Stage 2 | A/B/C LOSO confirmation (§5) | released eval-set experiment (§8) |

This will produce a wrong number in the paper. **Rename before writing any runner:**
use `EVAL` for the released-eval-set experiment and `LOSO` for the system-held-out folds,
with run tags `spl_eval_{A,C,D}_s{0,1,2}` and `spl_loso_{A,C,D}_{sys}_s{seed}`.

**Also use seeds 0, 1, 2**, not the plan's 1, 2, 3 — every existing run in the project uses
0–2, and mixing conventions across tables is how a matched-seed comparison silently breaks.

---

## A4 — Code that does not exist yet, and the real first blocker

The EVAL experiment cannot start today. In dependency order:

1. **emotion2vec embeddings for the 2731 eval wavs do not exist.** The model takes an
   emotion2vec embedding as an input (`Model(trunk, emb.shape[1], …)`), and
   `work/emotion2vec/emb_ids.txt` covers the 15477 train/dev utterances only —
   **0 / 2731 eval coverage**. One-off GPU job via `src/run_emotion2vec.py` (~15–20 min).
   *This is the true first blocker, ahead of any training.*
2. **16 kHz cache for the eval wavs** — `work/wav16k_eval.npy` plus index, via
   `src/cache_audio.py`.
3. **`train.py` has no "train on all labelled systems" mode.** `--holdout-system` is what
   pulls in the full labelled pool (12746 rows, sys011 included); without it the else-branch
   trains on `split == "train"` only (10021 rows, **sys011 entirely absent**).
   `--train-on train+val` reaches 12746 but sets `va_df` inside `tr_df`, so selection is
   meaningless. Add `--no-holdout` (train on every labelled row) and `--save-final`
   (checkpoint epoch 12 regardless of any selection metric).
4. **No eval-set inference script.** `src/predict.py` is the full submission pipeline
   (emotion2vec + UTMOS + ensemble + rank fusion + zip) and is the wrong tool. Write
   `src/predict_eval_raw.py`: one checkpoint to 2731 rows — C scalar, A's five rates,
   D's five conditioned scores, plus the target-selected read-outs.
5. **D's per-emotion scores are not dumped** — `pred_eMOS_cond` is a single target-selected
   column. Plan §9/§35 want all five. Three-line change in `dump()`, but it means the
   existing 12 D runs cannot supply them retroactively.
6. **Pre-flight discipline.** Extend `src/verify_cond_reg.py` so the new flags are proven to
   leave every existing objective bit-identical, as was done for `cond_reg`. Never launch on
   a red pre-flight.

---

## A5 — The natural/synthetic split matters on the folds, not on the eval set

Confirmed from the organizers' own manifests (`ESD_utts_eval.csv`, `DT_utts_eval.csv`),
not from a hand list: **sys006 = ESD natural speech**, **sys001 = DailyTalk natural speech**.

- On the eval set that is 157 / 2731 utterances = **5.7%**. Synthetic-only pooled SRCC will
  sit within noise of pooled SRCC — §11 will be a one-line null result there.
- On the LOSO folds, sys006 is **one of the four folds** — 25% of the fold structure, and
  the fold where D is weakest at epoch 12 (0.6065 against A's 0.6405).

§11's emphasis is backwards. Keep the pre-specification (it costs nothing), but expect the
natural/synthetic contrast to be a *fold-level* observation.

---

## A6 — The probe study needs one more pre-committed control

§20.2 argues that within a fixed system x target-emotion cell, additive offsets cannot change
SRCC, so U vs T tests whether target emotions need **different scoring directions**. The logic
is right, but a T-vs-U difference could also be a capacity / data-per-head artifact: T's
per-emotion heads each see about 1/5 of the training rows.

Add a third probe, **T-offset** — one shared direction plus a per-emotion intercept:

- T-offset vs U *within cells* must come out identical (a sanity check on the whole analysis);
- **T-full vs T-offset within cells** is the clean isolation of "different directions".

The probes are ridge regressions on frozen features — this costs CPU seconds, and it closes
the one hole a reviewer would find in Table 2.

---

## A7 — Gemini / B02 is a five-minute lookup, not an audit

The results PDF carries no numbers; all official scores are in the organizers' sheet
(doc `1jmgIGHRvuP9XvYQif6ChjdT6vZ0ZgraHv7TP_xQjBiU`, Track 2 tab `gid=2145567701`).
The record already has the baseline's EMOS **SYS** SRCC (B02 = 0.538) but not its **UTT**
SRCC. All teams and the baseline were scored on the same 2731 utterances, so if the sheet
reports the baseline's EMOS UTT SRCC, §6.2's first rule applies and Gemini can go in the
table directly. Budget one lookup and nothing else; §6.3 already forbids the rest.

---

## A8 — Revised run order and budget

Phase 0 is done. Phases are gated; nothing downstream starts until the gate is read.

| phase | work | cost |
|---|---|---|
| **0 — done** | coverage audit, fixed-epoch recovery, subset pre-registration | CPU, done |
| **1 — unblock** | eval emotion2vec + 16 kHz cache; `--no-holdout` / `--save-final`; 5-way D dump; `predict_eval_raw.py`; pre-flight | ~30 min GPU + code |
| **2 — EVAL gate** | A/C/D x seeds 0,1,2, all 10 labelled systems, fixed 12 epochs | 9 runs x ~65 min = **10 h** |
| **3 — read the gate** | subsets, bootstrap, per-system, agreement | CPU, ~1 h |
| **4 — LOSO re-runs** | *only if the probe study is kept* | 36 runs = **35 h** |
| **5 — probes** | U / T / T-offset on frozen trunks | CPU |
| **6 — z-C** | 4 folds x 3 seeds | 12 runs = **12 h** |

Total if everything runs: **57 runs = about 57 h** of exclusive GPU on a laptop that can hold
only one trainer in RAM at a time. Disk: 59 GB free, 57 checkpoints = about 22 GB — feasible,
tight; plan a cleanup pass after the probes have consumed the trunks.

EVAL runs train on 12746 rows against LOSO's roughly 11370, so budget ~65 min/run, not 58.

---

## A9 — Deviation from §36 (project structure)

The plan proposes a fresh `voicemos_spl/` tree. **Do not fork the project.** Every analysis
script imports metric definitions from `src/train.py` and `src/analyse_fair.py` precisely so
the numbers cannot drift (record §6), and `paper/numbers.csv` is the single source of truth.
Keep `src/` and `outputs/`, namespace the new work as `src/spl_*.py` and `outputs/spl/`.

---

## A10 — ICASSP overlap: resolved, 18 September

`paper/main.tex` carries the **same title** as this plan's working title — *Emotion-Similarity
MOS as a Target-Conditioned Prediction Problem* — and its abstract already reports
C 0.609 / D 0.810 / A 0.784, exactly the plan's §3 motivating table.

**The ICASSP 2027 paper was not submitted.** SPL is therefore a clean redirect of the same
study: no dual-submission constraint, no obligation to cite a conference version, and the
confirmatory A/C/D comparison remains the SPL paper's own contribution. §§1–38 stand as
written, subject to A1–A9, and the probe study stays **optional** — a decision to take after
the EVAL gate is read, not before (see A2).

`paper/main.tex`, `paper/numbers.csv` and `paper/NUMBERS.md` stay as the audit trail of the
verified numbers; do not delete them. `paper/README.md`'s claim-discipline section still
applies verbatim to the SPL manuscript.

---

# Phase 1 — built and verified, 18 September

All of it is in place and pre-flight-green. Nothing below has consumed meaningful GPU time.

| file | what it does |
|---|---|
| `src/spl_coverage_audit.py` | Stage 0 audit; the single definition of the seen/unseen and natural/synthetic flags |
| `src/spl_fixed_epoch_within.py` | recovers the fixed-epoch-12 within-system numbers from existing logs (A2) |
| `src/spl_prepare_eval.py` | builds `work/eval_table.csv` (VMC-compatible) and `work/wav16k_eval.npy` |
| `src/predict_eval_raw.py` | one checkpoint to 2731 raw rows — no ensemble, no fusion, no calibration |
| `src/spl_analyse_eval.py` | the gate: pre-registered subsets, per-system, agreement, paired bootstrap, verdict |
| `src/spl_preflight.py` | 7-section CPU pre-flight, in the style of `verify_cond_reg.py` |
| `run_spl_eval.ps1` | the 9 EVAL runs; resumable, pre-flight-gated |

Changes to existing code, all additive and all covered by the pre-flight:

- `src/train.py` — `--no-holdout` (train on every labelled utterance; no metrics, no
  selection, epoch 12 kept) and `--fixed-epoch` (keep the last epoch instead of the best
  `--select-on` epoch, for the Phase-4 LOSO re-runs). Config D now dumps all five
  `pred_eMOS_cond_<emotion>` columns alongside the existing target-selected one.
  Backup of the pre-SPL file: `src/train.py.pre_spl`.
- `src/run_emotion2vec.py`, `src/run_utmos.py` — `--source eval`, writing to
  `work/emotion2vec_eval/` and `work/utmos_eval/`. The frozen train/dev caches are
  unreachable from the eval path, and the pre-flight asserts both still hold 15477 rows.

**Verified, not assumed:**

- pre-flight: 7 sections, all green, `exit=0`;
- `--no-holdout` smoke run (1 epoch, real data): trains on 12746 utterances across 10
  labelled systems, saves the fixed-epoch checkpoint, returns without attempting a
  held-out dump. Artifacts deleted afterwards;
- `cond_reg`'s loss is EMOS-only — the `cat=` figure in its log is monitoring, and never
  enters the loss, so D remains a clean matched baseline;
- the bootstrap was unit-tested on synthetic data with a known ordering;
- both `predict_eval_raw.py` guard paths return actionable messages rather than tracebacks.

**What Phase 1 still needs on the GPU (~25 min, one-off):** the emotion2vec embeddings and
UTMOS scores for the 2731 evaluation utterances. The 16 kHz cache is already built
(`work/wav16k_eval.npy`, 0.48 GB, mean 2.75 s/utterance).

## Handover — run in this order

```powershell
cd C:\Users\Raihan\Desktop\vmc

# Phase 1, remaining -- one-off feature extraction, both resumable
python src\run_emotion2vec.py --source eval    # ~15-20 min
python src\run_utmos.py       --source eval    # ~5-10 min

# Phase 2 -- the 9-run EVAL gate. Pre-flight runs automatically and blocks on red.
.\run_spl_eval.ps1                             # ~9.5 h; stop only after a green [done]
.\run_spl_eval.ps1 -PredictOnly                # score all 9 checkpoints, ~5 min

# Phase 3 -- read the gate
python src\spl_analyse_eval.py                 # ~2 min
```

Seeds loop outermost, so a complete matched A/C/D triple exists after about 3.1 h. To read
seed 0 early: Ctrl-C right after `[done] spl_eval_D_s0`, run `-PredictOnly` and the analysis,
then re-issue the same command — finished runs print `[skip]`.

Resume granularity is one whole run (~62 min) and the completion marker is a 12-row training
log, not the checkpoint — the checkpoint is rewritten every epoch and is never proof that a
run finished.

---

# Phases 2-3 — the EVAL gate, read 19 September

Nine runs (A/C/D x seeds 0,1,2), all 12746 labelled utterances, fixed 12 epochs, no
evaluation labels anywhere in training. Trained 18 Sep 13:40-22:45; scored and analysed
19 Sep. Artefacts: `outputs/spl/eval_{subset,persystem}_srcc.csv`, `eval_bootstrap.csv`,
`eval_preds/`, `probe_results.csv`, `gemini_audit.md`.

## The gate: CASE A, the strongest branch of sec. 15

D - C is +0.3120 on all systems, +0.1653 on seen systems and +0.4497 on sys010 — every
gate subset far above the 0.02 threshold — and A - C is +0.2991 pooled, so sec. 15's
"if A also clearly beats C" clause applies. D - C is positive in **36/36** system x seed
cells (min +0.0135). Per-seed bootstrap P(delta>0) = 1.000 on all-systems and
seen-systems, intervals strictly positive.

| subset | n | C | A | D |
|---|---:|---:|---:|---:|
| all systems | 2731 | 0.3925 +- 0.007 | 0.6916 +- 0.002 | 0.7045 +- 0.002 |
| seen systems | 1130 | 0.6252 +- 0.009 | 0.7690 +- 0.003 | 0.7905 +- 0.003 |
| sys010 only | 1500 | 0.1693 +- 0.007 | 0.6154 +- 0.002 | 0.6190 +- 0.003 |
| unseen ex sys010 | 101 | 0.3242 +- 0.027 | 0.5463 +- 0.006 | 0.4423 +- 0.041 |
| synthetic only | 2574 | 0.3693 +- 0.007 | 0.6804 +- 0.002 | 0.6954 +- 0.002 |
| natural only | 157 | 0.0164 +- 0.038 | 0.5527 +- 0.005 | 0.5174 +- 0.007 |

**The gap is larger on EVAL than on LOSO** (+0.312 against +0.201), and it is C that
moves: A and D lose 0.09-0.11 relative to the folds while C loses 0.217 and reaches 0.016
on natural speech. **Sec. 14's attenuation wording therefore does not apply and must be
rewritten in the opposite direction.**

**D vs A (sec. 10 secondary).** Every interval covers zero — all systems +0.016/+0.013/
+0.009 with P = 0.89/0.86/0.78 — so the two target-aware read-outs are not separable,
replicating the LOSO result. The sign is consistent though: D leads on seen systems
(+0.017 to +0.027), A leads on unseen (-0.000 to -0.011) and on the small
out-of-distribution slices (unseen ex sys010 +0.104, natural only +0.035, both in all
three seeds), where D is also six times more seed-variable. Report both directions.

**Agreement (sec. 13) is a null.** Spearman(target-perception agreement, D-C gap) =
-0.1119 over 12 systems. One candidate mechanism is closed, which puts the whole
mechanism section on Table 2.

## Sec. 6.2 closed — see `outputs/spl/gemini_audit.md`

Official B02 EMOS **UTT** SRCC = **0.347** (SYS 0.538), verified by three anchors already
in the record. Same 2731 utterances, so the first branch of the inclusion rule applies and
B02 enters Table 1 Panel B numerically.

## Stage 3b probes (sec. 21-22 + A6) — done with no training

`src/spl_probe.py` reads the nine EVAL trunks that already exist. Within-cell SRCC over
45 system x target-emotion cells, mean over 3 seeds, `head` features (the 256-d shared-head
representation; renamed from `z` on 19 Sep so it cannot be confused with the z-scored EMOS
*labels* of normalized C):

| trunk | U | T-offset | T | directions (T - T-offset) |
|---|---:|---:|---:|---:|
| C | 0.1816 | 0.1816 | 0.3581 | +0.1765 |
| D | 0.1687 | 0.1687 | 0.4758 | +0.3071 |
| A | 0.2061 | 0.2061 | 0.5098 | +0.3037 |

- **A6's invariant holds exactly**: max |cell SRCC(U) - cell SRCC(T-offset)| = 0.00e+00
  over 18 trunk x feature pairs. T-offset shares U's ridge including alpha; selecting
  alpha independently broke the invariant by 1.4e-02 and was a real bug, caught by this
  control before any result was read.
- **Offsets explain nothing**: +0.008/+0.020/+0.030 pooled, exactly zero within cells.
  Sec. 20.2's question answers in favour of different scoring *directions*.
- **The probes reproduce the trained read-outs** — C head 0.1797 vs C->U 0.1816; D head
  0.4795 vs D->T 0.4758; A head 0.5042 vs A->T 0.5098 — so the probe apparatus is sound.
- **Sec. 20.3**: target-decomposed trunks win only under a target-indexed probe
  (A->T - C->T = +0.152, D->T - C->T = +0.118) and *not* under an unconditional one
  (D->U 0.169 vs C->U 0.182). The training does not make generically better features; it
  makes more target-indexable ones.
- **CORRECTED 19 Sep — do not use a 60/40 decomposition.** An earlier version of this
  section said "about 60% read-out structure, about 40% target-decomposed training",
  reading C->U -> C->T -> D->T. That split is **path-dependent**: traversing the other way,
  C->U -> D->U -> D->T, gives -0.013 for the trunk step and +0.307 for the read-out step.
  The path-independent summary is the **training x read-out interaction**,
  (D->T - D->U) - (C->T - C->U) = +0.131 on the rounded means, and it is reported with an
  interval rather than as a percentage split. See the sec. 3.3 contrast table in
  `outputs/spl/RESULTS.md`, where the interaction clears zero in all three seeds.
- Trunk-only `pool` features beat `head` on the C trunk (T cells 0.425 vs 0.358) and lose
  on the A and D trunks: an unconditional objective teaches the shared head to discard
  target-indexable structure the trunk still carries.

## Consequences for the remaining budget

**Phase 4 (36 LOSO runs, 35 h) is now judged optional.** It would repeat the matrix above
on four folds; the eval version is consistent across 3 seeds and 2 feature sets, A2
already recovered the fixed-epoch within-system table, and the letter has a two-table
budget. Not a refusal to run it — a ranking below z-C if only one spend survives.

**Phase 6 (z-C, 12 runs, 12 h) now tests a stated prediction.** z-C keeps target-aware
training but infers one scalar with no target input, so it cannot implement per-emotion
directions — and directions are the whole within-cell effect. That points to sec. 25
Outcome A. It is not settled in advance: target-aware training could still reshape the
representation the way A and D trunks are reshaped, which is exactly Outcome B.

---

# A11 — Normalized-C execution amendment, 19 September 2026

Recorded **before** the runs, as required by sec. 4.4 of
`voicemos_spl_revised_completion_plan.md`.

> We amend the remaining exploratory normalization analysis to use three matched-seed,
> train-all models evaluated on the released partition. This aligns the control with the
> completed main experiment and does not alter the status of the earlier confirmatory
> comparisons.

This replaces the frozen plan's §24 protocol of 4 folds x 3 seeds = 12 LOSO runs with
**3 train-all runs** matching the completed EVAL experiment exactly. It is an exploratory
control, decided after the EVAL results were known, and it is **not** part of the original
pre-result protocol. Cost falls from about 12 h to about 3.1 h.

Protocol, matched to `spl_eval_C_s*` field for field (read from the checkpoint args, not
retyped): `--objective emos_only --no-holdout --epochs 12`, seeds 0/1/2, lr_trunk 1e-5,
batch 8, accum 3, mixed_frac 0.3, max_s 6.0, freeze_layers 6, lora_r 0, emos_loss mse,
no checkpoint selection, final-epoch checkpoint. The single difference is the training
label:

    z_i = (y_i - mu_e(train)) / sigma_e(train)

with mu and sigma taken over the 12746-row training pool, which under `--no-holdout` *is*
the training set, so the statistics are training-only by construction. Recorded values,
computed 19 Sep from `work/utt_table.csv` under train.py's own filter:

| target emotion | n | mean | sd |
|---|---:|---:|---:|
| Angry | 2458 | 3.0493 | 1.1153 |
| Happy | 2454 | 2.7915 | 1.0798 |
| Neutral | 2931 | 3.6239 | 0.7250 |
| Sad | 2452 | 3.2125 | 0.9915 |
| Surprise | 2451 | 3.1724 | 1.0103 |

No degenerate variance: the smallest sd is 0.7250 and the smallest group is 2451 rows, so
no clipping or fallback rule is triggered. The stats are stored inside every checkpoint
(`args.label_znorm_stats`) so a result can never be separated from the transform that
produced it. Note that Neutral has the smallest spread, so z-scoring *raises* Neutral's
effective weight in the squared-error objective — one of the reasons sec. 4.5 warns that
this is not a pure inference-time offset control.

`eMOS_std` is deliberately left in raw units; it feeds only the pairwise ranking loss,
which `emos_only` does not use.

**Reporting rule.** Primary views are macro system x emotion SRCC over the same 45
eligible cells and macro-by-emotion SRCC. Pooled raw-EMOS SRCC is *not* the primary
interpretation, because emotion-wise normalisation changes the cross-emotion scale.
Either outcome is reported; the three interpretations in sec. 4.5 are pre-committed here.


---

# Phase 3 audit — revised completion plan sec. 3, 19 September 2026

All of sec. 3 is complete. Nothing was retrained: every number comes from the prediction
files already on disk, via `src/spl_audit.py`, and is reproducible by re-running it.
**The tables live in `outputs/spl/RESULTS.md`, which is generated from the CSVs by
`src/spl_record.py` and checked against them by `src/verify_record.py`.** Numbers quoted
below are per seed 0/1/2.

## 3.1 — sys010 was inflating the headline, and the two summaries disagree

sys010 is 54.9% of the evaluation partition and 93.7% of its
unseen-system utterances. Recomputed on the 1231
remaining utterances across 13 systems:

| | pooled C | pooled A | pooled D |
|---|---:|---:|---:|
| all systems | 0.3925 | 0.6916 | 0.7045 |
| no sys010 | 0.5767 | 0.7551 | 0.7704 |

Removing it cuts pooled D − C from +0.309 / +0.320 / +0.307
to +0.193 / +0.204 / +0.185. The effect survives the dominance
check — intervals [+0.115, +0.334] [+0.128, +0.336] [+0.112, +0.322] exclude zero in every
seed — but **the headline +0.31 was substantially a sys010 artefact and must not be quoted
without this check beside it.**

**The utterance-pooled and system-balanced views disagree about D versus A.** Pooled, D
edges A by +0.016 / +0.013 / +0.009. Weighting each evaluable
system equally, the sign reverses: -0.019 / -0.034 / -0.035.
On unseen systems the reversal is large:

| unseen systems, macro-system | observed | 95% intervals |
|---|---|---|
| A − C | +0.324 / +0.437 / +0.377 | [+0.050, +0.546] [+0.174, +0.661] [+0.126, +0.601] |
| D − C | +0.200 / +0.235 / +0.213 | [-0.053, +0.441] [-0.007, +0.452] [-0.042, +0.469] |
| D − A | -0.124 / -0.202 / -0.164 | [-0.311, +0.083] [-0.439, +0.027] [-0.366, +0.032] |

**A's advantage over C is resolved on unseen systems under equal system weighting; D's is
not** — every D − C interval there covers zero, in all three seeds. This is the single most
consequential finding of the audit and it constrains the manuscript's claim directly.

## 3.2 — eligibility, stated rather than assumed

14 evaluation systems, 12 evaluable at n > 30; the two
dropped are sys008 (n=29), sys011 (n=6),
and that rule alone is why the per-system table has 12 rows.
54 system x target-emotion groups, 45 eligible; **all
9 exclusions are for size alone**, none for label variety.
Eligible sizes min 24, median
30, max 300, covering
2704 of 2731 utterances. Eligibility is computed from labels
only and never from predictions, so every method is scored on the same cells, and no cell
correlation was undefined for any method. On the evaluation partition the metric is named
**macro system x emotion SRCC over 45 eligible cells**; "20-cell"
stays reserved for the four-fold LOSO analysis.

## 3.3 — the probe contrasts now carry intervals

| contrast (macro-cell) | observed | 95% intervals |
|---|---|---|
| C→T − C→U | +0.195 / +0.159 / +0.175 | [+0.115, +0.262] [+0.084, +0.228] [+0.106, +0.239] |
| D→T − C→T | +0.107 / +0.144 / +0.102 | [+0.046, +0.169] [+0.072, +0.213] [+0.030, +0.162] |
| D→U − C→U | -0.000 / -0.001 / -0.037 | [-0.096, +0.091] [-0.096, +0.092] [-0.129, +0.057] |
| interaction (D vs C) x (T vs U) | +0.107 / +0.145 / +0.139 | [+0.024, +0.195] [+0.044, +0.242] [+0.045, +0.224] |
| interaction (A vs C) x (T vs U) | +0.095 / +0.149 / +0.138 | [-0.003, +0.193] [+0.033, +0.258] [+0.029, +0.242] |

The read-out effect and the training x read-out interaction both clear zero in all three
seeds for D; the representation effect under an **unconditional** read-out does not
(D→U − C→U covers zero every time). The (A vs C) interaction clears zero in two seeds of
three. **The interaction replaces the path-dependent 60/40 decomposition, which is
withdrawn above and must not be revived.**

## 3.4 — probe fitting verified, and a naming collision removed

Feature standardisation, probe fitting and alpha selection all use training rows only;
T-offset shares U's fitted ridge including alpha; no evaluation label is read before
scoring. The 256-d feature is now called **`head`**, never `z`, so it cannot be confused
with the z-scored EMOS *labels* of normalized C. Probes are fitted on rows the trunk was
trained on, by design (frozen plan sec. 21) — a matched comparison, never presented as an
out-of-sample estimate.

## Consequence for the sec. 5 route choice

The revised plan's rule is to *reduce the experiments by narrowing the claim, not to retain
the broader claim with weaker evidence*. The unseen-system, system-balanced result means a
prominent system-generalization claim **for D specifically** is not currently supported.
Either narrow the claim to what the mixed partition and the probes support, or run the 36
clean fold re-runs. Do not keep the broad claim on the present evidence.

## Regenerating all of this

```powershell
python src\spl_analyse_eval.py     # gate tables
python src\spl_probe.py fit        # probe matrix and per-utterance probe predictions
python src\spl_audit.py            # sec. 3 audits
python src\spl_znorm_report.py     # sec. 4.3, once all three Z runs exist
python src\spl_record.py           # regenerate RESULTS.md and MANIFEST.md
python srcerify_record.py        # cross-check the record against the CSVs
```

---

# A12 — Normalized C is null; sec. 5 route decision, 20 September 2026

## The result that closes the experimental programme

All three matched-seed normalized-C runs finished (12 epochs each, 19 Sep) and were scored
on the same 2731 released evaluation utterances and the same 45 eligible cells as C, A and
D. `src/spl_znorm_report.py` produced `outputs/spl/znorm_srcc.csv` and
`znorm_contrasts.csv`; `src/spl_record.py` regenerated the record and
`src/verify_record.py` reports RECORD VERIFIED.

**Sec. 4.5 outcome 1 obtains: normalized C remains near raw C.** On the primary macro-cell
view Z is 0.1855 +/- 0.009 against C's 0.1797 +/- 0.004. Per seed, Z - C is
+0.011 / -0.002 / +0.009 and every 95% interval covers zero ([-0.031, +0.056],
[-0.042, +0.033], [-0.041, +0.052]); the sign is not even stable across seeds. Meanwhile
D - Z is +0.288 / +0.303 / +0.291 with intervals [+0.177, +0.380], [+0.204, +0.393],
[+0.185, +0.385] and frac > 0 = 1.000 in all three seeds. The macro-emotion view puts Z
slightly *below* C (0.3575 vs 0.3753) and macro-system slightly above (0.2937 vs 0.2761) —
opposite small movements, consistent with no effect.

**Supported interpretation, pre-committed in sec. 4.5 and not chosen after the fact:**
emotion-wise label normalisation alone does not recover the target-aware advantage under
this protocol. The whole conditioning gap survives the transform. This is reported as a
negative control, in Table 2's separated panel, not buried.

Mean-centered C is **not** run. Sec. 4.5 keeps it in reserve only for a defined
normalization ambiguity; there is none — the null is clean and the interval is tight.

## Sec. 5 route decision: the narrow, mechanism-focused route

**Decided 20 Sep 2026. The 36 clean fold re-runs and their probe matrix stay deferred.**

The rule in sec. 5 is to reduce experiments by narrowing the claim, never to keep the
broader claim on weaker evidence. The sec. 3.1 audit settled which way that cuts: under
equal system weighting on unseen systems, A - C is resolved in all three seeds while every
D - C interval covers zero. A prominent system-held-out generalization claim for D is
therefore not supported by what is on disk, and the honest response is to drop the claim
rather than to spend 36 runs trying to rescue it.

Consequences, binding on the manuscript:

1. The main evidence is the released fixed-epoch evaluation and the frozen-trunk probes.
2. The evaluation partition is described as mixed seen/unseen throughout — never as an
   unseen-system test. sys010 is reported beside every headline number.
3. The recovered fixed-epoch within-system fold result appears only as a limited
   consistency check, in one row or one sentence.
4. Selected-checkpoint pooled and 20-cell fold figures are **not** retained as clean
   confirmatory headline results. The ICASSP-era draft's headline numbers
   (0.810 / 0.784 / 0.609 pooled) belong to that superseded analysis and do not move into
   the SPL manuscript.
5. No new experiment is authorised. Sec. 10's stop rule is in force.

## Manuscript number discipline, carried over from `paper/README.md`

The SPL manuscript gets its own single source of truth, `paper/spl_numbers.csv`, generated
by `src/make_spl_numbers.py` from the verified record in `outputs/spl/` — never from the
fold-era `paper/numbers.csv`, which stays untouched as the audit trail of the superseded
draft. If a number is not in `spl_numbers.csv`, it does not go in the paper;
`src/verify_spl_paper.py` enforces this against the LaTeX source.

---

# Completion record — sec. 10 checklist, 20 September 2026

Every item under "Finish now" is done. Nothing under "Defer" was run and nothing under
"Do not add" was added, so the sec. 10 stop rule is satisfied and in force.

| sec. 10 item | evidence |
|---|---|
| pooled C/A/D without sys010 on 1231 utterances | `outputs/spl/audit_subset_srcc.csv`, RESULTS.md |
| equal-weight per-system summary | same file, `macroSys_*` columns |
| 14 systems vs 12 evaluable | RESULTS.md eligibility section; `audit_systems.csv` |
| 45 eligible cells, sizes and exclusions | `audit_cells.csv`; all 9 exclusions size-only |
| training-only standardisation, probe fitting, hyperparameters | sec. 3.4 above; `spl_probe.py` |
| paired interval endpoints, predictive and probe | `audit_contrasts.csv`, 93 rows |
| normalized-C execution amendment recorded first | A11, 19 Sep, before the runs |
| three matched-seed train-all normalized-C models | `outputs/train_spl_eval_Z_s{0,1,2}.csv`, 12 epochs each |
| normalized C on the same metrics and cells | `znorm_srcc.csv`, `znorm_contrasts.csv` |
| either outcome preserved and reported | A12: null reported in Table 2 Panel C, not buried |
| reproducibility snapshot | `outputs/spl/repro/INVENTORY.md` + snapshot zip, sec. 9 |
| two-table manuscript | `paper/spl_main.tex`, 4 pages, 2 tables |

## What was built for the manuscript

- `src/make_spl_numbers.py` — generates `paper/spl_numbers.csv` (376 entries) and both
  tables from `outputs/spl/` alone. Protocol constants are read from their defining files
  (trunk config, runner script, `spl_audit.py` thresholds), not retyped.
- `src/verify_spl_paper.py` — enforces the numbers rule and the sec. 6-7 claim discipline
  against the LaTeX source. 265 numeric tokens checked, 10 claim rules. It caught two of
  my own rounding errors (0.684 for 0.685, +0.004 for +0.005) that had passed a read.
- `src/make_repro_snapshot.py` — sec. 9 package: 131 files archived and hashed, 48 large
  files hashed in place and referenced.
- `paper/spl_main.tex` — new document. `paper/main.tex` is untouched.

## One correction made while writing

The methods section first described the encoder as WavLM Base+ alone. `src/train.py`
line 228 fuses the 1536-d pooled trunk with a frozen 1024-d emotion2vec embedding and a
UTMOS scalar, giving the 2561-d input to the shared head. The manuscript now says so.
This changes nothing about the comparison — all four configurations share that encoder and
differ only in the head and its label — but the earlier wording would have misdescribed the
model to a reviewer.

## Open, and deliberately not resolved here

The draft compiles with the ICASSP kit (`spconf.sty`) because that is what is in the
repository and it gives the four-page two-column budget. Converting to the current SPL
template, the corresponding-author designation, the funding note and the abbreviated author
list on the `ge2026emotion` reference are submission-time tasks, listed in
`paper/README.md`.

## Correction to the completion record, same day

The first version of the record above claimed the checklists were complete. A re-audit
against the **frozen plan sec. 37 Phase 2** list — not just the revised plan's sec. 10 —
found two pre-registered analyses that were computed months ago but had not reached the
manuscript:

- **agreement vs D-C gap Spearman** (frozen plan sec. 13): the null recorded above,
  -0.1119 over the 12 evaluable systems. Now recomputed inside
  `src/make_spl_numbers.py` from `eval_persystem_srcc.csv` and `eval_systems.csv` rather
  than transcribed, reproducing -0.1119 exactly, and reported in sec. 5 of the manuscript
  in the sec. 7 wording: "provides no evidence for the proposed positive association".
- **synthetic-only A/C/D SRCC**: 0.369 / 0.680 / 0.695, now in the same sentence as the
  natural-speech figures.

Dropping a pre-registered analysis because it came out null is selective reporting, which
is exactly what the pre-registration exists to prevent. Both are one clause each and the
manuscript still fits four pages. The lesson for the remaining work: the frozen plan's
sec. 37 checklist is still binding for *reporting*, even though the revised plan replaced
its execution priorities.

---

# A13 — Optional strengthening checks A and B, 20 September 2026

`voicemos_spl_strengthening_and_submission_plan.md` (written 20 Sep, 04:15) supersedes the
revised completion plan's *next actions* while leaving its protocol definitions and the
completed evidence untouched. It asks for a pre-submission audit, offers two bounded
optional checks, and sets the submission conditions.

**Decision: run both checks.** Neither trains an encoder; both use artefacts already on
disk. The full locked protocol — hypotheses, architecture, fitting and selection
procedure, fit accounting, metrics, contrasts, interpretation table and stop rules — is in
**`voicemos_spl_exploratory_amendment.md`**, written and frozen *before* any new evaluation
prediction existed, as sec. 4 and sec. 10 of that plan require.

Summary: **Check A** fits one prespecified nonlinear shared audio-only head (one hidden
layer, GELU, width 32) on the frozen C and D `head` features for three seeds, selecting its
weight decay and step count by the same system-grouped 5-fold CV that chooses the ridge
penalty for U and T. **Check B** adds a within-speaker group feasibility analysis
(system x emotion x speaker, n >= 20 and non-degenerate labels, threshold declared before
inspection) and a speaker-cluster bootstrap sensitivity analysis beside the existing
system-based intervals.

## Required audit items fixed in the manuscript the same day

The audit found the evidence complete but four reporting defects in the draft, all now
corrected:

1. **The "differ only in one switch" framing is withdrawn.** Sec. 1 of the strengthening
   plan is explicit that C and D are the matched EMOS-regression pair while A uses
   different annotations (per-emotion listener fractions) and a different objective (L1).
   The abstract, sec. 2 and the Table 1 caption said or implied all three differed only in
   how the target enters supervision. That was an overstatement and is rewritten.
2. **The undefined-correlation policy is now stated in the paper**, not only implemented in
   `src/spl_audit.py`: a constant prediction inside an eligible cell gives an undefined
   SRCC, which is dropped from that method's macro average and counted, never replaced.
   The observed count is zero across C/A/D and all seeds.
3. **The seed convention is now explicit** — every point estimate is the mean of the three
   per-seed metrics, never a metric computed on seed-averaged predictions — and the
   three-seed interval envelope is stated as a deliberate choice rather than a single-seed
   interval attached to a three-seed mean.
4. **Planned and exploratory analyses are now marked as such** in a short paragraph: the
   C/A/D comparison, its subsets and the probes were specified in advance, the agreement
   hypothesis was pre-registered, normalized C and these two new checks are amendments.

Also: the working title becomes **"Target-Specific Readouts for Emotion-Similarity
Prediction"**, which matches the narrowed claim better than "target-aware estimation"; the
agreement paragraph heading no longer reads as "it is not hard systems"; and the
limitations now state the 22-of-24 speaker overlap, the read-out-bounded scope of the probe
conclusion, and that SRCC is ordering rather than calibrated absolute EMOS.

**Still open and not resolvable in-session:** verifying the related-work claims against the
original papers, and checking the current official SPL author instructions, abstract limit
and supplementary-material rules. Both are on the `paper/README.md` list.

## A13 results — both checks strengthen the paper, 20 September 2026

Reported against the interpretation table frozen in
`voicemos_spl_exploratory_amendment.md` before either was run.

**Check A: outcome 1 of the locked table — "T remains clearly above NL-U".** The shared
nonlinear head has 8,257 parameters against the target-indexed head's 1,285 and buys
nothing. NL-U - U is +0.004 [-0.015, +0.029] on the C trunk and +0.008 [-0.044, +0.050] on
D; both cover zero in all six fits. T - NL-U is +0.172 [+0.082, +0.255] on C and
+0.299 [+0.190, +0.410] on D, with frac > 0 = 1.000 in all six. Final training MSE 0.486
(C) and 0.640 (D), so the "failed to optimise" branch does not apply. Accounting as
declared: 150 selection fits + 6 final fits, 648 s, no encoder training.

The mechanism claim therefore survives the obvious reviewer objection: within the
read-outs tested, the advantage follows from the *structure* of the mapping, not from
read-out capacity. It remains bounded to the read-outs tested and is not a statement about
all possible models.

**Check B1: not sparse — and the advantage grows.** 90 of 113 system x emotion x speaker
groups meet the rule declared before the counts were inspected, retaining 2,692 of 2,731
utterances (98.6%), 13 systems, 16 speakers. Within group: C 0.168, A 0.547, D 0.530, so
D - C = +0.362 and A - C = +0.379, larger than the 45-cell macro figures. Zero undefined
group correlations.

**Check B2: the conclusion does not depend on the resampling unit.** Whole-speaker-block
resampling gives D - C = +0.312 [+0.225, +0.415] on all systems and +0.194 [+0.108, +0.290]
without sys010; A - C likewise excludes zero. Zero invalid resamples, none redrawn. The
system-based bootstrap remains the main analysis and both are reported; neither was
selected for being more favourable.

Together these close the two standing objections — "your probe was only linear" and "it is
speaker composition" — without widening any claim.

## Format compliance — the earlier build would have been rejected

Checking the official SPL author instructions (not assuming them) found two defects in the
draft as it stood:

1. **Font size.** The ICASSP kit renders at 9 pt; SPL requires double column at **10 pt or
   larger**. Converted to the IEEEtran journal class.
2. **Abstract length.** SPL requires **100-175 words**; ours was 196. Now 169, with the
   acronyms removed as the instructions ask.

Also corrected: the four-technical-pages-plus-references-page structure is a **journal
rule** with no exceptions, not the editorial choice the strengthening plan took it for.
Only the two-*table* cap is ours. The current build puts all technical content on pages 1-4
with page 5 carrying references alone, so it complies.

---

# A14 — Post-review revision, 20 September 2026

`voicemos_spl_exact_next_actions.md` (05:30) replaces the remaining-action lists in the
earlier plans. It does not reopen completed experiments. The frozen protocol for
everything below is that document; the honest freeze account, including the fact that no
separate amendment file preceded execution, is in `outputs/spl/revision/amendment.md`.

## Two defects found in numbers already written up

**1. Bootstrap cluster multiplicity (sec. 3.4) — a real bug.** In `hier_boot`, a system
drawn more than once arrived carrying its ORIGINAL system and cell ids, so the metric
merged the repeated draws into one enlarged system before applying eligibility and macro
averaging. A replicate that picked a system twice averaged it once over a double-size
block, and a small system could clear the n > 30 rule only by being duplicated. Each draw
now carries its own ids. Demonstrated on a toy case before fixing, then every macro-cell
and macro-system contrast was rescored from the saved predictions.

Pooled SRCC ignores those ids and came back bit-identical, as predicted. **Every macro
interval widened and not one conclusion changed sign or resolution** — for example
per-system D − C on all systems went from [+0.195, +0.427] to [+0.169, +0.445], and the
D-vs-C interaction from [+0.024, +0.242] to [+0.020, +0.262].

**2. System counts conflated (sec. 3.2).** The equal-weight column averages *evaluable*
systems: 12 of 14 overall, 11 of 13 without sys010, 9 of 10 seen, and **3 of the 4
unseen**. The draft wrote "the four unseen systems" beside a statistic computed over three,
one of which is sys010. Table 1 now prints both counts and the text states them per subset.

Audited and found correct, needing no change: "seen" does mean trained on (the flag agrees
with having training utterances for all 14 systems); all 9 cell exclusions are for size
alone; and across 49 method/seed combinations only the target-only prior is degenerate,
by construction.

## New results

**Target-only prior (sec. 4).** 0.025 pooled over all systems, 0.119 without sys010;
constant within every cell, so its macro-cell entry is *not applicable*, never zero.

**C + target offset (sec. 5).** Per-emotion training residuals leave C's within-cell
ranking identical to machine precision (max |1 - rho| = 2.2e-16) and move pooled SRCC by
+0.006 [-0.009, +0.041] over all systems and +0.019 [-0.002, +0.054] without sys010.
D still leads the corrected baseline by +0.306 [+0.122, +0.415] and +0.175 [+0.105, +0.302].
**Emotion-wise score alignment does not reproduce the pooled advantage.**

**NL-T (sec. 6), and it narrows a claim we had already written.** Macro-cell SRCC:

| trunk | U | NL-U | NL-T | T |
|---|---:|---:|---:|---:|
| C | 0.182 | 0.186 | 0.312 | 0.358 |
| D | 0.169 | 0.177 | 0.463 | 0.476 |

Capacity alone buys nothing (NL-U - U covers zero on both trunks). Giving the same
nonlinear family the target moves it decisively: NL-T - NL-U = +0.126 [+0.058, +0.191] on
C and +0.287 [+0.149, +0.420] on D, every resample positive. But **T - NL-T covers zero on
both trunks** (+0.046 [-0.009, +0.101] and +0.012 [-0.022, +0.048]), which is outcome 1 of
the locked interpretation table: both target-aware mappings are viable and no winner is
resolved.

The earlier wording "the advantage follows from the structure of the mapping, not from how
flexible it is" was therefore **too strong and has been withdrawn**. The supported claim is
about *information*: what the read-out needs is the intended emotion, and two ways of
supplying it are not distinguished here. That is not an equivalence result.

## Manuscript corrections (sec. 7)

Chronology (the draft claimed analyses predated opening the evaluation labels — false, and
replaced with the true account); "share one encoder" (implies shared weights; they are
trained separately); the natural-speech overclaim; the unseen-system paragraph, which no
longer lets one contrast excluding zero imply better generalization; the agreement
paragraph removed from the narrative and preserved in the record, with its hypothesis
direction no longer mis-stated and no longer called "closed"; reference grouping fixed;
the challenge paper verified (arXiv:2609.13792) and cited for the overview with the
website cited separately for the data release; amendment IDs removed from captions;
Section II now states data size, rating scale, listener counts, optimiser, schedule and the
exact emotion2vec/UTMOS checkpoints, and the clipping applied to A.

## Format

Table 1 rebuilt estimator-major with the two controls and direct macro-cell scores;
Table 2 rebuilt as the four-read-out panel. Technical content ends on page 4 with page 5
carrying references alone, and the abstract is 167 words — both SPL requirements.
Snapshot digest `889f662bf29bd75b8bbb21dea1189c2848369bcef367d5248f30c980344b22c5`.

---

# A15 — Post-review overclaim corrections, 20 September 2026

A reviewer pass found that the headline still generalised beyond the experiment. Three
statements were stronger than the evidence and are now withdrawn.

## What was overstated, and what replaced it

| withdrawn | now |
|---|---|
| "Frozen read-outs locate the effect in information, not capacity" | "adding the target to a shared nonlinear read-out improves within-condition ranking, whereas its difference from a target-indexed linear read-out is unresolved" |
| "Capacity alone buys nothing" | "increasing audio-only capacity leaves the score where it was ... unresolved in both" |
| "Two training-only controls show the gap is not emotion-wise score alignment" | "a target-only prior and training-fitted emotion offsets do not reproduce the pooled advantage" |
| "the standard formulation uses the signal alone" | removed; the abstract now describes our own comparator |

The reasoning is the same in each case: **one** nonlinear family was tested and its
improvement over U is *unresolved*, which does not establish that no capacity increase
would help; **two** alignment controls were run, which do not exhaust every emotion-specific
scaling or calibration procedure. A larger parameter count also does not establish that one
architecture contains every function expressible by another. The positive finding is both
stronger and harder to attack: *within the tested read-out family, supplying the intended
emotion produces a substantial improvement that increasing audio-only read-out complexity
does not reproduce.*

Six new linter rules now block the withdrawn phrasings, so the claim cannot drift back.
The linter runs 24 rules.

## Interval description

"Envelope ... deliberately attached to a three-seed mean because it is wider than any
individual interval" was transparent but did not establish a statistical interpretation.
Being wider than each constituent interval does not prove coverage for a different
statistic. Section III now reads: point estimates are means of the three seed-specific
statistics; for each seed we compute a paired hierarchical-bootstrap percentile interval;
brackets report the span from the smallest lower endpoint to the largest upper endpoint
across seeds; that span summarises the seed-specific intervals and is **not** a separately
calibrated 95% interval for the mean. Captions use the same wording. The replicate count,
4,000, is now stated.

## Two code facts the manuscript had wrong

1. **AdamW, not Adam.** `src/train.py:553` uses `torch.optim.AdamW(..., weight_decay=0.01)`
   with a `OneCycleLR` schedule (`pct_start=0.1`), gradient-norm clipping at 5 and mixed
   precision. The draft said "Adam" and gave no schedule while repeatedly calling the
   models "matched by schedule". All of it is now stated.
2. **The listener-rate loss is on unbounded outputs.** `F.l1_loss(cat, batch["cat"])` is
   applied without clipping; clipping to [0,1] happens only at read-out. The draft's "clipped
   at read-out, exactly as during training" was ambiguous and is replaced.

Also corrected: the natural-speech subset is **not** "a single recording condition" — it is
157 utterances from two corpora (DailyTalk `sys001`, 36; ESD `sys006`, 121).

## Scoring audit extended to every contrasted estimator

`src/spl_boot_audit.py` checks all **17** estimators that enter any contrast — C, A, D, Z,
the three probes on each of the three trunks, and NL-U/NL-T on C and D:

- all 45 eligible cells scored by every method, all three seeds;
- cluster multiplicity preserved in 400 of 400 replicates (it would have been 0 before the
  A14 fix);
- zero undefined cell correlations inside replicates, and zero replicates where methods
  disagreed on how many cells they scored.

## Smaller corrections

"Nothing is shared" replaced by same architecture, protocol and frozen auxiliary
extractors with trainable components optimised separately; "more than five distinct
labels" now "distinct human mean-EMOS values"; "no evaluation label is read before
scoring" now "no evaluation label is used to fit or select any read-out"; T-offset is an
"offset-only control" and the unexplained "18 combinations" is gone; the training-MSE
argument for the nonlinear baselines is removed, leaving the documented training-side
selection and the held-out comparison as the evidence; the nonlinear head's width, GELU
activation and selection procedure are restored to Sec. V.

Defensive phrasing removed throughout: the sys010 warning, the challenge-system defence and
the unseen-system paragraph are now declarative. Table captions no longer repeat Sec. III.

## Still open

Tables are set at `\footnotesize` (8 pt in a 10 pt document), not 10 pt. Body text is 10 pt
and the class is IEEEtran journal, i.e. IEEE's own template, whose margins are narrower
than the "at least one inch" the SPL author page mentions for manuscripts. **Confirm
against the template SPS distributes rather than assuming either reading.** Several
conference references still lack page numbers, and `chen2022wavlm` and `zhou2022esd` lack
volume and pages; these were deliberately not guessed. A stable code or data link is not
yet in the PDF.

---

# A16 — Figure 1 added, 20 September 2026

An experimental-design figure was added to address the "too many abbreviations" and
"audit-log style" criticisms. `paper/fig_design.tex`, hand-drawn TikZ, two panels:

- **(a) three training configurations.** C, A and D as separate rows, each audio to its own
  encoder to its head. Encoders are drawn separately and labelled as such, because the
  models do **not** share a trained representation. Solid arrows are inference paths,
  dashed arrows supervision; the shaded output is the one the target selects.
- **(b) the frozen read-out comparison.** One frozen representation feeding U, NL-U, NL-T
  and T, with the target arrow entering only NL-T and T. Absence of an arrow is the
  statement that U and NL-U never see the target.

It is greyscale-safe: meaning is carried by line style and fill, never colour. It lives in
its own file, outside the numbers check, because it contains coordinates rather than
results.

## What the figure cost, and what paid for it

The figure consumes about one column. The suggested budget — shorten the repeated estimator
descriptions and the long table captions — covered roughly half of it. Reaching four
technical pages also required cutting: the Sec. V read-out list (now a reference to the
figure), the Sec. III metrics paragraph, the "Table II reports the result" sentence, the
normalized-C caveat, and Sec. VI, which is now a single paragraph.

**Nothing was cut that a previous critique had asked to add.** Every removal was either
duplicated elsewhere or phrasing rather than substance. Two removals were duplicates worth
naming: the exploratory label on normalized C and on the added controls, both already
stated once in Sec. III's chronology paragraph.

One improvement fell out of the squeeze: Sec. III said the undefined-correlation count is
zero "across C, A and D". `src/spl_boot_audit.py` covers all **17** estimators that enter
any contrast and the bootstrap replicates too, so the text now says so — shorter and more
accurate at once.

## Two implementation notes

`out` cannot be used as a TikZ style name: it collides with the reserved `to[out=..,in=..]`
key and produces `The key '/tikz/out' requires a value`. Renamed to `obox`.

The linter's permitted-context patterns used literal spaces, so a permitted phrase that
wrapped across a source line ("not\na posterior") was reported as a violation. They are
whitespace-tolerant now.

---

# A17 — Second post-review pass, 20 September 2026

## Overclaims corrected again, in the other direction

The previous pass replaced "capacity buys nothing" with positive wording but left two
statements still broader than the experiment:

- **"one-hot plus linear buys nothing."** The algebra is right — for fixed features, a
  shared linear head with a concatenated one-hot target gives `w'h(x) + v_e + b`, an
  emotion-dependent intercept and no target-dependent acoustic weights. But our control
  fits offsets *after* C is trained. A jointly fitted additive head could change the shared
  `w`, and end-to-end additive conditioning could change `h(x)` itself. The Letter now says
  what was tested: *a shared linear head with a concatenated one-hot target provides
  emotion-dependent offsets but no target-dependent acoustic weights; our post-hoc offset
  control does not recover the observed advantage.*
- **The additive-versus-interactive contrast is not a clean decomposition.** C and D have
  separately trained representations while C+offset holds C fixed, so the comparison mixes
  training and read-out differences. Stated explicitly; the cleaner same-trunk evidence is
  NL-T − NL-U.

## "Prespecified" and "exploratory" are not opposites

Table II's panel said "prespecified contrasts", which reads as blind preregistration
against a chronology that openly says the evaluation labels had been inspected. Both are
true at once: the analyses were **specified in dated amendments before execution** and are
**exploratory** because they were developed after earlier results were seen. The panel is
renamed **"exploratory paired contrasts"** and the chronology paragraph keeps the
clarification. This was flagged as the clearest conceptual error in the earlier fix list,
and it was ours, not the reviewer's.

## Title

**"Target-Dependent Acoustic Scoring for Emotion-Similarity MOS Prediction."** It covers
both successful implementations, T and NL-T, rather than making the indexed architecture
sound like the contribution — which the unresolved T − NL-T intervals do not support.

## Tables consolidated

Z moves into Table I as a normalized-label control row, macro-cell only, with the caption
explaining that pooled SRCC is not reported for it because the comparison it supports is
within-condition ranking after normalization — **not** that pooled SRCC is undefined.
Table II drops its Panel C and is transposed to read-out x trunk, which made it fit a
single column at the same type size. Space came from the row descriptions, which repeated
the caption, and from shorter contrast labels — **not** from shrinking type.

## Figure 1 semantic correction

A's dashed supervision arrow pointed near the target-selected output, but its $L_1$ loss
supervises the **whole** listener-fraction vector. It now points at a bracket spanning all
five outputs, with a stem so it cannot be misread; D's still points at the shaded output
alone. The italic labels were about 7 pt and are now `\footnotesize`, matching the tables.

## Provenance audit

`src/spl_provenance.py` answers the question the PDF cannot: contrasts produced by
different scripts at the same seed use **identical** resamples, not merely the same
replicate count. `hier_boot` consumes the RNG only through the system draw and the
within-system row draw, both functions of `sid`, and never touches the prediction columns.
Verified by scoring a column alone and alongside others at the same seed and requiring
bit-identical replicates. Status PASS.

## Not adopted, with reasons

- **A second trunk.** It is six encoder-training runs for a matched C/D replication, not a
  table row, and a U/T probe on another frozen encoder answers a different question. It
  would not resolve the single-corpus, speaker-overlap or system-composition limits. Out of
  scope for this bounded Letter; sec. 12's stop rule stands.
- **A wrong-target control.** After swapping the target you are still scoring against EMOS
  judgements collected for the original intended emotion, so a correlation drop would not
  validate the swapped score as a human-consistent counterfactual.
- **Further type-size reduction.** Table entries are already about 8 pt against SPL's
  ten-point instruction; cutting prose is the correct lever and was used instead.

---

# A18 — Final editing pass, 20 September 2026

## Two copy errors that a final integrated read caught

1. **A duplicated fragment.** The partition paragraph read "...over 13 systems, and we
   report that We report pooled SRCC both with and without sys010." An earlier
   substitution replaced a clause but left its lead-in. Now: "Excluding sys010 leaves 1,231
   utterances from 13 systems. We report pooled SRCC both with and without this system."
2. **A caption citing a deleted panel.** Table II's caption still said "Panel C is a
   separate exploratory control: Z is C trained on emotion-wise z-scored labels" after Z
   had moved to Table I. Gone.

Both are the kind of leftover that makes finished work look unread. They are a direct
consequence of patching prose by substitution: a replacement that does not span the whole
sentence leaves a seam. Replace whole sentences.

## Five overstatements removed, two repeats deleted

| was | now |
|---|---|
| "A and D are therefore two different target-aware supervisions, not two settings of one switch." | deleted -- Sec. II already says A is complementary rather than matched |
| "a lower score than the submitted ensemble is not a failed reproduction of it" | deleted -- the Context paragraph already draws that distinction |
| "Speaker composition does not explain it." | "The advantage persists within speaker-matched conditions." |
| "both are far more flexible than the indexed-linear head" | "both have more trainable parameters than the indexed-linear head" |
| "Increasing audio-only capacity leaves the score where it was" | "The tested nonlinear audio-only read-out does not yield a resolved improvement over U" |

The last three claimed more than their analyses establish. A parameter count is not
flexibility, and an unresolved contrast is not an absence of effect. The nonlinear
paragraph already closed carefully; it now opens as carefully as it closes rather than
overclaiming first and qualifying afterwards.

## One eligibility clarification

"Across every estimator contrasted here ... that count is zero" could be read as covering
the target-only prior, whose within-cell score is constant by construction and whose table
entry is correctly n/a. The sentence now says "across all methods entering a macro-cell
comparison" and names the prior as the excluded case.

## Captions

Both replaced with compact versions. Space was recovered by cutting repeated method
descriptions and the two defensive sentences above -- **not** by shrinking type, which is
already at about 8 pt against SPL's ten-point instruction.

## Ending

The conclusion closed on "the intended emotion is part of the task, and ignoring it costs
accuracy" -- true, but it returns to the obvious after the paper has shown something more
specific. It now ends: *within this setting, the evidence supports target-dependent
acoustic scoring beyond the tested target-prior and additive-offset controls, without
resolving a difference between the indexed linear and target-aware nonlinear read-outs.*

## Known cosmetic residue

Three underfull hboxes (badness 2293-4872) in the nonlinear-results paragraph: a narrow
column with several unbreakable ~1.5 cm math atoms such as $[-0.015, +0.029]$ produces
loose lines. Not an error, and not worth degrading the prose to chase.

## Still not verifiable from here

That the archive actually contains what the Letter promises is checkable and checked
(`outputs/spl/repro/INVENTORY.md`), but whether it will accompany the submission is a
submission-time act. The manuscript says "reproducibility archive accompanying this
Letter" and must not be changed to claim public availability unless that becomes true.

---

# A19 — Second-backbone replication, recorded 20 September 2026 BEFORE the runs

## Scope: one bounded question, six runs

> Does the matched C-D advantage survive changing the pretrained speech encoder?

That is all this addresses. It is **not** cross-corpus evidence, and it does **not**
replicate the frozen-probe analysis. A, Z and the whole probe suite are not rerun.

| component | decision |
|---|---|
| alternative backbone | **HuBERT Base ls960**, chosen in advance, already in `work/models/`. The only alternative tried. |
| configurations | C and D only, seeds 0, 1, 2 -- **six** training runs |
| controls | training data, auxiliary features, objective, pooling/projection and training policy all held at the values in `run_spl_eval.ps1`; the only command-line difference is `--trunk` |
| protocol | fixed final epoch 12, no checkpoint selection |
| evaluation | pooled SRCC, pooled SRCC excluding sys010, macro-cell SRCC on the same 45 eligible cells, with paired C-D intervals under the existing convention |

**No backbone shopping.** Running a second alternative and keeping whichever looks better
would be selection on the evaluation set. HuBERT Base is named here, before the runs, and
its result is reported whichever way it falls.

## Why the substitution is clean, verified rather than assumed

HuBERT Base ls960 and WavLM Base+ have identical geometry: 12 transformer layers, hidden
size 768. So the attentive-statistics pooling still yields 1536, the fused head input stays
2561, and no hyperparameter changes. Confirmed by building the existing `Model` on the
HuBERT trunk and running a forward pass: head input 2561, 13 hidden states, 6 frozen
layers, output shapes unchanged, **no code modification required**. The three places
`train.py` reaches into trunk internals -- `feature_extractor._freeze_parameters()`,
`encoder.layers`, and `output_hidden_states` -- all exist on `HubertModel`.

This is why the replication is being prepared: the earlier judgement was that it stays
optional when it means substantial engineering. It does not. It is a flag.

## What it cannot establish

A single alternative backbone with the same frozen emotion2vec and UTMOS inputs is a
robustness check on one component, not an independent replication of the model family. It
leaves the single-corpus, speaker-overlap and system-composition limits exactly where they
are. If it disagrees with the WavLM result, that narrows the claim; it does not invalidate
the reported analyses, which stand on their own stated scope.

## Execution

```powershell
cd C:\Users\Raihan\Desktop\vmc
.\run_spl_hubert.ps1 -Smoke        # 1 epoch, seed 0, throwaway -- run this first
.\run_spl_hubert.ps1               # 6 runs, ~62 min each, ~6.2 h total
.\run_spl_hubert.ps1 -PredictOnly  # score the checkpoints (~3 min)
python src\spl_hubert_report.py    # pooled, pooled excl-sys010, macro-cell, paired C-D
```

Resumable: a finished run is detected by its completed 12-row training log and skipped. The
checkpoint is rewritten every epoch and is never proof of completion, so stop only just
after a green `[done]`.

**Not launched from here.** Six hours of GPU on the user's laptop is theirs to start.

## Still not adopted

The wrong-target control. After swapping the target you would still be scoring against EMOS
judgements collected for the *original* intended emotion, so a correlation drop would show
dependence on the metadata without validating the swapped score as a human-consistent
counterfactual rating. The same-trunk NL-U vs NL-T comparison already answers the question
it would be standing in for.

## A19 outcome -- 21 Sep 2026

Six runs, 12 fixed epochs each, seeds 0/1/2, scored on the released evaluation set with
`predict_eval_raw.py` and `spl_hubert_report.py`. Reported as the amendment required,
whichever way it fell.

| view | C | D | D - C (mean) | span of the seed intervals | frac > 0 |
|---|---:|---:|---:|---:|---:|
| pooled, all systems | 0.3342 | 0.6957 | +0.3615 | [+0.1708, +0.4807] | 1.000 |
| pooled, excl. sys010 | 0.5390 | 0.7722 | +0.2332 | [+0.1525, +0.3955] | 1.000 |
| macro-cell | 0.1768 | 0.4804 | +0.3036 | [+0.1697, +0.4034] | 1.000 |

**The matched C-D advantage survives the encoder change**, positive in every resample of
every seed on all three views.

What did *not* carry over unchanged: pooled C falls from 0.3925 on WavLM to 0.3342 on
HuBERT, and excluding sys010 from 0.5767 to 0.5390, so the unconditional regressor is the
weaker of the two on this encoder while D is nearly unchanged (0.7045 -> 0.6957 pooled,
0.7704 -> 0.7722 excluding sys010). The gap therefore widens slightly rather than
shrinking; that is a fact about C on HuBERT, not extra support for D. The macro-cell view
is close to identical on the two encoders (C 0.1797 -> 0.1768, D 0.4795 -> 0.4804).

One bug was found and fixed on the way: `predict_eval_raw.py` defaulted `--trunk` to WavLM,
so scoring a HuBERT checkpoint built a WavLM model and `load_state_dict` failed on the
WavLM-only attention parameters. It now takes the trunk recorded in the checkpoint unless
the caller overrides it, which removes the class of error rather than the instance.

Folded into the Letter in six places (abstract, contribution list, chronology, a results
paragraph in Sec. IV, the limitations scope list, the closing summary) and into
`outputs/spl/RESULTS.md`, `outputs/spl/MANIFEST.md` and `paper/spl_numbers.csv`. Space was
recovered by deleting repeated passages, not by shrinking type.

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

## A20 outcome -- 14 Oct 2026

Run as recorded above, once, with nothing changed after the first score. The generated
record is `outputs/tds/phase1/PHASE1_RESULTS.md`; the numbers below are copied from it, and
the four per-seed values from `contrasts.csv` beside it.

Checks that had to pass first, and did: the INT solver against a dense constrained solve
(1.9e-14); INT equal to T on the diagonal and to U+E at `lambda_delta = inf` (both exactly
0); U and T reproducing the published probes on all nine trunks (same `alpha`, largest
prediction difference 8.9e-16); NL-U and NL-T refitted at their recorded settings (2.4e-07
from the saved predictions); the fifteen contrasts shared with `audit_contrasts.csv` and
`readout_contrasts.csv` (2.2e-16, observed value and both interval ends). Undefined
correlations over every read-out, seed, subset and replicate: 0.

*Clarified in place the same day:* the 8.9e-16 was printed by `linear`, whose console output
was not kept, and it measured the CSV parser rather than the fit: it compared values in
memory with the published file read back from text. Compared as written, all 49,158 U and T
values in `outputs/tds/phase1/preds/` are identical, digit for digit, to the published
probe files, and `verify_tds_record.py` recomputes that difference as exactly 0. The other
figures in this paragraph are in `selftest.log`, `nonlinear.log` and `PHASE1_RESULTS.md`.

**The jointly fitted additive term closes none of the gap; the interaction model keeps all
of it.** Macro-cell SRCC, all systems, mean of three seeds, span of the three seed intervals:

| trunk | U | U+E | T | INT | (U+E) - U | INT - (U+E) | INT - T |
|---|---:|---:|---:|---:|---:|---:|---:|
| C | 0.1816 | 0.1936 | 0.3581 | 0.3705 | +0.0120 [-0.0138, +0.0376] | +0.1770 [+0.0917, +0.2534] | +0.0125 [-0.0183, +0.0605] |
| D | 0.1687 | 0.1789 | 0.4758 | 0.4724 | +0.0102 [-0.0401, +0.0663] | +0.2935 [+0.1688, +0.4138] | -0.0034 [-0.0170, +0.0083] |
| A | 0.2061 | 0.1963 | 0.5098 | 0.5109 | -0.0098 [-0.0630, +0.0371] | +0.3146 [+0.1843, +0.4505] | +0.0011 [-0.0138, +0.0195] |

| trunk | NL-U | NL-(U+E) | NL-T | NL-INT | NL-(U+E) - NL-U | NL-INT - NL-(U+E) |
|---|---:|---:|---:|---:|---:|---:|
| C | 0.1861 | 0.1850 | 0.3118 | 0.3308 | -0.0011 [-0.0308, +0.0303] | +0.1458 [+0.0709, +0.2202] |
| D | 0.1766 | 0.1860 | 0.4633 | 0.4628 | +0.0094 [-0.0545, +0.0664] | +0.2768 [+0.1567, +0.3976] |

- `(U+E) - U` and `NL-(U+E) - NL-U` cover zero in every seed on every trunk. As a share of
  the old `T - U` or `NL-T - NL-U` gap the additive term is between -10% and +7% across
  trunks and both metrics.
- `INT - (U+E)` excludes zero in all three seeds on all three trunks, and the smallest
  bootstrap positive fraction over every trunk, seed, metric and subset is 0.999 (linear)
  and 0.998 (nonlinear).
- `INT - T` is unresolved on D and A and resolved in one seed of three on C: partial pooling
  buys nothing reliable over fully separate maps on these features.
- On `R_target`, all systems, `INT - (U+E)` is +0.2248 [+0.0510, +0.3060] on C, +0.3520
  [+0.1148, +0.4394] on D and +0.3964 [+0.1467, +0.4779] on A; without sys010 it is +0.0878
  [+0.0374, +0.1692], +0.1864 [+0.0972, +0.3517] and +0.2411 [+0.1118, +0.4301]. The
  nonlinear contrast is +0.1939 [+0.0367, +0.2807] on C and +0.3329 [+0.1125, +0.4105] on D.
- Reselecting every linear read-out by held-out `R_target` changes nothing of substance:
  `INT - (U+E)` on the macro-cell metric is +0.1838, +0.3008 and +0.3112 on C, D and A, all
  three seed intervals excluding zero each time.

**The additive-controlled training x read-out interaction is slightly weaker than the
published one.** `[D->INT - D->(U+E)] - [C->INT - C->(U+E)]` on the macro-cell metric is
+0.1165 [-0.0110, +0.2483]: positive in all three seeds (+0.1160, +0.0879, +0.1455), but
seed 1's interval reaches zero, so it excludes zero in two seeds of three where the
published `(T vs U)` version (+0.1305 [+0.0201, +0.2620]) does in all three. The reason is
visible in the table: on C, seed 1, INT beats T by +0.0370, which raises C's own contrast.
With T in place of INT the controlled interaction is +0.1323 [+0.0302, +0.2510], three of
three; on `R_target` the INT version is +0.1272 [+0.0326, +0.1974], three of three; the
nonlinear version is +0.1311 [+0.0230, +0.2461], three of three. Any sentence that says
the interaction "excludes zero in all three seeds" must name which of these it means.

Selection notes, declared rather than tuned away: on the C trunk INT chose
`lambda_delta = 1`, the lower edge of its grid, in two seeds (T chose its own lower edge,
`alpha = 1`, in one). The edge limits how far the slopes may separate, so it works against
INT, not for it; the grid was not extended. NL-(U+E) chose the largest weight decay in four
of six fits.

## Reading under plan sec. 11

"U+E barely changes the target-aware advantage: proceed." Both controlled interactions
survive, linear and nonlinear, on every trunk, on both metrics, with and without sys010.
The earlier wording in Sec. IV of the Letter, that the offset controls are "not a clean
decomposition of additive versus interactive inference", can now be replaced by one that
is: on a fixed representation, a shared mapping with freely fitted emotion offsets does not
recover the advantage and a mapping whose acoustic weights depend on the target does.
Still bounded as before: read-outs fitted on rows the trunks trained on, one corpus, and a
representation that fuses emotion2vec and UTMOS -- which Phase 2 removes.

## Two plan items closed on the way

**Count audit (plan sec. 48), by utterance ID, not arithmetic.** `sets/train.csv` holds
91,121 ratings of 12,746 distinct utterances by 262 listeners; `sets/dev.scp` 2,731;
`sets/eval.csv` 2,731; no ID occurs in two sets; 18,208 in all. The evaluation set is 157
natural utterances (121 ESD, all filed as sys006; 36 DailyTalk, all sys001) and 2,574
synthetic. The training set's natural speech is ESD only (1,259 utterances, sys006): there
is no DailyTalk in training, so the pseudo-system grouping of plan sec. 16 is already what
the system IDs give -- nine synthetic systems and one ESD group.

**Official T08 row (plan sec. 49), from the organisers' sheet fetched 14 Oct 2026.** EMOS,
utterance level: MSE 0.694, LCC 0.710, SRCC 0.715, KTAU 0.531, ranked 5th, 4th, 4th and
4th of the nine entries including the baseline. System level: MSE 0.179, LCC 0.963, SRCC
0.969, KTAU 0.890, ranked 5th, 3rd, 1st and 1st. The best utterance-level EMOS SRCC is
T02's 0.758, then T14 0.745 and T05 0.737.

**SV56 (first Phase 2 item).** The challenge kit normalises with
`sv56demo -q -sf <native rate> -lev -26` on 16-bit mono input (`sv56scripts/sub_normRMSE.sh`),
before any resampling. Measured on the cached audio, every system in train, dev and eval,
synthetic and natural alike, sits at the same level (overall RMS -27.3 to -26.1 dBFS,
within-system SD 0.1 to 0.8 dB), so the distributed synthetic audio is already normalised
to that setting and the locally rebuilt natural speech matches it.

*Corrected in place the same day:* this sentence first read "-26.2 to -27.3". The -26.2
was a hand rounding of -26.15; `outputs/tds/audits/level_audit.csv`, which
`src/tds_audits.py levels` now writes, gives -26.146, so -26.1. Nothing else changed.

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

## A21 outcome -- 14 Oct 2026

Scored once, after the entry above was written (log entry 01:28, gate 01:30 local time),
with nothing changed afterwards. Generated record: `outputs/tds/phase2/PHASE2_RESULTS.md`;
every number below is copied from it.

**The gate passes.** `Delta_bar = +0.3483 [+0.0949, +0.4454]`, positive in every one of the
4,000 resamples.

`INT - (U+E)`, paired 95% interval:

| view | WavLM | HuBERT | encoder mean |
|---|---:|---:|---:|
| `R_target`, all systems -- the gate | +0.3414 [+0.0646, +0.4441] | +0.3551 [+0.1123, +0.4491] | **+0.3483 [+0.0949, +0.4454]** |
| `R_target`, without sys010 | +0.1347 [+0.0291, +0.2663] | +0.1570 [+0.0923, +0.2719] | +0.1459 [+0.0707, +0.2590] |
| macro system x emotion SRCC | +0.2946 [+0.1859, +0.3751] | +0.3129 [+0.2135, +0.3907] | +0.3037 [+0.2091, +0.3751] |

`R_target` on the 2,731 evaluation utterances:

| encoder | U | U+E | T | INT | NL-U | NL-(U+E) | NL-T | NL-INT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WavLM, hidden state 7 | 0.3411 | 0.3048 | 0.6434 | 0.6462 | 0.3635 | 0.2998 | 0.4188 | 0.3603 |
| HuBERT, layer average | 0.3142 | 0.2915 | 0.6452 | 0.6467 | 0.3306 | 0.2921 | 0.4068 | 0.3447 |

What else the record shows, good and bad:

- The additive term does not help: `(U+E) - U` is -0.0295 [-0.0483, +0.0044] on the
  encoder mean.
- `INT - T` is +0.0021 [-0.0051, +0.0052]: partial pooling is not distinguished from
  fully separate maps, as in Phase 1.
- Nonlinear, plan sec. 45: `NL-INT - NL-(U+E)` is +0.0566 [+0.0186, +0.0731], positive on
  both encoders, so this is the "linear positive, nonlinear positive" row. **Read it for
  its sign only.** On these features the nonlinear family is far weaker than the linear
  one (NL-T 0.4188 and 0.4068 against T 0.6434 and 0.6452), every nonlinear read-out chose
  the largest weight decay in its grid, and NL-INT falls *below* NL-T by -0.0603
  [-0.0885, -0.0119]. The family was frozen as Phase 1 left it and is under-fitted here;
  it corroborates, it does not carry weight.
- Context only (plan sec. 47): the zero-shot emotion2vec+ posterior of the intended emotion
  reaches `R_target` 0.4177, 0.4844 without sys010, and macro-cell 0.2057.
- Grid edges, stated and not tuned: U on WavLM chose `alpha = 1`; U+E on HuBERT chose the
  largest `lambda`; T and INT on HuBERT chose the smallest `alpha` and `lambda_delta`. On
  whitened components these are the two asymptotes, no shrinkage and complete shrinkage,
  so the edge is the limit of the family rather than a truncated search.
- A side effect worth knowing before anyone quotes it: `R_target` ignores the scale of the
  acoustic term inside an emotion, so selecting by it let HuBERT's U+E take a penalty so
  large that its *pooled* SRCC is 0.0909. Pooled SRCC of these read-outs is not a
  comparator and is not used for anything.
- Undefined correlations over every read-out, subset and replicate: 0.
- For completeness: before scoring, the gate code was run once on **permuted** evaluation
  labels (B = 200, written outside `phase2/` and deleted) to confirm it executed end to
  end. That computes nothing about the real result.

## Reading under plan sec. 24

The lower end is above zero: the gate passes, on both encoders separately as well as on
their mean, and it holds without sys010 and on the secondary metric. Phase 3, the external
amendment, may now be written. Nothing in Phase 3 has been started: it needs RAVDESS and
CREMA-D on disk, the rating-count inspection of plan sec. 32 and 36 before any hit rate is
computed, and `sv56demo -lev -26` applied to both corpora at their native rates.

## Plan sec. 3 item closed -- Jin & Cao 2019 read in full, 14 Oct 2026

Z. Jin and H. Cao, "Development of Emotion Rankers Based on Intended and Perceived Emotion
Labels", Interspeech 2019, pp. 3277-3281, doi 10.21437/Interspeech.2019-1831. Read from
the ISCA archive PDF, not from the abstract.

- **Metric names, exactly as the paper writes them:** "Precision at k" (Fig. 1);
  "R-precision" with R the number of target-emotion utterances, and "P@K", the precision at
  the K at which all target emotions have been retrieved (Table 2); "multi-class emotion
  classification accuracy" (Tables 3 and 4). Cross-validation is "leave-one-subject-out
  (LOSO)". The ground truth for every ranking metric is the **intended** label.
- Setup: CREMA-D, 7,442 clips, 91 actors, six emotions; perceived labels from the audio
  evaluations only; INTERSPEECH 2009 challenge features; SVMrank, pairs formed within a
  speaker; one ranker per target emotion.
- **One correction to the distinction drafted in plan sec. 3.** The plan says they use
  listener agreement only to build graded training pairs, whereas we use the listener
  target-recognition rate itself as the prediction target. Their Rule 3 ranks "based on the
  continuous score r_x", defined as the percentage of raters who gave label x. So training
  an emotion-specific ranker on the listener rate is in their paper (it is the weakest of
  their three rules). What their paper does not contain, and what the distinction should
  rest on: (i) evaluation *within a fixed intended emotion* against the listener rate --
  they evaluate retrieval of the intended category among all of a speaker's utterances;
  (ii) any comparison of a shared mapping with emotion offsets against emotion-specific
  mappings -- all three of their systems are per-emotion rankers.

# Record of Phases 1 and 2 -- 14 October 2026

A20 and A21 above are the protocols and their outcomes. This entry says where the rest of
the record is and how it is checked, so that nothing about the two phases rests on a
console that has since scrolled away.

## What was added, and why

| file | what it holds |
|---|---|
| `outputs/tds/RECORD.md` | the entry point: where things stand, the headline numbers read back out of the CSVs, every item of the plan's sec. 61 checklist with its status and the file that is its evidence, what is open and whose move it is. Generated by `src/tds_record.py` |
| `outputs/tds/MANIFEST.md` | environment; the plan, this log and the frozen protocols with their hashes; the code; every input the analyses read, down to the cached audio and the encoder weights; every output; and the order in which protocols, predictions and scores were written |
| `outputs/tds/protocols/` | the text of A20 and A21 as appended here, kept with the time each was written (00:38 and 01:17), which is before the scores each governs (00:57 and 01:30) |
| `src/tds_audits.py`, `outputs/tds/audits/` | the count audit, the speech-level check and the official T08 row were first run as one-off commands. They are now a script with saved outputs, and the organisers' sheet they read is kept beside them. Rerun from the script they returned the same figures, except the rounding corrected in place above |
| `src/tds_gate_dryrun.py` | the permuted-label dry run that A21's outcome mentions, as a file that can be read and rerun |
| `outputs/tds/phase1/selftest.log` | the solver, nesting, scorer and bootstrap checks, kept |
| `outputs/tds/references/` | the Jin & Cao 2019 paper as read. Third-party; not archived, not redistributed |
| `src/verify_tds_record.py` | the check described below |
| `src/make_tds_snapshot.py`, `outputs/tds/repro/` | an archive of all of it with a hashed inventory, the same device as the SPL snapshot. Its digest is in `INVENTORY.md` beside it and nowhere else |

The plan itself was not edited. Its checklist is reported in `RECORD.md`, parsed from the
plan, so the document that governed the runs is still the document on disk.

## What the verifier establishes

`python src/verify_tds_record.py` re-derives the numbers with code that shares nothing with
the phase scripts: pandas group-bys, `scipy.stats.spearmanr`, and the published
`spl_audit.macro_cell` and `spl_audit.hier_boot` in place of the vectorised scorer and
bootstrap the phases use. It checks that

- all 192 observed Phase 1 values and all 16 observed Phase 2 `R_target` values reproduce;
- the gate reproduces end to end, point estimate and both ends of the interval, from the
  saved predictions, and the verdict on record is the one the rule gives;
- every hash in the records and the manifest is still the hash on disk;
- both protocols stand in this log word for word and predate the scores they govern;
- no fitting step loads an evaluation label (`linear`, `nonlinear`, `select` and `fit` do
  not; `report`, `selftest` and `gate` do);
- every four-decimal number in the two outcome sections above is a number the code wrote,
  and the count, T08 and level figures are those in the audit files;
- nothing under `outputs/spl/` was written after the plan, and the SPL modules the new code
  imports still carry the hashes in the SPL manifest.

It must end `TDS RECORD VERIFIED`. `python src/verify_record.py` and
`python src/verify_spl_paper.py` still pass unchanged.

## What is not in the record, said plainly

- The console output of `tds_phase1.py linear` and `report` was not captured. Everything
  they print is in the CSVs and in `PHASE1_RESULTS.md`; one figure that existed only on the
  console is clarified in place in A20's outcome.
- File times corroborate the order of events; they do not prove it. There is no commit
  history here to do that.
- The gate was frozen and scored by the assistant without a separate sign-off from an
  author. `RECORD.md` lists that first among the open items.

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

## A22 correction 1 -- 14 Oct 2026, before any label was kept

The first `labels` run stopped, as item 2 requires. Hits coded as "response = intended
emotion" disagreed with the authors' coding (S5 `Speech_RawAccuracy`) on 823 of 14,400
ratings and with S1 `PropCorr` on 266 of 1,440 clips (91 of 96 neutral, 175 of 192 calm).
Every disagreement is a calm answer to a neutral clip (240) or a neutral answer to a calm
clip (583). The paper, Analysis of validity task: "responses of neutral or calm were accepted
as correct for both neutral and calm expressions".

Item 2's RAVDESS hit becomes the authors' rule: the response equals the intended emotion or,
for a neutral or calm clip, is neutral or calm. Both checks stay as frozen and now pass. The
other six emotions, "None of these" and CREMA-D are unchanged. (Record:
`outputs/tds/phase3/audit/ravdess_coding.log`, written by `src/tds_ravdess_coding.py`.)

The stopped run had already written the strict per-rating hits (`ratings_ravdess.npy` and its
row list) before its checks; nothing read them, the rerun overwrites them, and `labels` now
writes nothing until every check passes. It also refuses to run until this correction stands
in `outputs/tds/protocols/A22_correction_1.md`.

## A22 hashes of the external predictions, written 2026-10-14 19:31 before `score`

| file | sha256 |
|---|---|
| `outputs/tds/phase3/labels/labels_cremad.csv` | `7e04efa781f44bdf24d44ba09a9efeefec5288dd3032359f17b60805229cfdfe` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/tds/phase3/labels/labels_summary.json` | `692b1ae2c8ba75de8e417c532b565e3f26863ee0848799cd4b2e63e4b0bf9dc0` |
| `outputs/tds/phase3/labels/ratings_cremad.csv` | `62da97aa12ebbfbcc94b9523787665f5df5a607fc06af819bb0733aa1b56df21` |
| `outputs/tds/phase3/labels/ratings_ravdess.npy` | `dd67769ee0862acfd62aba9fbf22edf3781263a3ef23108cb070e2bb28864c2c` |
| `outputs/tds/phase3/labels/ratings_ravdess_rows.csv` | `a23cf6f38449c0a98584689a1dea9ce08d1a290057a639840820c5a74e8e7e3c` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |
| `outputs/tds/phase4/preds/cremad_hubert_nl.csv` | `95d052cddce2ad3e7452ccdcf64f66acdbaef870c8e3323ae03c7211bb7ff689` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/tds/phase4/preds/cremad_wavlm_nl.csv` | `60be34cce719801d7254f3f403fb28091e14feab34679f64de7e75864c917024` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/tds/phase4/preds/ravdess_hubert_nl.csv` | `deea17107211f1952284fcb88d25608648994550ca61939660031f940a845b59` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/preds/ravdess_wavlm_nl.csv` | `6e4da5f0ef1c8ef5032a98db0d8c203dd0f9f63682288ac1a5e2378fc13a2b3a` |
| `outputs/tds/phase4/selection/cremad_hubert_linear_chosen.csv` | `2e9f8c259d77d56c5a1a90721da87b1f9aec978dce1bab9897a8299b8495b76d` |
| `outputs/tds/phase4/selection/cremad_hubert_linear_inner.csv` | `78e7ef170cab5d742dbf373ef1308b2f94389e4231d431a35bad80a6ee30f0da` |
| `outputs/tds/phase4/selection/cremad_hubert_nl_chosen.csv` | `5cf5b632b037c7fa95bbc0886f2a252ce3ab8daf32468605176851637dff1d2f` |
| `outputs/tds/phase4/selection/cremad_hubert_nl_inner.csv` | `04615f1854d718712f981e03d9a041fa3ab41ed3d0b69c2308b8e3a6b3ef5e0d` |
| `outputs/tds/phase4/selection/cremad_wavlm_linear_chosen.csv` | `6d1fe85add48beed7534321d0103a11fc8cb9c4c079c96a3e96be34257696b1c` |
| `outputs/tds/phase4/selection/cremad_wavlm_linear_inner.csv` | `cbc34d9caf7a52968679303ea6684fcd53545918cd9d934b1ab10d6e22a9acf9` |
| `outputs/tds/phase4/selection/cremad_wavlm_nl_chosen.csv` | `32742fa0e5db9ce6239f82a5c46ebf1ed12b0bf5252655df2cea0ecd412b662b` |
| `outputs/tds/phase4/selection/cremad_wavlm_nl_inner.csv` | `2b3331ce6bff391a7e0f1550a68b19d99464aa9ac27a162fe2abb558d8c63506` |
| `outputs/tds/phase4/selection/ravdess_hubert_linear_chosen.csv` | `b6fffc0d5204c2a6d65297d52e4af7d1942593bba3bb8eba1407894bab20e2de` |
| `outputs/tds/phase4/selection/ravdess_hubert_linear_inner.csv` | `f3220a11751a985eff4cc103dd36e1be490fae3f207b624d043ba20f475fe750` |
| `outputs/tds/phase4/selection/ravdess_hubert_nl_chosen.csv` | `96e23ce45734722ad7462db7a219b494640cd88ed74579d88453c49f17d558da` |
| `outputs/tds/phase4/selection/ravdess_hubert_nl_inner.csv` | `a2fbcdc92fa14bac43a5fce5341d8866b1de063dba03bc1c32a4865afd0194ec` |
| `outputs/tds/phase4/selection/ravdess_wavlm_linear_chosen.csv` | `75b14e97f15f45440b3dc479c60df5d67b0235ad3b268b3cff6e54ee632ad235` |
| `outputs/tds/phase4/selection/ravdess_wavlm_linear_inner.csv` | `4502dbacc743b84227f8000cdeb4c1ddfc95f2b98b11ba1ab279cbbde3522c28` |
| `outputs/tds/phase4/selection/ravdess_wavlm_nl_chosen.csv` | `c09613c013b62c6d5c0c0c78f69cf9bd9a0cc715c6150008e4b818c5857bfd08` |
| `outputs/tds/phase4/selection/ravdess_wavlm_nl_inner.csv` | `f32d265ee55f6d96ccb5c6a422f36d962980f29ee58971869fcaf9bf525dfc45` |
| `outputs/tds/phase4/feats/hubert_meta.json` | `d397b01b399a6f787a065ee27a06227839cf149e569b716e32a11615e162d278` |
| `outputs/tds/phase4/feats/wavlm_meta.json` | `b63cd774c266e130c7b885f4b241d85b28a00ff18524d6e07aa617144d9418f7` |
| `outputs/tds/phase4/e2v/probs_cremad.csv` | `feda7b437505b57696e6a0394e7102d42c6622ec7a6fcc65c6b9d1d9b51cd5af` |
| `outputs/tds/phase4/e2v/probs_ravdess.csv` | `9deecf6509360336bbf8ff9702686570a7500ef4f3611efbbfe72e32db8dc550` |
| `outputs/tds/phase3/folds_cremad.csv` | `8b6e1403fc3f2f71d7ad46a3b82f0b4d282d6c90efb329559ee36647e89e730b` |
| `outputs/tds/phase3/folds_ravdess.csv` | `24c0ea468db1b7824dbc4eab7d851baa018c7cb14a676cbf9c1ee1a6cbae49aa` |
| `outputs/tds/phase3/audit/sv56_manifest.json` | `c0033d6a65276bf38d4ee646e7038037288718a75981733293bf7c3378325a83` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/tds_phase3.py` | `c46533aaab98f390d29a5de94870748a5c9c18f65dd806d0fac18775ff0ae3c6` |
| `src/tds_ext_sv56.py` | `ea931a2c4fc4fcfadde6f8196f7be8125d6ea8254299ee1abd0f1c939ef5f929` |
| `src/cache_audio.py` | `59696265d8f264747af67d2fc724a65a4a6f6b9ce12eb24be418a44e044627cc` |
| `src/tds_frozen_feats.py` | `c6d7d2586aa2f6e1dec9583de5c526db9396b8f2041698744be50dad88413ee8` |
| `src/tds_ravdess_coding.py` | `5add019c82a453223d52e806086f0a60d1be339c116c0629a0a9083a429bebe6` |

## A22 outcome -- 14 Oct 2026

Scored once, at B = 4,000, after `HASHES.md` was appended above (hashes 19:31; `score` 19:32
to 19:36 local time, its console output in `outputs/tds/phase5/score.log`); the scorer refuses
a second run. Generated record: `outputs/tds/phase5/EXTERNAL_RESULTS.md`; every number below
is copied from it or from `outputs/tds/RECORD.md`.

**Branch C: strong replication under A22's rule.** All four `INT - (U+E)` point estimates are
above zero and both corpus encoder means have their 95% interval above zero. No undefined
correlation in any read-out, view or replicate.

`INT - (U+E)`, `R_target` inside each outer fold and averaged over folds, paired actor
bootstrap stratified by fold:

| corpus | WavLM | HuBERT | encoder mean |
|---|---:|---:|---:|
| RAVDESS | +0.1220 [+0.0373, +0.1720] | +0.1014 [+0.0189, +0.1578] | **+0.1117 [+0.0423, +0.1511]** |
| CREMA-D | +0.1664 [+0.1439, +0.1894] | +0.1664 [+0.1446, +0.1874] | **+0.1664 [+0.1459, +0.1871]** |

`R_target`, the same metric:

| corpus, encoder | U | U+E | T | INT | NL-U | NL-(U+E) | NL-T | NL-INT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RAVDESS, WavLM | 0.2023 | 0.2931 | 0.4121 | 0.4150 | 0.1816 | 0.2510 | 0.1739 | 0.2601 |
| RAVDESS, HuBERT | 0.2105 | 0.2994 | 0.4202 | 0.4009 | 0.2023 | 0.2811 | 0.2016 | 0.2846 |
| CREMA-D, WavLM | 0.1580 | 0.3405 | 0.5092 | 0.5069 | 0.2291 | 0.3544 | 0.3547 | 0.3744 |
| CREMA-D, HuBERT | 0.1825 | 0.3419 | 0.5087 | 0.5083 | 0.2220 | 0.3441 | 0.3497 | 0.3612 |

What else the record shows, good and bad:

- **The plan's first-named metric reverses RAVDESS.** On the pooled out-of-fold predictions
  (plan sec. 41's primary, A22's secondary) `INT - (U+E)` is -0.2026 [-0.2842, -0.0982] on
  RAVDESS and +0.1597 [+0.1394, +0.1804] on CREMA-D (encoder means); under that metric the
  rule would have given branch D. A22 swapped the two before any label existed, from the dry
  run on synthetic labels, and the pattern here is the one its mechanism names: fold
  intercepts built from training labels weigh most on a read-out with little spread inside a
  fold. On RAVDESS, four actors to a fold, T took the largest `alpha` in its grid in 5 of its
  12 fold fits (CREMA-D 0 of 14) and its pooled `R_target` falls to 0.0135 and -0.0168
  against 0.4121 and 0.4202 inside folds, while CREMA-D, thirteen actors to a fold, agrees
  under both metrics. But the reversal is far larger than the dry run's pooled value for the
  same contrast (-0.0304), and nothing beyond that mechanism has been tested. Any write-up
  reports both, and says that the swap was made on synthetic labels before the real ones
  were computed.
- **INT is not distinguished from T.** `INT - T` is -0.0082 [-0.0195, +0.0037] on RAVDESS and
  -0.0014 [-0.0027, -0.0001] on CREMA-D, and the two have the same `R_target` exactly in 19
  of 26 outer-fold fits. `T - (U+E)` carries the effect: +0.1199 [+0.0548, +0.1560] and
  +0.1678 [+0.1476, +0.1882]. What replicates is a target-specific acoustic mapping against a
  shared one with free target offsets, as on VoiceMOS; partial pooling adds nothing.
- Unlike VoiceMOS, the additive term helps on both corpora: `(U+E) - U` is +0.0899
  [+0.0614, +0.1521] and +0.1709 [+0.1422, +0.1959].
- Secondary views of `INT - (U+E)`, reported whichever way they fall: common four emotions
  +0.0623 [-0.0131, +0.1374] (RAVDESS) and +0.1724 [+0.1461, +0.1976] (CREMA-D); emotion x
  intensity / level cells +0.1451 [+0.0169, +0.2373] and +0.1226 [+0.0894, +0.1705]. Scored as
  the corpus authors score them, RAVDESS neutral meets the eligibility rule in 0 of 6 folds
  and calm in 3 of 6, so RAVDESS's common four are three and its `R_target` averages over six
  or seven emotions per fold.
- Nonlinear, plan sec. 45: `NL-INT - NL-(U+E)` is +0.0063 [-0.0186, +0.0309] on RAVDESS --
  "linear positive, nonlinear null: primary linear result stands" -- and +0.0186 [+0.0106,
  +0.0278] on CREMA-D, "supported across both families". The family is under-fitted again
  (RAVDESS NL-T 0.1739 and 0.2016 against T 0.4121 and 0.4202) and corroborates only.
- Context only (plan sec. 47): the zero-shot emotion2vec+ posterior of the intended emotion
  reaches `R_target` 0.2900 on RAVDESS (seven emotions; calm has no class) and 0.2851 on
  CREMA-D.
- Reliability (plan sec. 42), never used to rescale: split-half Spearman-Brown per emotion
  runs from 0.227 (neutral) to 0.826 (happy) on RAVDESS and from 0.442 (neutral) to 0.787
  (angry) on CREMA-D.
- Changed in `src/tds_external.py` after the predictions and before `hash`: the hash list
  was widened to the folds, the SV56 manifest and the upstream scripts; `score` gained its
  guard (once, at B = 4,000, only on files whose hashes stand in this log); the heading of
  `HASHES.md` became a subsection. None of it touches fitting or scoring, and the file that
  scored is the one hashed above.
- The nonlinear fit was run by the authors on their GPU (18:02 to 19:27); `hash` and `score`
  were run by the assistant after they reported it finished.

## Reading under plan sec. 40, 45 and 46

Branch C, whose conclusion the plan words as "target-dependent acoustic mapping beyond
additive target offsets replicates across VoiceMOS EMOS and two acted-speech
target-recognition datasets". Two qualifications from this record travel with it: on RAVDESS
the replication holds under A22's per-fold metric and reverses under the pooled one the plan
first named; and the mapping that replicates is T's, which INT matches without improving on.
Plan sec. 38: a positive acted-speech interaction is not surprising by itself.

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

# A24 — does T rank beyond recognisability? Recorded 15 October 2026 BEFORE A23's round 1 is scored

Approved by the authors on 15 October 2026, as drafted, before it was frozen and before any
score involving REC existed. `src/tds_a23.py score-a24` refuses to run until this text is
copied to `outputs/final/A24_protocol.md`.

## Why

A23's P2 sets the intended-category recognizer (REC) against the rating read-outs head to
head. It does not ask what a reviewer will ask first: whether a target-specific read-out
carries any within-target ranking information beyond the recognizer's p(target | clip). This
entry registers one statistic for that question before any score involving REC exists.

Like A23, it is post-hoc: T, INT and the labels were scored under A21 and A22. Chronology,
stated exactly: A23 was frozen on 15 Oct 2026; its `predict --part rec`, `--part swap` and
`--part small` and P4's `nl` have all run and written their predictions; no A23 statistic has
been computed on a real label, and nothing involving REC has been scored. Read so far: the
penalties REC chose (from intended labels alone) and P4's selection tables (inner scores on
training folds only). The A24 step was added to `src/tds_a23.py` before A23's round-1 hashes
were taken; it passed the self-test (two new checks: its resampler reproduces A22's
fold-stratified bootstrap, and its partial correlation equals the correlation of rank
residuals) and a dry run on synthetic labels.

## What is fixed

| component | decision |
|---|---|
| statistic | inside each scoring group, the partial Spearman correlation of the human score y with T's prediction, controlling for REC's score: rho(y, T \| REC) = (r_yT - r_yR r_TR) / sqrt((1 - r_yR^2)(1 - r_TR^2)), every r the Pearson correlation of average ranks. Beside it rho(y, REC \| T), and the same pair with INT in place of T |
| pairing | T (or INT) and REC from the same encoder; REC is A23's score, p(target \| clip), with p(neutral) + p(calm) for RAVDESS neutral and calm clips |
| groups | VoiceMOS: each target emotion over the 2,731 evaluation utterances, A21's eligibility (at least 30 utterances, more than five distinct labels); all systems, and without sys010 beside it. RAVDESS and CREMA-D: each emotion inside each outer fold, A22's eligibility (at least 10 clips, more than five distinct rates) |
| aggregation | VoiceMOS: the mean over eligible emotions. External: the mean over eligible emotions inside a fold, then over folds |
| predictions | T and INT as registered under A21 and A22, REC as written by A23's round 1; nothing is refitted |
| uncertainty | the registered resamples: VoiceMOS A21's hierarchical bootstrap (systems, then utterances), external A22's actor bootstrap stratified by fold; B = 4000, `RandomState(0)`, 95% percentile intervals. Encoder mean: the mean of the two encoders' values inside each replicate |
| undefined | a group whose partial is undefined (a zero denominator or an undefined correlation) is counted and left out, never replaced |
| code and order | `src/tds_a23.py score-a24`, once, after A23's round-1 hashes stand in the log and A23's `score` has run; it refuses a second run and any file changed since those hashes |

## Reading rule, fixed now

- **T ranks beyond recognisability** on a corpus if and only if the encoder-mean
  rho(y, T | REC) has its 95% interval above zero (VoiceMOS: all systems; external:
  fold-wise).
- If it does not on VoiceMOS, the letter says that target-specific slopes are not shown to
  add within-target ranking information beyond recognition confidence, beside A23's
  recognizer rule.
- rho(y, REC | T) is reported whichever way it falls; if both partials are above zero, the
  two carry complementary information. INT's pair is reported beside T's.
- Nothing here changes an A20-A23 endpoint, rule or the A22 branch.

## What it cannot establish

- A partial rank correlation removes REC's monotone linear association with the ranks; it
  does not exclude every way in which recognition could account for T.
- REC is one recognizer, multinomial logistic regression on the A21 features. A stronger
  recognizer could explain more.
- Post-hoc on data whose labels were inspected or scored before: it can show plausibility,
  not confirm. A confirmatory claim needs fresh data.

## Execution

```powershell
cd C:\Users\Raihan\Desktop\vmc
python -I src\tds_a23.py hash        # A23 round 1 -> outputs\final\HASHES_A23_R1.md, appended to the log
python -I src\tds_a23.py score       # A23 round 1, once
python -I src\tds_a23.py score-a24   # this entry, once -> outputs\final\results\A24_RESULTS.md
```

## A23 hashes, round 1, written 2026-10-15 12:08 before `score`

| file | sha256 |
|---|---|
| `outputs/final/preds/rec_cremad_hubert.csv` | `86e03f5e1205126fb415211a25e5a5e162eb2b97166d8504293d5aeefa1bad3c` |
| `outputs/final/preds/rec_cremad_hubert_selection.csv` | `dcb02167398bc7f6e95d4856192687df4cc5e88eb7161c19b91cbab07c3e53c9` |
| `outputs/final/preds/rec_cremad_wavlm.csv` | `5428d9d0fab7bf997a17fdbea221d02ffca0e8ede2da2b958f09088260bd02b9` |
| `outputs/final/preds/rec_cremad_wavlm_selection.csv` | `fa5dfacc73c7bafd5ff8156a239554f66d02755034106408957bdf85d0b0a214` |
| `outputs/final/preds/rec_ravdess_hubert.csv` | `821286318718e97ecf218fb1a136961b21e1b000d27dcce00fc6ccd0e2904771` |
| `outputs/final/preds/rec_ravdess_hubert_selection.csv` | `a53e6632d8fb2854f7fcd4286f725fe3c9a3f4680b24e21ace87466c2630653a` |
| `outputs/final/preds/rec_ravdess_wavlm.csv` | `b6995d3148ded284d96ad011460b12042a7ab50860d027f733f816f2ee4b9a31` |
| `outputs/final/preds/rec_ravdess_wavlm_selection.csv` | `056686971a399c4296d9e5a289600ef2b45d0de00cce3664b56f414bb4d98fe5` |
| `outputs/final/preds/rec_voicemos_hubert.csv` | `5a1e09a313c01b710648b111c23c0cacc0604b659532a5639ca33e30bb554a6e` |
| `outputs/final/preds/rec_voicemos_hubert_selection.csv` | `c4f983b9e8bc83286f7a49b45caa6b0486d20671f6745c46179aebeca68ef7bb` |
| `outputs/final/preds/rec_voicemos_wavlm.csv` | `56ab173c405d762630f5d34588e72850bbb3b194d54ac9f0d7a4f790519c1453` |
| `outputs/final/preds/rec_voicemos_wavlm_selection.csv` | `c7fe625c954882ccf96823f3885b6531cfe3de8538abcf5219fc847914e2090e` |
| `outputs/final/preds/rec_warnings.csv` | `916042b6b3ff92d2c792b417b58b5e62ec0662bbe9b7c9e6e22ac144d9b86ff0` |
| `outputs/final/preds/small_actor_emotion_counts.csv` | `3772da4969134f2cbf3387e4441990db3f15d4f9e20524c50bbc922bd03b142a` |
| `outputs/final/preds/small_d00_hubert.csv` | `490e087e3b89b43ddedfa7abb8828c5fc287c21b8455f91d58dde5ea33aebcb9` |
| `outputs/final/preds/small_d00_hubert_chosen.csv` | `98b93e3e8c053e632f333533028aab528d9a2a7b5a5142f2ce326ec590cf973b` |
| `outputs/final/preds/small_d00_wavlm.csv` | `ee11a0eda06c478a0c90f146e12747ca8e26963d57e21e739a1d8b84a2ecd3d5` |
| `outputs/final/preds/small_d00_wavlm_chosen.csv` | `e5dd28fc0eceda9884bd3770ebd9d1c4aee039fbfa93d415a55357fb96b3b5b7` |
| `outputs/final/preds/small_d01_hubert.csv` | `f25cbfe550d7808f3df521db3d0eb17b5a38cc6b1775b13b1c47e6d6d30b775a` |
| `outputs/final/preds/small_d01_hubert_chosen.csv` | `05263a33a4a59ca0beb646998095325c2a3fcf35a65e9ee2dcbf9e1ddfae4a4a` |
| `outputs/final/preds/small_d01_wavlm.csv` | `219bdd18ac12616f1a9c13dc0fe5e03420ff7e721d2386f53af2f90ab3b401ae` |
| `outputs/final/preds/small_d01_wavlm_chosen.csv` | `641288523ec059d69f69b3b8927bfee377e25dec61c706d3a7fb92ad28a16dab` |
| `outputs/final/preds/small_d02_hubert.csv` | `eb79c7098a9f2760f063d4a766210602ce9754f0d7bc1d814e1d43310f1b8767` |
| `outputs/final/preds/small_d02_hubert_chosen.csv` | `6f833eebf49091d1ae3cbc149aaee092a2d58ba1796cc61bd20ee84c318a422b` |
| `outputs/final/preds/small_d02_wavlm.csv` | `ac9e504e5cbc4212bd3fc9bb76a73315a7fdff805d05c83288bf4289ca0ce41c` |
| `outputs/final/preds/small_d02_wavlm_chosen.csv` | `3d810185f0b60cdd8b5386aadf4fbf5a98bc2107fa16a5fb7cfc45d56aa9280a` |
| `outputs/final/preds/small_d03_hubert.csv` | `0966b2f868b35ac71ff203af10544d50859dfbe7b89466c3b50fee21c25480d5` |
| `outputs/final/preds/small_d03_hubert_chosen.csv` | `074bbd805fc9f2e76023b232899021c517a02b1d90a22daadf7d93ca367e6a53` |
| `outputs/final/preds/small_d03_wavlm.csv` | `2a45f1c20a3faa308535164ec05fb5e1da58de70df4466a0f8117b545cd322d4` |
| `outputs/final/preds/small_d03_wavlm_chosen.csv` | `0c1796ab5909705422c4c58c63a065d59df277da0459f1450f278ba8198c9b9c` |
| `outputs/final/preds/small_d04_hubert.csv` | `2301298646b59dd46689d64681e344caafe5c56468282c77382e95672b489cde` |
| `outputs/final/preds/small_d04_hubert_chosen.csv` | `ecc0f2e238ede66923d73c116f1b9c4f40705bdc4bbc22b782d0ff165593729d` |
| `outputs/final/preds/small_d04_wavlm.csv` | `aade3d441cbb669bfe7d57d4033395e45d2b7d1c8d53aeb8266d1ab24540b12c` |
| `outputs/final/preds/small_d04_wavlm_chosen.csv` | `a415f75a84b8f931e8a821cbfe51e109dee79992fb8c4b3a9bb8b5eb068408bd` |
| `outputs/final/preds/small_d05_hubert.csv` | `205df602020fa5964d1b14488db69d004e5ef874769497a13e994aee8505d1f4` |
| `outputs/final/preds/small_d05_hubert_chosen.csv` | `f11656c0be09424029e76d49b30ef4601a62ac8dff061fb03e6ac57c21762d4a` |
| `outputs/final/preds/small_d05_wavlm.csv` | `d2f97a592340e57da93b776311b54b4926c85499daf273576301c65084144dd4` |
| `outputs/final/preds/small_d05_wavlm_chosen.csv` | `c9ce1440fef899ad42ad2b5e3e1f080eb34487cec261a4a39e6ec606c14a4784` |
| `outputs/final/preds/small_d06_hubert.csv` | `0d59c9ffc9d4ac89855d360a4d699971bae5de9e6848043a71af5ed261a99cbd` |
| `outputs/final/preds/small_d06_hubert_chosen.csv` | `3597021cf882238a8fa5691b14333176b6cb7dd13267a0004d14b40127b4cfe4` |
| `outputs/final/preds/small_d06_wavlm.csv` | `dbce5b2d39880a651cac4074b01e32a976737323125d4c86b1b033cb5c68e43f` |
| `outputs/final/preds/small_d06_wavlm_chosen.csv` | `f25a5c2b99609fbc6c4d3aba9eefd8922b92778be4063ce3732cceae22d76665` |
| `outputs/final/preds/small_d07_hubert.csv` | `2caaf952192e6ba38854285cc379c6d44f4fef3bace51c215da338f150e450c4` |
| `outputs/final/preds/small_d07_hubert_chosen.csv` | `5e27fb0170b328770e9a85aa50a1b784d1c058c6706c1c0c6f70ea41d000fbc5` |
| `outputs/final/preds/small_d07_wavlm.csv` | `2706aadabf4f007a02896410a785ca117c486304c624b4ddd0c60f9575ed0fc9` |
| `outputs/final/preds/small_d07_wavlm_chosen.csv` | `616ed7156ec2e7e90133afe006e3c051609c714f852cbe677a3f9bbcea22f2da` |
| `outputs/final/preds/small_d08_hubert.csv` | `e18fa9d0fcfb518f384867020a7cbd4643b03d7116ec9caf3568c7bfa6bea3dc` |
| `outputs/final/preds/small_d08_hubert_chosen.csv` | `1723eaf766893ff36e03f8dc298f2a88f6f3cf381c89268f4fe48c50d313cf40` |
| `outputs/final/preds/small_d08_wavlm.csv` | `6a2177ffb2fc9a96549a4b82132c19ea9e176411d7bff8d09d34f781fc9b98d3` |
| `outputs/final/preds/small_d08_wavlm_chosen.csv` | `6a9a90a95ece6077a2b642781f7729c0bbb9ed42cecf8ffad86cbfb423466879` |
| `outputs/final/preds/small_d09_hubert.csv` | `d6ae7223955c438a05b431fd114e69001e38e349d364d4dcaf9c033cb7db11dd` |
| `outputs/final/preds/small_d09_hubert_chosen.csv` | `f9af403e41e6a67ce59b42a2057c217c2f3d5597023664c161bf271df27da55d` |
| `outputs/final/preds/small_d09_wavlm.csv` | `a5c6a749a8ff5cdfd777deb72a35e990c665eb9eddb8279762d93a12b84765d6` |
| `outputs/final/preds/small_d09_wavlm_chosen.csv` | `3ed71ec854e36031330c6e87e6991ee7d3dddde00dc44c46d1c999b23fa4dc0c` |
| `outputs/final/preds/small_d10_hubert.csv` | `f66ed1af4de79138793235f490c45c4f2394b44272e31c3673372c9e03fda397` |
| `outputs/final/preds/small_d10_hubert_chosen.csv` | `a69ef94951e9065db1ea8682aa5b0a86119c22a518392cc63f4288e992765463` |
| `outputs/final/preds/small_d10_wavlm.csv` | `180f7ae19f32831ece552ec247979eaf7b32ccb5923ba2e8d285d33d549cd6c4` |
| `outputs/final/preds/small_d10_wavlm_chosen.csv` | `b5bab12086d0148f7c2a7e86b32472cbaac3e8b8cd8b9c2e13e349a6d03e378a` |
| `outputs/final/preds/small_d11_hubert.csv` | `601058f985597d975c010fc13ecff086c63ac961f2da2278a803912739bc191e` |
| `outputs/final/preds/small_d11_hubert_chosen.csv` | `645900754e9f4f462ed8b4d51e2918de81e456c1487cc06534f9efa733ed29da` |
| `outputs/final/preds/small_d11_wavlm.csv` | `b4f416faf8a65d5e977331588cc1e73d7e93a827278cdad1465fe6e64d44893e` |
| `outputs/final/preds/small_d11_wavlm_chosen.csv` | `88d4ce455295d11a9a5f36698d1c118c754375887acd130ce532c27fab07689a` |
| `outputs/final/preds/small_d12_hubert.csv` | `031b720731a5a32738d3ad9cf3b83a1e84fe5900c7646e51181d06d726791ef9` |
| `outputs/final/preds/small_d12_hubert_chosen.csv` | `4155b018d4f30020a545ba8db81a76cdb031030e602759a4ab0322a4cf5c4279` |
| `outputs/final/preds/small_d12_wavlm.csv` | `327bb55c16e724e45f9ecbaf972b8c7a4823353e95feae99c8d674dc4814448a` |
| `outputs/final/preds/small_d12_wavlm_chosen.csv` | `034fb2071bbbf41cfc745f9599f7e4a60b30f1bbacab111db871b0ad929d3988` |
| `outputs/final/preds/small_d13_hubert.csv` | `4d008e817c831f57874850b52d6d8484f2fd4a1170cebdb0b3b971fea3f52647` |
| `outputs/final/preds/small_d13_hubert_chosen.csv` | `3937e3296a84b5fb169c1e022a0319a0e705fb6e66192f394306ccda53633169` |
| `outputs/final/preds/small_d13_wavlm.csv` | `a13260d512deb1270deb56c6e7d8b98058e8eacf967708fce5eb4e937ac8f9a6` |
| `outputs/final/preds/small_d13_wavlm_chosen.csv` | `94ec808c5628b523971ac2e42ba1ccf5ee90e031251f3193836c00154eb4cfaf` |
| `outputs/final/preds/small_d14_hubert.csv` | `4b87101bf3799409c0dfb9d20020c349f14796484f9f62b6c76b3a3eae77be89` |
| `outputs/final/preds/small_d14_hubert_chosen.csv` | `a43ddaa5b65172e2141289b66987059b93650e51484a0e839e64c0feb6aaf507` |
| `outputs/final/preds/small_d14_wavlm.csv` | `65d16f954facce90ebc6672863e667808976341e1f79878e3af1fc392fdbb137` |
| `outputs/final/preds/small_d14_wavlm_chosen.csv` | `37f0cdef5d18c66176f0cefbb86b8d21f7bc7e0d7c95a858b4b62835a7c7b5ca` |
| `outputs/final/preds/small_d15_hubert.csv` | `dbd01a00c00f72a2ef8cfa55a4f7669bd8cf85a7be5ac89803a8e3b101da668c` |
| `outputs/final/preds/small_d15_hubert_chosen.csv` | `717664d75d44ef5986ec177dac86f916d8685c89ffb66e394ee1ed36dd605569` |
| `outputs/final/preds/small_d15_wavlm.csv` | `6e85589ab1c773fb6db49e1f04d68c338267ed79906b7004c72f25acd61d2eba` |
| `outputs/final/preds/small_d15_wavlm_chosen.csv` | `75842d8dabb8e35b53ba7c3b03f67aa3b056d531839adb33681df2a23312babb` |
| `outputs/final/preds/small_d16_hubert.csv` | `18795e9813476a437f37b6821b8eb0cee7c1a9a966984239ef34057fe26c338c` |
| `outputs/final/preds/small_d16_hubert_chosen.csv` | `66aad6a2daeacdab2cce25fe51dd6446cd6e4dcd4ed73a86d5820bbe25d877b9` |
| `outputs/final/preds/small_d16_wavlm.csv` | `0917d6f715ee7371878b069d255a6a98ab7f831454f9cce4dde29265e561fe6e` |
| `outputs/final/preds/small_d16_wavlm_chosen.csv` | `571354bb37a7b38ef181b27b41a6031ffbf2b1627561db51f87fa65a9d8d709c` |
| `outputs/final/preds/small_d17_hubert.csv` | `4301a560112084265b6279cc304648fd2990a105d43900d1d16a45a38041aeb4` |
| `outputs/final/preds/small_d17_hubert_chosen.csv` | `4e9248cff5df7910ba92915d8c2f2a22329e36f4fc9bd5ed93974aaabfa5dc34` |
| `outputs/final/preds/small_d17_wavlm.csv` | `fb3c233f626196b97049d805d823c2dac0f935e4b6876d8241ede837839485a4` |
| `outputs/final/preds/small_d17_wavlm_chosen.csv` | `3d57fe57faec3889b0e53f1625db1a8b8f3501e6a0e66be6732a020ad3e1898a` |
| `outputs/final/preds/small_d18_hubert.csv` | `7d856e28e1ade4cd6ebe08ce038e12b78628021d2fd280c521d64e3923374139` |
| `outputs/final/preds/small_d18_hubert_chosen.csv` | `35054bde2fa63d88721863746860ee76e2d16c7e4f11fb897849964c33d959e6` |
| `outputs/final/preds/small_d18_wavlm.csv` | `aba7e5a345e16f9dd8f6961b888f97e56c5ea3b7faf3b6965b3fd4f0e22023f8` |
| `outputs/final/preds/small_d18_wavlm_chosen.csv` | `1eab708777d657d7a6dfe043b3ad015b896fa11228983c411ec582793b97dda2` |
| `outputs/final/preds/small_d19_hubert.csv` | `1f3a61f5cb0a575f94f441c19470d5c258d6a1bcf8ffbff6feeecc8410b2512d` |
| `outputs/final/preds/small_d19_hubert_chosen.csv` | `7868685bd53b4d116add2756367dcd5e9b41d207925fd7ee15182fd46344a1a6` |
| `outputs/final/preds/small_d19_wavlm.csv` | `0f628685a7443fccb17743995eddf1a77b8914f8921dee5ab96577761a36f05c` |
| `outputs/final/preds/small_d19_wavlm_chosen.csv` | `44821d8c7205ee5fc6e4a5993d5807ef82667cc2d2f14c264f90f876951bf9d9` |
| `outputs/final/preds/small_d20_hubert.csv` | `056b105564ef4bfe467169e0e9005860750ae43a080b9f0c5d5d775c7c475136` |
| `outputs/final/preds/small_d20_hubert_chosen.csv` | `e3b2c854f8b66869b58c8f8d8c09bbd3686771ef4e95ff85e123f14ca1a296e9` |
| `outputs/final/preds/small_d20_wavlm.csv` | `1ebb49687e74dbc89f95c34b84a912ed76d8e4632b553b3f296a1dfa6b1fa18c` |
| `outputs/final/preds/small_d20_wavlm_chosen.csv` | `c91f480cf931bf5c45dee7296dfcec72184daacbafeb75ab1ead3263d5df4ee7` |
| `outputs/final/preds/small_d21_hubert.csv` | `eed987772713ea88f568f4ee72bf1e23895dacdb4aa7d32d8a96092538f73b06` |
| `outputs/final/preds/small_d21_hubert_chosen.csv` | `89f0eb22342b17466791869f6a3f0bd3e177b5efcaab575696c7e3ce0d6b8e6e` |
| `outputs/final/preds/small_d21_wavlm.csv` | `56fc7b171221551daecbf1b6ac8a083a0220bd77fd68076e2d945e10960b397c` |
| `outputs/final/preds/small_d21_wavlm_chosen.csv` | `b4746a03b30f266533dfd7c5dc72883cc3867bf2fd14d74e6020e2aad8d4505b` |
| `outputs/final/preds/small_d22_hubert.csv` | `adfe1dc8889ccf1c2d1e14d88a14e6f5ac5780c3a7e44825a432c631eca485cc` |
| `outputs/final/preds/small_d22_hubert_chosen.csv` | `858fc452b5149fb894e3b598dd0728cdd57aa8716c77f7efbe0786625f7da079` |
| `outputs/final/preds/small_d22_wavlm.csv` | `0455f6ccd477bf47ed34ed2e0244fd7ab171f2a5822fde666fa7c2a159e7a535` |
| `outputs/final/preds/small_d22_wavlm_chosen.csv` | `648575bb27a3374feab32b6e230724d48085484c2a6995be3a48cd99c500b7f4` |
| `outputs/final/preds/small_d23_hubert.csv` | `41dd63bd0ed79bb06e957647cd6cd8cb0c4dd13553eaa153cdefa3c077cf877d` |
| `outputs/final/preds/small_d23_hubert_chosen.csv` | `37e8fe9178469e864c708cf68003cf7618cdd529d1341258f3b3d7de90472d46` |
| `outputs/final/preds/small_d23_wavlm.csv` | `d3a034ece5e08de9fc7e0885fbecaa5cbaeb24aecb0e5ac041c00c3d31d80c7e` |
| `outputs/final/preds/small_d23_wavlm_chosen.csv` | `378ce18be7d99c90b195969afc2de6595edc062c3950fbed8ae82ee0df8a1c6e` |
| `outputs/final/preds/small_d24_hubert.csv` | `bc9c5f069a4777c5514e0845d599a6fec1143c9bef0e079b374e31442cf1798e` |
| `outputs/final/preds/small_d24_hubert_chosen.csv` | `d689a12c489dcc46cd0403c74de92c3b3bae4cc7cffd19af465c21cad41edb82` |
| `outputs/final/preds/small_d24_wavlm.csv` | `5d948bf3f89dff5721c4995f894f5d9a3c0af2721781dc0d8889115c57f0f8a6` |
| `outputs/final/preds/small_d24_wavlm_chosen.csv` | `a2d70330f0e3f145b87ec8db86653dfdba89cb7901f72da0ceef00c6ea964dd2` |
| `outputs/final/preds/small_draws.csv` | `cb76296882f6988d2ce87dce01b4e1f23e60816bf231225fb0fb5a1f9c437440` |
| `outputs/final/preds/tswap_checks.csv` | `c0260d7f1801d7c0974f1ef17a38209af67b2ae8ee0c6f5a4d9b4570b2eae58a` |
| `outputs/final/preds/tswap_cremad_hubert.csv` | `c68a603f4d1d150e4f92d9b9b226b524e8a807a1f4459c23925c3317e6411bd9` |
| `outputs/final/preds/tswap_cremad_wavlm.csv` | `c63f8fd936941a5121a4f753c9fad11bbb970f981341cebf16c5ffcd7f5f90fb` |
| `outputs/final/preds/tswap_ravdess_hubert.csv` | `22e0ee2eb67eb10503d3cfa7aae56636944dae844a2328bc0e7ceddfcd619eef` |
| `outputs/final/preds/tswap_ravdess_wavlm.csv` | `ce0035215ae78cd953236899cfba52e20c952e854f3e6127705b15e1bb783131` |
| `outputs/final/preds/tswap_voicemos_hubert.csv` | `8436db7592824b8ea3f2f87356464bf2d2345a118160a92ede194cbe406bb056` |
| `outputs/final/preds/tswap_voicemos_wavlm.csv` | `d244b39df70577e84b0a7aaad84491c61f6e289bf2d3b38d2b08330c3e3a5e1b` |
| `outputs/tds/phase3/labels/labels_cremad.csv` | `7e04efa781f44bdf24d44ba09a9efeefec5288dd3032359f17b60805229cfdfe` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/selection/cremad_hubert_linear_chosen.csv` | `2e9f8c259d77d56c5a1a90721da87b1f9aec978dce1bab9897a8299b8495b76d` |
| `outputs/tds/phase4/selection/cremad_wavlm_linear_chosen.csv` | `6d1fe85add48beed7534321d0103a11fc8cb9c4c079c96a3e96be34257696b1c` |
| `outputs/tds/phase4/selection/ravdess_hubert_linear_chosen.csv` | `b6fffc0d5204c2a6d65297d52e4af7d1942593bba3bb8eba1407894bab20e2de` |
| `outputs/tds/phase4/selection/ravdess_wavlm_linear_chosen.csv` | `75b14e97f15f45440b3dc479c60df5d67b0235ad3b268b3cff6e54ee632ad235` |
| `outputs/spl/eval_preds/spl_eval_D_s0_evalpreds.csv` | `a3ee01d35e7cae1443f2071042b58d958b0f07b4519317dbb6dc38ada71fcee3` |
| `outputs/spl/eval_preds/spl_eval_D_s1_evalpreds.csv` | `3f4b37483dfebf79edf9d29cbdc1c4a139448d364774b3df17d78e50c8d820fe` |
| `outputs/spl/eval_preds/spl_eval_D_s2_evalpreds.csv` | `d9e42144a779a8aa2cc35c42f52ba25d58f0e554c4a1c2dc4488954a1ea198d5` |
| `outputs/spl/eval_preds/spl_hub_D_s0_evalpreds.csv` | `32816ca58490d954a57be8d9a6cc8f2f8728ddeb6dcf2144fd1c9ddae6faab68` |
| `outputs/spl/eval_preds/spl_hub_D_s1_evalpreds.csv` | `af1c981736551cf94f404ca42dc0cb0b544e817a74b2e6945156419d8e5f2529` |
| `outputs/spl/eval_preds/spl_hub_D_s2_evalpreds.csv` | `af5a65b0aac4d1861639091fee71a02769e0c490479f45ab9e60c9f944442dd9` |
| `outputs/tds/phase2/preds/wavlm_preds.csv` | `bd38c81e58f0c2e9c3dd99c2eeab67a716146242f2c7bd08148f6d4bc82f6dca` |
| `outputs/tds/phase2/preds/hubert_preds.csv` | `90902c6c9503127db923e555b236c29d5ed9df588cde7cc786c273d5b00d0d04` |
| `outputs/tds/phase2/linear_selected.csv` | `dce36ec92f98c94bfbcaa0f0d1b63c0f8e492dcb86ad384752e71068abd1344e` |
| `outputs/tds/phase2/pipeline.json` | `4c09c3c8e321090c61833e5fd89f99665043f40c936add61f4c3de33717c87cb` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/tds/phase4/feats/hubert_meta.json` | `d397b01b399a6f787a065ee27a06227839cf149e569b716e32a11615e162d278` |
| `outputs/tds/phase4/feats/wavlm_meta.json` | `b63cd774c266e130c7b885f4b241d85b28a00ff18524d6e07aa617144d9418f7` |
| `outputs/tds/frozen_feats/hubert_meta.json` | `b80e2a47959e1f71aceee97d516acdf5e59797257fc916c0856024b1190cc66b` |
| `outputs/tds/frozen_feats/wavlm_meta.json` | `cdd1937fe012abc06a11954b3bdbfc0e1e12674a4b2deb8b065107db7b566b72` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |

## A23 hashes, round 2, written 2026-10-15 12:21 before `score-nl`

| file | sha256 |
|---|---|
| `outputs/final/preds/nl4_cremad_hubert.csv` | `e88b72af9d7ddbc77c3ebc38255c9377ae7c450658d1975ae83b991de79b7a5d` |
| `outputs/final/preds/nl4_cremad_hubert_selection.csv` | `b484e33ec3b3ae4c898696a3ce6665d618d598a99c7def8b9a59152992217506` |
| `outputs/final/preds/nl4_cremad_wavlm.csv` | `b1a2c0a553713db6748166af13dfe91b26c43500331a482a74a2a1020ee5c60c` |
| `outputs/final/preds/nl4_cremad_wavlm_selection.csv` | `5b7103e7b65a337a125fcd0ff8aa9bb13bad07fba88324475595cf3d74764514` |
| `outputs/final/preds/nl4_ravdess_hubert.csv` | `2e7084db3dd43fe2ad15b22043eb59b4f428640f08af07e9205a664a2a633033` |
| `outputs/final/preds/nl4_ravdess_hubert_selection.csv` | `3d2e0601910fea8bfd759ecf7a29e4fabf8c43c277a35638673ef53d297d9e3d` |
| `outputs/final/preds/nl4_ravdess_wavlm.csv` | `417ee02c4f3994a4cf0cd672983da13cc80ebf17347936365c35d3cbf0ad7165` |
| `outputs/final/preds/nl4_ravdess_wavlm_selection.csv` | `016b0e986bd5a1dd05eae64810394f403157593dfd37a255b5dd8876947d3854` |
| `outputs/final/preds/nl4_voicemos_hubert.csv` | `1d7ea3951438589bd0d785ce8036cda78afbc60fb2b555915870d4d0ae9b5cb4` |
| `outputs/final/preds/nl4_voicemos_hubert_selection.csv` | `cc8d7de314ddabe3714186dfb0baba9a949199d2bd644fc7752c354ae26f2964` |
| `outputs/final/preds/nl4_voicemos_wavlm.csv` | `6165c8daac1f3e62d4d6f513b3e3a4da326f25f1d4397a76847b31a713271adf` |
| `outputs/final/preds/nl4_voicemos_wavlm_selection.csv` | `6d40cb3d231bc281693a46b5f999e2262b9aa2b8b85bd9da1d10a506edd3d8f0` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |
| `outputs/tds/phase4/preds/cremad_hubert_nl.csv` | `95d052cddce2ad3e7452ccdcf64f66acdbaef870c8e3323ae03c7211bb7ff689` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/tds/phase4/preds/cremad_wavlm_nl.csv` | `60be34cce719801d7254f3f403fb28091e14feab34679f64de7e75864c917024` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/tds/phase4/preds/ravdess_hubert_nl.csv` | `deea17107211f1952284fcb88d25608648994550ca61939660031f940a845b59` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/preds/ravdess_wavlm_nl.csv` | `6e4da5f0ef1c8ef5032a98db0d8c203dd0f9f63682288ac1a5e2378fc13a2b3a` |
| `outputs/tds/phase2/preds/wavlm_preds.csv` | `bd38c81e58f0c2e9c3dd99c2eeab67a716146242f2c7bd08148f6d4bc82f6dca` |
| `outputs/tds/phase2/preds/hubert_preds.csv` | `90902c6c9503127db923e555b236c29d5ed9df588cde7cc786c273d5b00d0d04` |
| `outputs/tds/phase2/linear_selected.csv` | `dce36ec92f98c94bfbcaa0f0d1b63c0f8e492dcb86ad384752e71068abd1344e` |
| `outputs/tds/phase2/pipeline.json` | `4c09c3c8e321090c61833e5fd89f99665043f40c936add61f4c3de33717c87cb` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/tds/phase4/feats/hubert_meta.json` | `d397b01b399a6f787a065ee27a06227839cf149e569b716e32a11615e162d278` |
| `outputs/tds/phase4/feats/wavlm_meta.json` | `b63cd774c266e130c7b885f4b241d85b28a00ff18524d6e07aa617144d9418f7` |
| `outputs/tds/frozen_feats/hubert_meta.json` | `b80e2a47959e1f71aceee97d516acdf5e59797257fc916c0856024b1190cc66b` |
| `outputs/tds/frozen_feats/wavlm_meta.json` | `cdd1937fe012abc06a11954b3bdbfc0e1e12674a4b2deb8b065107db7b566b72` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |

## A23 and A24 outcome -- 15 Oct 2026

Each scored once, after the round-1 and round-2 hashes above were appended: A23's `score`,
then `score-a24`, then A23's `score-nl`; B = 4,000; no undefined correlation or partial.
Generated records: `outputs/final/results/A23_R1_RESULTS.md`, `A24_RESULTS.md` and
`A23_R2_RESULTS.md`; every number below is copied from them. All of it is post-hoc on labels
inspected or scored before: it narrows alternative explanations, it does not confirm, and none
of it moves an A20-A22 endpoint or the A22 branch C.

The decision rules, as frozen:

| question | outcome |
|---|---|
| Is the RAVDESS pooled reversal explained? | yes: with the training intercept removed, pooled INT - (U+E) is +0.1174 [+0.0513, +0.1994] on the registered support, against -0.2026 as pooled |
| Does the recognizer match T? | no reframe: VoiceMOS T ahead (T - REC +0.2300 [+0.1628, +0.3143]), RAVDESS a tie (+0.0679 [-0.0416, +0.1633]), CREMA-D T ahead (+0.1949 [+0.1719, +0.2191]) |
| Does T rank beyond recognisability? (A24) | yes in all three: rho(y, T \| REC) +0.5341 [+0.4397, +0.6063] on VoiceMOS, +0.3825 [+0.2984, +0.4182] on RAVDESS, +0.4403 [+0.4164, +0.4533] on CREMA-D |
| Does D depend on the right index? | yes: S above zero in all three WavLM D seeds (+0.7914, +0.7967, +0.7978) |
| Is each T read-out specific to its target? | yes in all three: S +0.6620 [+0.4579, +0.7188] on VoiceMOS, +0.3971 [+0.3151, +0.4335] on RAVDESS, +0.4862 [+0.4640, +0.5026] on CREMA-D |
| Does one VoiceMOS system carry the effect? | no: the smallest leave-one-system-out INT - (U+E) is +0.1459, with sys010 left out |
| Does a tuned shared nonlinear map close the gap? | no: T - NL-(U+E) after P4 is +0.3484 [+0.0941, +0.4282] on VoiceMOS, +0.2233 [+0.1122, +0.3075] on RAVDESS, +0.1480 [+0.1290, +0.1666] on CREMA-D |

What else the record shows, good and bad:

- The pooled RAVDESS reversal follows the fold intercept. Standardising inside each test fold
  gives +0.1232 [+0.0643, +0.1947]. On the matched support, without neutral and calm, the
  intercept-free value is smaller: +0.0719 [+0.0083, +0.1514]. On RAVDESS the fold means of T
  and INT spread 0.721 to 2.513 times as wide as their within-fold spread (U and U+E 0.244 to
  0.340); on CREMA-D every read-out stays between 0.104 and 0.254 (P1.3).
- Cut to RAVDESS's shape, CREMA-D reverses the same way in 0.88 of the 25 draws: fold-wise
  INT - (U+E) averages +0.0836 (smallest +0.0274) while pooled averages -0.0759.
- The recognizer is no stand-in for T: on VoiceMOS it reaches R_target 0.4569 (WavLM) and
  0.3717 (HuBERT). But where listeners chose categories it adds beyond T: rho(y, REC | T) is
  +0.3101 [+0.2011, +0.3579] on RAVDESS and +0.1701 [+0.1487, +0.1868] on CREMA-D, against
  +0.0991 [-0.0048, +0.1476] on VoiceMOS.
- Within actor, the RAVDESS contrast shrinks to +0.0381 [+0.0021, +0.0787]; CREMA-D keeps
  +0.1676 [+0.1469, +0.1890].
- Nonlinear, after the retune: NL-INT - NL-(U+E) is +0.0566 [+0.0186, +0.0731] on VoiceMOS,
  where the widened grid chose A21's points again and reproduced its predictions exactly;
  +0.0959 [+0.0408, +0.1765] on RAVDESS; +0.0058 [-0.0019, +0.0128] on CREMA-D. On RAVDESS the
  retuned shared nonlinear map falls below linear U+E: -0.1168 [-0.2303, -0.0533].
- D's swap statistic lies between +0.7914 and +0.8109 on both trunks in every seed.

## Reading of A23 and A24

Every A23 rule and A24's come out on the side of the registered claim. The RAVDESS reversal
is the fold-intercept artefact A22 named, and CREMA-D reproduces it when cut to RAVDESS's
shape; the target-specific read-outs are specific to their targets, carry ranking information
beyond recognition confidence, and are not matched by a retuned shared nonlinear map; no
VoiceMOS system carries the effect alone. Two limits travel with this: on RAVDESS the
recognizer ties T and the within-actor contrast is small, and recognition confidence adds
information of its own on both acted corpora. Post-hoc on inspected data, all of this narrows
the alternatives; a confirmatory claim still needs fresh, preregistered data.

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

## A25 hashes, written 2026-10-15 21:33 before `score`

| file | sha256 |
|---|---|
| `outputs/final/a25/preds/egemaps_cremad_linear.csv` | `a76cc7d881e475c4a038d77e27bfb791e11de0e9a04dd867b11c7e551c6100db` |
| `outputs/final/a25/preds/egemaps_ravdess_linear.csv` | `5244703d61a85d03aa0ba120d99d90a50844e704893e00a9b24b098cdaeecc02` |
| `outputs/final/a25/preds/egemaps_voicemos_linear.csv` | `6f3cbb8d058bc7f6ab4fec174bf0565a98ac0b418e99bb37798cbdf40e2c20e6` |
| `outputs/final/a25/preds/recl_cremad_hubert.csv` | `e35b2976bd03f131aee9523728b02c365fda530a3dbf6aab1d6594bebff9a145` |
| `outputs/final/a25/preds/recl_cremad_hubert_selection.csv` | `3e427e045b71619f758c2fa43d782fcef7c79f22af805d4838299a1b6ba1ab7b` |
| `outputs/final/a25/preds/recl_cremad_wavlm.csv` | `73cbf7aa1c6f0c3880bd04b5a15cf2f3b69dc59660c2e3441b37f16b6d61e8c8` |
| `outputs/final/a25/preds/recl_cremad_wavlm_selection.csv` | `ed2d91b34a9826b2a1e8551635452e2b3de2946e10829b154101086ff436cda5` |
| `outputs/final/a25/preds/recl_events.csv` | `c1970f9e772f031a458789e739aa0dfe9aee3e072c9d4812017d5e95b09c0593` |
| `outputs/final/a25/preds/recl_ravdess_hubert.csv` | `f9f56c3b50dfcd5a0a24cd5e70adfc1ddbc2c91caca44d1727851016c3828f0a` |
| `outputs/final/a25/preds/recl_ravdess_hubert_selection.csv` | `4dbc96bc60f9325370326df079110bb99a89732125f736b08c9cfe0172fe87c7` |
| `outputs/final/a25/preds/recl_ravdess_wavlm.csv` | `128dcd42aaf3ae945869ab34ec73d21392ef147a0e901d43a78521f5d852cbef` |
| `outputs/final/a25/preds/recl_ravdess_wavlm_selection.csv` | `39d6d2463b13b6408269a7d502b54487ccf396bb1f851bba6115890c1979375a` |
| `outputs/final/a25/preds/recl_voicemos_hubert.csv` | `5620523dd3157caacd94b592b5526327a32be6a52b2468b872ba877827a98baf` |
| `outputs/final/a25/preds/recl_voicemos_hubert_selection.csv` | `f5de21833ebbe8f3c2e14bf0470bb475d94cc4085db38395010ada72a893dfe6` |
| `outputs/final/a25/preds/recl_voicemos_wavlm.csv` | `3be3b4a3f663028fa53b5f011bfc7ff51b0a9fc1c5786053d17f1babad8a36f5` |
| `outputs/final/a25/preds/recl_voicemos_wavlm_selection.csv` | `f4ed76cc31631a88440c277ee78b06871f37ff8426f0edb70194d29ee1bca456` |
| `outputs/final/a25/preds/recl_warnings.csv` | `916042b6b3ff92d2c792b417b58b5e62ec0662bbe9b7c9e6e22ac144d9b86ff0` |
| `outputs/final/a25/selection/egemaps_chosen_all.csv` | `4ba287424c6e2aa003663b7770d69a97d10d2963de3085c6f09126799b9b4c97` |
| `outputs/final/a25/selection/egemaps_cremad_chosen_round1.csv` | `5f400c0662eb9b31e74a40f1f6f6543b3c690e591e62c7793cfb09acd5706d9b` |
| `outputs/final/a25/selection/egemaps_cremad_chosen_round2.csv` | `64c3a88597dc45d88b3f51ffb5bc2f58a7bf5cb38e7e02dfe9ed50f1f8f03e9d` |
| `outputs/final/a25/selection/egemaps_cremad_inner_round1.csv` | `a5e1d8c1827e1355c0c3f2af902293b1369a813c9cf391c35648855a96b12b76` |
| `outputs/final/a25/selection/egemaps_cremad_inner_round2.csv` | `fbcd84a77a2dea02acc7b00b8b6bf6f932c9a5722208e239c25b3204eb846ae0` |
| `outputs/final/a25/selection/egemaps_grids.json` | `4be73d98afb7eb590a7d79e03e27548181f7d1894f141c0a0c16b2d8628b92c3` |
| `outputs/final/a25/selection/egemaps_ravdess_chosen_round1.csv` | `0aca5e5ee96e63b4e58a1107c8dc4d9df9892ea263eccdf250e28a3ae8a8b540` |
| `outputs/final/a25/selection/egemaps_ravdess_chosen_round2.csv` | `2b00f885451d3c5e589db3cc49ebdc8020556267722500d139d4b3d8d2ca1584` |
| `outputs/final/a25/selection/egemaps_ravdess_inner_round1.csv` | `0460b3fde8f31b30001ee28fcbf532462e2f1d0c35850aa171a1044aa0554906` |
| `outputs/final/a25/selection/egemaps_ravdess_inner_round2.csv` | `83881e3200b261354ceff4b81ca18e723d4bd27a0d642e03b59874415298f7ae` |
| `outputs/final/a25/selection/egemaps_voicemos_chosen_round1.csv` | `ecdea9efd1092530348fd68710cafb2c060e2835f72c9a206e6f5bd42189abf3` |
| `outputs/final/a25/selection/egemaps_voicemos_inner_round1.csv` | `577123a0d14906e6b4b66d3944c0e2717e47ef8bfc6b82911003e17818ab3c81` |
| `outputs/final/a25/feats/egemaps_cremad.npy` | `80e753edc34a88fc73d2f460dd01bd3e7943302ab31b2e9a769baac8c530e09f` |
| `outputs/final/a25/feats/egemaps_cremad_rows.csv` | `8cdc15c2ea8a560c6001859126b93dcacf0c2b7542e1960bc52f5385e35a65d6` |
| `outputs/final/a25/feats/egemaps_meta.json` | `24c5fd9f051df88b7812f6d87e74d1b751bd8c62a337cecc0fd06e53dfd90735` |
| `outputs/final/a25/feats/egemaps_ravdess.npy` | `2597db27ef70ecd586ac6ea62a98184afa5ece739324687bd6c1b352e2c0d18b` |
| `outputs/final/a25/feats/egemaps_ravdess_rows.csv` | `cb466ebdd764ea8d4591ef534ec7c0818cbaeef797ab50316efedc02ba1c6d2a` |
| `outputs/final/a25/feats/egemaps_voicemos_eval.npy` | `889ddfec62785fb9b0caadaff2b3d430551ce30f74e3f290028d9d5ab9451f52` |
| `outputs/final/a25/feats/egemaps_voicemos_eval_rows.csv` | `159f14f6064e2daa2fbd7d2041a914c7765726f1bc96384fb40269f298406d34` |
| `outputs/final/a25/feats/egemaps_voicemos_train.npy` | `80887879e238f7ef990755e8acdc8c7d973c52e8822fbad41865b88a00ddba83` |
| `outputs/final/a25/feats/egemaps_voicemos_train_rows.csv` | `c4a230fdffc15b2f3e85e166caaad93ed565e9e25d2bcdcda0955a108d7e6065` |
| `outputs/final/a25/feats.log` | `f584ebf64ac4ec0fd2183ef7f0674e48a679ada4afec3b85393160cd0adf08a1` |
| `outputs/final/a25/predict.log` | `42b91ab922c328ecfe191b960af1b1a12b0efb80206052a1d51f1b9bef1ee55a` |
| `outputs/final/a25/select.log` | `6a3c451aa729f3e087c87f74030af32ba8027d16cf21964b7363e2918e1ec2a2` |
| `outputs/final/a25/audit/AUDIT.md` | `b7e633884238b9bba89fc86715129df1017fa628ab008806a0ad609654cfa0b8` |
| `outputs/final/a25/audit/category_weights.csv` | `badaa8ee34bea27d093648f73f1bf8d266efe1386847b0e85d7ab026d731816a` |
| `outputs/final/a25/audit/code_facts.json` | `1edccf2c07a97728091255b8d8089318ac2607215036ee2e1cf0c72b034af81e` |
| `outputs/final/a25/audit/eligibility_drop.csv` | `fda71756ba18ff65b1e939e0702cfba1bb9c8f0c8159b53ecfff15d6ce85f730` |
| `outputs/final/a25/audit/eligibility_drop_cells.csv` | `cf0992d94dfbb9510136034b0c34f68d6bdd55e222d2ee90b350f8600332c89c` |
| `outputs/final/a25/audit/hash_check.csv` | `77c20a16d8ab79903dbbe3ae089ccfee3c3fc89edff0446d9516ed12b74ad8dd` |
| `outputs/final/a25/audit/labels_check.json` | `99b39a49d769f4e0262fa6e29a3c7d5427a7153bd9f64864b2124d5fab3c7410` |
| `outputs/tds/phase2/preds/wavlm_preds.csv` | `bd38c81e58f0c2e9c3dd99c2eeab67a716146242f2c7bd08148f6d4bc82f6dca` |
| `outputs/tds/phase2/preds/hubert_preds.csv` | `90902c6c9503127db923e555b236c29d5ed9df588cde7cc786c273d5b00d0d04` |
| `outputs/tds/phase2/linear_selected.csv` | `dce36ec92f98c94bfbcaa0f0d1b63c0f8e492dcb86ad384752e71068abd1344e` |
| `outputs/tds/phase2/pipeline.json` | `4c09c3c8e321090c61833e5fd89f99665043f40c936add61f4c3de33717c87cb` |
| `outputs/tds/phase2/scores.csv` | `c8e3e8db700455860005f2703266717959209391d32b45738a1b60f8c6bc23a0` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/tds/phase3/labels/labels_cremad.csv` | `7e04efa781f44bdf24d44ba09a9efeefec5288dd3032359f17b60805229cfdfe` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/selection/cremad_hubert_linear_chosen.csv` | `2e9f8c259d77d56c5a1a90721da87b1f9aec978dce1bab9897a8299b8495b76d` |
| `outputs/tds/phase4/selection/cremad_wavlm_linear_chosen.csv` | `6d1fe85add48beed7534321d0103a11fc8cb9c4c079c96a3e96be34257696b1c` |
| `outputs/tds/phase4/selection/ravdess_hubert_linear_chosen.csv` | `b6fffc0d5204c2a6d65297d52e4af7d1942593bba3bb8eba1407894bab20e2de` |
| `outputs/tds/phase4/selection/ravdess_wavlm_linear_chosen.csv` | `75b14e97f15f45440b3dc479c60df5d67b0235ad3b268b3cff6e54ee632ad235` |
| `outputs/tds/phase5/scores.csv` | `3d935d0a25c682988cbd5ac92ffe6230bf1176d31f7a0383a8c429dd37cf35f1` |
| `outputs/tds/phase5/contrasts.csv` | `103bc042ce70e1d4b59bb478dcf5ba6a48cf5e679aa99261ca2bbb38e2ac5321` |
| `outputs/final/preds/rec_cremad_hubert.csv` | `86e03f5e1205126fb415211a25e5a5e162eb2b97166d8504293d5aeefa1bad3c` |
| `outputs/final/preds/rec_cremad_hubert_selection.csv` | `dcb02167398bc7f6e95d4856192687df4cc5e88eb7161c19b91cbab07c3e53c9` |
| `outputs/final/preds/rec_cremad_wavlm.csv` | `5428d9d0fab7bf997a17fdbea221d02ffca0e8ede2da2b958f09088260bd02b9` |
| `outputs/final/preds/rec_cremad_wavlm_selection.csv` | `fa5dfacc73c7bafd5ff8156a239554f66d02755034106408957bdf85d0b0a214` |
| `outputs/final/preds/rec_ravdess_hubert.csv` | `821286318718e97ecf218fb1a136961b21e1b000d27dcce00fc6ccd0e2904771` |
| `outputs/final/preds/rec_ravdess_hubert_selection.csv` | `a53e6632d8fb2854f7fcd4286f725fe3c9a3f4680b24e21ace87466c2630653a` |
| `outputs/final/preds/rec_ravdess_wavlm.csv` | `b6995d3148ded284d96ad011460b12042a7ab50860d027f733f816f2ee4b9a31` |
| `outputs/final/preds/rec_ravdess_wavlm_selection.csv` | `056686971a399c4296d9e5a289600ef2b45d0de00cce3664b56f414bb4d98fe5` |
| `outputs/final/preds/rec_voicemos_hubert.csv` | `5a1e09a313c01b710648b111c23c0cacc0604b659532a5639ca33e30bb554a6e` |
| `outputs/final/preds/rec_voicemos_hubert_selection.csv` | `c4f983b9e8bc83286f7a49b45caa6b0486d20671f6745c46179aebeca68ef7bb` |
| `outputs/final/preds/rec_voicemos_wavlm.csv` | `56ab173c405d762630f5d34588e72850bbb3b194d54ac9f0d7a4f790519c1453` |
| `outputs/final/preds/rec_voicemos_wavlm_selection.csv` | `c7fe625c954882ccf96823f3885b6531cfe3de8538abcf5219fc847914e2090e` |
| `outputs/final/preds/rec_warnings.csv` | `916042b6b3ff92d2c792b417b58b5e62ec0662bbe9b7c9e6e22ac144d9b86ff0` |
| `outputs/tds/phase3/folds_ravdess.csv` | `24c0ea468db1b7824dbc4eab7d851baa018c7cb14a676cbf9c1ee1a6cbae49aa` |
| `outputs/tds/phase3/folds_cremad.csv` | `8b6e1403fc3f2f71d7ad46a3b82f0b4d282d6c90efb329559ee36647e89e730b` |
| `outputs/tds/phase4/feats/hubert_meta.json` | `d397b01b399a6f787a065ee27a06227839cf149e569b716e32a11615e162d278` |
| `outputs/tds/phase4/feats/wavlm_meta.json` | `b63cd774c266e130c7b885f4b241d85b28a00ff18524d6e07aa617144d9418f7` |
| `outputs/tds/frozen_feats/hubert_meta.json` | `b80e2a47959e1f71aceee97d516acdf5e59797257fc916c0856024b1190cc66b` |
| `outputs/tds/frozen_feats/wavlm_meta.json` | `cdd1937fe012abc06a11954b3bdbfc0e1e12674a4b2deb8b065107db7b566b72` |
| `external/ravdess_plos_s5/pone.0196391.s008.xlsx` | `b304b75a1a1a8928be557b0fe6a248c40db193e95e4d5b02073dce8dd034fcee` |
| `external/CREMA-D/finishedResponses.csv` | `939d02d2dddddf575bbccffb80f14f1d110fda88f092f2a68201994eb3bcb45b` |
| `external/CREMA-D/finishedEmoResponses.csv` | `beaf937b1a802557fe499a54f236b12e5a2f82eea71f31208dc96ac5536cfbbd` |
| `external/CREMA-D/SentenceFilenames.csv` | `ba8c2d1ec4a0b585ca003ffe37fd59cff9a7e2d5b23389e4769b355fd363dfb7` |
| `vmc2026-track2/sets/train.csv` | `ff6b737b3e7cee2f4f21feea1e6e71c1e6a1638c9b3ea79d26bbc6b52e0716a3` |
| `work/utt_table.csv` | `a207823586ca9fb87024378f911ab8a62d8af65685d187f1a64790b555ecaa0b` |
| `src/tds_a25.py` | `df62117709fcea2f67ee2811758d0bfc38f613867817e62bc7b716fb1997a603` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `src/prepare_data.py` | `9f327a8d4f6830875794ad8d38a2f1fbefa4385e93586640302d04102d810e74` |

## A25 outcome -- 15 Oct 2026

**Chronology.** Frozen at 21:27. `predict` wrote every held-out prediction between 21:29 and
21:33, after its reproduction check had passed. The hashes above were written and appended
at 21:33. `score` ran once, from then until 21:46; its console output is in
`outputs/final/a25/score.log`, and the scorer refuses a second run. Generated records:
`outputs/final/results/A25_RESULTS.md` and its `a25_*.csv` tables, formatted in
`outputs/tds/RECORD.md`; every number below is copied from them.

**Status.** Post-hoc on labels inspected or scored before: it narrows alternatives, it does
not confirm, and none of it moves an A20-A24 endpoint or the A22 branch C. The authors had
fixed in advance that A25 is the final bounded validation and is reported whichever way it
falls.

**Every integrity check held:**

- `predict` refit the registered WavLM linear read-outs with A25's generic code and got back
  A21's VoiceMOS predictions within 8.9e-16 and A22's RAVDESS predictions within 2.2e-16.
- `score` recomputed A21's and A22's registered `R_target` within 1e-16, and A22's
  registered INT - (U+E) and T - (U+E) intervals exactly, at B = 4,000.
- No correlation, partial or fixed-eligibility cell was undefined.
- REC-L chose C = 0.1 in every fit, with no convergence warning, no constant-probability
  fallback and no empty response category.

The reading rules, as frozen:

| question | outcome |
|---|---|
| Does T outrank REC-L? | **VoiceMOS:** a tie, T - REC-L +0.0147 [-0.0152, +0.1032]. **RAVDESS:** REC-L ahead, -0.1005 [-0.1737, -0.0127]. **CREMA-D:** REC-L ahead, -0.0464 [-0.0595, -0.0334] |
| Does T rank beyond listener-trained recognition? | **Yes in all three.** rho(y, T \| REC-L) is +0.2595 [+0.1769, +0.4049] on VoiceMOS, +0.1950 [+0.1129, +0.2590] on RAVDESS and +0.1243 [+0.1014, +0.1463] on CREMA-D |
| Do the read-outs transfer to eGeMAPS? | **VoiceMOS:** supported, INT - (U+E) +0.2745 [+0.0866, +0.3371]. **RAVDESS:** null, +0.0395 [-0.0150, +0.0774]. **CREMA-D:** supported, +0.0851 [+0.0641, +0.1096] |
| Does one actor carry the acted effect? | **No.** None of the 24 RAVDESS or 91 CREMA-D deletions reverses the sign. The smallest encoder-mean INT - (U+E) is +0.0781 (RAVDESS, actor A18 left out) and +0.1636 (CREMA-D, actor 1059). No deletion drops a cell, and none leaves a cell undefined |
| Does A22's per-replicate eligibility matter? | **Little.** RAVDESS INT - (U+E) with eligibility held fixed is +0.1117 [+0.0459, +0.1438], beside the registered +0.1117 [+0.0423, +0.1511]; T - (U+E) is +0.1199 [+0.0581, +0.1497], beside [+0.0548, +0.1560]. CREMA-D's intervals are identical, as they must be, since no cell ever drops there. Post-hoc sensitivity estimates; the registered intervals stay primary |

Under decision 1 (choice 5a), the VoiceMOS tie changes the letter's practical claim only. T
is not shown to outrank a recognizer trained on listener category choices. The structural
claim, INT - (U+E), is untouched.

What else the record shows, good and bad:

- **REC-L is a far stronger recognizer than A23's intended-label one.**
  - REC-L - REC-I is +0.2153 [+0.1084, +0.2679] on VoiceMOS, +0.1684 [+0.1126, +0.2049] on
    RAVDESS and +0.2413 [+0.2243, +0.2609] on CREMA-D.
  - On VoiceMOS, REC-L reaches `R_target` 0.6391 (WavLM) and 0.6202 (HuBERT), beside T's
    0.6434 and 0.6452. Correction 6 anticipated this from configuration A.
- **The VoiceMOS tie holds in every view.** T - REC-L is +0.0618 [-0.0230, +0.1227] without
  sys010 and +0.0201 [-0.0227, +0.0580] on the macro system x emotion SRCC.
- **The other direction of the partials depends on the outcome.**
  - On VoiceMOS, rho(y, REC-L \| T) is +0.1601 [-0.0041, +0.2095]; its interval just covers
    zero.
  - On RAVDESS it is +0.3682 [+0.2571, +0.4164], and on CREMA-D +0.2983 [+0.2739, +0.3186].
  - Where the outcome is defined by category choices, the recognizer carries more of it than
    T does, and T keeps a share of its own. INT's pair matches T's.
- **On eGeMAPS the read-outs are weaker than on SSL features.**
  - T on eGeMAPS minus T on SSL is -0.1888 [-0.2324, -0.0850] on VoiceMOS, -0.0364
    [-0.0950, +0.0462] on RAVDESS and -0.1443 [-0.1623, -0.1253] on CREMA-D.
  - On VoiceMOS, INT chose T's point (INT - T +0.0000).
  - On RAVDESS the shared eGeMAPS map does better than the shared SSL map (U, +0.1211
    [+0.0361, +0.2393]), which leaves T - (U+E) at +0.0390 [-0.0061, +0.0739].
  - The VoiceMOS contrast holds beside the primary view: +0.1623 [+0.0544, +0.3077] without
    sys010, +0.1751 [+0.0925, +0.2535] on the macro-cell metric.
  - Pooled out-of-fold, a diagnostic only: RAVDESS +0.1543 [+0.0672, +0.2352], CREMA-D
    +0.0847 [+0.0614, +0.1076].
  - The clips without voiced frames stayed in (VoiceMOS training 1, evaluation 2, RAVDESS 0,
    CREMA-D 38). No analysis excluding them was run, because none was registered.
- **The VoiceMOS cue panel** (training rows, centred within system x emotion) shows cue
  associations that change sign across intended emotions:
  - F0 mean: +0.2887 for happy, +0.2176 for surprise, -0.1206 for neutral;
  - alpha ratio: +0.1644 for happy, -0.1959 for sad;
  - spectral flux: +0.1911 for happy, -0.2673 for sad.

  Descriptive associations, not proof of listeners' cue use.

## Reading of A25

Every A25 rule was applied as frozen.

**The structural result.** It holds where it was registered and largely beyond:

- the point estimate is unchanged by holding RAVDESS's eligibility fixed, and the interval
  is slightly narrower;
- it survives every single-actor deletion on both acted corpora;
- it transfers to eGeMAPS on VoiceMOS and CREMA-D, though not on RAVDESS (null), with weaker
  read-outs on eGeMAPS throughout.

**The practical comparison does not favour T.** A recognizer trained on listener category
choices ties T on VoiceMOS and beats it on both acted corpora. Even so, T still carries
within-target ranking information beyond that recognizer in all three, since
rho(y, T | REC-L) is above zero.

**What the letter can say.** Target-dependent mappings beyond free target offsets are needed,
and T ranks beyond listener-trained recognition. It cannot say that T outperforms
recognition-based scoring.

A25 closes the experimental programme. A confirmatory claim still needs fresh, preregistered
data.

## A25 verification -- 15 Oct 2026: the cue panel does not reproduce exactly

**What ran.** `python src/verify_tds_record.py --full`, extended to A25, ran after the outcome
above. 110 checks passed and 3 failed, so it ends `TDS RECORD HAS ERRORS`
(`outputs/final/a25/verification/verify_20261015_cue_panel_fail.log`).

**What failed.** The three failures are the cue panel's reproduction on each corpus. The
largest difference is 4.4e-03 on RAVDESS, 3.4e-05 on CREMA-D and 3.0e-05 on VoiceMOS.

**What passed.** Every other A25 check passed:

- every observed REC-L, eGeMAPS, partial and leave-one-actor-out value;
- the replay of the VoiceMOS T - REC-L interval with the published bootstrap;
- the replay of the fixed-eligibility intervals on A22's draws;
- the reading rules, the hashes and the order of events.

**Cause.** Established by `src/tds_a25_cuecheck.py`, which reads labels and eGeMAPS features
only; its outputs are in `outputs/final/a25/verification/`.

- The stored panel is exactly what `tds_a25.py`'s code computes (largest difference 9.7e-17),
  so no row, label or feature is wrong.
- The statistic is a Spearman with average ranks of group-centred residuals, and the outcomes
  take few distinct values.
- Residuals that are equal in exact arithmetic therefore come out of floating point a few
  bits apart. Average ranks then break ties the statistic means to keep, and the scorer and
  the verifier break them differently.

**Size, against a tie-exact computation** (both residuals rounded to 12 decimals before
ranking):

- **RAVDESS:** at most 0.0059. 61 of 64 cells change at the fourth decimal. One sign changes:
  surprised x HNR, -0.0017 stored against +0.0006 tie-exact.
- **CREMA-D:** at most 0.000026; 4 of 48 cells change at the fourth decimal.
- **VoiceMOS:** at most 0.000030; 1 of 40 cells changes at the fourth decimal. That cell is
  sad x spectral flux, quoted above as -0.2673, which is -0.2672 tie-exact.

No reading rule, contrast or interval depends on the panel.

**Where this leaves the run.** Following the authors' instruction, it stops here: the snapshot
is not built, and the record does not claim to verify.

**Proposed for the authors' decision: A25 correction 1** (draft in
`outputs/final/a25/A25_correction_1_draft.md`):

- report the tie-exact panel, written beside the stored one by a separate script;
- keep the stored table as computed;
- have the verifier check the tie-exact panel against its own tie-exact recomputation.

## A25 correction 1 -- 15 Oct 2026: report the cue panel tie-exact

**Status.** Approved by the authors on 15 October 2026, as drafted
(`outputs/final/a25/A25_correction_1_draft.md`). This text was written into the log before
the tie-exact table existed.

**What it answers.** The failure documented above under "A25 verification -- 15 Oct 2026".
The numbers come from `src/tds_a25_cuecheck.py`
(`outputs/final/a25/verification/cue_panel_diagnosis.csv`).

**What is wrong.** A25.2's cue panel takes the Spearman, with average ranks, of
group-centred residuals. The outcomes take few distinct values (RAVDESS rates are tenths), so
residuals that are equal in exact arithmetic differ in their last floating-point bits.
Average ranks then break ties the protocol means to keep.

The stored panel is exactly what `tds_a25.py` computes, but that is not the statistic the
protocol defines. It is off by at most 0.0059 on RAVDESS and 0.00003 on CREMA-D and VoiceMOS,
with one sign change on a value that is zero either way (RAVDESS surprised x HNR). No cell is
NA in either version.

**What this correction does:**

1. **A separate script writes the tie-exact panel.** `src/tds_a25_cuecheck.py` gains a
   `write` step producing `outputs/final/results/a25_cue_panel_tie_exact.csv`, in the same
   layout as `a25_cue_panel.csv`.
   - Both residuals are rounded to 12 decimals before ranking.
   - A residual that is constant after rounding gives NA.
   - Everything else is unchanged: the groups, the two-clip and three-group rules, and the
     counts.

   `tds_a25.py` stays as hashed, and the stored `a25_cue_panel.csv` stays as computed,
   labelled as subject to floating-point tie-breaking.
2. **The tie-exact panel becomes the reported one:**
   - the SPL figure's panel (a);
   - the VoiceMOS cue table in `outputs/tds/RECORD.md`;
   - any value quoted in the letter.

   In the A25 outcome above, sad x spectral flux reads -0.2672 instead of -0.2673; this note
   says so, and the outcome text is not edited.
3. **The verifier checks both tables.** It checks the tie-exact panel against its own
   tie-exact recomputation (pandas residuals rounded to 12 decimals, scipy) within 1e-9. It
   checks the stored panel against the scorer's code path within 1e-12, a reproduction check
   rather than an independent one.
4. **Nothing else changes.** No A25 reading rule, contrast, interval, prediction or other
   table moves.
5. **The run then resumes:** the record is regenerated, the verifier runs in full, and the
   snapshot is built.

**Not chosen:**

- **(b)** Keep the stored panel as the reported one, with the verifier's cue tolerance
  loosened to 1e-2.
- **(c)** Drop the RAVDESS and CREMA-D panels and report only VoiceMOS's.

## A25 correction 1 applied -- 15 Oct 2026

**The table.** `python -I src/tds_a25_cuecheck.py write` wrote
`outputs/final/results/a25_cue_panel_tie_exact.csv` (sha256
`54045a7b5e0034e569cbd177706c5ae854662d059a467c1e75e403ac4d343828`).

**The checks behind it** (`outputs/final/a25/verification/cue_panel_tie_exact_meta.json`), all
five passed before it was written:

- With the rounding switched off, its panel function is `tds_a25.cue_panel` bit for bit and
  gives back the stored table.
- The tie-exact panel keeps the stored layout, rows, counts and NA pattern; no cell is NA.
- It equals the diagnosis's scipy computation within 1e-12.

**How far it moves from the stored panel**, as the diagnosis said:

- **VoiceMOS:** at most 3.0e-05; 1 of 40 cells changes at the fourth decimal (sad x spectral
  flux).
- **RAVDESS:** at most 5.9e-03; 61 of 64 cells change.
- **CREMA-D:** at most 2.6e-05; 4 of 48 cells change.

**What reads it now:**

- `tds_record.py` reports it (the VoiceMOS table in `outputs/tds/RECORD.md`, beside the one
  stored cell that moves).
- `verify_tds_record.py` checks it against its own tie-exact recomputation, and checks the
  stored panel against the scorer's code path.

**What follows.** The full verifier's output goes to `outputs/tds/verify.log`. The snapshot
is built from this state only once that output ends `TDS RECORD VERIFIED`.

# A26 — the A21 test on the VoiceMOS development partition, recorded 20 October 2026 BEFORE any development row is predicted or scored

Status: FROZEN on 20 October 2026 at 22:16. Approved by the authors on 20 October 2026 as drafted, with T − (U+E) and INT − T reported beside the primary contrast; they chose to run it now.

## What this entry is

It adopts the authors' proposal of 20 October 2026 ("My proposed A26 experiment") as one bounded experiment, specified exactly below. It repeats the registered A21 test, with nothing selected anew, on the only partition with VoiceMOS EMOS labels that no analysis of A20 to A25 has scored. A20 to A25 are unchanged; nothing in them is re-run, re-tuned or reinterpreted.

**Hypothesis.** Emotion-dependent acoustic weights improve within-target EMOS ranking over a shared acoustic mapping with emotion-specific offsets on the VoiceMOS development partition.

## The development partition and its status, stated before scoring

- 2,731 utterances from 13 systems with all five intended emotions (`vmc2026-track2/sets/dev.scp`; emotions from `vmc2026-track2/metadata.csv`). sys012 supplies 1,500 of them (54.9%). The four systems absent from training supply 1,607; the nine that occur in training supply 1,124. 19 of its 21 speakers occur in training, and 96.1% of its utterances share a transcript with a training utterance (metadata audit made while drafting, outside the verified record).
- **Not untouched: "partly consulted during development".** Its labels were used before this entry, in four ways:
  1. July 2026: development-leaderboard scores, computed by the organizers on these labels, guided the challenge design, including the decision to read EMOS from the categorical head;
  2. August 2026: our own scorer was validated against `dev_with_labels.csv`; it reproduced the leaderboard scores of the official baseline and of our final development submission exactly (project notes; the scripts were deleted on 19 August);
  3. 15 October 2026: `src/tds_audits.py` read the file for its identifier column (count audit), and the record hashed it;
  4. 20 October 2026: a format check displayed the header and one row (sys001-spk012-utt183: QMOS 1.75 and the start of its category fractions, not its EMOS); disclosed in `paper/long_form_spl_draft/review_log.md`, item C1.

  None of these uses touched the frozen-encoder features, the pipeline, the read-outs or their penalties, which A21 chose on training rows only.
- The label file is the one the record hashed on 15 October 2026 (SHA-256 `b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e`, `outputs/tds/MANIFEST.md`); `hash` refuses to run if it differs.

## Exactly what runs

- **Representations.** A21's frozen WavLM Base+ (hidden state 7) and HuBERT Base (layer average) features: mean and standard deviation over frames, z-scored, PCA to 256, z-scored, with every statistic from the 12,746 training rows (`outputs/tds/phase2/pipeline.json`). The development features are extracted by A21's own function (`tds_frozen_feats.pooled`) from the same 16 kHz cache, and only after the extraction has reproduced five rows of A21's evaluation dump.
- **Read-outs.** U+E, T and INT, refitted on the 12,746 training rows with the penalties A21 selected (`outputs/tds/phase2/linear_selected.csv`). There is no nonlinear read-out, no recognizer and no new feature family. Nothing is selected or tuned on development data.
- **Metric.** `R_target` with A21's definition and eligibility rule: an emotion counts with at least 30 utterances and more than five distinct label values.
- **Uncertainty.** One paired hierarchical bootstrap, shared by every read-out and both encoders: systems are drawn, then utterances within each drawn system, and each drawn copy of a system is its own cluster. B = 4,000, `RandomState(0)`, with a fresh stream for each subset; 95% percentile intervals.
- **Primary statistic.** Δ̄, the mean over the two encoders of `R_target`(INT) − `R_target`(U+E), on all 2,731 development utterances.
- **Reported beside it, unable to change the result:** each encoder's own contrast; the same contrasts without sys012 (1,231 utterances, 12 systems); T − (U+E) and INT − T.

## Reading rule, fixed now

This is A21's gate, with a name for every outcome:

- **SUPPORTED** if the lower end of Δ̄'s interval is above zero;
- **INCONCLUSIVE** if Δ̄ is positive but its interval includes zero;
- **NOT SUPPORTED** if Δ̄ is not positive and its interval includes zero;
- **REVERSED** if the interval lies below zero;
- **NOT A RESULT UNDER THE RULE** if any correlation is undefined or B differs from 4,000.

"Consistent with A21" means SUPPORTED. The view without sys012 and the secondary contrasts are reported whatever they show, and none of them can rescue or sink the primary result.

## Order, hashing and who runs what

1. **Done before freezing** (20 Oct): `rows` and `verify`; see "Pre-freeze outcome".
2. **Freeze:** after the authors approve, the status line reads FROZEN and this text is appended to `voicemos_spl_plan_amendments.md`.
3. **`features`** (GPU, about two minutes), **`predict`** and **`dryrun`** (the scoring path on synthetic labels drawn without the audio). No development label is read.
4. **`hash`:** `outputs/final/a26/HASHES_A26.md` is appended to the amendment log.
5. **`score`, once:** it recomputes every hash, reads the development labels and writes `outputs/final/a26/A26_RESULTS.md`. A second run is refused.
6. **Afterwards:** an A26 outcome in the amendment log, reported whichever way it fell. The working manuscript (`paper/spl_working_draft/`) gains one result row (A26 on all systems and without sys012) and a short discussion. A20 to A25, their record and the long draft stay unchanged.

## Pre-freeze outcome (20 Oct)

- **`rows`:** 2,731 unique identifiers, 13 systems and five emotions, none shared with training or evaluation; 1,500 from sys012.
- **`verify`** (`outputs/final/a26/verify_a26.md`): A21's read-outs, refitted on the training rows, re-predict the evaluation rows within 8.9e-16 of A21's saved predictions. This scorer, run on A21's evaluation predictions and labels, reproduces A21's 18 `R_target` contrasts within 1.4e-16. No development label was read.

## What it cannot establish

- **Not blind or untouched:** the partition was partly consulted during development (see above). A SUPPORTED result is a second evaluation partition, not a fresh confirmation; a negative result counts against the generality of A21 and is reported as such.
- **Not independent of the evaluation set in kind:** same task, corpus family and listener pool; 9 of 13 systems and most transcripts overlap training; and sys012 dominates this partition as sys010 dominates the evaluation set.
- **One bounded test:** nothing is added, re-run or tuned if it falls short.

## A26 hashes, written 2026-10-20 22:20 before `score`

SHA-256 of every file `score` reads or depends on. `score` recomputes each one and refuses to run if any differs. The development label file's hash equals the one the record wrote on 15 October 2026 (`outputs/tds/MANIFEST.md`).

| file | sha256 |
|---|---|
| `outputs/final/a26/A26_protocol.md` | `2dea515464fbb353cccc3c222a210b78d58b2cef328f03828d3fd565c082638a` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/tds_frozen_feats.py` | `c6d7d2586aa2f6e1dec9583de5c526db9396b8f2041698744be50dad88413ee8` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/tds/phase2/pipeline.json` | `4c09c3c8e321090c61833e5fd89f99665043f40c936add61f4c3de33717c87cb` |
| `outputs/tds/phase2/linear_selected.csv` | `dce36ec92f98c94bfbcaa0f0d1b63c0f8e492dcb86ad384752e71068abd1344e` |
| `outputs/tds/frozen_feats/wavlm_train.npy` | `63ddd8cd525a735a46da83e6ad7910af8b86bc982369e092445ec2ce74a4bd34` |
| `outputs/tds/frozen_feats/hubert_train.npy` | `43568053f63d9ce8d33ec52663ebc87c5e950b9798d64ede90d271f634d15a47` |
| `outputs/tds/frozen_feats/wavlm_meta.json` | `cdd1937fe012abc06a11954b3bdbfc0e1e12674a4b2deb8b065107db7b566b72` |
| `outputs/tds/frozen_feats/hubert_meta.json` | `b80e2a47959e1f71aceee97d516acdf5e59797257fc916c0856024b1190cc66b` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `vmc2026-track2/sets/dev.scp` | `8e49984aeac9fa114ab16cd2b2c7427d53e3de4755f8f6993a8f96ff234b2cfc` |
| `vmc2026-track2/metadata.csv` | `b93a107b5ca53ab7920091212624350f18eb0d57caabd79f4e3d7e95d3dab8b2` |
| `work/wav16k.npy` | `9397f73cb11564d66ea90ab4940ae3c9356d49c8338f41668e1806e117624633` |
| `work/wav16k_index.csv` | `feafa4c58b5b553547f778c7f37c788c1c553e6f8eb67caf0179b40b94b8234a` |
| `outputs/final/a26/dev_rows.csv` | `dda38f9d7e641e7dcd92700ebd937db0c0013b0704ed9fb27a4895468b02f6b8` |
| `outputs/final/a26/verify_a26.md` | `c8795c732d6f6a6f2ce1a74d6bf0fad92fdcfa47074b36a8c7128b4b95ba7b5d` |
| `outputs/final/a26/dryrun_synthetic_labels.md` | `1bae36dfc84d2c27e6ec5d562dee922e695d636220730564ad974051c53bc2ba` |
| `outputs/final/a26/frozen_feats/wavlm_dev.npy` | `6a2d27febc8aa84eb01ccc0ac93630c6149f2f278307a6ac813f49b8d7cf747c` |
| `outputs/final/a26/frozen_feats/hubert_dev.npy` | `d21f3dac9e954fce02d40fcd26036b9d3b4a15befa8e801546c049a35b0adeeb` |
| `outputs/final/a26/frozen_feats/wavlm_meta.json` | `f12a6eca95f0113abb6f08f22ba720a82dbddac9699a253d045a8dfda8348b83` |
| `outputs/final/a26/frozen_feats/hubert_meta.json` | `e2425917019a21be17e40b7bb209f6c032c90521bd93aff16029f38ce1497875` |
| `outputs/final/a26/preds/wavlm_dev_preds.csv` | `936f59c9650893ded573b51a598690007e34cbf0174dbcd9b2a25bdbb71bebe0` |
| `outputs/final/a26/preds/hubert_dev_preds.csv` | `d74011c89ec4378e34c308d149bd7eb143f16191e834f7a4c68e2d8c8b2048d1` |
| `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv` | `b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e` |

## A26 outcome -- 20 Oct 2026

Scored once, after the hashes above were appended (hashes 22:20; `score` wrote
`outputs/final/a26/score.lock` at 22:20:44, before it read the labels, and finished at 22:21
local time). A second `score` was refused afterwards ("refused: A26 is scored once, and it has
been scored"). Generated record: `outputs/final/a26/A26_RESULTS.md`, with `contrasts.csv` and
`scores.csv` beside it; every number below is copied from them or, for the evaluation set, from
`outputs/tds/phase2/PHASE2_RESULTS.md`.

**SUPPORTED under A26's rule, which is A21's gate.** `Delta_bar = +0.2308 [+0.1782, +0.3197]`
on all 2,731 development utterances, positive in every one of the 4,000 replicates. No
correlation was undefined in any read-out, subset or replicate, and all five emotions were
eligible in both subsets.

`INT - (U+E)`, paired 95% interval:

| view | WavLM | HuBERT | encoder mean |
|---|---:|---:|---:|
| `R_target`, all 13 systems -- the rule | +0.2078 [+0.1582, +0.3259] | +0.2538 [+0.1883, +0.3291] | **+0.2308 [+0.1782, +0.3197]** |
| `R_target`, without sys012 (1,231 utterances, 12 systems) | +0.2357 [+0.1686, +0.3537] | +0.2356 [+0.1719, +0.3426] | +0.2356 [+0.1741, +0.3426] |

`R_target` on the development utterances:

| subset | encoder | U+E | T | INT |
|---|---|---:|---:|---:|
| all systems | WavLM | 0.3594 | 0.5694 | 0.5672 |
| all systems | HuBERT | 0.3066 | 0.5605 | 0.5603 |
| without sys012 | WavLM | 0.4542 | 0.6858 | 0.6899 |
| without sys012 | HuBERT | 0.4665 | 0.6978 | 0.7021 |

What else the record shows, good and bad:

- `T - (U+E)` is +0.2319 [+0.1786, +0.3150] on the encoder mean and `INT - T` is
  -0.0012 [-0.0030, +0.0091] (+0.0042 [-0.0016, +0.0109] without sys012). As on the evaluation
  set and the acted corpora, the gain is that of emotion-specific weights; partial pooling is
  not distinguished from fully separate maps.
- Removing the dominant system did not shrink the contrast (+0.2356 without sys012), unlike the
  evaluation set, where it fell from +0.3483 to +0.1459 without sys010. There, sys010 mainly
  lowered U+E's `R_target` (0.3048 and 0.2915 with it, 0.5126 and 0.5140 without); here every
  read-out's `R_target` is lower with sys012 than without it, T and INT as well as U+E. The view
  is secondary and cannot change the result; per-system values are not in the record.
- The interval is narrower than the evaluation set's (+0.0949 to +0.4454), with as many
  utterances (2,731) and a dominant system of the same size (1,500 utterances, 54.9%). The
  record holds nothing that would show why.
- Against the evaluation set, T and INT rank lower on all systems (0.5603 to 0.5694, against
  0.6434 to 0.6467) and U+E about as well (0.3066 and 0.3594, against 0.2915 and 0.3048).
- Status, unchanged by the result: the partition was partly consulted during development (the
  four uses listed in the protocol above); 9 of its 13 systems and 19 of its 21 speakers occur in
  training, and 96.1% of its utterances share a transcript with a training utterance. A26 is a
  second evaluation partition under a rule fixed in advance, not a blind or prospective
  confirmation.

Nothing else was run, re-run or tuned; A20 to A25 and their record are unchanged.

Line endings: the A26 protocol and hash entries above were first appended with LF endings to
this CRLF file. Before this entry was written they were converted to CRLF, with their text
unchanged; the 237,994-byte prefix listed in `outputs/tds/MANIFEST.md` still hashes to its
listed value.

# A27 — post-hoc diagnostics on saved predictions, recorded 20 October 2026 BEFORE any of their results is computed

Status: FROZEN on 20 October 2026 at 23:51, by the assistant on the first author's permission to run the plan as written; not reviewed by the coauthors.

## What this entry is

On 20 October 2026 the first author asked for `VoiceMOS_SPL_Posthoc_Analyses_and_Revision_Plan.docx` (repository root) to be carried out, and gave permission to run everything it specifies ("anything written to run just, i have permission"). The assistant wrote this entry from the plan and froze it on that permission. No coauthor has reviewed this text.

This entry is one bounded round of post-hoc diagnostics. It answers three alternative explanations of the primary contrast INT − (U+E):
1. unseen systems;
2. system × emotion structure;
3. text, on VoiceMOS and on the acted corpora.

It also audits the plurality-tie rule behind the manuscript's 37.3% figure. Every number comes from saved predictions. Nothing is refitted, retuned or reselected; no eligibility threshold is changed; A20 to A26 and their record stay unchanged. **The whole entry is post hoc**: every label it reads has been scored before. None of its results can change a primary result.

## Labels and their status

- **VoiceMOS evaluation set:** previously inspected. Its labels were scored by A21 and the post-hoc analyses A23 to A25.
- **VoiceMOS development partition:** partly consulted during development, and scored once by A26. **A27 reads its label file a second time**, through the same columns (`wavID`, `eMOS`). It first checks that the file still has A26's hash (`b184126e…`). A26's registered result is not recomputed or replaced; A27's development numbers are post hoc.
- **RAVDESS and CREMA-D:** the listener recognition rates A22 built and scored.
- **Training EMOS:** `outputs/spl/probe_feats/train_rows.csv`. This is training data, used only for the transcript × emotion prior of Block 3A.

## Inputs (all saved before this entry)

- **Predictions:**
  - evaluation set: A21's U+E, T and INT predictions (`outputs/tds/phase2/preds/`);
  - development partition: A26's (`outputs/final/a26/preds/`);
  - acted corpora: A22's outer-fold linear predictions (`outputs/tds/phase4/preds/*_linear.csv`).
- **Metadata:** system, speaker and transcript from the challenge metadata. Natural speech is identified from the organizers' ESD and DailyTalk mapping files, which name only sys006 (ESD) and sys001 (DailyTalk). No published source maps the other anonymized IDs, including sys010 and sys012, to a synthesis method, so they are reported as anonymized synthetic systems.

## Block 1: unseen systems

**Question.** Does INT − (U+E) in `R_target` stay positive on systems absent from training? This is different from removing only the dominant system.

- **Subsets.** For each VoiceMOS partition, the systems absent from the 12,746 training rows give three subsets:
  - (i) all unseen systems;
  - (ii) the dominant unseen system alone (sys010 on the evaluation set, sys012 on the development partition);
  - (iii) the other unseen systems.
- **Metric.** A21's `R_target` and eligibility: an emotion counts with at least 30 utterances and more than five distinct labels. No threshold is lowered. An emotion that fails the rule is reported as unavailable. A subset with no eligible emotion is reported as unavailable, with its counts.
- **Uncertainty.** A21's paired hierarchical bootstrap (`tds_phase1.boot`): systems, then utterances; B = 4,000; `RandomState(0)`, with a fresh stream for each subset. For subset (ii), the system draw is fixed and only utterances are resampled. With four unseen systems, the intervals for (i) rest on very few clusters, and are to be read with that in mind.
- **Reported.** The utterance and system counts; per-emotion counts and the eligible emotions; `R_target` of U+E, T and INT; and INT − (U+E) per encoder and for the encoder mean (the mean taken inside each replicate).

## Block 2: system × emotion coverage and scores

- **Coverage.** One row per system and partition:
  - membership: in training or not, natural or synthetic, dominant or not;
  - counts: utterances, observed emotion cells, eligible cells (at least 20 utterances and more than five distinct labels, A21's macro-cell rule), and utterances retained;
  - for every cell, whether it was excluded and why (too few utterances, or five or fewer distinct labels);
  - undefined model correlations, counted separately.
- **Per-system scores.** Each system's macro-cell SRCC of U+E, T and INT is the mean of the cell Spearman over its eligible cells. Its INT − (U+E) gets the same bootstrap, restricted to the system, so only utterances are resampled. These are the per-system, within-emotion values the manuscript said it lacked for sys010.
- **Partition views.** The macro-cell INT − (U+E) is reported with all systems and without the dominant system, for each partition. The evaluation-set views must reproduce A21's recorded macro-cell contrasts (`outputs/tds/phase2/contrasts.csv`) to rounding error, or `score` stops.

## Block 3A: transcript × emotion prior on VoiceMOS

**Question.** Does the contrast remain after controlling for a simple transcript × emotion mean estimated from training data? This addresses one text-related alternative explanation, not all lexical effects.

- **Prior.** p(t, e) is the mean training EMOS of the training utterances with transcript t and intended emotion e. Transcripts are compared under the drafting audit's rule: lowercase, punctuation other than apostrophes removed, whitespace collapsed. On these data that rule matches exactly the same pairs as exact string matching.
- **Coverage.** The diagnostic uses only held-out utterances whose transcript × emotion pair occurs in training. The pre-freeze audit found 2,630 of 2,731 evaluation utterances (150 of 186 pairs) and 2,624 of 2,731 development utterances (150 of 188 pairs).
- **Statistics, on exactly the covered utterances.**
  - (a) **Unadjusted:** `R_target` of each read-out, with A21's eligibility rule.
  - (b) **Adjusted:** within each eligible emotion, the partial Spearman correlation of the outcome with each read-out's prediction, controlling for p:
    `rho(y, yhat | p) = (r_y,yhat − r_y,p · r_yhat,p) / sqrt((1 − r_y,p²)(1 − r_yhat,p²))`,
    computed from Spearman correlations with average ranks. This adjusts both the outcome ranks and the prediction ranks for the prior. It is an evaluation calculation, not a refit.
  - The contrast is the mean over eligible emotions of the read-outs' values, INT minus U+E: per encoder, and for the encoder mean inside each replicate.
- **Labels.** Statistic (b) is labelled a difference in partial Spearman correlations. It is never called `R_target`.
- **Uncertainty.** The same hierarchical bootstrap on the covered subset (B = 4,000, `RandomState(0)`, one stream per partition). Eligibility is re-derived inside each replicate.

## Block 3B: sentence cells inside the acted-corpus folds

**Question.** Does the contrast remain when clips are compared only with clips of the same intended emotion and the same sentence, inside the existing held-out folds?

- **Cells.** A cell is outer fold × intended emotion × sentence. The sentence is the RAVDESS statement field or the CREMA-D sentence code. A22's eligibility is kept: at least 10 clips and more than five distinct rates. The pre-freeze count rule leaves:
  - RAVDESS: 84 of 96 cells. Neutral has 8 clips per sentence in every fold and drops out.
  - CREMA-D: all 504 cells.
  The rate part of the rule is applied at scoring.
- **Statistic.** Inside each fold and emotion, INT − (U+E) is averaged over the eligible sentence cells, using only cells where both read-outs are defined. The result is then averaged over the emotions that have such a cell, and then over folds.
- **Same-row comparison.** A22's within-emotion statistic is recomputed inside folds on exactly the retained clips, meaning the clips in observed-eligible cells. The full-data A22 value is quoted from the record beside it. A smaller sentence-controlled estimate would not by itself show that sentence identity explained the original result: smaller cells, changed coverage and noisier correlations also move it.
- **Uncertainty.** A22's paired actor bootstrap stratified by fold (`tds_external.fold_boot`): whole actors are resampled within each fold, with all their clips. B = 4,000; `RandomState(0)`, with a fresh stream for each corpus. Both statistics are scored on the same replicates, and eligibility is re-derived inside each replicate, as in A22.

## Plurality ties

The 37.3% figure ("the intended emotion equals the category most listeners chose") is `target_plurality_agreement` = 0.37276 in `paper/spl_numbers.csv`. It comes from `src/spl_coverage_audit.py`, where `argmax` over the categories (Neutral, Angry, Happy, Sad, Surprise) breaks a tie in favour of the first category. `score` reproduces the figure and counts three things: the utterances whose top fraction is tied, those ties that involve the intended emotion, and the agreement range obtained by counting every tie as a miss or as a hit. No new tie rule is adopted.

## Reporting commitments

- Every result is reported, including negative, inconclusive, undefined and unavailable ones, together with coverage and the reason for each unavailable statistic.
- No threshold is lowered and nothing is refitted after an outcome is seen.
- No diagnostic replaces a primary result.
- **Interpretation is limited.**
  - The unseen-system subsets are dominated by one system each, so a positive aggregate would not establish broad generalization to unseen systems.
  - A positive adjusted contrast in 3A supports only "the advantage remains after controlling for a simple transcript × emotion mean estimated from training data". It does not show independence from lexical content or generalization to unseen sentences.
  - A positive 3B supports only the same statement for sentence cells inside the folds.
- The manuscript names these analyses scientifically, and its new results table gives coverage, metric, contrast and interval.

## Order

1. **Done before freezing:** the label-free audit (`python src/tds_a27.py audit`, `outputs/final/a27/prefreeze_audit.md`).
2. **Freeze:** this text, with its status line set to FROZEN, is appended to the amendment log.
3. **`dryrun`:** every block on synthetic labels drawn without the audio (seed 27).
4. **`hash`:** `HASHES_A27.md` is appended to the log.
5. **`score`, once:** it writes `outputs/final/a27/score.lock`, then the results and `A27_RESULTS.md`. A second run is refused.
6. **Outcome entry:** appended to the log whichever way the results fall.

## What it cannot establish

- Every label here was scored before, so nothing here is confirmatory.
- The two unseen-system subsets are dominated by sys010 and sys012. The other unseen systems contribute about a hundred utterances in each partition, mostly neutral, and at most one emotion can meet the eligibility rule.
- The transcript prior captures one text effect, a mean per transcript and emotion. The sentence cells control sentence identity only inside folds whose sentences all occur in training.

## A27 hashes, written 2026-10-21 00:06 before `score`

SHA-256 of every file `score` reads or depends on; `score` recomputes each and refuses to run if any differs.

| file | sha256 |
|---|---|
| `outputs/final/a27/A27_protocol.md` | `092c5db8f4009eb92c203c482ceebd436039b091cdb93c84d0f97b566a4320c1` |
| `src/tds_a27.py` | `236b23e67853b8c500a9a6f1e6c0f2c47d1a87d6505ecdedb0e482f9df8c45b9` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/tds/phase2/contrasts.csv` | `3576595a266b64b90bad5b4e5c60c60e1f2bf50fb623a7e34574324b459c3ea5` |
| `outputs/tds/phase5/contrasts.csv` | `103bc042ce70e1d4b59bb478dcf5ba6a48cf5e679aa99261ca2bbb38e2ac5321` |
| `outputs/final/a26/dev_rows.csv` | `dda38f9d7e641e7dcd92700ebd937db0c0013b0704ed9fb27a4895468b02f6b8` |
| `vmc2026-track2/metadata.csv` | `b93a107b5ca53ab7920091212624350f18eb0d57caabd79f4e3d7e95d3dab8b2` |
| `vmc2026_track2_eval_phase_distro/metadata.csv` | `ecdf1a83055d7807796770e5f7fddda53c233ba5b59edf6a039914cdd2f29af1` |
| `vmc2026-track2/ESD_utts_train_dev.csv` | `4dd9b647ea973b0d7847be96910783d2ba485d587068f6d4def5074764c41248` |
| `vmc2026-track2/DT_utts_train_dev.csv` | `0361872e33f77d23bf20fc1e499373c9991a8d6a14ddb1938f4118d7b159795d` |
| `vmc2026_track2_eval_phase_distro/ESD_utts_eval.csv` | `56d023d525d5c17f4f553c8770f5d57a880b923175ecda2d6d3379f99d85361a` |
| `vmc2026_track2_eval_phase_distro/DT_utts_eval.csv` | `fb37b2bf47d22c164564161b8896c2666786ce220a83d1c4289a20338701fbc4` |
| `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv` | `b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e` |
| `eval_GT_labels.csv` | `d3a1bb9510197c54e3f790e48f17b7580229b86ea87057af4db1dadafd8435f1` |
| `outputs/final/a27/prefreeze_audit.md` | `b139c036b954ef89fc305e62f980645eb3fe395f87dba6b06de5a6656ea84756` |
| `outputs/final/a27/dryrun/DRYRUN.md` | `8c70a962763d8d41eeb266b317ca9620d66f17131a2f554e675f8afce1df6e68` |
| `outputs/tds/phase2/preds/wavlm_preds.csv` | `bd38c81e58f0c2e9c3dd99c2eeab67a716146242f2c7bd08148f6d4bc82f6dca` |
| `outputs/tds/phase2/preds/hubert_preds.csv` | `90902c6c9503127db923e555b236c29d5ed9df588cde7cc786c273d5b00d0d04` |
| `outputs/final/a26/preds/wavlm_dev_preds.csv` | `936f59c9650893ded573b51a598690007e34cbf0174dbcd9b2a25bdbb71bebe0` |
| `outputs/final/a26/preds/hubert_dev_preds.csv` | `d74011c89ec4378e34c308d149bd7eb143f16191e834f7a4c68e2d8c8b2048d1` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/tds/phase3/labels/labels_cremad.csv` | `7e04efa781f44bdf24d44ba09a9efeefec5288dd3032359f17b60805229cfdfe` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |

## A27 outcome -- 21 Oct 2026

**Timeline.** Frozen 20 Oct at 23:51. The first `dryrun` stopped on a bug in the script: it also compared the synthetic-label macro-cell views with A21's record. The comparison now runs only in `score`, where the protocol puts it. The second `dryrun` passed: 44 encoder-mean contrasts on null labels, none with an interval excluding zero (23:55 to 00:05). The hashes of 31 files were taken on 21 Oct at 00:06 and appended above. `score` ran once from 00:06, writing `score.lock` before it read any label; a second run is refused.

**Development labels.** `score` read the development label file for the second time, after checking A26's hash. The separate verifier below read it a third time.

**Record.** The generated record is `outputs/final/a27/A27_RESULTS.md` with `results/*.csv` and `results/plurality_ties.json`. Every number below is copied from them.

**Post hoc throughout; no primary result changes.**

### Block 1: systems absent from training, INT - (U+E) in R_target, encoder mean

| partition | subset | utterances | eligible emotions | INT - (U+E) |
|---|---|---|---|---|
| evaluation | four unseen systems | 1,601 | all five | +0.4465 [-0.1917, +0.4879] |
| evaluation | sys010 alone | 1,500 | all five | +0.4548 [+0.4044, +0.5019] |
| evaluation | the other three | 101 | neutral only | +0.0204 [-0.3431, +0.4018] |
| development | four unseen systems | 1,607 | all five | +0.2211 [+0.1670, +0.5419] |
| development | sys012 alone | 1,500 | all five | +0.2059 [+0.1515, +0.2594] |
| development | the other three | 107 | neutral only | +0.4049 [+0.1711, +0.6277] |

On the dominant unseen systems, U+E hardly orders utterances within an emotion:
- sys010: `R_target` 0.0964 (WavLM) and 0.0971 (HuBERT), against 0.5435 to 0.5585 for T and INT;
- sys012: 0.0206 and -0.0139, against 0.2090 to 0.2111.

The interval for the evaluation set's four unseen systems includes zero because resampling four systems lets replicates omit sys010.

### Block 2: system x emotion cells

- **Cells.** 45 eligible cells in each partition, 40 without the dominant system. Every excluded cell (9 evaluation, 8 development) failed on size alone.
- **Per system.** The encoder-mean macro-cell INT - (U+E) is positive for 12 of the 13 evaluation systems with an eligible cell and for all 13 development systems.
  - sys011 has no eligible cell.
  - sys002 on the evaluation set is negative, -0.2914 [-0.7091, +0.1287], from one cell.
  - Intervals include zero only for unseen systems with one eligible cell: evaluation sys001, sys002 and sys008; development sys002 and sys008.
- **Partition views:**
  - evaluation, all systems: +0.3037 [+0.2091, +0.3751], which reproduces A21 with a largest difference of 8.3e-17;
  - evaluation, without sys010: +0.2849 [+0.1883, +0.3638];
  - development, all systems: +0.3343 [+0.2489, +0.4132];
  - development, without sys012: +0.3504 [+0.2514, +0.4311].

### Block 3A: training transcript x emotion mean held fixed, encoder mean

- **Evaluation:** 2,630 covered utterances, 150 of 186 pairs. Unadjusted +0.3533 [+0.1164, +0.4460]; difference in partial Spearman +0.3123 [+0.0544, +0.4038].
- **Development:** 2,624 covered utterances, 150 of 188 pairs. Unadjusted +0.2222 [+0.1627, +0.3017]; partial +0.1931 [+0.1066, +0.2633].
- No correlation was undefined.

### Block 3B: sentence cells inside the acted-corpus folds, encoder mean

- **RAVDESS:** 76 of 96 cells eligible, keeping 1,216 clips from 24 actors. The 12 neutral cells failed on size and 8 more (calm 6, fearful 2) on rate variety.
  - Sentence cells: +0.1090 [-0.0057, +0.1597].
  - Within emotion on the same clips: +0.1101 [+0.0425, +0.1504].
  - A22 on all clips: +0.1117.
- **CREMA-D:** 499 of 504 cells eligible (5 failed on rate variety), keeping 7,362 clips from 91 actors.
  - Sentence cells: +0.0982 [+0.0653, +0.1276].
  - Within emotion on the same clips: +0.1646 [+0.1445, +0.1850].
  - A22 on all clips: +0.1664.

### Plurality ties

504 of the 2,731 evaluation utterances have a tied top category, and 308 of those ties involve the intended emotion. The recorded 37.3% (0.37276, reproduced) gives each tie to the first category in a fixed order. Counting every tie as a miss gives 33.4%; counting every tied intended emotion as a hit gives 44.6%. The manuscript now gives the range, and no new tie rule is adopted.

### Verification

`src/verify_a26_a27.py` passed 16 of 16 checks on 21 Oct (log `outputs/final/a27/verify_a26_a27.log`). It uses scipy and pandas and no scorer code. It recomputed:
- A26's 12 `R_target` values and 6 INT - (U+E) contrasts;
- A26's paired hierarchical bootstrap, by replay: all 6 intervals match within 1.1e-16;
- the transcript and speaker audit;
- A27's block 1 values, block 2 eligible cells and per-system macro-cell values, block 3A coverage and partial-correlation contrasts, block 3B sentence-cell contrasts, and the plurality figure.

Its first run stopped on a bug in the verifier: pandas read `.clip` as a method. It was fixed and run again. A27's intervals come from the existing bootstrap functions and were not replayed.

### Reading

1. **Unseen systems.** The contrast held on each dominant unseen system alone, with utterances resampled, and on the development partition's four unseen systems together. On the evaluation set's four, the interval includes zero. The other unseen systems give neutral-only estimates. Transfer to unseen systems beyond sys010 and sys012 is not shown.
2. **System x emotion cells.** Within these cells, ordering between systems cannot contribute, and the contrast stays above zero in both partitions, with and without the dominant system. sys010 supplies 5 of the 45 evaluation cells, and removing them leaves +0.2849, so the macro-cell result is not mostly sys010's.
3. **Transcript prior.** Holding the training transcript x emotion mean fixed lowers the contrast by about 0.04 (evaluation) and 0.03 (development), and both intervals stay above zero. This does not show independence from lexical content.
4. **Sentence cells.** On RAVDESS the estimate is unchanged, but its interval now includes zero. On CREMA-D the estimate falls from +0.1646 to +0.0982 on the same clips and stays above zero. Emotion-by-sentence differences may explain part of the acted-corpus contrast, but smaller cells and noisier correlations also lower such estimates, so the record cannot apportion the drop.

Nothing else was run, re-run or tuned. A20 to A26 and their record are unchanged.

# A28 — revision-time reporting quantities after Paula's review, recorded 29 October 2026 BEFORE anything under it runs

Status: FROZEN on 29 October 2026 at 01:09. Approved by Md Raihan on 29 October 2026 ("approve A28, do the label-free prep now") as drafted in `outputs/revision/A28_draft.md`, with every open choice at its default. Written and frozen by the AI assistant at that instruction. The label-free steps run now; `score` waits for the human audit.

## What this entry is

Paula's review of 23 October 2026 (35 notes) and her follow-up message ask for two changes. Results should be reported as "mean (standard deviation)" rather than as confidence intervals. The letter should also show ordinary utterance-level correlation and MAE/RMSE on the 1–5 EMOS scale (note 16). `VoiceMOS_SPL_Revision_Checklist_v2.md` (Stages 2 and 3) turns these into computations.

This entry fixes those computations before they run. It is not a new hypothesis test. It re-summarises archived results, with an SD in place of the interval, and adds the conventional metrics. Nothing in A20 to A27 is re-run for a new decision, re-tuned or reinterpreted. The A21 and A26 decisions stand on their archived intervals.

## Choices, settled at approval

1. **Timing.** `predict`, `dryrun` and `hash` run now. `score` runs after the human audit (v2 Stage 1). It refuses while `outputs/revision/audit/independent_human_audit.md` reads "Status: NOT STARTED", unless it is given `--before-audit`; any such override is recorded in the outcome entry.
2. **Development labels.** The sixth read of `dev_with_labels.csv` is approved, at `score` only. The human auditor's own read is logged separately.
3. **Which SDs.** An SD is written for every replayed row: each encoder and the encoder mean of every contrast listed under Part 2. The letter draws on the 22 values of `outputs/revision/results/letter_values.csv` and on the per-encoder rows of the two without-dominant-system VoiceMOS contrasts.
4. **SDs for the practical metrics.** Yes.
5. **Clipping.** No clipped variant is computed.
6. **SD unit.** The paired-bootstrap SD. If Paula prefers an SD across outer folds for the acted corpora, that needs a dated addition. (The per-fold values are already saved in `outputs/tds/phase5/per_fold.csv`.)

## Exactly what runs

### Part 1 — U on the development partition (no held-out label)

A26 fixed U+E, T and INT, so the 16 metric cases of Part 3 lack U's development predictions.
- Each encoder's state comes from `tds_a26.fitted`: A21's pipeline (`outputs/tds/phase2/pipeline.json`) and the four linear read-outs, refitted on the 12,746 training rows.
- U is predicted on A26's development features (`outputs/final/a26/frozen_feats/`) at A21's training-selected penalty: WavLM α = 1, HuBERT α = 10⁴ (`outputs/tds/phase2/linear_selected.csv`).
- Checks before use: the same state reproduces A21's saved evaluation predictions of U, U+E, T and INT, and A26's saved development predictions of U+E, T and INT, each to within 1e-9.

### Part 2 — bootstrap SDs by exact replay

No replicate array was saved, so every listed contrast's original bootstrap is rerun: the same function, the same rows in the same order, the same prediction columns in the same order, `RandomState(0)` and B = 4,000.

| archived rows | rows | prediction columns, in order | function |
|---|---|---|---|
| A21, `outputs/tds/phase2/contrasts.csv` | the 2,731 evaluation rows in `eval_rows.csv` order; all systems, and without sys010 (a fresh stream) | per encoder, the eight columns of `outputs/tds/phase2/preds/{encoder}_preds.csv` | `tds_phase1.boot` |
| A26, `outputs/final/a26/contrasts.csv`, and A27's development macro-cell rows, `outputs/final/a27/results/b2_con.csv` | the 2,731 development rows in `dev_rows.csv` order; all systems, and without sys012 | per encoder, U+E, T and INT of `outputs/final/a26/preds/` | `tds_phase1.boot` |
| A25.1, VoiceMOS rows of `outputs/final/results/a25_scores.csv` | the evaluation rows, all systems | per encoder U, U+E, T and INT; per encoder REC-I and REC-L; the four eGeMAPS read-outs | `tds_phase1.boot` |
| A22, `outputs/tds/phase5/contrasts.csv` | the included clips of `outputs/tds/phase3/labels/labels_{corpus}.csv` | per encoder U, U+E, T, INT, NL-U, NL-(U+E), NL-T and NL-INT; then the emotion2vec+ target posterior | `tds_external.fold_boot` inside folds; `tds_external.actor_boot` pooled |
| A23, `outputs/final/results/r1_within.csv` | the same clips | per encoder U, U+E, T and INT | `tds_a23.within_actor_boot` |
| A25.1, acted rows of `a25_scores.csv` | the same clips | as for A25.1 VoiceMOS, per corpus | `tds_external.fold_boot` |

Contrasts replayed, for each encoder and the encoder mean (the mean is formed inside each replicate):
- A21: R_target INT − (U+E), T − (U+E) and INT − T, for all systems and without sys010; macro-cell INT − (U+E), all systems.
- A26: R_target INT − (U+E), T − (U+E) and INT − T, for all systems and without sys012.
- A27: macro-cell INT − (U+E), development, all systems.
- A25.1: T − REC-L on VoiceMOS (R_target, all systems) and on RAVDESS and CREMA-D (inside folds).
- A22: INT − (U+E) inside folds on RAVDESS and CREMA-D, and pooled on RAVDESS.
- A23: INT − (U+E) within actor, on RAVDESS and CREMA-D.

**Replay gate.** For every replayed row, the recomputed observed value, the bootstrap mean (where archived), the 2.5% and 97.5% points and the fraction above zero must lie within 1e-12 of the archived row, and the number of valid replicates must be equal. If any row fails, the run stops and no SD is reported.

Per row:
- the archived full-sample estimate, unchanged;
- the SD of the valid replicate contrasts, ddof = 1;
- the bootstrap mean;
- the asymmetry, (hi95 − estimate) / (estimate − lo95).

All replicate contrasts are saved in `bootstrap_contrasts.npz`.

**Mixture diagnostic (v2 Stage 2).** Each replicate's encoder-mean INT − (U+E) contrast is joined to the number of times that replicate drew the dominant system. The run reports the mean and SD of the contrast for replicates with 0, 1 and 2 or more draws. This covers sys010 on the evaluation set (all systems) and sys012 on the development partition (all systems). The draw counts come from the resample generator and must equal `outputs/revision/results/draw_counts_*.csv`. This describes the bootstrap distribution. It is not a test.

### Part 3 — conventional metrics (v2 Stage 3B)

There are 16 cases: two partitions × two encoders × U, U+E, T and INT, all on the same utterances. Evaluation predictions come from `outputs/tds/phase2/preds/`. Development predictions are A26's plus Part 1's U. Each case gets:
- `R_target`, as in A21 and A26 (`tds_phase1.metrics`);
- pooled utterance SRCC, the Spearman correlation (average ranks) between reference EMOS and prediction over the whole partition (`tds_phase1.metrics`);
- MAE and RMSE in EMOS points, on the raw stored predictions with no clipping and no calibration.

The run also reports:
- encoder means of each metric;
- the bootstrap SD of each metric, and of its paired difference INT − (U+E), from the all-systems stream of Part 2. The resamples come from `tds_a23.vm_resamples`, which consumes the stream exactly as `boot` does.

Checks:
- every R_target already archived (`outputs/tds/phase2/scores.csv`, `outputs/final/a26/scores.csv`) is reproduced within 1e-12;
- the per-replicate R_target from the generator equals `boot`'s within 1e-12;
- the pooled SRCC, MAE and RMSE agree with an independent `scipy` and `numpy` computation within 1e-12.

REC-L predicts a category probability, so it gets no error metric. Outputs: `metrics_revision.csv` and `metrics_contrasts_revision.csv`.

Stated now, before any value is seen: the penalties were selected by training-fold R_target, not by error. HuBERT's U+E sits at the top of its grid, and its within-emotion prediction SD is 0.001 EMOS (`outputs/revision/freeze/prediction_scale.csv`). Its MAE and RMSE will therefore be close to those of an emotion-mean predictor. The error metrics are secondary and may rank the read-outs differently from R_target. Status line for the letter: "computed during revision, after the primary within-target contrast, using the original frozen predictions and penalties selected by training-fold R_target".

## Label reads

- Training: `eMOS_mean` of `outputs/spl/probe_feats/train_rows.csv`, for Part 1's refit (as A26).
- At `score` only:
  - evaluation: `eMOS_mean` of `outputs/spl/probe_feats/eval_rows.csv`, the column A21 scored;
  - development: `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv`, columns wavID and eMOS only, after its SHA-256 is checked against A26's pin. This is the file's sixth read;
  - acted corpora: column `y` of the included clips of `outputs/tds/phase3/labels/labels_{ravdess,cremad}.csv`.

## Dry run

`dryrun` reads no real held-out label. It runs every computation of Parts 2 and 3 at B = 4,000 on synthetic labels:
- VoiceMOS evaluation and development: drawn with replacement from the training EMOS means, `RandomState(28)` and `RandomState(29)`.
- RAVDESS and CREMA-D: k/10 with k ~ Binomial(10, 0.6), `RandomState(30)` and `RandomState(31)`.

Requirements:
- the replay gate must reject the synthetic replay of every row (a negative control: synthetic labels cannot return the archived intervals);
- the generator-against-`boot` check and the metric cross-checks must pass.

## Order

1. This entry is appended to the amendment log in CRLF.
2. `predict` (Part 1), with its checks.
3. `dryrun`.
4. `hash`: SHA-256 of this protocol, `src/tds_a28.py`, the original modules it imports, every row, prediction, feature and archived-result file it reads, the development label file (bytes only; it must equal A26's pin), and the Part 1 and dry-run outputs. The hashes are appended to the log.
5. `score`, once, after the human audit, behind a lock file. It refuses if any hashed file has changed. It runs the replay gate, then Part 2, then Part 3, and appends the outcome to the log.

## What this entry cannot change

- No estimate, interval or verdict of A20 to A27 changes.
- Nothing is selected, refitted or tuned on evaluation or development labels. Part 1's refit uses A21's training-selected penalty.
- The SDs are sampling SDs of fixed-model contrasts, equivalent to bootstrap standard errors. They are not across-run SDs. An SD is not a test, and "two SDs from zero" is never written.

# A28 addition 1 — the unseen-system rows of A27 block 1, recorded 29 October 2026 BEFORE A28's hashes and score

Status: FROZEN on 29 October 2026 at 01:26. Approved by Md Raihan on 29 October 2026; asked "Add the unseen-system rows (A28 addition 1) before hashing?", he chose "Approve addition 1". Written and frozen by the AI assistant at that instruction. No label had been read under A28 when it was frozen.

## Why

Paula's PDF note "And more thatn uncertanty I will add STD" (page 9, xref 501) replies to her note on Table IV (xref 486). That
note asks to "report the key system-by-emotion result and the uncertainty for unseen systems in the text". In her later message she
confirmed the SD is the bootstrap standard deviation (`outputs/revision/inputs/paula_message_sd_and_claims.txt`).

A28 already replays the system-by-emotion (macro-cell) rows. The unseen-system values are A27's block 1
(`outputs/final/a27/results/b1_con.csv`, 18 rows), which A28's frozen list does not replay.

## What is added to Part 2

All 18 rows of `b1_con.csv`. For each partition, they cover the subsets "all unseen systems", the dominant system alone (sys010,
sys012) and "other unseen systems", with each encoder and the encoder mean of R_target INT − (U+E).

The replay is A27's `block1`, exactly:
- **Rows.** The partition's rows in `eval_rows.csv` or `dev_rows.csv` order, with codes computed on the whole partition, restricted
  to the subset's systems. The unseen systems are those absent from the training rows (`train_rows.csv`).
- **Columns.** U+E, T and INT per encoder, as A27's `voicemos(part)` builds them.
- **Bootstrap.** `tds_phase1.boot`, with a fresh `RandomState(0)` for each subset and B = 4,000.
- **Weights.** Each encoder, then the encoder mean, as A27's `weights` builds them.

The gate, the per-row outputs and the saved replicate arrays are the same as in A28.

Letter rows: the encoder means of "all unseen systems" and of the dominant system alone, in both partitions.

## What does not change

Everything else in A28 stays as frozen, and no label is read beyond A28's own. The B = 4,000 dry run is rerun with these rows before
`hash`, and `hash` covers this entry.

## A28 hashes, written 2026-10-29 01:36 before `score`

SHA-256 of the 76 files A28's `score` reads or rests on: the protocol and its addition 1, the scorer and the original modules it imports, rows and label files (the development file as bytes only; it equals A26's pin), predictions, frozen features, archived results, Stage 0's draw counts and letter values, Part 1's output and the B = 4000 dry run. `score` refuses if any of them changes. A smoke run at B = 50 on the same synthetic labels checked the code before the dry run; it is not hashed.

| file | SHA-256 |
|---|---|
| `outputs/revision/a28/A28_protocol.md` | `b89fd77c93102fd34ac39a08a65e7f8356872143ec1ba06fe3e2f2a5e03f159f` |
| `outputs/revision/a28/A28_addition1.md` | `79df091dddba736c6a1c79733b644a5e08af5f67c1dad9fc287fe85ee3e79606` |
| `src/tds_a28.py` | `52632e037937bf8167735b59a2581c2584418b9dfd16c4a80f580642dd0cf55f` |
| `outputs/final/a27/results/b1_con.csv` | `9c379a940378be3d6c088a53f50a5e783780294929e497798f1c0645b16b62fc` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/final/a26/dev_rows.csv` | `dda38f9d7e641e7dcd92700ebd937db0c0013b0704ed9fb27a4895468b02f6b8` |
| `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv` | `b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/tds/phase3/labels/labels_cremad.csv` | `7e04efa781f44bdf24d44ba09a9efeefec5288dd3032359f17b60805229cfdfe` |
| `outputs/tds/phase2/pipeline.json` | `4c09c3c8e321090c61833e5fd89f99665043f40c936add61f4c3de33717c87cb` |
| `outputs/tds/phase2/linear_selected.csv` | `dce36ec92f98c94bfbcaa0f0d1b63c0f8e492dcb86ad384752e71068abd1344e` |
| `outputs/tds/phase2/contrasts.csv` | `3576595a266b64b90bad5b4e5c60c60e1f2bf50fb623a7e34574324b459c3ea5` |
| `outputs/tds/phase2/scores.csv` | `c8e3e8db700455860005f2703266717959209391d32b45738a1b60f8c6bc23a0` |
| `outputs/final/a26/contrasts.csv` | `da372c1dcda1a99405fdba500e629a7c66d6661eaca9cd7c205ecfa6a98c823b` |
| `outputs/final/a26/scores.csv` | `413ca34244c40254eccd5817b4642febdb1d8ff51e445d7c3c1a92c2d1faf887` |
| `outputs/tds/phase5/contrasts.csv` | `103bc042ce70e1d4b59bb478dcf5ba6a48cf5e679aa99261ca2bbb38e2ac5321` |
| `outputs/final/results/r1_within.csv` | `5b430b3c3ec3f5a1952fb34a7d0c946b3d2b91f940293a0ea5849528e1b696e9` |
| `outputs/final/results/a25_scores.csv` | `cc01d98d2b376acbe485f4eaae40c0e15a02068c8a2e312a9e8966cd9b96f681` |
| `outputs/final/a27/results/b2_con.csv` | `dc32adfecc34ac3eb277cbaf7cff7fbcc6ffe1cfa836f7b3799618a7b5cc0d3f` |
| `outputs/revision/results/letter_values.csv` | `30a345864e122049dc69a1388878047dfab02daa555ca2c00792456460462642` |
| `outputs/revision/results/draw_counts_evaluation_sys010.csv` | `d10a3b544cd4032a40730fd04469883e4c02bdfba41b87f6f29b944bd9fd7e5b` |
| `outputs/revision/results/draw_counts_development_sys012.csv` | `76d88117b0b7e5bb06633dd980f2788c17cc6c4ef932b31e24127edf6f917e43` |
| `outputs/tds/phase2/preds/wavlm_preds.csv` | `bd38c81e58f0c2e9c3dd99c2eeab67a716146242f2c7bd08148f6d4bc82f6dca` |
| `outputs/final/a26/preds/wavlm_dev_preds.csv` | `936f59c9650893ded573b51a598690007e34cbf0174dbcd9b2a25bdbb71bebe0` |
| `outputs/revision/a28/preds/wavlm_dev_U.csv` | `525df6145785a01fcb348466ab4f5a6a160428009b01ab24760e96ddff29d90f` |
| `outputs/tds/frozen_feats/wavlm_train.npy` | `63ddd8cd525a735a46da83e6ad7910af8b86bc982369e092445ec2ce74a4bd34` |
| `outputs/tds/frozen_feats/wavlm_eval.npy` | `860528f8474862740fb9b1f39ccfdf7de4a12648bf37746bb34e1a1d6262e083` |
| `outputs/final/a26/frozen_feats/wavlm_dev.npy` | `6a2d27febc8aa84eb01ccc0ac93630c6149f2f278307a6ac813f49b8d7cf747c` |
| `outputs/final/preds/rec_voicemos_wavlm.csv` | `56ab173c405d762630f5d34588e72850bbb3b194d54ac9f0d7a4f790519c1453` |
| `outputs/final/a25/preds/recl_voicemos_wavlm.csv` | `3be3b4a3f663028fa53b5f011bfc7ff51b0a9fc1c5786053d17f1babad8a36f5` |
| `outputs/final/preds/rec_ravdess_wavlm.csv` | `b6995d3148ded284d96ad011460b12042a7ab50860d027f733f816f2ee4b9a31` |
| `outputs/final/a25/preds/recl_ravdess_wavlm.csv` | `128dcd42aaf3ae945869ab34ec73d21392ef147a0e901d43a78521f5d852cbef` |
| `outputs/final/preds/rec_cremad_wavlm.csv` | `5428d9d0fab7bf997a17fdbea221d02ffca0e8ede2da2b958f09088260bd02b9` |
| `outputs/final/a25/preds/recl_cremad_wavlm.csv` | `73cbf7aa1c6f0c3880bd04b5a15cf2f3b69dc59660c2e3441b37f16b6d61e8c8` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/preds/ravdess_wavlm_nl.csv` | `6e4da5f0ef1c8ef5032a98db0d8c203dd0f9f63682288ac1a5e2378fc13a2b3a` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/tds/phase4/preds/cremad_wavlm_nl.csv` | `60be34cce719801d7254f3f403fb28091e14feab34679f64de7e75864c917024` |
| `outputs/tds/phase2/preds/hubert_preds.csv` | `90902c6c9503127db923e555b236c29d5ed9df588cde7cc786c273d5b00d0d04` |
| `outputs/final/a26/preds/hubert_dev_preds.csv` | `d74011c89ec4378e34c308d149bd7eb143f16191e834f7a4c68e2d8c8b2048d1` |
| `outputs/revision/a28/preds/hubert_dev_U.csv` | `d6c084fc34a49e91fbded345ece56cf7ead795fd1438cbd8ca27a1e5e9c99ac9` |
| `outputs/tds/frozen_feats/hubert_train.npy` | `43568053f63d9ce8d33ec52663ebc87c5e950b9798d64ede90d271f634d15a47` |
| `outputs/tds/frozen_feats/hubert_eval.npy` | `c3e6082eef40e4e993b1be2e1352a161d09724d7d80e7e5ffbfeed8510c6ab69` |
| `outputs/final/a26/frozen_feats/hubert_dev.npy` | `d21f3dac9e954fce02d40fcd26036b9d3b4a15befa8e801546c049a35b0adeeb` |
| `outputs/final/preds/rec_voicemos_hubert.csv` | `5a1e09a313c01b710648b111c23c0cacc0604b659532a5639ca33e30bb554a6e` |
| `outputs/final/a25/preds/recl_voicemos_hubert.csv` | `5620523dd3157caacd94b592b5526327a32be6a52b2468b872ba877827a98baf` |
| `outputs/final/preds/rec_ravdess_hubert.csv` | `821286318718e97ecf218fb1a136961b21e1b000d27dcce00fc6ccd0e2904771` |
| `outputs/final/a25/preds/recl_ravdess_hubert.csv` | `f9f56c3b50dfcd5a0a24cd5e70adfc1ddbc2c91caca44d1727851016c3828f0a` |
| `outputs/final/preds/rec_cremad_hubert.csv` | `86e03f5e1205126fb415211a25e5a5e162eb2b97166d8504293d5aeefa1bad3c` |
| `outputs/final/a25/preds/recl_cremad_hubert.csv` | `e35b2976bd03f131aee9523728b02c365fda530a3dbf6aab1d6594bebff9a145` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/tds/phase4/preds/ravdess_hubert_nl.csv` | `deea17107211f1952284fcb88d25608648994550ca61939660031f940a845b59` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |
| `outputs/tds/phase4/preds/cremad_hubert_nl.csv` | `95d052cddce2ad3e7452ccdcf64f66acdbaef870c8e3323ae03c7211bb7ff689` |
| `outputs/final/a25/preds/egemaps_voicemos_linear.csv` | `6f3cbb8d058bc7f6ab4fec174bf0565a98ac0b418e99bb37798cbdf40e2c20e6` |
| `outputs/final/a25/preds/egemaps_ravdess_linear.csv` | `5244703d61a85d03aa0ba120d99d90a50844e704893e00a9b24b098cdaeecc02` |
| `outputs/final/a25/preds/egemaps_cremad_linear.csv` | `a76cc7d881e475c4a038d77e27bfb791e11de0e9a04dd867b11c7e551c6100db` |
| `outputs/tds/phase4/e2v/probs_ravdess.csv` | `9deecf6509360336bbf8ff9702686570a7500ef4f3611efbbfe72e32db8dc550` |
| `outputs/tds/phase4/e2v/probs_cremad.csv` | `feda7b437505b57696e6a0394e7102d42c6622ec7a6fcc65c6b9d1d9b51cd5af` |
| `outputs/revision/a28/preds/predict_check.md` | `76da9ad777546f0e968c327a5972b1c7bd9b3627b76a7945a9931dcad7a1ac98` |
| `outputs/revision/a28/dryrun/DRYRUN_A28.md` | `06c1d4f14a80fa76327ae2ba9dfaf78c3c0bffd8e521af5949d287b012b0c1db` |
| `outputs/revision/a28/dryrun/dryrun_bootstrap_contrasts.npz` | `d3ad66a511be92dbca0273c210ba936bc3c70da8d238745f55573d65d556e50f` |
| `outputs/revision/a28/dryrun/dryrun_bootstrap_sd.csv` | `3268b75d0a8127da8082c0dca2855f1d0b6f3bb5ed9d1ee840070de75aecea5a` |
| `outputs/revision/a28/dryrun/dryrun_metrics_contrasts_revision.csv` | `8b2570b299b98932059169332d2c3fe48bcb774af9e740ab212f0cd07aa0e18a` |
| `outputs/revision/a28/dryrun/dryrun_metrics_revision.csv` | `c1cbb095cb369b8038c7b04fc1526b95dbc1792224b296508df239276892ea85` |
| `outputs/revision/a28/dryrun/dryrun_mixture.csv` | `f15801a91838bc726a37c15e2410f049991ceb3c7715389f11ea0f0bb12b89e4` |

## A28 outcome -- 2026-10-29 02:32

`src/tds_a28.py score` ran once (527 s; before the human audit: True). Every check passed.

- [PASS] evaluation: R_target, SRCC, MAE and RMSE agree with an independent scipy/numpy computation: max |difference| 1.8e-15
- [PASS] evaluation: the resample generator reproduces boot's R_target in all 4000 replicates (8 shared columns): max |difference| 0.0e+00
- [PASS] evaluation: per-replicate sys010 draw counts equal Stage 0's label-free counts: 4000 replicates
- [PASS] evaluation: every archived R_target of the four read-outs is reproduced: max |difference| 5.6e-17
- [PASS] development: R_target, SRCC, MAE and RMSE agree with an independent scipy/numpy computation: max |difference| 1.1e-15
- [PASS] development: the resample generator reproduces boot's R_target in all 4000 replicates (6 shared columns): max |difference| 0.0e+00
- [PASS] development: per-replicate sys012 draw counts equal Stage 0's label-free counts: 4000 replicates
- [PASS] development: every archived R_target of the four read-outs is reproduced: max |difference| 5.6e-17
- [PASS] replay gate: every replayed row returns its archived interval: 84 of 84 rows; worst |difference| 9.9e-17

Rows the letter uses: full-sample estimate (paired bootstrap SD), with the archived interval kept for the record.

| analysis | place | view | who | contrast | estimate | bootstrap SD | archived 95% |
|---|---|---|---|---|---|---|---|
| A21 | evaluation | R_target, all systems | wavlm | INT - U+E | +0.3414 | 0.1192 | [+0.0646, +0.4441] |
| A21 | evaluation | R_target, all systems | hubert | INT - U+E | +0.3551 | 0.1086 | [+0.1123, +0.4491] |
| A21 | evaluation | R_target, all systems | encoder mean | INT - U+E | +0.3483 | 0.1130 | [+0.0949, +0.4454] |
| A21 | evaluation | R_target, all systems | encoder mean | T - U+E | +0.3462 | 0.1112 | [+0.0988, +0.4417] |
| A21 | evaluation | R_target, all systems | encoder mean | INT - T | +0.0021 | 0.0026 | [-0.0051, +0.0052] |
| A21 | evaluation | macro-cell SRCC, all systems | encoder mean | INT - U+E | +0.3037 | 0.0426 | [+0.2091, +0.3751] |
| A21 | evaluation | R_target, no sys010 | wavlm | INT - U+E | +0.1347 | 0.0597 | [+0.0291, +0.2663] |
| A21 | evaluation | R_target, no sys010 | hubert | INT - U+E | +0.1570 | 0.0450 | [+0.0923, +0.2719] |
| A21 | evaluation | R_target, no sys010 | encoder mean | INT - U+E | +0.1459 | 0.0477 | [+0.0707, +0.2590] |
| A25.1 | evaluation | R_target, all systems | encoder mean | T - REC-L | +0.0147 | 0.0320 | [-0.0152, +0.1032] |
| A27 | evaluation | R_target, all unseen systems | encoder mean | INT - U+E | +0.4465 | 0.2156 | [-0.1917, +0.4879] |
| A27 | evaluation | R_target, sys010 alone | encoder mean | INT - U+E | +0.4548 | 0.0248 | [+0.4044, +0.5019] |
| A26 | development | R_target, all systems | wavlm | INT - U+E | +0.2078 | 0.0420 | [+0.1582, +0.3259] |
| A26 | development | R_target, all systems | hubert | INT - U+E | +0.2538 | 0.0365 | [+0.1883, +0.3291] |
| A26 | development | R_target, all systems | encoder mean | INT - U+E | +0.2308 | 0.0360 | [+0.1782, +0.3197] |
| A26 | development | R_target, all systems | encoder mean | T - U+E | +0.2319 | 0.0347 | [+0.1786, +0.3150] |
| A26 | development | R_target, all systems | encoder mean | INT - T | -0.0012 | 0.0034 | [-0.0030, +0.0091] |
| A27 | development | macro-cell SRCC, all systems | encoder mean | INT - U+E | +0.3343 | 0.0421 | [+0.2489, +0.4132] |
| A26 | development | R_target, no sys012 | wavlm | INT - U+E | +0.2357 | 0.0475 | [+0.1686, +0.3537] |
| A26 | development | R_target, no sys012 | hubert | INT - U+E | +0.2356 | 0.0435 | [+0.1719, +0.3426] |
| A26 | development | R_target, no sys012 | encoder mean | INT - U+E | +0.2356 | 0.0435 | [+0.1741, +0.3426] |
| A27 | development | R_target, all unseen systems | encoder mean | INT - U+E | +0.2211 | 0.1054 | [+0.1670, +0.5419] |
| A27 | development | R_target, sys012 alone | encoder mean | INT - U+E | +0.2059 | 0.0274 | [+0.1515, +0.2594] |
| A22 | ravdess | R_target | encoder mean | INT - U+E | +0.1117 | 0.0291 | [+0.0423, +0.1511] |
| A22 | ravdess | R_target pooled out-of-fold | encoder mean | INT - U+E | -0.2026 | 0.0470 | [-0.2842, -0.0982] |
| A23 | ravdess | within actor | encoder mean | INT - U+E | +0.0381 | 0.0198 | [+0.0021, +0.0787] |
| A25.1 | ravdess | fold-wise | encoder mean | T - REC-L | -0.1005 | 0.0432 | [-0.1737, -0.0127] |
| A22 | cremad | R_target | encoder mean | INT - U+E | +0.1664 | 0.0105 | [+0.1459, +0.1871] |
| A23 | cremad | within actor | encoder mean | INT - U+E | +0.1676 | 0.0107 | [+0.1469, +0.1890] |
| A25.1 | cremad | fold-wise | encoder mean | T - REC-L | -0.0464 | 0.0066 | [-0.0595, -0.0334] |

Conventional metrics, encoder means (bootstrap SD): `outputs/revision/a28/results/metrics_revision.csv`; mixture by dominant-system draws: `mixture.csv`.

# A28 addition 2 — the SD of the intercept-removed pooled RAVDESS contrast, drafted 29 October 2026 BEFORE anything under it runs

Status: FROZEN on 29 October 2026 at 04:40. Approved by Md Raihan on 29 October 2026 with the message "approval of A28 addition 2, which would add an SD to the RAVDESS intercept check. add". Written and frozen by the AI assistant at that instruction. Nothing under this addition had run when it was frozen.

## Why

A review of the revised letter (29 October) asked for the corrected pooled RAVDESS contrast to be reported numerically,
with its paired bootstrap SD. The letter currently says only that subtracting the training intercept "made the pooled
RAVDESS contrast positive". The archived value is +0.1174 [+0.0513, +0.1994] (`outputs/final/results/r1_p1.csv`, line 22,
from A23). Its replicate array was never saved, and A28 did not replay it.

What was subtracted is confirmed from the code. `tds_a23.training_intercepts` subtracts, from each held-out prediction of
U+E, T and INT, the mean outer-training recognition rate of the clip's intended emotion; for U it subtracts the mean over
all clips. Only the outer-training labels of each fold are used, and nothing is refitted.

## What runs

The three RAVDESS rows of `r1_p1.csv` with support "registered" and view "pooled, training intercept removed", for INT −
(U+E): WavLM (line 20), HuBERT (line 21) and the encoder mean (line 22).

The replay is A23's `score_external` for RAVDESS, exactly:
- **Rows.** The included clips of `labels_ravdess.csv`.
- **Columns, in A23's order.** The eight linear read-outs; the same columns standardized inside each test fold × emotion;
  the eight columns minus `training_intercepts`; then REC-I for each encoder.
- **Bootstrap.** `tds_external.per_group` and `tds_external.actor_boot`, with the pooled grouping (at least 30 clips, more
  than five distinct rates), `RandomState(0)` and B = 4,000. This is the same actor stream A28 already replayed exactly
  for the pooled RAVDESS row.
- **Contrast.** `tds_external.paired` for each encoder, then the mean over the two encoders inside each replicate.

The gate, outputs and SD definition are A28's. Observed value, interval ends and fraction above zero must match the
archive within 1e-12, and the valid replicate count must match exactly. The SD has ddof = 1. The replicate arrays are
saved.

## Label reads and code

- RAVDESS recognition rates (`y` of `outputs/tds/phase3/labels/labels_ravdess.csv`), already read by A22, A23 and
  A28's score. No VoiceMOS label is read.
- A new script, `src/tds_a28_add2.py`, with `dryrun` (synthetic rates), `hash` and a single locked `score`, so that the
  hashed `src/tds_a28.py` stays unchanged. The outcome is appended to the amendment log.

## What it can change in the letter

If the gate passes, Section IV can say: "subtracting ... changed the pooled RAVDESS contrast from −0.203 (0.047) to
+0.117 ([SD])". If the gate fails, the letter keeps the qualitative sentence. No other number or claim changes.

## A28 addition 2 hashes, written 2026-10-29 04:43 before `score`

SHA-256 of the 25 files addition 2's `score` reads or rests on: the addition, its scorer, the hashed A28 scorer and the original modules they import, the RAVDESS label file, the linear and REC-I predictions, A23's archived rows, A28's own replays of the pooled RAVDESS row (dry run and score) and the B = 4000 dry run. The 17 files A28 also hashed still have A28's hashes. `score` refuses if any file changes.

| file | SHA-256 |
|---|---|
| `outputs/revision/a28/A28_addition2.md` | `ba72c955bf69567f0dbbabc23fa9d54ff025cde56358912cedebacc8b641fed5` |
| `src/tds_a28_add2.py` | `b4206ac6f72357d6287ab6ea5329a2633bbada672191a9cf3580465fe4d487a7` |
| `src/tds_a28.py` | `52632e037937bf8167735b59a2581c2584418b9dfd16c4a80f580642dd0cf55f` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/final/results/r1_p1.csv` | `b1dbe5ffa101b42ae8ffea7d4bfed1a191281cec321fbaeb764f11560bcef97b` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/final/preds/rec_ravdess_wavlm.csv` | `b6995d3148ded284d96ad011460b12042a7ab50860d027f733f816f2ee4b9a31` |
| `outputs/final/preds/rec_ravdess_hubert.csv` | `821286318718e97ecf218fb1a136961b21e1b000d27dcce00fc6ccd0e2904771` |
| `outputs/revision/a28/dryrun/dryrun_bootstrap_contrasts.npz` | `d3ad66a511be92dbca0273c210ba936bc3c70da8d238745f55573d65d556e50f` |
| `outputs/revision/a28/dryrun/dryrun_bootstrap_sd.csv` | `3268b75d0a8127da8082c0dca2855f1d0b6f3bb5ed9d1ee840070de75aecea5a` |
| `outputs/revision/a28/results/bootstrap_contrasts.npz` | `2f82cf13f605e7d34c82a4165ebc69f392e084be0c1756cb3633ad194aaae3e1` |
| `outputs/revision/a28/results/bootstrap_sd.csv` | `e860737e564e10f33adf039a04cbdff7093e3f148f4e62b03b031dade48c9350` |
| `outputs/revision/a28/addition2/dryrun/DRYRUN_A28_ADD2.md` | `62cb9af4290ca8b7fc30702ed84ef5fbf7d147be537b230f022170c1726c02f3` |
| `outputs/revision/a28/addition2/dryrun/dryrun_bootstrap_contrasts.npz` | `ad540a38ed0fcceeee42d54c369378a9b9e52f566c69dd2732692f69043002ed` |
| `outputs/revision/a28/addition2/dryrun/dryrun_bootstrap_sd.csv` | `486711d74ffac33092e5b479e61371108a392c4733a88fa2ffe4a8f49d73a4a1` |

## A28 addition 2 outcome -- 2026-10-29 04:44

`src/tds_a28_add2.py score` ran once (11 s; before the human audit: True). Every check passed.

- [PASS] same actor stream: the raw pooled INT - U+E returns A28's score replay of the A22 pooled RAVDESS row (observed values and all 4,000 replicates, three rows): max |difference| 1.1e-16
- [PASS] replay gate: every replayed row returns its archived interval: 3 of 3 rows; worst |difference| 8.3e-17

Full-sample estimate (paired bootstrap SD), with the archived interval kept for the record.

| corpus | view | who | contrast | estimate | bootstrap SD | archived 95% | source |
|---|---|---|---|---|---|---|---|
| ravdess | pooled, training intercept removed | wavlm | INT - U+E | +0.0958 | 0.0446 | [+0.0146, +0.1868] | `outputs/final/results/r1_p1.csv:20` |
| ravdess | pooled, training intercept removed | hubert | INT - U+E | +0.1389 | 0.0403 | [+0.0683, +0.2242] | `outputs/final/results/r1_p1.csv:21` |
| ravdess | pooled, training intercept removed | encoder mean | INT - U+E | +0.1174 | 0.0384 | [+0.0513, +0.1994] | `outputs/final/results/r1_p1.csv:22` |

# A28 addition 3 — a per-emotion breakdown of the primary contrast for a Figure 2, drafted 29 October 2026 BEFORE anything under it runs

Status: FROZEN on 29 October 2026 at 15:05. Approved by Md Raihan on 29 October 2026 with the message "add figure 2", in reply to the draft and its four open choices. The message did not answer the choices, so each is set to the first option the draft listed (see "Choices"). Written and frozen by the AI assistant at that instruction. Before freezing, the assistant corrected one sentence of the draft: the new script imports only the hashed `tds_a28.py`, not `tds_a28_add2.py`. It also wrote out how the dry run checks the gates. Nothing under this addition had run, and no per-emotion VoiceMOS value had been computed or seen, when it was frozen.

## Why

The revision plan (`VoiceMOS_SPL_Revision7_Combined_Editorial_and_Figure_Plan.md`, Section 4) asks for a Figure 2. It
would show whether the mean gain of INT over U+E is shared across intended emotions or concentrated in some of them, by
plotting within-emotion Spearman correlations of U+E and INT per emotion on both VoiceMOS partitions. No such values
exist. The only archived per-emotion file, `outputs/final/results/r1_per_emotion.csv`, covers RAVDESS and CREMA-D.
Computing them reads VoiceMOS labels.

## Status of the analysis

Post hoc and descriptive. It is specified after the primary results were scored. It has no decision rule and tests
nothing. The letter calls it post hoc, and the aggregate contrast and its SD stay in Table I.

## What runs

- **Rows.** The 2,731 evaluation and 2,731 development rows exactly as A21 and A26 scored them (A28's `vm_rows`).
- **Predictions.** U+E and INT for each encoder, read as A28 Part 3 reads them (`cols_part3`): A21's
  `outputs/tds/phase2/preds/{wavlm,hubert}_preds.csv` and A26's `outputs/final/a26/preds/{wavlm,hubert}_dev_preds.csv`,
  unrounded float64. Nothing is refitted.
- **Statistic.** For partition s, emotion e, encoder m and model M: r is the Spearman correlation (average ranks,
  `tds_phase1.rank_corr`) between EMOS and prediction among the partition's utterances with intended emotion e.
  Eligibility is R_target's: at least 30 utterances and more than five distinct label values. The plotted value is the
  mean of the two encoders' correlations; predictions are never averaged. Δ = INT − U+E of those encoder means.
- **Emotion order, fixed now.** Angry, Happy, Neutral, Sad, Surprise, the release's labels in alphabetical order. Never
  sorted by result.
- **Uncertainty (repository only).** A28 Part 3's resample generator (`tds_a23.vm_resamples`: systems, then utterances
  within each drawn system, each drawn copy its own cluster), `RandomState(0)`, B = 4,000. These are the same replicates
  as A28's R_target replay. In each replicate: per-emotion r for both models and encoders, the encoder mean inside the
  replicate, then Δ per emotion. Reported per emotion: Δ's bootstrap SD (ddof = 1), the 95% percentile interval and the
  number of valid replicates. An emotion that is ineligible or undefined in a replicate is counted and left out of that
  emotion's summary, never set to zero. Constant predictions give an undefined correlation, which is counted and
  reported.
- **Dominant-system exclusions (repository only).** The same values without sys010 (evaluation) and without sys012
  (development), each with its own bootstrap, as A21 and A26 did for the aggregate.
- **Encoder-specific values** are archived next to the encoder means.

## Gates

If any gate fails, nothing is reported and the letter is unchanged.

1. Every full-sample per-emotion r agrees with an independent `scipy.stats.spearmanr` computation within 1e-12.
2. The mean over the five emotions of the full-sample encoder-mean Δ reproduces the archived full-precision primary
   contrast within 1e-12: evaluation 0.34825475681311729 (`outputs/tds/phase2/contrasts.csv`, line 44) and development
   0.23077122654182131 (`outputs/final/a26/contrasts.csv`, line 8); likewise the archived values without sys010 and
   without sys012.
3. In every replicate where all five emotions are eligible and defined, the mean over emotions of the per-emotion Δ
   reproduces A28's saved replicate array within 1e-12 (`outputs/revision/a28/results/bootstrap_contrasts.npz`, keys
   `A21|evaluation|R_target, all systems|encoder mean|INT - U+E`, `A21|evaluation|R_target, no sys010|...`,
   `A26|development|R_target, all systems|...` and `A26|development|R_target, no sys012|...`). This ties the breakdown
   to the reported SDs replicate by replicate.
4. A dry run on synthetic labels (A28's `synthetic_labels` scheme, new seeds 32 and 33) exercises every step and draws
   the figure before any real label is read, so the layout is fixed before the values exist. In the dry run, gates 2
   and 3 compare against `tds_phase1.metrics` and `tds_phase1.boot` recomputed on the same synthetic labels, because the
   archive holds real-label values. As a negative control, the synthetic values must not reproduce the archive.

## Figure, fixed before any value is seen

- One column (3.5 in), a horizontal paired-dot plot drawn by `outputs/revision/letter/make_fig2.py` from the CSV this
  addition writes. For each emotion, in the fixed order, two rows: evaluation and development, labeled.
- U+E is an open circle and INT a filled square, so shape and color both differ. A thin grey segment joins U+E and INT
  for the same emotion and partition; it is not an interval.
- x axis: within-emotion Spearman correlation, −1 to 1, the same for both partitions, with a vertical line at 0.
- No whiskers, significance marks or causal labels. Vector PDF with embedded fonts; the script and the CSV it plots are
  archived.
- Caption, from the plan: "Within-emotion Spearman correlations for U+E and INT on the VoiceMOS evaluation and
  development partitions (post hoc). Points average the encoder-specific correlations; connecting lines show the change
  from U+E to INT and are not uncertainty intervals. Per-emotion uncertainty and sample counts are in the repository."

## What it can change in the letter

If the gates pass: Figure 2, and one sentence in Section III that describes the pattern over all five emotions in both
partitions, including any small or negative difference, and calls it post hoc and descriptive. Every computed value is
archived whatever it shows.

## Label reads and code

- **Evaluation labels** through `tds_phase1.load_rows(eval_labels=True)`. This set is previously inspected; its labels
  were read by earlier analyses, including A21 and A28.
- **Development labels**, `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv`, checked against A26's SHA-256.
  This is the **seventh read**, logged in the amendment log.
- **A new script, `src/tds_a28_add3.py`,** with `freeze`, `dryrun`, `hash` and one locked `score`. `score` refuses to
  run twice and records whether it ran before the human audit. It imports the hashed `tds_a28.py` without editing it.
- Outputs go to `outputs/revision/a28/addition3/{dryrun,results}`. The outcome is appended to the amendment log (CRLF,
  append-only).

## Space

Under the IEEEtran defaults, page 4 has room for a one-column figure, which moves more references to page 5. Under
SPL's 1-inch margin requirement, the letter is already about 25 to 30 lines too long, and a Figure 2 adds about 2.5 in
of column height. The margin question is still open.

## Choices

Each is set to the first option the draft listed, because the approving message did not answer them:

1. **When:** now, before the human audit, as A28 and addition 2 were. `score` runs with `--before-audit`, which the
   outcome records.
2. **Axis:** −1 to 1.
3. **Uncertainty and exclusions:** computed, for the repository.
4. **Placement:** Figure 2 in the letter.

## A28 addition 3 hashes, written 2026-10-29 15:16 before `score`

SHA-256 of the 33 files addition 3's `score` reads or rests on: the addition, its scorer, the hashed A28 scorer and the original modules they import, the figure script, the row and label files, the archived contrasts, the prediction files, A28's replicate arrays and the B = 4000 dry run. The 22 files A28 also hashed still have A28's hashes. `score` refuses if any file changes.

| file | SHA-256 |
|---|---|
| `outputs/revision/a28/A28_addition3.md` | `4b853dc851be58ab15d38bf984033f0476d2fa6ba0ed62df26600a73afe1122f` |
| `src/tds_a28_add3.py` | `a8d761eb5773fab767abd4d90419e9297aa969d8d166447a865328bf914fa9be` |
| `src/tds_a28.py` | `52632e037937bf8167735b59a2581c2584418b9dfd16c4a80f580642dd0cf55f` |
| `outputs/revision/letter/make_fig2.py` | `76d7e47159d6779c99021774e6dfb9da800df6c93eb37a4141d588c3d5ddae7d` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/final/a26/dev_rows.csv` | `dda38f9d7e641e7dcd92700ebd937db0c0013b0704ed9fb27a4895468b02f6b8` |
| `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv` | `b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e` |
| `outputs/tds/phase2/contrasts.csv` | `3576595a266b64b90bad5b4e5c60c60e1f2bf50fb623a7e34574324b459c3ea5` |
| `outputs/final/a26/contrasts.csv` | `da372c1dcda1a99405fdba500e629a7c66d6661eaca9cd7c205ecfa6a98c823b` |
| `outputs/revision/a28/results/bootstrap_contrasts.npz` | `2f82cf13f605e7d34c82a4165ebc69f392e084be0c1756cb3633ad194aaae3e1` |
| `outputs/revision/a28/results/bootstrap_sd.csv` | `e860737e564e10f33adf039a04cbdff7093e3f148f4e62b03b031dade48c9350` |
| `outputs/tds/phase2/preds/wavlm_preds.csv` | `bd38c81e58f0c2e9c3dd99c2eeab67a716146242f2c7bd08148f6d4bc82f6dca` |
| `outputs/final/a26/preds/wavlm_dev_preds.csv` | `936f59c9650893ded573b51a598690007e34cbf0174dbcd9b2a25bdbb71bebe0` |
| `outputs/revision/a28/preds/wavlm_dev_U.csv` | `525df6145785a01fcb348466ab4f5a6a160428009b01ab24760e96ddff29d90f` |
| `outputs/tds/phase2/preds/hubert_preds.csv` | `90902c6c9503127db923e555b236c29d5ed9df588cde7cc786c273d5b00d0d04` |
| `outputs/final/a26/preds/hubert_dev_preds.csv` | `d74011c89ec4378e34c308d149bd7eb143f16191e834f7a4c68e2d8c8b2048d1` |
| `outputs/revision/a28/preds/hubert_dev_U.csv` | `d6c084fc34a49e91fbded345ece56cf7ead795fd1438cbd8ca27a1e5e9c99ac9` |
| `outputs/revision/a28/addition3/dryrun/DRYRUN_A28_ADD3.md` | `045d6320a3ba8029a179cd15658323152dffaf264a67f12f96930adf11152a03` |
| `outputs/revision/a28/addition3/dryrun/dryrun_fig2_data.csv` | `1a5bd9201099fd0f815c379b49b2479d4d09b40b9b40e409a6d61b230533f4f7` |
| `outputs/revision/a28/addition3/dryrun/dryrun_fig2_per_emotion.pdf` | `dc7c9e58a439ea0c37c9260c65b923ffa16c51524a1a8729409564be7a8686e2` |
| `outputs/revision/a28/addition3/dryrun/dryrun_fig2_per_emotion.png` | `1a567abf624bc5a5e4ee9ba7524d2ed8df7842dab86eef191a4e9efa6a5e32ca` |
| `outputs/revision/a28/addition3/dryrun/dryrun_per_emotion.csv` | `02ec76f756bebbb628e8308e675828bb1490f803f69b1763ff3509ba1e9ad53d` |
| `outputs/revision/a28/addition3/dryrun/dryrun_per_emotion_contrasts.npz` | `9adf97b6bf6e38b7849d42d562a871ef9a5b4a4ef1762cb90ad31dbb7793ba62` |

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

## A28 addition 3: Fig. 2 presentation change after the score -- 2026-10-29 16:43

At the first author's request (suggestions pasted on 29 October after the outcome above, then a review of the revised
letter), the letter's Fig. 2 is drawn by a new script, `outputs/revision/letter/make_fig2_panels.py`, from the same
`outputs/revision/a28/addition3/results/fig2_data.csv`. No label was read and no value changed. The figure departs
from the layout this addition fixed before any value was seen:

- the partitions are two side-by-side panels with the emotions named once, instead of two labeled rows per emotion;
- the x axis runs from −0.2 to 0.8, a range chosen after the values were seen (they lie between −0.03 and 0.74),
  instead of −1 to 1. The line at 0 stays, both panels share the axis, and the script stops if a value falls outside
  it;
- all text is at least 8 pt, and the figure is drawn at the column width, so it is placed unscaled.

The caption adds "with all systems included". Unchanged: the emotion order, the markers (U+E an open circle drawn
over INT's filled square), the grey connector, which is not an interval, and no whiskers or marks. The frozen
`make_fig2.py` and the figure the score drew (`outputs/revision/a28/addition3/results/fig2_per_emotion.*`) are
unchanged.

| file | SHA-256 |
|---|---|
| `outputs/revision/letter/make_fig2_panels.py` | `f2a76c84c086305e5256339ebe3e8110369122a2a5787cf03e3febbe116c6df5` |
| `outputs/revision/letter/figures/fig2_per_emotion_panels.pdf` | `20a948fa83eeecf6854648655a172622608833c3dcaf56e06b3dab8b07d3b3fe` |

A label-free check written for the same review, `outputs/revision/checks/verify_fig2_breakdown.py` (36 of 36 PASS;
`outputs/revision/checks/FIG2_CHECKS.md` and `fig2_breakdown_table.csv`), recomputes every per-emotion SD and
percentile interval from the saved replicates. It also ties the plotted points to Table II's R_target and the
per-emotion contrasts to the archived aggregates, for each encoder and dominant-system condition, and confirms the
per-emotion statements in Section III and that INT - REC-L reaches T - REC-L's interval conclusion on each corpus.

# A28 addition 4 — eGeMAPSv02 numbers for the letter, drafted 29 October 2026 BEFORE anything under it runs

Status: FROZEN on 29 October 2026 at 20:19. Approved by Md Raihan on 29 October 2026 in reply to the draft
(`A28_addition4_draft.md`) and two questions: "Approve, run all (Recommended)" for the approval, and "do all" for the
mechanism scope. Choices 2 and 4 were not asked separately and take the draft's first option (see "Choices"). Written
and frozen by the AI assistant at that instruction. Before freezing, the assistant changed the draft in four ways:
- the `feats` step became `predict`, which writes the development features and predictions, label-free, before
  anything is hashed (as A26 did);
- Part 3 computes all 88 functionals in one pass, the eight cues being a subset;
- the dry run's checks are spelled out;
- that INT and T coincide is recorded as a note, not a gate.

Nothing under this addition had run, and no eGeMAPS development value or cue-panel SD had been computed or seen, when
it was frozen.

## Why

Md Raihan asked to keep the eGeMAPS check and give its numbers: "the INT minus U+E difference with its bootstrap SD
for eGeMAPS on evaluation, development, CREMA-D and RAVDESS, as one row group in the main table, marked post hoc", the
RAVDESS interval reported as is, one name (eGeMAPSv02), and within-emotion feature correlations as measured evidence
for emotion-dependent weights. The letter had reported the check in words only, which a reader cannot review, and the
numbers do not exist in the letter's format:

- A25 (15 October) saved each eGeMAPS contrast's estimate and 95% interval but not its replicates, and A28 did not
  record these contrasts, so there is no SD.
- eGeMAPS was never run on the development partition. A25 predates A26 (20 October), and A26 re-ran nothing from A20
  to A25.
- The prespecified A25.2 cue panel (eight eGeMAPSv02 cues, within-emotion Spearman with EMOS on the training rows)
  shows associations that change sign across emotions. It has no uncertainty.

Archived values, for orientation (A25 outcome, intervals not SDs): INT − (U+E) +0.274 [+0.087, +0.337] on the
VoiceMOS evaluation set, +0.085 [+0.064, +0.110] on CREMA-D, +0.039 [−0.015, +0.077] on RAVDESS. On VoiceMOS, INT's
selected penalties (λ_w = 500, λ_δ = 100, so λ_w = Kλ_δ with K = 5) are the T limit, so INT and T coincide there.

## Status of the analysis

Post hoc. Part 1 replays archived estimates and adds their SDs; Parts 2 and 3 are new computations specified after the
primary results were scored. Nothing here has a decision rule beyond the letter's: a comparison whose 95% percentile
interval includes zero "did not establish a difference". The letter labels all of it post hoc.

## What runs

### Part 1: SDs for A25.2's archived eGeMAPS contrasts (replay)

- **Rows and predictions.** Exactly as A28 replays A25.1: `tds_a28.cols_a25(name, rows)`, whose columns already
  include A25.2's eGeMAPS read-outs (`outputs/final/a25/preds/egemaps_{voicemos,ravdess,cremad}_linear.csv`).
- **Draws.** A25's calls, unchanged: on the evaluation rows `tds_phase1.boot(..., RandomState(0))`, B = 4,000, with
  all systems and without sys010; on the acted corpora `tds_external.fold_boot(..., RandomState(0))`, fold-wise. These
  are the draws behind A25's intervals.
- **Contrasts.** On eGeMAPS: INT − (U+E) (the letter's), T − (U+E), INT − T. Views: VoiceMOS R_target with all systems
  (letter) and without sys010 (repository); RAVDESS and CREMA-D fold-wise (letter).
- **Reported.** Each replicate array's SD (ddof = 1), mean and 95% percentile interval. The arrays are saved so the
  SDs can be rechecked without labels.

### Part 2: eGeMAPS on the development partition (new)

- **Rows.** A26's 2,731 development rows (`outputs/final/a26/dev_rows.csv`), in that order.
- **Features (`predict`, audio only).** `tds_a25.egemaps_extractor()`, which pins `opensmile` 2.6.0 and the 88
  eGeMAPSv02 functional names and order. Input: the SV56-normalized 16 kHz waveforms A26's features read
  (`work/wav16k.npy` with `work/wav16k_index.csv`; all 2,731 development clips are in it), one `process_signal` call
  per whole clip. Any non-finite value stops the run; clips without voiced frames are counted and kept, as in A25.2.
- **Read-outs (`predict`, training labels only).** A25.2's VoiceMOS path (`tds_a25.predict_egemaps`): the selection is
  rerun on the training rows with A25.2's final grids and must return the recorded choice; U, U+E, T and INT are refit
  on all 12,746 training rows, each feature z-scored with the training rows' statistics (`tds_a25.vm_linear_predict`
  with `tds_a25.Standardise`), and applied to the development rows. The predictions are written and hashed before any
  held-out label is read.
- **Score.** R_target with A26's eligibility. Quantities: each read-out's R_target, INT − (U+E) (letter), T − (U+E),
  INT − T, and each read-out's eGeMAPS − SSL difference (encoder mean; repository). Views: all 13 systems (letter) and
  without sys012 (repository). Draws: `tds_phase1.boot(..., RandomState(0))`, B = 4,000, on the same rows as A26, with
  A26's SSL predictions as further columns, so the draws are those behind A26's and A28's development SDs.

### Part 3: uncertainty for the cue panel (mechanism evidence)

- **Statistic.** The tie-exact A25.2 cue panel (A25 correction 1, `tds_a25_cuecheck.cue_panel`) for all 88 functionals:
  for each intended emotion and functional, the Spearman correlation of feature and EMOS residuals after each
  (system, emotion) mean is removed, on A21's 12,746 training rows. Residuals are rounded to 12 decimals before ranking;
  groups under two clips are left out; NA with fewer than three groups or a constant residual. The eight prespecified
  cues (F0 mean, F0 variability, alpha ratio, loudness 20th to 80th percentile range, spectral flux, jitter, shimmer,
  HNR) are a subset of the 88.
- **Draws.** A21's two-stage design on the training rows (`tds_a23.vm_resamples`: systems, then utterances within each
  drawn system), RandomState(0), B = 4,000. Each drawn copy of a system is its own group, so a system drawn twice is
  centered as two groups. The panel is recomputed in every replicate.
- **Reported.** Per functional and emotion: SD (ddof = 1), 95% percentile interval, valid replicates (undefined ones
  counted, left out). The full 88 × 5 table goes to the repository, with the eight cues' replicate arrays.
- **Letter summary, fixed now, on the eight cues only.** (a) The number of cues, of eight, with two emotions whose
  intervals both exclude zero on opposite sides. (b) The cue with the largest spread between its highest and lowest
  within-emotion correlation, given as those two values with SDs. On the archived estimates (A25 outcome, seen on
  15 October) (b) is spectral flux, +0.191 for happy and −0.267 for sad; the SDs are not known. If (a) is zero, the
  letter says so. The all-88 table is never quoted in the letter; its count of functionals with opposite-signed
  intervals is repository-only, post hoc and uncorrected for multiple comparisons.
- **Reading.** Descriptive associations in the training data; not evidence of which cues listeners use.

## Gates

If a gate fails, nothing from that part is reported and the letter keeps its current text for it.

1. **Part 1 (`score`).** Every replayed estimate, interval end, share above zero and replicate count equals the
   archived A25.2 row in `outputs/final/results/a25_scores.csv` within 1e-12 (`tds_a28.gate`). In the same run, the
   encoder-mean A25.1 T − REC-L replicate arrays of the same draws equal the ones A28 saved
   (`outputs/revision/a28/results/bootstrap_contrasts.npz`, keys `A25.1|evaluation|R_target, all systems|encoder
   mean|T - REC-L`, `A25.1|ravdess|fold-wise|...` and `A25.1|cremad|fold-wise|...`) within 1e-12.
2. **Part 2 (`predict`).** Five evaluation clips (RandomState(0)) re-extracted reproduce A25's stored eGeMAPS values
   within 1e-9; the VoiceMOS selection returns A25.2's recorded choice; the refit reproduces A25.2's hashed evaluation
   predictions (`outputs/final/a25/preds/egemaps_voicemos_linear.csv`) within 1e-9. If any fails, no development
   feature or prediction is written.
3. **Part 2 (`score`).** The SSL read-outs' development R_target equals A26's archived values (`scores.csv`) within
   1e-12, and their encoder-mean INT − (U+E) replicate arrays equal A28's saved ones
   (`A26|development|R_target, all systems|encoder mean|INT - U+E` and `...|R_target, no sys012|...`) within 1e-12.
4. **Part 3.** The 88-column panel equals `tds_a25_cuecheck.cue_panel` on the eight cues for the same labels within
   1e-12 (both runs), and the full-sample panel equals `outputs/final/results/a25_cue_panel_tie_exact.csv` in all 40
   VoiceMOS cells within 1e-12 (`score`).
5. **Dry run.** Every step of `score` runs first at B = 4,000 on synthetic labels (seeds 34 evaluation, 35
   development, 36 RAVDESS, 37 CREMA-D, 38 training rows; VoiceMOS labels drawn from the training EMOS, acted rates
   binomial tenths), before any real held-out label is read. Its checks:
   - negative controls: no synthetic Part 1 INT − (U+E) estimate returns its archived row; the synthetic T − REC-L
     arrays are not A28's; the synthetic cue panel is not the archived one;
   - Part 2: adding the eGeMAPS columns leaves the SSL estimates and draws exactly as `tds_phase1.metrics` and `boot`
     give them on the SSL columns alone;
   - Part 3: the gate 4 comparison with `tds_a25_cuecheck.cue_panel`.

## What it can change in the letter

If the gates pass, every value is reported as it comes out, including a development contrast that is small, negative
or has an interval including zero:

- **Table I:** a row group "eGeMAPSv02 read-outs (post hoc)" with INT − (U+E) (SD) for the evaluation set (all 14
  systems), the development partition (all 13 systems), CREMA-D inside folds and RAVDESS inside folds. Generated by
  `src/tds_rev_tables.py` from this addition's outputs.
- **Section II-C:** the eGeMAPSv02 sentence (88 functionals, z-scored with training-row statistics, no dimensionality
  reduction) returns.
- **Section IV:** one sentence on the eGeMAPSv02 result, pointing to Table I, with RAVDESS reported as is; one sentence
  with the cue-panel summary, labeled post hoc and descriptive. "eGeMAPSv02" in both sections.
- Every computed value is archived whatever it shows.

## Label reads and code

- **Training labels** (Parts 2 and 3), as every read-out uses them.
- **Evaluation labels** through `tds_phase1.load_rows(eval_labels=True)` (Part 1). This set is previously inspected.
- **Acted-corpus labels** (Part 1), as A28 read them.
- **Development labels,** `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv`, checked against A26's SHA-256
  (Part 2). This is the **eighth read**, before the human audit, logged in the amendment log. The auditor's read would
  then be the ninth.
- **A new script, `src/tds_a28_add4.py`,** with `freeze`, `predict`, `dryrun`, `hash` and one locked `score` that
  records whether it ran before the human audit. It imports the hashed `tds_a28.py`, `tds_a25.py` and `tds_a26.py`, and
  `tds_a25_cuecheck.py`, without editing them. `freeze`, `predict`, `dryrun` and `hash` read no evaluation,
  development or acted-corpus label.
- Outputs go to `outputs/revision/a28/addition4/{feats,preds,dryrun,results}`. The outcome is appended to the
  amendment log (CRLF, append-only).

## Space

The eGeMAPS text and table rows need about 12 lines; page 4 has about 7 free (references [1] and [2] sit at its foot).
About 5 lines must come out elsewhere. A candidate is the "Further post-hoc checks are in the repository" sentence
(the T read-out swap and the nonlinear read-out), which reports two checks in words only. This is a letter decision,
made with Md Raihan when the numbers exist.

## Choices

1. **Development run:** now, before the human audit (the eighth development-label read). Answered: "Approve, run all".
2. **Exclusion views** (without sys010 and without sys012): repository only (draft default; not asked).
3. **Mechanism scope:** "do all": the eight prespecified cues with SDs for the letter summary, and all 88 functionals
   with SDs for the repository.
4. **Letter summary of the cue panel:** the count and the widest-spread cue, as fixed above (draft default; not asked).

## A28 addition 4 hashes, written 2026-10-29 20:34 before `score`

SHA-256 of the 70 files addition 4's `score` reads or rests on: the addition, its scorer, the hashed modules they import, the row and label files, the archived scores and cue panel, A28's replicate arrays, the eGeMAPS features, selections and predictions (A25.2's and the new development ones) and the B = 4000 dry run. The 41 files A28 also hashed still have A28's hashes. `score` refuses if any file changes.

| file | SHA-256 |
|---|---|
| `outputs/revision/a28/A28_addition4.md` | `5b6b413f6d1b0d8613085fd496c7f93416739bc9a46f1e12539165a515aa9ca3` |
| `src/tds_a28_add4.py` | `5fd3a64d7beefe7b53bdab4de9260635524803f528d6a1620aca0664d2df58a5` |
| `src/tds_a28.py` | `52632e037937bf8167735b59a2581c2584418b9dfd16c4a80f580642dd0cf55f` |
| `src/tds_a25.py` | `df62117709fcea2f67ee2811758d0bfc38f613867817e62bc7b716fb1997a603` |
| `src/tds_a25_cuecheck.py` | `46f332bad7bfe1e50da5ff8f09cac387e3f21fa1b40ad2d59920d4db58b171c6` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/final/a26/dev_rows.csv` | `dda38f9d7e641e7dcd92700ebd937db0c0013b0704ed9fb27a4895468b02f6b8` |
| `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv` | `b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e` |
| `outputs/final/results/a25_scores.csv` | `cc01d98d2b376acbe485f4eaae40c0e15a02068c8a2e312a9e8966cd9b96f681` |
| `outputs/final/results/a25_cue_panel_tie_exact.csv` | `54045a7b5e0034e569cbd177706c5ae854662d059a467c1e75e403ac4d343828` |
| `outputs/revision/a28/results/bootstrap_contrasts.npz` | `2f82cf13f605e7d34c82a4165ebc69f392e084be0c1756cb3633ad194aaae3e1` |
| `outputs/revision/a28/results/bootstrap_sd.csv` | `e860737e564e10f33adf039a04cbdff7093e3f148f4e62b03b031dade48c9350` |
| `outputs/final/a26/scores.csv` | `413ca34244c40254eccd5817b4642febdb1d8ff51e445d7c3c1a92c2d1faf887` |
| `outputs/final/a25/feats/egemaps_meta.json` | `24c5fd9f051df88b7812f6d87e74d1b751bd8c62a337cecc0fd06e53dfd90735` |
| `outputs/final/a25/selection/egemaps_grids.json` | `4be73d98afb7eb590a7d79e03e27548181f7d1894f141c0a0c16b2d8628b92c3` |
| `outputs/final/a25/selection/egemaps_voicemos_chosen_round1.csv` | `ecdea9efd1092530348fd68710cafb2c060e2835f72c9a206e6f5bd42189abf3` |
| `outputs/revision/a28/addition4/feats/egemaps_voicemos_dev.npy` | `0a803181c79954a5a52799b75910ec8b1d6b1759cdb0d94ad7f1084522ed1ee0` |
| `outputs/revision/a28/addition4/feats/egemaps_voicemos_dev_rows.csv` | `10258e7d0ba240c921ac9ba05dcdd5dd0e825ea385241def4c40e52bea1590ba` |
| `outputs/revision/a28/addition4/feats/egemaps_dev_meta.json` | `046e5f0e3483145c720b8b51b150154f4cd5d025b20016229cdc4966611c1b8b` |
| `outputs/revision/a28/addition4/preds/egemaps_voicemos_dev_linear.csv` | `1fdac525c7ef75eb8e53727531f3c7acdbc7cde58c761aa2414cdb7e4f384ce8` |
| `outputs/revision/a28/addition4/preds/PREDICT_A28_ADD4.md` | `7ee212c65467ed12df4daaeb7d949a40f816f369f29db1f2288095913c5cae65` |
| `outputs/final/a25/feats/egemaps_voicemos_train.npy` | `80887879e238f7ef990755e8acdc8c7d973c52e8822fbad41865b88a00ddba83` |
| `outputs/final/a25/feats/egemaps_voicemos_train_rows.csv` | `c4a230fdffc15b2f3e85e166caaad93ed565e9e25d2bcdcda0955a108d7e6065` |
| `outputs/final/a25/feats/egemaps_voicemos_eval.npy` | `889ddfec62785fb9b0caadaff2b3d430551ce30f74e3f290028d9d5ab9451f52` |
| `outputs/final/a25/feats/egemaps_voicemos_eval_rows.csv` | `159f14f6064e2daa2fbd7d2041a914c7765726f1bc96384fb40269f298406d34` |
| `outputs/final/a25/feats/egemaps_ravdess.npy` | `2597db27ef70ecd586ac6ea62a98184afa5ece739324687bd6c1b352e2c0d18b` |
| `outputs/final/a25/feats/egemaps_ravdess_rows.csv` | `cb466ebdd764ea8d4591ef534ec7c0818cbaeef797ab50316efedc02ba1c6d2a` |
| `outputs/final/a25/feats/egemaps_cremad.npy` | `80e753edc34a88fc73d2f460dd01bd3e7943302ab31b2e9a769baac8c530e09f` |
| `outputs/final/a25/feats/egemaps_cremad_rows.csv` | `8cdc15c2ea8a560c6001859126b93dcacf0c2b7542e1960bc52f5385e35a65d6` |
| `outputs/final/a25/preds/egemaps_voicemos_linear.csv` | `6f3cbb8d058bc7f6ab4fec174bf0565a98ac0b418e99bb37798cbdf40e2c20e6` |
| `outputs/final/a25/preds/recl_voicemos_wavlm.csv` | `3be3b4a3f663028fa53b5f011bfc7ff51b0a9fc1c5786053d17f1babad8a36f5` |
| `outputs/final/preds/rec_voicemos_wavlm.csv` | `56ab173c405d762630f5d34588e72850bbb3b194d54ac9f0d7a4f790519c1453` |
| `outputs/final/a25/preds/recl_voicemos_hubert.csv` | `5620523dd3157caacd94b592b5526327a32be6a52b2468b872ba877827a98baf` |
| `outputs/final/preds/rec_voicemos_hubert.csv` | `5a1e09a313c01b710648b111c23c0cacc0604b659532a5639ca33e30bb554a6e` |
| `outputs/final/a25/preds/egemaps_ravdess_linear.csv` | `5244703d61a85d03aa0ba120d99d90a50844e704893e00a9b24b098cdaeecc02` |
| `outputs/final/a25/preds/recl_ravdess_wavlm.csv` | `128dcd42aaf3ae945869ab34ec73d21392ef147a0e901d43a78521f5d852cbef` |
| `outputs/final/preds/rec_ravdess_wavlm.csv` | `b6995d3148ded284d96ad011460b12042a7ab50860d027f733f816f2ee4b9a31` |
| `outputs/final/a25/preds/recl_ravdess_hubert.csv` | `f9f56c3b50dfcd5a0a24cd5e70adfc1ddbc2c91caca44d1727851016c3828f0a` |
| `outputs/final/preds/rec_ravdess_hubert.csv` | `821286318718e97ecf218fb1a136961b21e1b000d27dcce00fc6ccd0e2904771` |
| `outputs/final/a25/preds/egemaps_cremad_linear.csv` | `a76cc7d881e475c4a038d77e27bfb791e11de0e9a04dd867b11c7e551c6100db` |
| `outputs/final/a25/preds/recl_cremad_wavlm.csv` | `73cbf7aa1c6f0c3880bd04b5a15cf2f3b69dc59660c2e3441b37f16b6d61e8c8` |
| `outputs/final/preds/rec_cremad_wavlm.csv` | `5428d9d0fab7bf997a17fdbea221d02ffca0e8ede2da2b958f09088260bd02b9` |
| `outputs/final/a25/preds/recl_cremad_hubert.csv` | `e35b2976bd03f131aee9523728b02c365fda530a3dbf6aab1d6594bebff9a145` |
| `outputs/final/preds/rec_cremad_hubert.csv` | `86e03f5e1205126fb415211a25e5a5e162eb2b97166d8504293d5aeefa1bad3c` |
| `outputs/tds/phase2/preds/wavlm_preds.csv` | `bd38c81e58f0c2e9c3dd99c2eeab67a716146242f2c7bd08148f6d4bc82f6dca` |
| `outputs/final/a26/preds/wavlm_dev_preds.csv` | `936f59c9650893ded573b51a598690007e34cbf0174dbcd9b2a25bdbb71bebe0` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/tds/phase2/preds/hubert_preds.csv` | `90902c6c9503127db923e555b236c29d5ed9df588cde7cc786c273d5b00d0d04` |
| `outputs/final/a26/preds/hubert_dev_preds.csv` | `d74011c89ec4378e34c308d149bd7eb143f16191e834f7a4c68e2d8c8b2048d1` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/tds/phase3/labels/labels_cremad.csv` | `7e04efa781f44bdf24d44ba09a9efeefec5288dd3032359f17b60805229cfdfe` |
| `outputs/revision/a28/addition4/dryrun/DRYRUN_A28_ADD4.md` | `e4720eb3425ef887032bac1fe967dda9f52e639e451b09c027b4a607cbb9f5d2` |
| `outputs/revision/a28/addition4/dryrun/dryrun_bootstrap_contrasts.npz` | `93f7aa04a04b9c81afe0482ae0b26a2ed9f20f1e90a0e2207fbcb60395d9ace0` |
| `outputs/revision/a28/addition4/dryrun/dryrun_cue_panel_boot.npz` | `5e7942947986ea4dd958ecbaf0b97d4e45627211474a2fdfebfda37f85902d97` |
| `outputs/revision/a28/addition4/dryrun/dryrun_cue_panel_sd.csv` | `e9ffeb089884b0cde97dfb6408ae55b95ea6f90adc27f29723fdf7b900fe1784` |
| `outputs/revision/a28/addition4/dryrun/dryrun_development.csv` | `bf5428bfb187cafc437f9807d5824c96b660dada522f3af7bb13ec562f814157` |
| `outputs/revision/a28/addition4/dryrun/dryrun_replay_sd.csv` | `2eecfc16022695781bb88a75848f3c23ada0c7616b65dffad237ad400872e395` |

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

# A28 addition 5 — the recognizer on the development partition, and SDs for the recognizer, nonlinear and swap comparisons, drafted 29 October 2026 BEFORE anything under it runs

Status: FROZEN on 29 October 2026 at 23:41. Approved by Md Raihan on 29 October 2026 in reply to the draft
(`A28_addition5_draft.md`) and three questions:
- "Approve Parts 1 + 2 (Recommended)";
- for where the numbers go: "In Section IV's text (Recommended)";
- for the nested cross-validation: "Draft it". That becomes a separate draft, A28 addition 6, which does not run under
  this addition.

Part 3 (REC-L selected by R_target) is therefore not part of this addition. Written and frozen by the AI assistant at
that instruction. Before freezing, the assistant fixed the exact code paths (below) after reading the original scorers.
Nothing under this addition had run, and no development REC-L value or new SD had been computed or seen, when it was
frozen.

## Why

Section IV reports three comparisons in words only, which a reader cannot review: "INT − REC-L led to the same three
conclusions", the T read-out swap (A23.1) and the retuned shared nonlinear read-out (A23 P4). Their estimates and 95%
intervals are archived, but A28 replayed none of them, so there are no SDs. REC-L was never run on the development
partition: A25 (15 October) predates A26 (20 October), and A26 re-ran nothing from A20 to A25.

## Status of the analysis

Post hoc. Part 1 replays archived estimates and adds SDs; Part 2 is a new computation specified after the primary
results were scored. The letter's rule applies: a comparison whose 95% percentile interval includes zero "did not
establish a difference".

## What runs

### Part 1: SDs for archived comparisons (evaluation and acted-corpus labels; no development label)

- **VoiceMOS evaluation, all systems, on one stream.** A28's columns (`tds_a28.cols_a25`) are combined with A23 P4's
  `NL-(U+E)` and `NL-INT` columns (`outputs/final/preds/nl4_voicemos_{enc}.csv`), using `tds_phase1.metrics` and
  `tds_phase1.boot` at RandomState(0), B = 4,000. Quantities:
  - INT − REC-L (A25.1), per encoder and encoder mean;
  - REC-L's own R_target per encoder (A25 absolute rows);
  - its encoder mean, which has no archived row and is the mean of the two encoders' replicate values;
  - T − NL4-(U+E) and INT − NL4-(U+E) (A23 P4).
- **The swap statistic on VoiceMOS** (A23.1): the T-swap block (`tswap_voicemos_{enc}.csv`, emotion order Neutral,
  Angry, Happy, Sad, Surprise), with `tds_external.per_group` at minimum 30 and `tds_a23.swap_stat`. The resamples are
  `tds_a23.vm_resamples` at RandomState(0), the stream `boot` consumes. Per encoder, plus the encoder mean.
- **Acted corpora, fold-wise, on one stream.** `cols_a25` with the P4 columns and the T-swap block, using
  `tds_external.by_fold` and `fold_boot` at RandomState(0). Quantities:
  - INT − REC-L and T and INT against NL4-(U+E), each by `fold_paired`;
  - REC-L's R_target by `fold_mean`, as `tds_a23.absolute_rows` takes it;
  - S as the mean over folds of `swap_stat`, as `tds_a23.score_external` takes it.
- **Gate (`score`).** Every replayed row equals its archived row within 1e-12 (`tds_a28.gate`: estimate, interval ends,
  share above zero and replicate count). The archived rows are in `a25_scores.csv`, `r2_nonlinear.csv` and
  `r1_swap.csv`. The encoder-mean A25.1 T − REC-L arrays of the same draws must equal A28's saved ones. If any gate
  fails, Part 1 reports nothing.

### Part 2: REC-L on the development partition (new; the ninth development-label read)

- **`predict`, before any held-out label.** A25.1's VoiceMOS REC-L path (`tds_a25.predict_recl`) is rerun:
  - the training features and pipeline are `tds_a23.vm_features` and `tds_phase2.Pipeline`;
  - the training listeners' category rates are `tds_a25.vm_cat`;
  - the cross-entropy selection (`tds_a25.select_binary` on A21's five folds) must return the recorded C
    (`recl_voicemos_{enc}_selection.csv`);
  - the refit (`soft_binary`, `binary_proba`) must reproduce A25.1's evaluation predictions within 1e-9.

  Only then is it applied to A26's development dump at A21's layer (`outputs/final/a26/frozen_feats/{enc}_dev.npy`),
  read at the intended emotion, and written to `outputs/revision/a28/addition5/preds/`.
- **`score`.** On A26's development rows, using `tds_phase1.metrics` and `boot` at RandomState(0) with A26's SSL
  columns alongside:
  - REC-L's R_target (per encoder and encoder mean), T − REC-L and INT − REC-L;
  - for all 13 systems (letter) and without sys012 (repository).

  The SSL R_target must equal A26's archived values within 1e-12, and the SSL INT − (U+E) arrays must equal A28's saved
  ones.
- **Dry run.** Synthetic labels: seeds 39 (evaluation), 40 (development), 41 (RAVDESS) and 42 (CREMA-D). It checks:
  - negative controls, Part 1: the synthetic INT − REC-L estimates and T − REC-L arrays must not return the archive;
  - Part 2: adding the REC-L columns leaves the SSL estimates and draws as the SSL columns alone give them.

## What it can change in the letter

If the gates pass, every value is reported as it comes out, in Section IV's text:
- INT − REC-L (SD) on the three sets replaces "led to the same three conclusions";
- REC-L on the development partition, labeled post hoc, with the partition's status phrase;
- the swap statistic and T − NL4-(U+E) (estimate, SD) replace the words-only clause.

Pages are left to Md Raihan.

## Label reads and code

- Training labels and the training listeners' category rates (`predict`).
- Evaluation and acted-corpus labels (`score`, Part 1).
- Development labels, checked against A26's SHA-256 (`score`, Part 2). This is the **ninth read**, before the human
  audit; the auditor's read would then be the tenth.
- `src/tds_a28_add5.py` (`freeze`, `predict`, `dryrun`, `hash`, one locked `score` with `--before-audit` recorded). It
  imports the hashed modules without editing them. Outputs go to `outputs/revision/a28/addition5/`, and the outcome is
  appended to the amendment log (CRLF, append-only).

## Choices

1. Part 2 now, before the human audit: "Approve Parts 1 + 2".
2. Part 3 (REC-L selected by R_target): not included.
3. Part 4 (nested system-held-out CV): drafted separately as A28 addition 6; nothing of it runs under this addition.
4. The numbers go in Section IV's text.

## A28 addition 5 hashes, written 2026-10-29 23:47 before `score`

SHA-256 of the 73 files addition 5's `score` reads or rests on: the addition, its scorer, the hashed modules they import, the row and label files, the archived scores, A28's replicate arrays, the prediction files (A21, A22, A23, A25, A26 and the new development REC-L) and the B = 4000 dry run. The 44 files A28 also hashed still have A28's hashes. `score` refuses if any file changes.

| file | SHA-256 |
|---|---|
| `outputs/revision/a28/A28_addition5.md` | `dc05485f1d5495b38e11911dca00908065f1f84f386c89a162ef371361a2fac9` |
| `src/tds_a28_add5.py` | `1c37d0c9af0ff059050e848408f86ccc4a9ef3aa22fbffc014fb2efacd0bed07` |
| `src/tds_a28.py` | `52632e037937bf8167735b59a2581c2584418b9dfd16c4a80f580642dd0cf55f` |
| `src/tds_a25.py` | `df62117709fcea2f67ee2811758d0bfc38f613867817e62bc7b716fb1997a603` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/final/a26/dev_rows.csv` | `dda38f9d7e641e7dcd92700ebd937db0c0013b0704ed9fb27a4895468b02f6b8` |
| `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv` | `b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e` |
| `outputs/final/results/a25_scores.csv` | `cc01d98d2b376acbe485f4eaae40c0e15a02068c8a2e312a9e8966cd9b96f681` |
| `outputs/final/results/r2_nonlinear.csv` | `4d0ca0f5264b4498f32a74d3ec9c8938293a6f5e0674ea73b514e266d885e875` |
| `outputs/final/results/r1_swap.csv` | `1301a969d6907cb215eb5a08ff7924f9190e9a3a5fd23749decb4bcf20a56483` |
| `outputs/revision/a28/results/bootstrap_contrasts.npz` | `2f82cf13f605e7d34c82a4165ebc69f392e084be0c1756cb3633ad194aaae3e1` |
| `outputs/revision/a28/results/bootstrap_sd.csv` | `e860737e564e10f33adf039a04cbdff7093e3f148f4e62b03b031dade48c9350` |
| `outputs/final/a26/scores.csv` | `413ca34244c40254eccd5817b4642febdb1d8ff51e445d7c3c1a92c2d1faf887` |
| `outputs/tds/phase2/pipeline.json` | `4c09c3c8e321090c61833e5fd89f99665043f40c936add61f4c3de33717c87cb` |
| `outputs/revision/a28/addition5/preds/PREDICT_A28_ADD5.md` | `74d7c7068aa1935320142cdc382e1442f1181bee84d51f0bc0832ebf695c3459` |
| `outputs/tds/phase2/preds/wavlm_preds.csv` | `bd38c81e58f0c2e9c3dd99c2eeab67a716146242f2c7bd08148f6d4bc82f6dca` |
| `outputs/final/a26/preds/wavlm_dev_preds.csv` | `936f59c9650893ded573b51a598690007e34cbf0174dbcd9b2a25bdbb71bebe0` |
| `outputs/final/a26/frozen_feats/wavlm_dev.npy` | `6a2d27febc8aa84eb01ccc0ac93630c6149f2f278307a6ac813f49b8d7cf747c` |
| `outputs/revision/a28/addition5/preds/recl_voicemos_wavlm_dev.csv` | `3da2c90a09a4a5e9f6655f26cfaa99193bb41d363cbaf4bf611ba1ee3e7b9c31` |
| `outputs/final/a25/preds/recl_voicemos_wavlm_selection.csv` | `f4ed76cc31631a88440c277ee78b06871f37ff8426f0edb70194d29ee1bca456` |
| `outputs/final/a25/preds/recl_voicemos_wavlm.csv` | `3be3b4a3f663028fa53b5f011bfc7ff51b0a9fc1c5786053d17f1babad8a36f5` |
| `outputs/final/preds/rec_voicemos_wavlm.csv` | `56ab173c405d762630f5d34588e72850bbb3b194d54ac9f0d7a4f790519c1453` |
| `outputs/final/preds/nl4_voicemos_wavlm.csv` | `6165c8daac1f3e62d4d6f513b3e3a4da326f25f1d4397a76847b31a713271adf` |
| `outputs/final/preds/tswap_voicemos_wavlm.csv` | `d244b39df70577e84b0a7aaad84491c61f6e289bf2d3b38d2b08330c3e3a5e1b` |
| `outputs/final/a25/preds/recl_ravdess_wavlm.csv` | `128dcd42aaf3ae945869ab34ec73d21392ef147a0e901d43a78521f5d852cbef` |
| `outputs/final/preds/rec_ravdess_wavlm.csv` | `b6995d3148ded284d96ad011460b12042a7ab50860d027f733f816f2ee4b9a31` |
| `outputs/final/preds/nl4_ravdess_wavlm.csv` | `417ee02c4f3994a4cf0cd672983da13cc80ebf17347936365c35d3cbf0ad7165` |
| `outputs/final/preds/tswap_ravdess_wavlm.csv` | `ce0035215ae78cd953236899cfba52e20c952e854f3e6127705b15e1bb783131` |
| `outputs/final/a25/preds/recl_cremad_wavlm.csv` | `73cbf7aa1c6f0c3880bd04b5a15cf2f3b69dc59660c2e3441b37f16b6d61e8c8` |
| `outputs/final/preds/rec_cremad_wavlm.csv` | `5428d9d0fab7bf997a17fdbea221d02ffca0e8ede2da2b958f09088260bd02b9` |
| `outputs/final/preds/nl4_cremad_wavlm.csv` | `b1a2c0a553713db6748166af13dfe91b26c43500331a482a74a2a1020ee5c60c` |
| `outputs/final/preds/tswap_cremad_wavlm.csv` | `c63f8fd936941a5121a4f753c9fad11bbb970f981341cebf16c5ffcd7f5f90fb` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/tds/phase2/preds/hubert_preds.csv` | `90902c6c9503127db923e555b236c29d5ed9df588cde7cc786c273d5b00d0d04` |
| `outputs/final/a26/preds/hubert_dev_preds.csv` | `d74011c89ec4378e34c308d149bd7eb143f16191e834f7a4c68e2d8c8b2048d1` |
| `outputs/final/a26/frozen_feats/hubert_dev.npy` | `d21f3dac9e954fce02d40fcd26036b9d3b4a15befa8e801546c049a35b0adeeb` |
| `outputs/revision/a28/addition5/preds/recl_voicemos_hubert_dev.csv` | `ceb3e950821d3c93dcaa03c2931ea4cdb8a65ec47e7103c7e5e9c579d51dce90` |
| `outputs/final/a25/preds/recl_voicemos_hubert_selection.csv` | `f5de21833ebbe8f3c2e14bf0470bb475d94cc4085db38395010ada72a893dfe6` |
| `outputs/final/a25/preds/recl_voicemos_hubert.csv` | `5620523dd3157caacd94b592b5526327a32be6a52b2468b872ba877827a98baf` |
| `outputs/final/preds/rec_voicemos_hubert.csv` | `5a1e09a313c01b710648b111c23c0cacc0604b659532a5639ca33e30bb554a6e` |
| `outputs/final/preds/nl4_voicemos_hubert.csv` | `1d7ea3951438589bd0d785ce8036cda78afbc60fb2b555915870d4d0ae9b5cb4` |
| `outputs/final/preds/tswap_voicemos_hubert.csv` | `8436db7592824b8ea3f2f87356464bf2d2345a118160a92ede194cbe406bb056` |
| `outputs/final/a25/preds/recl_ravdess_hubert.csv` | `f9f56c3b50dfcd5a0a24cd5e70adfc1ddbc2c91caca44d1727851016c3828f0a` |
| `outputs/final/preds/rec_ravdess_hubert.csv` | `821286318718e97ecf218fb1a136961b21e1b000d27dcce00fc6ccd0e2904771` |
| `outputs/final/preds/nl4_ravdess_hubert.csv` | `2e7084db3dd43fe2ad15b22043eb59b4f428640f08af07e9205a664a2a633033` |
| `outputs/final/preds/tswap_ravdess_hubert.csv` | `22e0ee2eb67eb10503d3cfa7aae56636944dae844a2328bc0e7ceddfcd619eef` |
| `outputs/final/a25/preds/recl_cremad_hubert.csv` | `e35b2976bd03f131aee9523728b02c365fda530a3dbf6aab1d6594bebff9a145` |
| `outputs/final/preds/rec_cremad_hubert.csv` | `86e03f5e1205126fb415211a25e5a5e162eb2b97166d8504293d5aeefa1bad3c` |
| `outputs/final/preds/nl4_cremad_hubert.csv` | `e88b72af9d7ddbc77c3ebc38255c9377ae7c450658d1975ae83b991de79b7a5d` |
| `outputs/final/preds/tswap_cremad_hubert.csv` | `c68a603f4d1d150e4f92d9b9b226b524e8a807a1f4459c23925c3317e6411bd9` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |
| `outputs/final/a25/preds/egemaps_voicemos_linear.csv` | `6f3cbb8d058bc7f6ab4fec174bf0565a98ac0b418e99bb37798cbdf40e2c20e6` |
| `outputs/final/a25/preds/egemaps_ravdess_linear.csv` | `5244703d61a85d03aa0ba120d99d90a50844e704893e00a9b24b098cdaeecc02` |
| `outputs/final/a25/preds/egemaps_cremad_linear.csv` | `a76cc7d881e475c4a038d77e27bfb791e11de0e9a04dd867b11c7e551c6100db` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/tds/phase3/labels/labels_cremad.csv` | `7e04efa781f44bdf24d44ba09a9efeefec5288dd3032359f17b60805229cfdfe` |
| `outputs/revision/a28/addition5/dryrun/DRYRUN_A28_ADD5.md` | `f3b4909194c260941a120ef4f105681dd852357869971b86f97d6c4c8f44f238` |
| `outputs/revision/a28/addition5/dryrun/dryrun_bootstrap_contrasts.npz` | `ec248de968bff5dc5155f49753791f7edde587574ad6f369eeaaa7324a30cf1c` |
| `outputs/revision/a28/addition5/dryrun/dryrun_development.csv` | `dcdeed2d5efcf26aa91728c0f0a3b4adbaca1fd874c53348732989050b083851` |
| `outputs/revision/a28/addition5/dryrun/dryrun_recl_encoder_mean.csv` | `91498d074b5c5955f145f20f5c4ab17f448f2890cf6cd1e8da81399a3e6dbd50` |
| `outputs/revision/a28/addition5/dryrun/dryrun_replay_sd.csv` | `25b3250dccb142f7b1af41560702310b5bbc939eb675c6e78936865723416622` |

## A28 addition 5 outcome -- 2026-10-29 23:51

`src/tds_a28_add5.py score` ran once (247 s; before the human audit: True). It read the evaluation labels, the acted-corpus labels and, for the ninth time, the development labels. Every check passed.

- [PASS] Part 1, evaluation: the draws are A28's (`A25.1|evaluation|R_target, all systems|encoder mean|T - REC-L` comes back): max |difference| 0.0e+00
- [INFO] Part 1, evaluation: 0 undefined correlations
- [PASS] Part 1, ravdess: the draws are A28's (`A25.1|ravdess|fold-wise|encoder mean|T - REC-L` comes back): max |difference| 0.0e+00
- [PASS] Part 1, cremad: the draws are A28's (`A25.1|cremad|fold-wise|encoder mean|T - REC-L` comes back): max |difference| 0.0e+00
- [PASS] Part 1: evaluation, R_target, all systems, wavlm, INT - REC-L returns its archived row outputs/final/results/a25_scores.csv:21: max |difference| 6.9e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, hubert, INT - REC-L returns its archived row outputs/final/results/a25_scores.csv:22: max |difference| 3.8e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, encoder mean, INT - REC-L returns its archived row outputs/final/results/a25_scores.csv:23: max |difference| 9.0e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, wavlm, T - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:5: max |difference| 4.2e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, hubert, T - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:6: max |difference| 9.7e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, encoder mean, T - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:7: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, wavlm, INT - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:8: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, hubert, INT - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:9: max |difference| 1.4e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, encoder mean, INT - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:10: max |difference| 4.2e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, wavlm, REC-L returns its archived row outputs/final/results/a25_scores.csv:11: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, R_target, all systems, hubert, REC-L returns its archived row outputs/final/results/a25_scores.csv:13: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, swap, wavlm, S returns its archived row outputs/final/results/r1_swap.csv:8: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, swap, hubert, S returns its archived row outputs/final/results/r1_swap.csv:9: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: evaluation, swap, encoder mean, S returns its archived row outputs/final/results/r1_swap.csv:10: max |difference| 0.0e+00, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, wavlm, INT - REC-L returns its archived row outputs/final/results/a25_scores.csv:161: max |difference| 8.3e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, hubert, INT - REC-L returns its archived row outputs/final/results/a25_scores.csv:162: max |difference| 8.3e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, encoder mean, INT - REC-L returns its archived row outputs/final/results/a25_scores.csv:163: max |difference| 8.3e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, wavlm, T - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:27: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, hubert, T - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:28: max |difference| 9.7e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, encoder mean, T - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:29: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, wavlm, INT - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:30: max |difference| 2.8e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, hubert, INT - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:31: max |difference| 6.9e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, encoder mean, INT - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:32: max |difference| 2.8e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, wavlm, REC-L returns its archived row outputs/final/results/a25_scores.csv:151: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: ravdess, fold-wise, hubert, REC-L returns its archived row outputs/final/results/a25_scores.csv:157: max |difference| 0.0e+00, 4000 valid
- [PASS] Part 1: ravdess, swap, wavlm, S returns its archived row outputs/final/results/r1_swap.csv:2: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: ravdess, swap, hubert, S returns its archived row outputs/final/results/r1_swap.csv:3: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: ravdess, swap, encoder mean, S returns its archived row outputs/final/results/r1_swap.csv:4: max |difference| 0.0e+00, 4000 valid
- [PASS] Part 1: cremad, fold-wise, wavlm, INT - REC-L returns its archived row outputs/final/results/a25_scores.csv:233: max |difference| 8.3e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, hubert, INT - REC-L returns its archived row outputs/final/results/a25_scores.csv:234: max |difference| 8.0e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, encoder mean, INT - REC-L returns its archived row outputs/final/results/a25_scores.csv:235: max |difference| 6.2e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, wavlm, T - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:49: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, hubert, T - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:50: max |difference| 2.8e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, encoder mean, T - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:51: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, wavlm, INT - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:52: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, hubert, INT - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:53: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, encoder mean, INT - NL4-(U+E) returns its archived row outputs/final/results/r2_nonlinear.csv:54: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: cremad, fold-wise, wavlm, REC-L returns its archived row outputs/final/results/a25_scores.csv:223: max |difference| 0.0e+00, 4000 valid
- [PASS] Part 1: cremad, fold-wise, hubert, REC-L returns its archived row outputs/final/results/a25_scores.csv:229: max |difference| 0.0e+00, 4000 valid
- [PASS] Part 1: cremad, swap, wavlm, S returns its archived row outputs/final/results/r1_swap.csv:5: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: cremad, swap, hubert, S returns its archived row outputs/final/results/r1_swap.csv:6: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 1: cremad, swap, encoder mean, S returns its archived row outputs/final/results/r1_swap.csv:7: max |difference| 5.6e-17, 4000 valid
- [PASS] Part 2: the SSL read-outs' development R_target equals A26's archived values: max |difference| 5.6e-17
- [PASS] Part 2, all systems: the draws are A28's (`A26|development|R_target, all systems|encoder mean|INT - U+E` comes back): max |difference| 5.6e-17
- [INFO] Part 2, all systems: 0 undefined correlations
- [PASS] Part 2, no sys012: the draws are A28's (`A26|development|R_target, no sys012|encoder mean|INT - U+E` comes back): max |difference| 5.6e-17
- [INFO] Part 2, no sys012: 0 undefined correlations

Post hoc. Full-sample estimate (paired bootstrap SD) and 95% percentile interval, B = 4,000.

Part 1, archived comparisons with their bootstrap SD:

| set | view | who | quantity | estimate (SD) | 95% percentile | gate |
|---|---|---|---|---:|---|---|
| evaluation | R_target, all systems | wavlm | INT - REC-L | +0.0071 (0.0263) | [-0.0284, +0.0761] | pass |
| evaluation | R_target, all systems | hubert | INT - REC-L | +0.0265 (0.0369) | [-0.0013, +0.1315] | pass |
| evaluation | R_target, all systems | encoder mean | INT - REC-L | +0.0168 (0.0301) | [-0.0116, +0.0997] | pass |
| evaluation | R_target, all systems | wavlm | T - NL4-(U+E) | +0.3437 (0.1142) | [+0.0722, +0.4279] | pass |
| evaluation | R_target, all systems | hubert | T - NL4-(U+E) | +0.3531 (0.1064) | [+0.1081, +0.4329] | pass |
| evaluation | R_target, all systems | encoder mean | T - NL4-(U+E) | +0.3484 (0.1096) | [+0.0941, +0.4282] | pass |
| evaluation | R_target, all systems | wavlm | INT - NL4-(U+E) | +0.3464 (0.1166) | [+0.0665, +0.4318] | pass |
| evaluation | R_target, all systems | hubert | INT - NL4-(U+E) | +0.3545 (0.1075) | [+0.1064, +0.4359] | pass |
| evaluation | R_target, all systems | encoder mean | INT - NL4-(U+E) | +0.3505 (0.1114) | [+0.0898, +0.4316] | pass |
| evaluation | R_target, all systems | wavlm | REC-L | +0.6391 (0.0494) | [+0.4794, +0.6860] | pass |
| evaluation | R_target, all systems | hubert | REC-L | +0.6202 (0.0483) | [+0.4668, +0.6621] | pass |
| evaluation | swap | wavlm | S | +0.6714 (0.0732) | [+0.4457, +0.7335] | pass |
| evaluation | swap | hubert | S | +0.6527 (0.0629) | [+0.4615, +0.7057] | pass |
| evaluation | swap | encoder mean | S | +0.6620 (0.0674) | [+0.4579, +0.7188] | pass |
| ravdess | fold-wise | wavlm | INT - REC-L | -0.0828 (0.0448) | [-0.1654, +0.0031] | pass |
| ravdess | fold-wise | hubert | INT - REC-L | -0.1345 (0.0476) | [-0.2152, -0.0315] | pass |
| ravdess | fold-wise | encoder mean | INT - REC-L | -0.1087 (0.0431) | [-0.1835, -0.0203] | pass |
| ravdess | fold-wise | wavlm | T - NL4-(U+E) | +0.1863 (0.0533) | [+0.0542, +0.2775] | pass |
| ravdess | fold-wise | hubert | T - NL4-(U+E) | +0.2603 (0.0746) | [+0.1139, +0.4002] | pass |
| ravdess | fold-wise | encoder mean | T - NL4-(U+E) | +0.2233 (0.0495) | [+0.1122, +0.3075] | pass |
| ravdess | fold-wise | wavlm | INT - NL4-(U+E) | +0.1870 (0.0570) | [+0.0475, +0.2830] | pass |
| ravdess | fold-wise | hubert | INT - NL4-(U+E) | +0.2424 (0.0783) | [+0.0959, +0.3953] | pass |
| ravdess | fold-wise | encoder mean | INT - NL4-(U+E) | +0.2147 (0.0525) | [+0.1003, +0.3081] | pass |
| ravdess | fold-wise | wavlm | REC-L | +0.4979 (0.0334) | [+0.4039, +0.5357] | pass |
| ravdess | fold-wise | hubert | REC-L | +0.5354 (0.0361) | [+0.4267, +0.5690] | pass |
| ravdess | swap | wavlm | S | +0.3897 (0.0337) | [+0.3072, +0.4320] | pass |
| ravdess | swap | hubert | S | +0.4045 (0.0357) | [+0.3177, +0.4471] | pass |
| ravdess | swap | encoder mean | S | +0.3971 (0.0322) | [+0.3151, +0.4335] | pass |
| cremad | fold-wise | wavlm | INT - REC-L | -0.0655 (0.0079) | [-0.0813, -0.0501] | pass |
| cremad | fold-wise | hubert | INT - REC-L | -0.0301 (0.0074) | [-0.0455, -0.0159] | pass |
| cremad | fold-wise | encoder mean | INT - REC-L | -0.0478 (0.0066) | [-0.0610, -0.0348] | pass |
| cremad | fold-wise | wavlm | T - NL4-(U+E) | +0.1483 (0.0104) | [+0.1282, +0.1687] | pass |
| cremad | fold-wise | hubert | T - NL4-(U+E) | +0.1476 (0.0103) | [+0.1270, +0.1671] | pass |
| cremad | fold-wise | encoder mean | T - NL4-(U+E) | +0.1480 (0.0096) | [+0.1290, +0.1666] | pass |
| cremad | fold-wise | wavlm | INT - NL4-(U+E) | +0.1460 (0.0107) | [+0.1255, +0.1668] | pass |
| cremad | fold-wise | hubert | INT - NL4-(U+E) | +0.1472 (0.0102) | [+0.1269, +0.1665] | pass |
| cremad | fold-wise | encoder mean | INT - NL4-(U+E) | +0.1466 (0.0096) | [+0.1279, +0.1651] | pass |
| cremad | fold-wise | wavlm | REC-L | +0.5723 (0.0087) | [+0.5495, +0.5837] | pass |
| cremad | fold-wise | hubert | REC-L | +0.5384 (0.0100) | [+0.5136, +0.5525] | pass |
| cremad | swap | wavlm | S | +0.4944 (0.0108) | [+0.4694, +0.5121] | pass |
| cremad | swap | hubert | S | +0.4781 (0.0112) | [+0.4532, +0.4968] | pass |
| cremad | swap | encoder mean | S | +0.4862 (0.0099) | [+0.4640, +0.5026] | pass |

REC-L's R_target, encoder mean (no archived row; mean of the two encoders' replicate values):

| set | estimate (SD) | 95% percentile |
|---|---:|---|
| evaluation | +0.6296 (0.0482) | [+0.4744, +0.6726] |
| ravdess | +0.5166 (0.0314) | [+0.4224, +0.5474] |
| cremad | +0.5554 (0.0088) | [+0.5327, +0.5671] |

Part 2, the development partition (A25.1's REC-L refit, A26's draws):

| view | who | quantity | estimate (SD) | 95% percentile |
|---|---|---|---:|---|
| R_target, all systems | wavlm | REC-L | +0.5445 (0.0997) | [+0.3587, +0.7125] |
| R_target, all systems | hubert | REC-L | +0.5447 (0.0987) | [+0.3569, +0.7090] |
| R_target, all systems | encoder mean | REC-L | +0.5446 (0.0987) | [+0.3582, +0.7086] |
| R_target, all systems | wavlm | T - REC-L | +0.0248 (0.0219) | [-0.0365, +0.0547] |
| R_target, all systems | hubert | T - REC-L | +0.0158 (0.0239) | [-0.0323, +0.0679] |
| R_target, all systems | encoder mean | T - REC-L | +0.0203 (0.0209) | [-0.0345, +0.0545] |
| R_target, all systems | wavlm | INT - REC-L | +0.0226 (0.0197) | [-0.0278, +0.0537] |
| R_target, all systems | hubert | INT - REC-L | +0.0157 (0.0236) | [-0.0269, +0.0694] |
| R_target, all systems | encoder mean | INT - REC-L | +0.0192 (0.0196) | [-0.0253, +0.0557] |
| R_target, no sys012 | wavlm | REC-L | +0.6749 (0.0440) | [+0.5552, +0.7256] |
| R_target, no sys012 | hubert | REC-L | +0.6713 (0.0417) | [+0.5608, +0.7237] |
| R_target, no sys012 | encoder mean | REC-L | +0.6731 (0.0407) | [+0.5627, +0.7203] |
| R_target, no sys012 | wavlm | T - REC-L | +0.0109 (0.0292) | [-0.0492, +0.0676] |
| R_target, no sys012 | hubert | T - REC-L | +0.0265 (0.0354) | [-0.0571, +0.0843] |
| R_target, no sys012 | encoder mean | T - REC-L | +0.0187 (0.0303) | [-0.0504, +0.0701] |
| R_target, no sys012 | wavlm | INT - REC-L | +0.0150 (0.0268) | [-0.0388, +0.0677] |
| R_target, no sys012 | hubert | INT - REC-L | +0.0308 (0.0342) | [-0.0499, +0.0866] |
| R_target, no sys012 | encoder mean | INT - REC-L | +0.0229 (0.0283) | [-0.0413, +0.0709] |

# A28 addition 7 — SDs for the transcript-prior control and the swap's two parts, the swap on the development partition, and REC-L selected by R_target, recorded 30 October 2026 BEFORE anything under it runs

Status: FROZEN on 30 October 2026 at 10:59. Approved by Md Raihan on 30 October 2026 in four answers to the draft's
open choices (`outputs/revision/a28/A28_addition7_draft.md`): "Run Part 1 now (Recommended)", "Include Part 2
(Recommended)", "Include in Part 1's read (Recommended)" (Part 3) and "Include Part 4". Drafted by the AI assistant
from a combined review Md Raihan pasted. The development labels are read for the tenth time, before the human audit,
as the first answer accepted.

## Why

- **Transcript prior.** Section IV gives the archived A27 Block 3A estimates (encoder means). INT − (U+E) in
  within-emotion partial Spearman correlation, prior held fixed, is +0.312 on the 2,630 covered evaluation utterances
  and +0.193 on the 2,624 covered development utterances. Unadjusted on the same utterances, it is +0.353 and +0.222
  (`outputs/final/a27/results/b3a_con.csv`). A28 replayed none of Block 3A, so these values have no SDs, and the review
  forbids deriving SDs from the percentile intervals.
- **Swap parts.** On VoiceMOS evaluation, S = 0.662 (0.067) splits exactly into 0.644 for the own read-outs (T's
  R_target) and −0.018 for the other emotions' read-outs (`outputs/final/results/r1_swap_matrix.csv`). The second
  value has no SD. On the acted corpora S is a mean over folds, so the split must be computed fold by fold.
- **Swap on development.** Section IV says the check was not run on the development partition.
- **REC-L's selection objective.** REC-L chose C by held-out cross-entropy, the read-outs by held-out R_target. Section
  II-C says we did not test how this difference affects the comparison.

## Status of the analysis

Post hoc. Part 1 replays archived estimates and adds SDs. Parts 2 to 4 are computations specified after the primary
results were scored. The letter's rule applies: a comparison whose 95% percentile interval includes zero "did not
establish a difference".

## What runs

### Part 1: SDs for A27 Block 3A (replay; evaluation and development labels)

- `tds_a27.block3a`'s computation, run with A27's own helpers (`train_info`, `transcripts`, `prior`, `voicemos`,
  `codes`, `weights`, `by_emotion`, `hier_draws`) on the covered utterances of each partition. B = 4,000,
  `RandomState(0)` per partition, as A27 ran it, with the replicate arrays kept. The statistics are the unadjusted
  R_target contrast and the partial-Spearman contrast, INT − (U+E), per encoder and encoder mean.
- **Gates:** the coverage counts (utterances, covered utterances, held-out and covered pairs) equal
  `b3a_cov.csv`. Each replayed estimate, 95% interval, fraction above zero and valid-replicate count equals its row of
  `b3a_con.csv` within 1e-12 (`tds_a28.gate`). A row whose gate fails reports nothing.

### Part 2: SDs for the swap's two parts (evaluation and acted-corpus labels)

- The parts follow `tds_a23.swap_stat`'s rows: eligible targets with a finite diagonal and at least one finite
  off-diagonal cell. Own is the mean of their diagonal; other is the mean over those rows of their finite off-diagonal
  means. S = own − other.
- **VoiceMOS evaluation:** A23.1's T swap columns (`outputs/final/preds/tswap_voicemos_{enc}.csv`),
  `tds_external.per_group` with at least 30 utterances. Resampled with `tds_a23.vm_resamples` at `RandomState(0)`, as
  addition 5 ran S.
- **Acted corpora:** the same parts inside each outer fold (`tds_external.by_fold` and `fold_boot` at
  `RandomState(0)`, as addition 5), then averaged over folds with `nanmean`, as S is.
- **Gates:** own − other reproduces addition 5's saved S arrays (`addition5/results/bootstrap_contrasts.npz`, keys
  `A23.1|{place}|swap|{who}|S`) within 1e-12 in every replicate, and its full-sample value reproduces addition 5's
  estimate. On VoiceMOS evaluation, the own part's full-sample value and replicate array equal T's R_target from
  `tds_phase1.metrics` and `tds_phase1.boot` on the same seed within 1e-12 (a structural check; the dry run tests it
  on synthetic labels).

### Part 3: the swap on the development partition (new; within Part 1's development read)

- **Predict, label-free.** A21's T heads are refit on the 12,746 training rows with A21's selected penalties
  (`outputs/tds/phase2/linear_selected.csv`) and A21's pipeline, as `tds_a23.predict_swap` rebuilt them. Every head
  is applied to every development utterance with A26's features (`outputs/final/a26/frozen_feats/{enc}_dev.npy`,
  A21's layer).
- **Gates before any development label is read:**
  - the rebuilt heads reproduce A23.1's evaluation swap file (all five columns) within 1e-9;
  - each development utterance's own-emotion column equals A26's T development prediction within 1e-9.

  The predictions are written and hashed.
- **Score:** S, own and other on all 13 development systems, per encoder and encoder mean. Resampled with
  `tds_a23.vm_resamples` at `RandomState(0)`, which consumes the stream as `tds_phase1.boot` does, so the draws are
  A26's.
- **Gates:** `tds_phase1.boot` on A26's SSL columns at the same seed returns A28's saved INT − (U+E) array for the
  development partition. The own part equals T's R_target from that run, in every replicate, within 1e-12.

### Part 4: REC-L selected by training-fold R_target (REC-L′)

- **Predict.** A25.1's REC-L model and C grid (`tds_a25.soft_binary` on VoiceMOS, `soft_multinomial` on the acted
  corpora; C in {1e-4, ..., 100}), with C chosen by mean held-out R_target (`tds_phase1.r_target_1`), first maximum
  in grid order, instead of cross-entropy:
  - VoiceMOS: over A21's five system-grouped training folds, with training EMOS;
  - acted corpora: inside each outer-training set over A22's inner folds (the other outer folds), with those
    training actors' recognition rates, as A22's nested selection does.

  The held-out actors' rates are never used to predict them. Then REC-L′ is refit on all training rows (each
  outer-training set on the acted corpora) and read at the intended emotion. On RAVDESS, neutral and calm targets sum
  the two probabilities (`tds_a23.rec_score`). Development predictions use A26's features.
- **Gate before any prediction of held-out rows:** with C fixed at A25.1's recorded value, the same code reproduces
  A25.1's evaluation predictions (VoiceMOS) and its held-out predictions in every outer fold (acted corpora) within
  1e-9. If R_target selects the recorded C, REC-L′ equals REC-L, and the report says so.
- **Score:** REC-L′'s R_target, T − REC-L′ and INT − REC-L′, per encoder and encoder mean.
  - VoiceMOS evaluation: `tds_phase1.boot` with A25's columns. Gate: T − REC-L returns A28's saved array.
  - Development partition: `tds_phase1.boot` with A26's SSL columns and addition 5's development REC-L. Gates: the SSL
    INT − (U+E) array returns A28's, and T − REC-L returns addition 5's.
  - Acted corpora, fold-wise: `tds_external.fold_boot` with A25's columns. Gate: T − REC-L returns A28's array.

  The original REC-L stays the baseline in Table III.

## What it can change in the letter

If the gates pass, every value is reported as it comes out:
- Section IV, transcript prior: the four values get their SDs.
- Section IV, swap: the own and other parts get SDs. The clause "this check was not run on the development partition"
  is replaced by the development result (post hoc, with the partition's status phrase).
- Section II-C: "we did not test how this difference in selection affects the comparison" is replaced by one sentence
  on REC-L′, whichever way it falls.
- Pages are left to Md Raihan.

## Label reads and code

- Training EMOS and training category rates (Part 4, VoiceMOS predictions).
- The acted corpora's training-actor rates inside each outer fold (Part 4 predictions; A22's nested design).
- Evaluation labels and acted-corpus labels (scoring, Parts 1, 2 and 4).
- Development labels, checked against A26's SHA-256 (Parts 1, 3 and 4, read once in the scoring run). This is the
  **tenth read**, before the human audit; the auditor's read would be the eleventh.
- A new script, `src/tds_a28_add7.py`, with these steps:
  - `freeze`;
  - `predict` (Parts 3 and 4; no held-out label);
  - `dryrun` (synthetic labels, B = 4,000, seeds 43 to 46);
  - `hash`;
  - one locked `score`.

  It imports the hashed modules without editing them. Outputs go to `outputs/revision/a28/addition7/`, and the
  outcome is appended to the amendment log.

## A28 addition 7 hashes, written 2026-10-30 11:10 before `score`

SHA-256 of the 93 files addition 7's `score` reads or rests on: the addition, its scorer, the hashed modules they import, the row, transcript and label files, A27's Block 3A results, the replicate arrays of A28 and addition 5, the prediction files (A21, A22, A23, A25, A26, addition 5 and the new development swap columns and REC-L') and the B = 4000 dry run. The 43 files A28 also hashed still have A28's hashes. `score` refuses if any file changes.

| file | SHA-256 |
|---|---|
| `outputs/revision/a28/A28_addition7.md` | `f8ce00c29cd0a53573f4c787b56180be099270a72400d683dddbed078317c4a9` |
| `src/tds_a28_add7.py` | `faa80c278815156829d6c6d14954e14bc91f8fed4416486fcd16add434fa6b4a` |
| `src/tds_a28.py` | `52632e037937bf8167735b59a2581c2584418b9dfd16c4a80f580642dd0cf55f` |
| `src/tds_a27.py` | `236b23e67853b8c500a9a6f1e6c0f2c47d1a87d6505ecdedb0e482f9df8c45b9` |
| `src/tds_a25.py` | `df62117709fcea2f67ee2811758d0bfc38f613867817e62bc7b716fb1997a603` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/final/a26/dev_rows.csv` | `dda38f9d7e641e7dcd92700ebd937db0c0013b0704ed9fb27a4895468b02f6b8` |
| `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv` | `b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e` |
| `vmc2026-track2/metadata.csv` | `b93a107b5ca53ab7920091212624350f18eb0d57caabd79f4e3d7e95d3dab8b2` |
| `vmc2026_track2_eval_phase_distro/metadata.csv` | `ecdf1a83055d7807796770e5f7fddda53c233ba5b59edf6a039914cdd2f29af1` |
| `outputs/final/a27/results/b3a_con.csv` | `00449d760247cdb055dfba82408c6d5e6d4cebb519cd85eddd337e769f1dae76` |
| `outputs/final/a27/results/b3a_cov.csv` | `90120333366070921670ab165ae03cb0585d8c7ddf04b3ec363a025c7be4c2cb` |
| `outputs/revision/a28/results/bootstrap_contrasts.npz` | `2f82cf13f605e7d34c82a4165ebc69f392e084be0c1756cb3633ad194aaae3e1` |
| `outputs/revision/a28/results/bootstrap_sd.csv` | `e860737e564e10f33adf039a04cbdff7093e3f148f4e62b03b031dade48c9350` |
| `outputs/revision/a28/results/metrics_revision.csv` | `89ae6b2c80dd95e22777b691e9b45220de431566b245f4886c0ae8a78b67c1d4` |
| `outputs/revision/a28/addition5/results/bootstrap_contrasts.npz` | `169ddca5ea8d092d74251c6938233fcef113d38cd5c24da9b47e2576a94a7bca` |
| `outputs/revision/a28/addition5/results/replay_sd.csv` | `301ac086071262db1b8f3dd9928e1b14a88877f077426504e16ebdab6215d87a` |
| `outputs/tds/phase2/pipeline.json` | `4c09c3c8e321090c61833e5fd89f99665043f40c936add61f4c3de33717c87cb` |
| `outputs/tds/phase2/linear_selected.csv` | `dce36ec92f98c94bfbcaa0f0d1b63c0f8e492dcb86ad384752e71068abd1344e` |
| `work/utt_table.csv` | `a207823586ca9fb87024378f911ab8a62d8af65685d187f1a64790b555ecaa0b` |
| `outputs/revision/a28/addition7/preds/PREDICT_A28_ADD7.md` | `0543ae0faac9a18c85c52194b7e68454b0029dc4bb87711a0d2f4c52c8ab98c6` |
| `outputs/tds/phase2/preds/wavlm_preds.csv` | `bd38c81e58f0c2e9c3dd99c2eeab67a716146242f2c7bd08148f6d4bc82f6dca` |
| `outputs/final/a26/preds/wavlm_dev_preds.csv` | `936f59c9650893ded573b51a598690007e34cbf0174dbcd9b2a25bdbb71bebe0` |
| `outputs/final/a26/frozen_feats/wavlm_dev.npy` | `6a2d27febc8aa84eb01ccc0ac93630c6149f2f278307a6ac813f49b8d7cf747c` |
| `outputs/revision/a28/addition5/preds/recl_voicemos_wavlm_dev.csv` | `3da2c90a09a4a5e9f6655f26cfaa99193bb41d363cbaf4bf611ba1ee3e7b9c31` |
| `outputs/revision/a28/addition7/preds/tswap_dev_wavlm.csv` | `bee1e78cd240f758210d717d365e537cf4fdfd4e9e83a2c8b3bb5cc32892b437` |
| `outputs/revision/a28/addition7/preds/recl2_voicemos_wavlm.csv` | `9e609e3744cf10d842fdde79b80921ad35b3b4251dcf9878ce240b1aa0c378ac` |
| `outputs/revision/a28/addition7/preds/recl2_voicemos_wavlm_dev.csv` | `cb3bbcfa515757be9b6d6871869a351db5e57b24b0ef4fe3a2bf97509dd84394` |
| `outputs/revision/a28/addition7/preds/recl2_voicemos_wavlm_selection.csv` | `558ce662f1109e70b051a2a2c8118abc7921c1c498dfefd240a31f132b89268a` |
| `outputs/final/a25/preds/recl_voicemos_wavlm.csv` | `3be3b4a3f663028fa53b5f011bfc7ff51b0a9fc1c5786053d17f1babad8a36f5` |
| `outputs/final/a25/preds/recl_voicemos_wavlm_selection.csv` | `f4ed76cc31631a88440c277ee78b06871f37ff8426f0edb70194d29ee1bca456` |
| `outputs/final/preds/rec_voicemos_wavlm.csv` | `56ab173c405d762630f5d34588e72850bbb3b194d54ac9f0d7a4f790519c1453` |
| `outputs/final/preds/tswap_voicemos_wavlm.csv` | `d244b39df70577e84b0a7aaad84491c61f6e289bf2d3b38d2b08330c3e3a5e1b` |
| `outputs/final/a25/preds/recl_ravdess_wavlm.csv` | `128dcd42aaf3ae945869ab34ec73d21392ef147a0e901d43a78521f5d852cbef` |
| `outputs/final/a25/preds/recl_ravdess_wavlm_selection.csv` | `39d6d2463b13b6408269a7d502b54487ccf396bb1f851bba6115890c1979375a` |
| `outputs/final/preds/rec_ravdess_wavlm.csv` | `b6995d3148ded284d96ad011460b12042a7ab50860d027f733f816f2ee4b9a31` |
| `outputs/final/preds/tswap_ravdess_wavlm.csv` | `ce0035215ae78cd953236899cfba52e20c952e854f3e6127705b15e1bb783131` |
| `outputs/final/a25/preds/recl_cremad_wavlm.csv` | `73cbf7aa1c6f0c3880bd04b5a15cf2f3b69dc59660c2e3441b37f16b6d61e8c8` |
| `outputs/final/a25/preds/recl_cremad_wavlm_selection.csv` | `ed2d91b34a9826b2a1e8551635452e2b3de2946e10829b154101086ff436cda5` |
| `outputs/final/preds/rec_cremad_wavlm.csv` | `5428d9d0fab7bf997a17fdbea221d02ffca0e8ede2da2b958f09088260bd02b9` |
| `outputs/final/preds/tswap_cremad_wavlm.csv` | `c63f8fd936941a5121a4f753c9fad11bbb970f981341cebf16c5ffcd7f5f90fb` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/revision/a28/addition7/preds/recl2_ravdess_wavlm.csv` | `89cb2925d687a2273a2a0328a77d437316c2ac98815a3b16661de17f1620416d` |
| `outputs/revision/a28/addition7/preds/recl2_ravdess_wavlm_selection.csv` | `2f26b6bc7907d69239acd5065cecd7f327e745da58266f5ba778cf86bcd15adc` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/revision/a28/addition7/preds/recl2_cremad_wavlm.csv` | `5e79ae68656acc6c260df07b5b296dfaa6db4d626320f9b9df5ab5c66bf9166a` |
| `outputs/revision/a28/addition7/preds/recl2_cremad_wavlm_selection.csv` | `d329986651c9bbc620778af00a3f46316bb7cab3dac350cb95725609b6789644` |
| `outputs/tds/phase2/preds/hubert_preds.csv` | `90902c6c9503127db923e555b236c29d5ed9df588cde7cc786c273d5b00d0d04` |
| `outputs/final/a26/preds/hubert_dev_preds.csv` | `d74011c89ec4378e34c308d149bd7eb143f16191e834f7a4c68e2d8c8b2048d1` |
| `outputs/final/a26/frozen_feats/hubert_dev.npy` | `d21f3dac9e954fce02d40fcd26036b9d3b4a15befa8e801546c049a35b0adeeb` |
| `outputs/revision/a28/addition5/preds/recl_voicemos_hubert_dev.csv` | `ceb3e950821d3c93dcaa03c2931ea4cdb8a65ec47e7103c7e5e9c579d51dce90` |
| `outputs/revision/a28/addition7/preds/tswap_dev_hubert.csv` | `9f21aa6b53b3c1f8ed44572001b8c19477325cecee26816fa2e82f9a8c9839fa` |
| `outputs/revision/a28/addition7/preds/recl2_voicemos_hubert.csv` | `cd7453461ca7fd1e59e8bad527393e4ebabc4d31182c6c5c2169b9000bb1fc5b` |
| `outputs/revision/a28/addition7/preds/recl2_voicemos_hubert_dev.csv` | `b53a76dc3dec3ffb9ab7a8896fa4082613171686430e5d62877f88efd6baaa6f` |
| `outputs/revision/a28/addition7/preds/recl2_voicemos_hubert_selection.csv` | `fc437ce6ac2ec1b9846c6bea75f011281acfab4755e7fab2bbae61dff00a69ac` |
| `outputs/final/a25/preds/recl_voicemos_hubert.csv` | `5620523dd3157caacd94b592b5526327a32be6a52b2468b872ba877827a98baf` |
| `outputs/final/a25/preds/recl_voicemos_hubert_selection.csv` | `f5de21833ebbe8f3c2e14bf0470bb475d94cc4085db38395010ada72a893dfe6` |
| `outputs/final/preds/rec_voicemos_hubert.csv` | `5a1e09a313c01b710648b111c23c0cacc0604b659532a5639ca33e30bb554a6e` |
| `outputs/final/preds/tswap_voicemos_hubert.csv` | `8436db7592824b8ea3f2f87356464bf2d2345a118160a92ede194cbe406bb056` |
| `outputs/final/a25/preds/recl_ravdess_hubert.csv` | `f9f56c3b50dfcd5a0a24cd5e70adfc1ddbc2c91caca44d1727851016c3828f0a` |
| `outputs/final/a25/preds/recl_ravdess_hubert_selection.csv` | `4dbc96bc60f9325370326df079110bb99a89732125f736b08c9cfe0172fe87c7` |
| `outputs/final/preds/rec_ravdess_hubert.csv` | `821286318718e97ecf218fb1a136961b21e1b000d27dcce00fc6ccd0e2904771` |
| `outputs/final/preds/tswap_ravdess_hubert.csv` | `22e0ee2eb67eb10503d3cfa7aae56636944dae844a2328bc0e7ceddfcd619eef` |
| `outputs/final/a25/preds/recl_cremad_hubert.csv` | `e35b2976bd03f131aee9523728b02c365fda530a3dbf6aab1d6594bebff9a145` |
| `outputs/final/a25/preds/recl_cremad_hubert_selection.csv` | `3e427e045b71619f758c2fa43d782fcef7c79f22af805d4838299a1b6ba1ab7b` |
| `outputs/final/preds/rec_cremad_hubert.csv` | `86e03f5e1205126fb415211a25e5a5e162eb2b97166d8504293d5aeefa1bad3c` |
| `outputs/final/preds/tswap_cremad_hubert.csv` | `c68a603f4d1d150e4f92d9b9b226b524e8a807a1f4459c23925c3317e6411bd9` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/revision/a28/addition7/preds/recl2_ravdess_hubert.csv` | `1d0f4764d1d32b27ae7d8efccedafaa98b23acf82a3709f5e86e08e34c45ea86` |
| `outputs/revision/a28/addition7/preds/recl2_ravdess_hubert_selection.csv` | `77bf8ba8d1bd4b96d618f41b5f23def54a63886db5f56bc1ec4302711f12a12b` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |
| `outputs/revision/a28/addition7/preds/recl2_cremad_hubert.csv` | `ce06775101ea7cefb6a2dabf9526e473324b1a6cdd7fd310d5d3472d28401ebb` |
| `outputs/revision/a28/addition7/preds/recl2_cremad_hubert_selection.csv` | `569737fd89a524e5c4d6cf98b72952f5287d0157f34aeee3b36f3166914687c9` |
| `outputs/final/a25/preds/egemaps_voicemos_linear.csv` | `6f3cbb8d058bc7f6ab4fec174bf0565a98ac0b418e99bb37798cbdf40e2c20e6` |
| `outputs/final/a25/preds/egemaps_ravdess_linear.csv` | `5244703d61a85d03aa0ba120d99d90a50844e704893e00a9b24b098cdaeecc02` |
| `outputs/final/a25/preds/egemaps_cremad_linear.csv` | `a76cc7d881e475c4a038d77e27bfb791e11de0e9a04dd867b11c7e551c6100db` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/tds/phase3/labels/labels_cremad.csv` | `7e04efa781f44bdf24d44ba09a9efeefec5288dd3032359f17b60805229cfdfe` |
| `outputs/revision/a28/addition7/dryrun/DRYRUN_A28_ADD7.md` | `50bc33e403a08bce431cea69154fca713d75fc2dd942d3701fed2f068673a698` |
| `outputs/revision/a28/addition7/dryrun/dryrun_bootstrap_contrasts.npz` | `a52d5c3d403bb66a2e7a519cb9fc56e749122693928a144f603bb57a516de205` |
| `outputs/revision/a28/addition7/dryrun/dryrun_recl_rtarget.csv` | `e9e9277cd949e31152a13048e00630f82958e5a6e4dfc22dd2f66119aaed0898` |
| `outputs/revision/a28/addition7/dryrun/dryrun_replay_sd.csv` | `a8d9823d4cb198b822377fe39e6bdba828158b17387133f42eaa2fc6d65b0d9c` |
| `outputs/revision/a28/addition7/dryrun/dryrun_swap_parts.csv` | `1a9eb8a8e268dc0fcd77b6e9f23f7e39bff50009fc9a213d9ab4fdcaa31f8182` |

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

# A28 addition 8 — the shared nonlinear read-out against U+E, on the development partition too, and a null-based test for the cue-pair differences, recorded 30 October 2026 BEFORE anything under it runs

Status: FROZEN on 30 October 2026 at 11:56. Approved by Md Raihan on 30 October 2026 in three answers to the draft's
open choices (`outputs/revision/a28/A28_addition8_draft.md`): "Include Part A (Recommended)", "Include Part B" and
"Include Part C". Drafted by the AI assistant from a second combined review Md Raihan pasted. The development labels
are read for the eleventh time, before the human audit, as the second answer accepted.

## Why

- **Nonlinear against U+E.** A23 P4 scored NL-(U+E) − (U+E) (`outputs/final/results/r2_nonlinear.csv`, encoder
  means): −0.0022 [−0.0265, +0.0254] on VoiceMOS evaluation, −0.1168 [−0.2303, −0.0533] on RAVDESS and +0.0198
  [+0.0132, +0.0273] on CREMA-D. These have no SDs. NL-(U+E) is f(z) + a_e: one hidden layer of 32 GELU units on
  A21's components, with per-emotion offsets solved as the mean training residual. On RAVDESS the saved arrays cannot
  give the SD, because the two saved contrasts are paired over different emotion groups.
- **Development.** The nonlinear check covers the evaluation set and the acted corpora only, and the fitted networks
  were not saved.
- **Cue-pair inference.** The letter withdrew its Bonferroni claim, because a bootstrap sign count is not a null-based
  test.

## Status of the analysis

Post hoc. Part A replays archived estimates and adds SDs. Parts B and C are new computations specified after the
primary results were scored.

## What runs

### Part A: NL-(U+E) − (U+E) with SDs (replay; evaluation and acted-corpus labels)

- Addition 5's Part 1 columns: A25's columns (`tds_a28.cols_a25`) and A23 P4's `nl4_*` columns. VoiceMOS evaluation
  uses `tds_phase1.boot` at `RandomState(0)`; the acted corpora use `tds_external.fold_boot` at `RandomState(0)` with
  fold-paired contrasts (`tds_external.fold_paired`). Per encoder and encoder mean.
- **Gates:** each replayed estimate, 95% interval, fraction above zero and valid-replicate count equals its
  `NL4-(U+E) - U+E` row of `r2_nonlinear.csv` within 1e-12 (`tds_a28.gate`). The encoder-mean T − NL4-(U+E) arrays
  of the same draws equal addition 5's saved arrays within 1e-12.

### Part B: NL-(U+E) on the development partition (new; the eleventh development-label read)

- **Predict.** A23 P4's selected weight decay and step count per encoder: the rows "chosen" of
  `outputs/final/preds/nl4_voicemos_{enc}_selection.csv`, 0.1 and 1,000 for both encoders. The network is refit once on
  the 12,746 training rows with A21's pipeline, `tds_phase2.nl_predict` with seed 0, on the GPU (`cuda`) as P4 ran. It
  predicts the evaluation and development rows in one call, the development rows from A26's features
  (`outputs/final/a26/frozen_feats/{enc}_dev.npy`, A21's layer).
- **Gate before any development prediction is written:** the refit's evaluation predictions equal P4's saved ones
  (`nl4_voicemos_{enc}.csv`, column `NL-(U+E)`, stored in float32) within 1e-5. Otherwise Part B stops and reports
  nothing.
- **Score:** NL-(U+E) − (U+E) and T − NL-(U+E) on all 13 development systems with A26's draws (`tds_phase1.boot`,
  `RandomState(0)`, with A26's SSL columns), per encoder and encoder mean. Gate: the SSL INT − (U+E) array returns
  A28's saved array.

### Part C: a null-based test for the 80 cue-pair differences (training rows)

- **Statistic,** for each of the eight prespecified cues and each of the ten emotion pairs (a, b): Spearman(a) −
  Spearman(b). The residuals are A25.2's tie-exact ones: the cue and EMOS centered within system × emotion, rounded to
  12 decimals, with groups under two clips left out. **Gate:** each observed correlation equals A28 addition 4's
  `cue_panel_sd.csv` within 1e-12.
- **Null.** H0 is the same residual association in both emotions. Within each system, the emotion labels a and b are
  permuted among that system's residual pairs, which keeps each system's counts, and both correlations are recomputed.
  N = 20,000 permutations per pair, shared by the eight cues, at `RandomState(0)`; pairs in `itertools.combinations`
  order, systems in sorted order.
- **p value:** two-sided, (k + 1)/(N + 1), where k counts permutations with |difference| ≥ |observed|. Bonferroni and
  Holm over the 80.
- **Reported:** the pairs that pass, and per cue whether an opposite-signed pair (both per-emotion intervals excluding
  zero, A28 addition 4) passes Bonferroni.
- **Caveat, stated with any claim:** utterances are treated as exchangeable within a system, so speaker or sentence
  clustering inside a system is ignored, and the test may be liberal.
- **Dry run:** Part C on synthetic EMOS drawn independently of the audio, with the same N. The share of the 80 p values
  at or below 0.05 is reported as a calibration note, expected near 5%.

## What it can change in the letter

- Part A: one clause in Section IV giving NL-(U+E) − (U+E) on the three sets (estimate, SD). If an interval includes
  zero, the clause says the comparison did not establish a difference; it never says "the same".
- Part B: the development value joins that clause, with the partition's status phrase.
- Part C: if an opposite-signed pair passes Bonferroni, one sentence names the test, its result and its caveat.
  Otherwise the cue sentence stays descriptive.

## Label reads and code

- Training EMOS (Part C); evaluation and acted-corpus labels (Part A); development labels, checked against A26's
  SHA-256 (Part B). This is the **eleventh** development-label read, before the human audit; the auditor's would be the
  twelfth.
- `src/tds_a28_add8.py` with these steps:
  - `freeze`;
  - `predict` (Part B on the GPU; no held-out label);
  - `dryrun` (synthetic labels; Parts A and B at B = 4,000, Part C at N = 20,000);
  - `hash`;
  - one locked `score`.

  It imports the hashed modules without editing them. Outputs go to `outputs/revision/a28/addition8/`, and the outcome
  is appended to the amendment log.

# A28 addition 6 — nested held-out-system and held-out-transcript cross-validation on the training data, recorded 30 October 2026 BEFORE anything under it runs

Status: FROZEN on 30 October 2026 at 12:02. Approved by Md Raihan on 30 October 2026 with "Approve, crossed design",
offered as follows: freeze with the crossed design and the draft's other defaults; the assistant runs a timing run
first, then Md Raihan starts the full run. Drafted by the AI assistant on 29 October (`A28_addition6_draft.md`) and
extended on 30 October from a second pasted review. That review asked for folds that hold out transcripts as well as
systems, and for every selection to be nested inside each outer training partition.

## Why

The VoiceMOS evaluation and development partitions share most systems, speakers and transcripts with training. Their
evidence on systems absent from training rests mainly on sys010 and sys012. A21's five system-grouped training folds
selected the layer, the scaling and every penalty, so their held-out scores are tuning results, not a validation. This
addition gives held-out estimates in which every choice is made without the held-out systems and without the
held-out transcripts.

The design that removes from training every transcript of the held-out systems is impossible here
(`outputs/revision/checks/TRANSCRIPT_DISJOINT_FEASIBILITY.md`). The training rows contain 34 transcripts, and all ten
systems speak all 34. The crossed design below is feasible.

## Status of the analysis

Post hoc, and a within-training transfer check, not an independent test. The ten training systems and their 34
transcripts are the data on which the method was developed. It reads training labels only (EMOS and the listeners'
category rates); no evaluation, development or acted-corpus label.

## What runs

- **Rows:** A21's 12,746 training rows (`tds_phase2.train_frame`), with listener-mean EMOS and intended emotions.
  Transcripts are normalized by `tds_a27.transcripts`.
- **Outer blocks.** A21's five system folds (`tds_phase2.train_frame`, two whole systems each) are crossed with five
  transcript groups (`GroupKFold(5)` over the sorted 34 normalized transcripts), giving 25 blocks.
  - Block (i, k) tests on the rows of fold i's two systems whose transcript is in group k.
  - It trains on the rows of the other eight systems whose transcript is not in group k.
  - The feasibility check found test blocks of 434 to 627 rows, with at least 79 per emotion, and training sets of
    7,710 to 8,459 rows.
- **Inside each block, on its training rows only.** Inner folds are `GroupKFold(4)` by system over the eight training
  systems. Every selection A21 made is made again, with A21's code and grids:
  - the layer and the scaling, by U+E's mean inner held-out R_target over A21's 28 candidates (`tds_phase2.LAYERS` x
    `PRESCALE`, first maximum), as `tds_phase2.run_select`;
  - each linear read-out's penalties (U, U+E, T, INT) over A21's grids (`tds_phase2.candidates`,
    `tds_phase1.choose`, first maximum), as `tds_phase2.run_fit`;
  - REC-L's C by inner soft binary cross-entropy (`tds_a25.select_binary`), as A25.1.

  The PCA (256 components), its centering and scaling and the final standardization are refitted inside every inner
  fold and on the block's training rows. Each read-out is refit on the block's training rows and predicts the block's
  test rows; REC-L is read at the intended emotion.
- **Statistic.** On each block's test rows, R_target uses A21's eligibility (`tds_external.per_group`, at least 30
  utterances and more than five distinct labels per emotion). Contrasts are paired over the emotions defined for both
  read-outs: INT − (U+E), T − (U+E), INT − T, T − REC-L and INT − REC-L. The reported value is the mean over the 25
  blocks, per encoder and encoder mean. Per-block values, the selections and the spread over blocks are archived.
- **Uncertainty.** A bootstrap of utterances within each held-out system of each block, stratified by block and system:
  B = 4,000 at `RandomState(0)`, consumed in block order and then system order. The same draws serve both encoders and
  every read-out, and the block mean is formed inside each replicate. It is conditional on the held-out systems and
  transcripts and treats utterances within a system as exchangeable. The SD over the 25 blocks is reported beside it.

## Gates (training labels only; each reproduces an archived value)

1. With all 12,746 rows, A21's five folds and the selection code above:
   - the layer-and-scaling scores equal `outputs/tds/phase2/pipeline_selection.csv` (each candidate's best lambda and
     its score) within 1e-9;
   - the chosen layers and scalings equal `pipeline.json`.
2. With A21's layers and scalings imposed:
   - every training-fold held-out R_target equals `outputs/tds/phase2/linear_selection.csv` (fold, candidate) within
     1e-9;
   - the chosen penalties equal `linear_selected.csv`.
3. `tds_a25.select_binary` on all rows with A21's folds returns A25.1's recorded C for each encoder.

## Dry run and timing

On synthetic training EMOS (drawn from the training values, independent of the audio; seed 52) and synthetic category
rates (`tds_a25.vm_cat` in its dry mode), block (0, 0) runs every step for both encoders, at B = 200 for the
bootstrap. The time it takes, times 25 plus the bootstrap, is the runtime estimate reported to Md Raihan before he
starts `score`.

## What it can change in the letter

At most one sentence in Section IV, labeled post hoc and as a within-training check, giving INT − (U+E) on held-out
systems and transcripts (estimate, SD), with the rest in the repository. A small, negative or uncertain result is
reported as is.

## Code

`src/tds_a28_add6.py` with these steps:
- `freeze`;
- `gate`;
- `dryrun` (the timing run);
- `hash`;
- one locked `score`, which Md Raihan starts.

It reuses the hashed fitting code (`tds_phase1`, `tds_phase2`, `tds_a25`, `tds_external`, `tds_a27`) without editing
it. Outputs go to `outputs/revision/a28/addition6/`; the outcome is appended to the amendment log.

## A28 addition 6 hashes, written 2026-10-30 12:12 before `score`

SHA-256 of the 30 files addition 6's `score` reads or rests on: the addition, its scorer, the hashed modules they import, the training rows, transcripts and category rates, A21's frozen training features and selection tables, A25.1's REC-L selections, the gate report and the dry run. `score` refuses if any file changes.

| file | SHA-256 |
|---|---|
| `outputs/revision/a28/A28_addition6.md` | `8cfa898e74bc337a0bab2b565d578d81b5386396ee4e8f2e5c6305466fe69154` |
| `src/tds_a28_add6.py` | `16d1afcaa0625905392dc49f964e86d04cd95572673a32e775185bdd9176c3fe` |
| `src/tds_a28.py` | `52632e037937bf8167735b59a2581c2584418b9dfd16c4a80f580642dd0cf55f` |
| `src/tds_a27.py` | `236b23e67853b8c500a9a6f1e6c0f2c47d1a87d6505ecdedb0e482f9df8c45b9` |
| `src/tds_a25.py` | `df62117709fcea2f67ee2811758d0bfc38f613867817e62bc7b716fb1997a603` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `vmc2026-track2/metadata.csv` | `b93a107b5ca53ab7920091212624350f18eb0d57caabd79f4e3d7e95d3dab8b2` |
| `vmc2026_track2_eval_phase_distro/metadata.csv` | `ecdf1a83055d7807796770e5f7fddda53c233ba5b59edf6a039914cdd2f29af1` |
| `work/utt_table.csv` | `a207823586ca9fb87024378f911ab8a62d8af65685d187f1a64790b555ecaa0b` |
| `outputs/tds/phase2/linear_selection.csv` | `5fa7a9e49e661bff7f0dd3a59ca627f563cad08c0d73f7acc39c2232d3ccb7df` |
| `outputs/tds/phase2/pipeline_selection.csv` | `916d428c96e9bd6438b4fa4424582266dfdfe45545d0287d6650335eca4d05fc` |
| `outputs/tds/phase2/linear_selected.csv` | `dce36ec92f98c94bfbcaa0f0d1b63c0f8e492dcb86ad384752e71068abd1344e` |
| `outputs/tds/phase2/pipeline.json` | `4c09c3c8e321090c61833e5fd89f99665043f40c936add61f4c3de33717c87cb` |
| `outputs/revision/a28/addition6/GATE_A28_ADD6.md` | `404eab31b670bd88da3882ba9f446d6fa8d87527c042a2727c656a6a66ce7003` |
| `outputs/tds/frozen_feats/wavlm_train.npy` | `63ddd8cd525a735a46da83e6ad7910af8b86bc982369e092445ec2ce74a4bd34` |
| `outputs/tds/frozen_feats/hubert_train.npy` | `43568053f63d9ce8d33ec52663ebc87c5e950b9798d64ede90d271f634d15a47` |
| `outputs/final/a25/preds/recl_voicemos_wavlm_selection.csv` | `f4ed76cc31631a88440c277ee78b06871f37ff8426f0edb70194d29ee1bca456` |
| `outputs/final/a25/preds/recl_voicemos_hubert_selection.csv` | `f5de21833ebbe8f3c2e14bf0470bb475d94cc4085db38395010ada72a893dfe6` |
| `outputs/revision/a28/addition6/dryrun/DRYRUN_A28_ADD6.md` | `a1d9050e4187b81981e694b215d62e259f449737003f382640d8900c96f8fea2` |
| `outputs/revision/a28/addition6/dryrun/dryrun_selections.csv` | `58019659f5dc21e9a3c86e87fa1d3e20fe65bd8e90cf56d9331085f4d5c453f7` |
| `outputs/revision/a28/addition6/dryrun/dryrun_summary.csv` | `bfd3057558b756a4cc0bcc13d97096120c0f4efed99381e36cb3989925b6b6c5` |

## A28 addition 8 hashes, written 2026-10-30 12:17 before `score`

SHA-256 of the 70 files addition 8's `score` reads or rests on: the addition, its scorer, the hashed modules they import, the row and label files, A23 P4's archived scores and predictions, the replicate arrays of A28 and addition 5, addition 4's cue panel and the training eGeMAPS features, the new development predictions and the dry run. The 42 files A28 also hashed still have A28's hashes. `score` refuses if any file changes.

| file | SHA-256 |
|---|---|
| `outputs/revision/a28/A28_addition8.md` | `025df3822cb13af33026809b341992c32efbe156fadd01f342489896797721a5` |
| `src/tds_a28_add8.py` | `a5ca305d4e770f8a1c2b560e8e7b1c9f60896d9ec0dacda341726f3d2d4c221a` |
| `src/tds_a28.py` | `52632e037937bf8167735b59a2581c2584418b9dfd16c4a80f580642dd0cf55f` |
| `src/tds_a25.py` | `df62117709fcea2f67ee2811758d0bfc38f613867817e62bc7b716fb1997a603` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/final/a26/dev_rows.csv` | `dda38f9d7e641e7dcd92700ebd937db0c0013b0704ed9fb27a4895468b02f6b8` |
| `vmc2026_track2_eval_phase_distro/sets/dev_with_labels.csv` | `b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e` |
| `outputs/final/results/r2_nonlinear.csv` | `4d0ca0f5264b4498f32a74d3ec9c8938293a6f5e0674ea73b514e266d885e875` |
| `outputs/revision/a28/results/bootstrap_contrasts.npz` | `2f82cf13f605e7d34c82a4165ebc69f392e084be0c1756cb3633ad194aaae3e1` |
| `outputs/revision/a28/results/bootstrap_sd.csv` | `e860737e564e10f33adf039a04cbdff7093e3f148f4e62b03b031dade48c9350` |
| `outputs/revision/a28/addition5/results/bootstrap_contrasts.npz` | `169ddca5ea8d092d74251c6938233fcef113d38cd5c24da9b47e2576a94a7bca` |
| `outputs/revision/a28/addition4/results/cue_panel_sd.csv` | `9177b51644136d049b36e0d88e3fca7f618aefbb1661469bd1f82d99883869f4` |
| `outputs/revision/checks/cue_pairs.csv` | `8855416ded17368fddaa46358865a8925ed1502ffba4c5c9fd82beda3cccce69` |
| `outputs/tds/phase2/pipeline.json` | `4c09c3c8e321090c61833e5fd89f99665043f40c936add61f4c3de33717c87cb` |
| `outputs/final/a25/feats/egemaps_meta.json` | `24c5fd9f051df88b7812f6d87e74d1b751bd8c62a337cecc0fd06e53dfd90735` |
| `outputs/final/a25/feats/egemaps_voicemos_train.npy` | `80887879e238f7ef990755e8acdc8c7d973c52e8822fbad41865b88a00ddba83` |
| `outputs/final/a25/feats/egemaps_voicemos_train_rows.csv` | `c4a230fdffc15b2f3e85e166caaad93ed565e9e25d2bcdcda0955a108d7e6065` |
| `outputs/revision/a28/addition8/preds/PREDICT_A28_ADD8.md` | `769a19ec62b5b2a426f4dfb7b01ca4eb6ffe2c438596fbd6da879466ec81d40b` |
| `outputs/tds/phase2/preds/wavlm_preds.csv` | `bd38c81e58f0c2e9c3dd99c2eeab67a716146242f2c7bd08148f6d4bc82f6dca` |
| `outputs/final/a26/preds/wavlm_dev_preds.csv` | `936f59c9650893ded573b51a598690007e34cbf0174dbcd9b2a25bdbb71bebe0` |
| `outputs/final/a26/frozen_feats/wavlm_dev.npy` | `6a2d27febc8aa84eb01ccc0ac93630c6149f2f278307a6ac813f49b8d7cf747c` |
| `outputs/revision/a28/addition8/preds/nl4_voicemos_wavlm_dev.csv` | `a1edbf3906ad064e3b61ef3c4c8a80dc61cb05f33271039b8bc2f6f1937f1e69` |
| `outputs/final/preds/nl4_voicemos_wavlm_selection.csv` | `6d40cb3d231bc281693a46b5f999e2262b9aa2b8b85bd9da1d10a506edd3d8f0` |
| `outputs/final/a25/preds/recl_voicemos_wavlm.csv` | `3be3b4a3f663028fa53b5f011bfc7ff51b0a9fc1c5786053d17f1babad8a36f5` |
| `outputs/final/preds/rec_voicemos_wavlm.csv` | `56ab173c405d762630f5d34588e72850bbb3b194d54ac9f0d7a4f790519c1453` |
| `outputs/final/preds/nl4_voicemos_wavlm.csv` | `6165c8daac1f3e62d4d6f513b3e3a4da326f25f1d4397a76847b31a713271adf` |
| `outputs/final/a25/preds/recl_ravdess_wavlm.csv` | `128dcd42aaf3ae945869ab34ec73d21392ef147a0e901d43a78521f5d852cbef` |
| `outputs/final/preds/rec_ravdess_wavlm.csv` | `b6995d3148ded284d96ad011460b12042a7ab50860d027f733f816f2ee4b9a31` |
| `outputs/final/preds/nl4_ravdess_wavlm.csv` | `417ee02c4f3994a4cf0cd672983da13cc80ebf17347936365c35d3cbf0ad7165` |
| `outputs/final/a25/preds/recl_cremad_wavlm.csv` | `73cbf7aa1c6f0c3880bd04b5a15cf2f3b69dc59660c2e3441b37f16b6d61e8c8` |
| `outputs/final/preds/rec_cremad_wavlm.csv` | `5428d9d0fab7bf997a17fdbea221d02ffca0e8ede2da2b958f09088260bd02b9` |
| `outputs/final/preds/nl4_cremad_wavlm.csv` | `b1a2c0a553713db6748166af13dfe91b26c43500331a482a74a2a1020ee5c60c` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/tds/phase2/preds/hubert_preds.csv` | `90902c6c9503127db923e555b236c29d5ed9df588cde7cc786c273d5b00d0d04` |
| `outputs/final/a26/preds/hubert_dev_preds.csv` | `d74011c89ec4378e34c308d149bd7eb143f16191e834f7a4c68e2d8c8b2048d1` |
| `outputs/final/a26/frozen_feats/hubert_dev.npy` | `d21f3dac9e954fce02d40fcd26036b9d3b4a15befa8e801546c049a35b0adeeb` |
| `outputs/revision/a28/addition8/preds/nl4_voicemos_hubert_dev.csv` | `f07ef4b442c90cdb03f735024f20394ff6102522e117082584caa9f5ae28d9ab` |
| `outputs/final/preds/nl4_voicemos_hubert_selection.csv` | `cc8d7de314ddabe3714186dfb0baba9a949199d2bd644fc7752c354ae26f2964` |
| `outputs/final/a25/preds/recl_voicemos_hubert.csv` | `5620523dd3157caacd94b592b5526327a32be6a52b2468b872ba877827a98baf` |
| `outputs/final/preds/rec_voicemos_hubert.csv` | `5a1e09a313c01b710648b111c23c0cacc0604b659532a5639ca33e30bb554a6e` |
| `outputs/final/preds/nl4_voicemos_hubert.csv` | `1d7ea3951438589bd0d785ce8036cda78afbc60fb2b555915870d4d0ae9b5cb4` |
| `outputs/final/a25/preds/recl_ravdess_hubert.csv` | `f9f56c3b50dfcd5a0a24cd5e70adfc1ddbc2c91caca44d1727851016c3828f0a` |
| `outputs/final/preds/rec_ravdess_hubert.csv` | `821286318718e97ecf218fb1a136961b21e1b000d27dcce00fc6ccd0e2904771` |
| `outputs/final/preds/nl4_ravdess_hubert.csv` | `2e7084db3dd43fe2ad15b22043eb59b4f428640f08af07e9205a664a2a633033` |
| `outputs/final/a25/preds/recl_cremad_hubert.csv` | `e35b2976bd03f131aee9523728b02c365fda530a3dbf6aab1d6594bebff9a145` |
| `outputs/final/preds/rec_cremad_hubert.csv` | `86e03f5e1205126fb415211a25e5a5e162eb2b97166d8504293d5aeefa1bad3c` |
| `outputs/final/preds/nl4_cremad_hubert.csv` | `e88b72af9d7ddbc77c3ebc38255c9377ae7c450658d1975ae83b991de79b7a5d` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |
| `outputs/final/a25/preds/egemaps_voicemos_linear.csv` | `6f3cbb8d058bc7f6ab4fec174bf0565a98ac0b418e99bb37798cbdf40e2c20e6` |
| `outputs/final/a25/preds/egemaps_ravdess_linear.csv` | `5244703d61a85d03aa0ba120d99d90a50844e704893e00a9b24b098cdaeecc02` |
| `outputs/final/a25/preds/egemaps_cremad_linear.csv` | `a76cc7d881e475c4a038d77e27bfb791e11de0e9a04dd867b11c7e551c6100db` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/tds/phase3/labels/labels_cremad.csv` | `7e04efa781f44bdf24d44ba09a9efeefec5288dd3032359f17b60805229cfdfe` |
| `outputs/revision/a28/addition8/dryrun/DRYRUN_A28_ADD8.md` | `d5746997af23c8226d8898d2158f3e58a642b3f0b3b9831dab525f494df20ddc` |
| `outputs/revision/a28/addition8/dryrun/dryrun_bootstrap_contrasts.npz` | `b19b95e7ec60dfa6a1537b0e761c4af551ae6ab9b1c297e0419272a55a055160` |
| `outputs/revision/a28/addition8/dryrun/dryrun_cue_pairs_permutation.csv` | `c1991ec072481600dce2a8d7a2f440af688e3a31ee2fe8593176c852ad56a2fe` |
| `outputs/revision/a28/addition8/dryrun/dryrun_development.csv` | `818a372a96d673fde066996b6b2a49ac2f085e44769d11b3f38a845986015f8d` |
| `outputs/revision/a28/addition8/dryrun/dryrun_replay_sd.csv` | `5894c6f60e20a0512f71847c61b614aa7e81a32c2a58bdff775a743a8226ba1b` |

## A28 addition 8 outcome -- 2026-10-30 12:34

`src/tds_a28_add8.py score` ran once (1029 s; before the human audit: True). It read the evaluation labels, the acted-corpus labels, the training EMOS and, for the eleventh time, the development labels. Every check passed.

- [PASS] Part A, evaluation: `A23|evaluation|R_target, all systems|encoder mean|T - NL4-(U+E)` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 0.0e+00
- [INFO] Part A, evaluation: 0 undefined correlations
- [PASS] Part A, ravdess: `A23|ravdess|fold-wise|encoder mean|T - NL4-(U+E)` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 0.0e+00
- [PASS] Part A, cremad: `A23|cremad|fold-wise|encoder mean|T - NL4-(U+E)` of outputs/revision/a28/addition5/results/bootstrap_contrasts.npz comes back: max |difference| 0.0e+00
- [PASS] Part A: evaluation, wavlm, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:11: max |difference| 9.8e-17, 4000 valid
- [PASS] Part A: evaluation, hubert, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:12: max |difference| 6.2e-17, 4000 valid
- [PASS] Part A: evaluation, encoder mean, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:13: max |difference| 8.0e-17, 4000 valid
- [PASS] Part A: ravdess, wavlm, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:33: max |difference| 6.3e-17, 4000 valid
- [PASS] Part A: ravdess, hubert, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:34: max |difference| 5.6e-17, 4000 valid
- [PASS] Part A: ravdess, encoder mean, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:35: max |difference| 5.6e-17, 4000 valid
- [PASS] Part A: cremad, wavlm, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:55: max |difference| 9.0e-17, 4000 valid
- [PASS] Part A: cremad, hubert, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:56: max |difference| 1.4e-17, 4000 valid
- [PASS] Part A: cremad, encoder mean, NL4-(U+E) - U+E returns its archived row outputs/final/results/r2_nonlinear.csv:57: max |difference| 8.7e-17, 4000 valid
- [PASS] Part B, A26's draws: `A26|development|R_target, all systems|encoder mean|INT - U+E` of outputs/revision/a28/results/bootstrap_contrasts.npz comes back: max |difference| 5.6e-17
- [INFO] Part B, development: 0 undefined correlations
- [PASS] Part C: the observed within-emotion correlations are addition 4's cue panel: max |difference| 9.0e-17
- [PASS] Part C: the rank correlation equals scipy's spearmanr
- [INFO] Part C: 53 of 80 pairs pass Bonferroni and 56 pass Holm; cues with an opposite-signed pair passing Bonferroni: 6 (F0 mean, F0 variability, alpha ratio, jitter, loudness 20-80th pct range, spectral flux)

Post hoc. Full-sample estimate (paired bootstrap SD) and 95% percentile interval, B = 4,000; Part C's p values are (k + 1)/(N + 1) against the within-system permutation null.

Part A, NL4-(U+E) - (U+E) with its bootstrap SD:

| set | who | estimate (SD) | 95% percentile | gate |
|---|---|---:|---|---|
| evaluation | wavlm | -0.0051 (0.0142) | [-0.0311, +0.0247] | pass |
| evaluation | hubert | +0.0006 (0.0166) | [-0.0281, +0.0377] | pass |
| evaluation | encoder mean | -0.0022 (0.0134) | [-0.0265, +0.0254] | pass |
| ravdess | wavlm | -0.0614 (0.0436) | [-0.1803, +0.0054] | pass |
| ravdess | hubert | -0.1722 (0.0675) | [-0.3321, -0.0748] | pass |
| ravdess | encoder mean | -0.1168 (0.0456) | [-0.2303, -0.0533] | pass |
| cremad | wavlm | +0.0204 (0.0045) | [+0.0122, +0.0293] | pass |
| cremad | hubert | +0.0192 (0.0045) | [+0.0111, +0.0288] | pass |
| cremad | encoder mean | +0.0198 (0.0036) | [+0.0132, +0.0273] | pass |

Part B, the development partition (P4's network refit, A26's draws):

| who | quantity | estimate (SD) | 95% percentile |
|---|---|---:|---|
| wavlm | NL4-(U+E) | +0.3647 (0.1093) | [+0.1469, +0.5515] |
| hubert | NL4-(U+E) | +0.3377 (0.1165) | [+0.1215, +0.5440] |
| encoder mean | NL4-(U+E) | +0.3512 (0.1124) | [+0.1334, +0.5460] |
| wavlm | NL4-(U+E) - U+E | +0.0053 (0.0200) | [-0.0130, +0.0585] |
| hubert | NL4-(U+E) - U+E | +0.0311 (0.0123) | [+0.0004, +0.0504] |
| encoder mean | NL4-(U+E) - U+E | +0.0182 (0.0112) | [+0.0028, +0.0466] |
| wavlm | T - NL4-(U+E) | +0.2046 (0.0326) | [+0.1525, +0.2808] |
| hubert | T - NL4-(U+E) | +0.2228 (0.0339) | [+0.1651, +0.2941] |
| encoder mean | T - NL4-(U+E) | +0.2137 (0.0316) | [+0.1618, +0.2847] |

Part C, the 80 cue-pair differences against the within-system permutation null (N = 20000), sorted by p:

| cue | pair | difference | p | Bonferroni | Holm | opposite signs |
|---|---|---:|---:|---|---|---|
| F0 mean | Neutral − Angry | -0.2108 | 0.00005 | yes | yes | yes |
| F0 variability | Neutral − Angry | +0.1284 | 0.00005 | yes | yes | no |
| shimmer | Neutral − Angry | +0.1294 | 0.00005 | yes | yes | no |
| HNR | Neutral − Angry | -0.1259 | 0.00005 | yes | yes | no |
| F0 mean | Neutral − Happy | -0.4093 | 0.00005 | yes | yes | yes |
| F0 variability | Neutral − Happy | +0.1160 | 0.00005 | yes | yes | no |
| alpha ratio | Neutral − Happy | -0.1501 | 0.00005 | yes | yes | no |
| loudness 20-80th pct range | Neutral − Happy | -0.1335 | 0.00005 | yes | yes | no |
| spectral flux | Neutral − Happy | -0.2372 | 0.00005 | yes | yes | no |
| HNR | Neutral − Happy | -0.2297 | 0.00005 | yes | yes | no |
| F0 variability | Neutral − Sad | +0.2078 | 0.00005 | yes | yes | yes |
| alpha ratio | Neutral − Sad | +0.2102 | 0.00005 | yes | yes | no |
| loudness 20-80th pct range | Neutral − Sad | +0.1503 | 0.00005 | yes | yes | no |
| spectral flux | Neutral − Sad | +0.2211 | 0.00005 | yes | yes | no |
| jitter | Neutral − Sad | +0.1668 | 0.00005 | yes | yes | no |
| shimmer | Neutral − Sad | +0.2274 | 0.00005 | yes | yes | no |
| HNR | Neutral − Sad | -0.2085 | 0.00005 | yes | yes | no |
| F0 mean | Neutral − Surprise | -0.3382 | 0.00005 | yes | yes | yes |
| spectral flux | Neutral − Surprise | -0.1639 | 0.00005 | yes | yes | no |
| jitter | Neutral − Surprise | -0.1733 | 0.00005 | yes | yes | no |
| shimmer | Neutral − Surprise | +0.1651 | 0.00005 | yes | yes | no |
| HNR | Neutral − Surprise | -0.2286 | 0.00005 | yes | yes | no |
| F0 mean | Angry − Happy | -0.1984 | 0.00005 | yes | yes | no |
| alpha ratio | Angry − Happy | -0.2053 | 0.00005 | yes | yes | no |
| F0 mean | Angry − Sad | +0.1181 | 0.00005 | yes | yes | no |
| alpha ratio | Angry − Sad | +0.1551 | 0.00005 | yes | yes | no |
| loudness 20-80th pct range | Angry − Sad | +0.1723 | 0.00005 | yes | yes | no |
| spectral flux | Angry − Sad | +0.3426 | 0.00005 | yes | yes | no |
| jitter | Angry − Sad | +0.1899 | 0.00005 | yes | yes | no |
| F0 mean | Angry − Surprise | -0.1273 | 0.00005 | yes | yes | no |
| jitter | Angry − Surprise | -0.1502 | 0.00005 | yes | yes | no |
| F0 mean | Happy − Sad | +0.3166 | 0.00005 | yes | yes | no |
| alpha ratio | Happy − Sad | +0.3604 | 0.00005 | yes | yes | yes |
| loudness 20-80th pct range | Happy − Sad | +0.2838 | 0.00005 | yes | yes | yes |
| spectral flux | Happy − Sad | +0.4583 | 0.00005 | yes | yes | yes |
| jitter | Happy − Sad | +0.2382 | 0.00005 | yes | yes | no |
| shimmer | Happy − Sad | +0.1632 | 0.00005 | yes | yes | no |
| alpha ratio | Happy − Surprise | +0.2099 | 0.00005 | yes | yes | no |
| loudness 20-80th pct range | Happy − Surprise | +0.1407 | 0.00005 | yes | yes | no |
| F0 mean | Sad − Surprise | -0.2455 | 0.00005 | yes | yes | no |
| F0 variability | Sad − Surprise | -0.1729 | 0.00005 | yes | yes | no |
| alpha ratio | Sad − Surprise | -0.1505 | 0.00005 | yes | yes | no |
| loudness 20-80th pct range | Sad − Surprise | -0.1431 | 0.00005 | yes | yes | no |
| spectral flux | Sad − Surprise | -0.3850 | 0.00005 | yes | yes | yes |
| jitter | Sad − Surprise | -0.3401 | 0.00005 | yes | yes | yes |
| spectral flux | Neutral − Angry | -0.1215 | 0.00010 | yes | yes | no |
| loudness 20-80th pct range | Angry − Happy | -0.1115 | 0.00010 | yes | yes | no |
| spectral flux | Angry − Happy | -0.1157 | 0.00015 | yes | yes | no |
| HNR | Angry − Happy | -0.1038 | 0.00020 | yes | yes | no |
| HNR | Angry − Surprise | -0.1027 | 0.00030 | yes | yes | no |
| shimmer | Angry − Sad | +0.0980 | 0.00035 | yes | yes | no |
| jitter | Happy − Surprise | -0.1019 | 0.00035 | yes | yes | no |
| shimmer | Happy − Surprise | +0.1010 | 0.00055 | yes | yes | no |
| F0 mean | Neutral − Sad | -0.0927 | 0.00085 | no | yes | no |
| F0 variability | Angry − Surprise | -0.0935 | 0.00120 | no | yes | no |
| F0 variability | Happy − Sad | +0.0918 | 0.00145 | no | yes | no |
| HNR | Angry − Sad | -0.0827 | 0.00340 | no | no | no |
| F0 variability | Angry − Sad | +0.0793 | 0.00450 | no | no | no |
| F0 variability | Happy − Surprise | -0.0811 | 0.00460 | no | no | no |
| F0 mean | Happy − Surprise | +0.0711 | 0.00870 | no | no | no |
| spectral flux | Happy − Surprise | +0.0734 | 0.00930 | no | no | no |
| jitter | Neutral − Happy | -0.0714 | 0.01010 | no | no | no |
| shimmer | Neutral − Happy | +0.0642 | 0.02055 | no | no | no |
| shimmer | Angry − Happy | -0.0652 | 0.02215 | no | no | no |
| shimmer | Sad − Surprise | -0.0623 | 0.02340 | no | no | no |
| alpha ratio | Neutral − Surprise | +0.0597 | 0.03135 | no | no | no |
| alpha ratio | Neutral − Angry | +0.0551 | 0.04565 | no | no | no |
| jitter | Angry − Happy | -0.0483 | 0.09345 | no | no | no |
| spectral flux | Angry − Surprise | -0.0423 | 0.13119 | no | no | no |
| F0 variability | Neutral − Surprise | +0.0349 | 0.19589 | no | no | no |
| shimmer | Angry − Surprise | +0.0358 | 0.20374 | no | no | no |
| loudness 20-80th pct range | Angry − Surprise | +0.0292 | 0.30448 | no | no | no |
| jitter | Neutral − Angry | -0.0231 | 0.40608 | no | no | no |
| loudness 20-80th pct range | Neutral − Angry | -0.0220 | 0.43923 | no | no | no |
| HNR | Happy − Sad | +0.0211 | 0.45243 | no | no | no |
| HNR | Sad − Surprise | -0.0201 | 0.47678 | no | no | no |
| F0 variability | Angry − Happy | -0.0124 | 0.66447 | no | no | no |
| loudness 20-80th pct range | Neutral − Surprise | +0.0072 | 0.79346 | no | no | no |
| alpha ratio | Angry − Surprise | +0.0046 | 0.87301 | no | no | no |
| HNR | Happy − Surprise | +0.0010 | 0.96815 | no | no | no |

# A28 addition 9 — per-cell uncertainty for Fig. 2, the cross-application matrix, recorded 30 October 2026 BEFORE anything under it runs

Status: FROZEN on 30 October 2026 at 14:12. Approved by Md Raihan on 30 October 2026 with "Approve and run
(Recommended)", the only open choice of the draft (`outputs/revision/a28/A28_addition9_draft.md`). Drafted by the AI
assistant from a pasted review. It reads the evaluation labels only; no development label.

## Why

Fig. 2 shows A23.1's 5 × 5 matrix (`outputs/final/results/r1_swap_matrix.csv`, encoder mean) as point estimates, and
Section IV quotes four of its cells (0.32, 0.28, −0.30, −0.24) as post-hoc point estimates. No per-cell uncertainty
exists: A23.1 and addition 7 saved replicate arrays only for S and for its own and other parts.

## What runs

- **Data:** A23.1's T swap columns on VoiceMOS evaluation (`outputs/final/preds/tswap_voicemos_{enc}.csv`), every
  read-out applied to every utterance, with the official evaluation EMOS (`tds_a28.real_labels`).
- **Cell:** the Spearman correlation of read-out j's predictions with EMOS on the utterances of intended emotion i.
  It uses `tds_external.per_group` with at least 30 utterances, as A23.1 did, per encoder and as the encoder mean.
- **Bootstrap:** A21's draws, `tds_a23.vm_resamples` at `RandomState(0)` with B = 4,000, as addition 7 ran the
  swap's parts. The same replicates serve every cell and both encoders, and the encoder mean is formed inside each
  replicate. Reported per cell: SD (ddof = 1), 95% percentile interval (`spl_audit.interval`) and valid replicates.
  The utterance count of each row emotion is counted label-free from the evaluation rows.
- **Gates:**
  - every full-sample cell equals `r1_swap_matrix.csv` within 1e-12, per encoder;
  - in every replicate, the own and other parts (addition 7's definition, `tds_a28_add7.swap_parts`) equal addition 7's
    saved arrays (`addition7/results/bootstrap_contrasts.npz`, keys `A28.7|evaluation|swap|{who}|own` and `other`)
    within 1e-12, which shows the draws are the same;
  - the dry run on synthetic labels (seed 53) must reproduce neither.
- **No paired claims.** No difference between cells is computed or claimed.

## What it can change in the letter

Fig. 2's caption gains "Per-cell bootstrap SDs, 95% percentile intervals and sample counts are in the repository."
Section IV's four quoted cells stay post-hoc point estimates. If any of them has an interval including zero, the text
says so.

## Label reads and code

- Evaluation labels only; no development read, so the count stays at eleven.
- `src/tds_a28_add9.py` with `freeze`, `dryrun`, `hash` and one locked `score`. Outputs go to
  `outputs/revision/a28/addition9/`, and the outcome is appended to the amendment log.

## A28 addition 9 hashes, written 2026-10-30 14:12 before `score`

SHA-256 of the 23 files addition 9's `score` reads or rests on: the addition, its scorer, the hashed modules they import, the row files, A23.1's matrix and swap predictions, addition 7's replicate arrays and the dry run. `score` refuses if any file changes.

| file | SHA-256 |
|---|---|
| `outputs/revision/a28/A28_addition9.md` | `bae4fff01b2fa9ac2eba66aaa2eb6db6c39e5a99d28395ba3cff20c806a61b0b` |
| `src/tds_a28_add9.py` | `66e335e2b203d9ed4b5a585df21db55b65c98a201d98758bfb0e94db741bfe1d` |
| `src/tds_a28_add7.py` | `faa80c278815156829d6c6d14954e14bc91f8fed4416486fcd16add434fa6b4a` |
| `src/tds_a28.py` | `52632e037937bf8167735b59a2581c2584418b9dfd16c4a80f580642dd0cf55f` |
| `src/tds_a25.py` | `df62117709fcea2f67ee2811758d0bfc38f613867817e62bc7b716fb1997a603` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_a27.py` | `236b23e67853b8c500a9a6f1e6c0f2c47d1a87d6505ecdedb0e482f9df8c45b9` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/spl/probe_feats/train_rows.csv` | `74bf3c8248a6db8650d7ecc24883e8aed54733d39eb67a4dff38117b52242c50` |
| `outputs/spl/probe_feats/eval_rows.csv` | `f4f388fcaff2ad8cab9ff2279157924c32f2e3424c4d9c99cc7921c755cd6443` |
| `outputs/final/results/r1_swap_matrix.csv` | `82853d41ff9d245e141fcba3c00192ecaf64c00164cb739702e82a310b7d70ec` |
| `outputs/revision/a28/addition7/results/bootstrap_contrasts.npz` | `cd2a0556904c5d048c071e03785a937ab2d639473a2f92984d5fda07db1fd541` |
| `outputs/final/preds/tswap_voicemos_wavlm.csv` | `d244b39df70577e84b0a7aaad84491c61f6e289bf2d3b38d2b08330c3e3a5e1b` |
| `outputs/final/preds/tswap_voicemos_hubert.csv` | `8436db7592824b8ea3f2f87356464bf2d2345a118160a92ede194cbe406bb056` |
| `outputs/revision/a28/addition9/dryrun/DRYRUN_A28_ADD9.md` | `f62f755d8c8567d4ede4cce61981fb1f7ba7f33c82d6f7b3bcbef19a50e340a7` |
| `outputs/revision/a28/addition9/dryrun/dryrun_swap_cells.csv` | `eaffbd211c9760c31a9977f203e639e73b30433d14202473086654ac68ac22a5` |

## A28 addition 9 outcome -- 2026-10-30 14:12

`src/tds_a28_add9.py score` ran once (13 s; before the human audit: True). It read the evaluation labels only. Every check passed.

- [PASS] the full-sample cells equal A23.1's matrix (r1_swap_matrix.csv), per encoder: max |difference| 8.3e-17
- [PASS] the own part of every replicate is addition 7's (wavlm): max |difference| 0.0e+00
- [PASS] the other part of every replicate is addition 7's (wavlm): max |difference| 0.0e+00
- [PASS] the own part of every replicate is addition 7's (hubert): max |difference| 0.0e+00
- [PASS] the other part of every replicate is addition 7's (hubert): max |difference| 0.0e+00
- [PASS] the own part of every replicate is addition 7's (encoder mean): max |difference| 0.0e+00
- [PASS] the other part of every replicate is addition 7's (encoder mean): max |difference| 0.0e+00

Post hoc. Full-sample estimate (bootstrap SD) and 95% percentile interval, B = 4,000.

Encoder mean, estimate (bootstrap SD) [95% percentile]; rows: the utterances' intended emotion, columns: the emotion the T read-out was fitted for.

| utterances (n) | Neutral | Angry | Happy | Sad | Surprise |
|---|---|---|---|---|---|
| Neutral (414) | +0.537 (0.148) [+0.054, +0.677] | -0.234 (0.105) [-0.323, +0.082] | +0.063 (0.137) [-0.134, +0.466] | +0.030 (0.093) [-0.088, +0.302] | -0.165 (0.147) [-0.324, +0.243] |
| Angry (572) | -0.330 (0.087) [-0.468, -0.096] | +0.671 (0.073) [+0.450, +0.758] | -0.034 (0.108) [-0.229, +0.202] | +0.004 (0.085) [-0.157, +0.192] | +0.318 (0.091) [+0.167, +0.528] |
| Happy (592) | +0.114 (0.117) [-0.106, +0.394] | -0.286 (0.102) [-0.415, -0.013] | +0.670 (0.054) [+0.579, +0.783] | -0.243 (0.078) [-0.406, -0.096] | +0.280 (0.092) [+0.095, +0.472] |
| Sad (577) | +0.191 (0.116) [-0.085, +0.425] | +0.100 (0.132) [-0.059, +0.446] | -0.303 (0.140) [-0.458, +0.085] | +0.633 (0.063) [+0.515, +0.756] | -0.264 (0.110) [-0.385, +0.042] |
| Surprise (576) | -0.103 (0.162) [-0.476, +0.205] | +0.179 (0.126) [-0.004, +0.479] | +0.382 (0.139) [+0.150, +0.679] | -0.055 (0.174) [-0.304, +0.390] | +0.711 (0.073) [+0.561, +0.823] |

## A28 addition 6 outcome -- 2026-11-25 21:58

`src/tds_a28_add6.py score` ran once (10097 s; before the human audit: True). It read the training EMOS and category rates only. 0 constant-category events in REC-L's selection.

Post hoc; a within-training check. Mean over the 25 blocks (held-out systems x held-out transcripts), with the bootstrap SD of that mean (utterances within held-out systems) and the SD over blocks.

| who | quantity | estimate (bootstrap SD) | 95% percentile | SD over blocks |
|---|---|---:|---|---:|
| wavlm | U | +0.2729 (0.0078) | [+0.2553, +0.2855] | 0.1868 |
| hubert | U | +0.2965 (0.0080) | [+0.2785, +0.3097] | 0.1943 |
| encoder mean | U | +0.2847 (0.0070) | [+0.2687, +0.2964] | 0.1878 |
| wavlm | U+E | +0.2988 (0.0077) | [+0.2813, +0.3113] | 0.1749 |
| hubert | U+E | +0.3111 (0.0078) | [+0.2932, +0.3239] | 0.1733 |
| encoder mean | U+E | +0.3050 (0.0069) | [+0.2886, +0.3162] | 0.1712 |
| wavlm | T | +0.5147 (0.0066) | [+0.4976, +0.5236] | 0.1069 |
| hubert | T | +0.5115 (0.0070) | [+0.4938, +0.5208] | 0.0943 |
| encoder mean | T | +0.5131 (0.0059) | [+0.4974, +0.5202] | 0.0982 |
| wavlm | INT | +0.5128 (0.0067) | [+0.4957, +0.5217] | 0.1015 |
| hubert | INT | +0.5084 (0.0070) | [+0.4906, +0.5177] | 0.0811 |
| encoder mean | INT | +0.5106 (0.0059) | [+0.4951, +0.5177] | 0.0886 |
| wavlm | REC-L | +0.5367 (0.0067) | [+0.5194, +0.5454] | 0.0633 |
| hubert | REC-L | +0.5331 (0.0067) | [+0.5160, +0.5418] | 0.0630 |
| encoder mean | REC-L | +0.5349 (0.0060) | [+0.5185, +0.5425] | 0.0582 |
| wavlm | INT - U+E | +0.2139 (0.0087) | [+0.1950, +0.2291] | 0.0972 |
| hubert | INT - U+E | +0.1973 (0.0090) | [+0.1785, +0.2140] | 0.1164 |
| encoder mean | INT - U+E | +0.2056 (0.0076) | [+0.1891, +0.2192] | 0.1022 |
| wavlm | T - U+E | +0.2158 (0.0085) | [+0.1977, +0.2307] | 0.0878 |
| hubert | T - U+E | +0.2004 (0.0087) | [+0.1820, +0.2160] | 0.1021 |
| encoder mean | T - U+E | +0.2081 (0.0073) | [+0.1922, +0.2208] | 0.0903 |
| wavlm | INT - T | -0.0019 (0.0012) | [-0.0043, +0.0004] | 0.0137 |
| hubert | INT - T | -0.0031 (0.0014) | [-0.0058, -0.0004] | 0.0203 |
| encoder mean | INT - T | -0.0025 (0.0010) | [-0.0045, -0.0006] | 0.0155 |
| wavlm | T - REC-L | -0.0220 (0.0057) | [-0.0328, -0.0107] | 0.0679 |
| hubert | T - REC-L | -0.0217 (0.0056) | [-0.0325, -0.0108] | 0.0535 |
| encoder mean | T - REC-L | -0.0218 (0.0046) | [-0.0308, -0.0126] | 0.0574 |
| wavlm | INT - REC-L | -0.0239 (0.0055) | [-0.0343, -0.0131] | 0.0601 |
| hubert | INT - REC-L | -0.0248 (0.0053) | [-0.0350, -0.0144] | 0.0453 |
| encoder mean | INT - REC-L | -0.0243 (0.0044) | [-0.0327, -0.0156] | 0.0474 |

Selections per block and encoder: `results/selections.csv`.

# A28 addition 10 — how often the acted-corpus bootstrap dropped a fold, recorded 26 November 2026 BEFORE anything under it runs

Status: FROZEN on 26 November 2026 at 01:55. Approved by Md Raihan on 26 November 2026 with "Approve and run
(Recommended)", which keeps both open choices of the draft as drafted
(`outputs/revision/a28/A28_addition10_draft.md`). Drafted by the AI assistant after the Codex code review of 26
November (`outputs/revision/checks/codex_review_2026-11-26/`, finding A3). It reads the RAVDESS and CREMA-D listener
labels once more; no VoiceMOS label.

## Why

On the acted corpora R_target is computed inside each outer fold and then averaged over folds.
`tds_external.fold_mean` and `fold_paired` take that average with `nanmean`. If a bootstrap replicate resamples a fold
so that no emotion in it is eligible (at least 10 clips and more than five distinct rates), the fold leaves that
replicate's mean. The scorer counts undefined correlations among eligible emotions (0 in A22) and does not count such
folds, so how often it happened is unknown. It cannot happen in the full sample. A RAVDESS fold has four actors, so
a replicate draws one actor four times with probability 1/64 per fold; whether that leaves no eligible emotion
depends on the labels.

## What runs

- **Part 1, the count (reads the labels).** For each corpus, `tds_external.fold_boot` is called exactly as
  `tds_a28.replay_acted` calls it: A22's prediction columns, the emotion grouping with at least 10 clips,
  `RandomState(0)` and B = 4,000. Its eligibility array (replicate × fold × emotion) gives
  - the fold × replicate cells with no eligible emotion, per fold and in total;
  - the replicates with at least one such fold;
  - for context, the number of eligible emotions per fold × replicate (minimum and median) beside the full-sample
    number per fold.
- **Part 2, the effect on the SDs (no further label read).** Only for a corpus in which at least one fold was dropped.
  For every saved fold-wise replicate array of that corpus (A22's `R_target` view and the `fold-wise` views in
  `a28/results/` and in additions 4, 5, 7 and 8), per encoder and for the encoder mean: the SD over all 4,000
  replicates as reported, the SD over the replicates in which no fold was dropped, and their difference (ddof = 1).
- **Gates:**
  - the regenerated INT − (U+E) replicates equal A28's saved arrays `A22|{corpus}|R_target|...` within 1e-12, per
    encoder and for the encoder mean, which shows that the labels and the draws are the registered ones;
  - the full-sample contrasts equal `outputs/tds/phase5/contrasts.csv` within 1e-12;
  - the dry run on synthetic labels (seeds 54 and 55) must reproduce neither.
- **Limits.** The within-actor and swap views and the pooled bootstrap are not covered: they use other statistics or
  have no folds. That additions 4, 5, 7 and 8 used the same draws rests on their own protocols and replay gates; this
  addition does not rederive it.

## What it can change

No estimate and no SD in the letter changes. The outcome goes into the amendment log and the review's `README.md`.
If any fold was dropped, the record gives the counts and the conditional SDs, and whether the letter should mention
them is the authors' decision.

## Label reads and code

- RAVDESS and CREMA-D labels, once. No VoiceMOS evaluation or development label, so the development count stays at
  eleven.
- `src/tds_a28_add10.py` with `freeze`, `dryrun`, `hash` and one locked `score`, run before the human audit, which the
  outcome records. Outputs go to `outputs/revision/a28/addition10/`.

## Choices settled at approval

1. Part 2 runs only where a fold was dropped.
2. Part 2 covers the fold-wise arrays of A28 and of additions 4, 5, 7 and 8.

## A28 addition 10 hashes, written 2026-11-26 02:02 before `score`

SHA-256 of the 33 files addition 10's `score` reads or rests on: the addition, its scorer, the hashed modules they import, the acted-corpus label files, A22's predictions and contrasts, the saved replicate arrays of A28 and of additions 4, 5, 7 and 8, and the dry run. `score` refuses if any file changes.

| file | SHA-256 |
|---|---|
| `outputs/revision/a28/A28_addition10.md` | `0efc856e6b2a43c1ad9651a52768b3840756e07211f1b8ee8d148968e936dc2a` |
| `src/tds_a28_add10.py` | `dc53d27553217534b58986c54263afafcf4e6bc6ce20b3722d7b18aeb5d7bdd8` |
| `src/tds_a28.py` | `52632e037937bf8167735b59a2581c2584418b9dfd16c4a80f580642dd0cf55f` |
| `src/tds_a23.py` | `7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4` |
| `src/tds_a26.py` | `c4a62c80203bb7930e2e2adc5fe9f686806a51459de8979904f62ceb9292e9d6` |
| `src/tds_external.py` | `74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299` |
| `src/tds_phase1.py` | `2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391` |
| `src/tds_phase2.py` | `db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b` |
| `src/spl_audit.py` | `d43cb78b44497efa4fca5697532ac34db9f8bb0ee7108f31c9769b8bb578e3ef` |
| `src/spl_probe.py` | `7319a4c546d93cd34232efdf4e2c243d8f1a5e69798b6596d10788a9d1eaa472` |
| `src/spl_nlprobe.py` | `9e75609f19948defae706c06e5b2e8741649e9782193de0a3eaa73553fdada95` |
| `src/train.py` | `2ed1a0e432a5d7eef030467518f375e6c68c24df06a85e2b62ce0347741c0788` |
| `outputs/tds/phase3/labels/labels_ravdess.csv` | `56d576fa6b722084405fe82eb98a50638283e33598a831658bbd20437de82a9a` |
| `outputs/tds/phase3/labels/labels_cremad.csv` | `7e04efa781f44bdf24d44ba09a9efeefec5288dd3032359f17b60805229cfdfe` |
| `outputs/tds/phase5/contrasts.csv` | `103bc042ce70e1d4b59bb478dcf5ba6a48cf5e679aa99261ca2bbb38e2ac5321` |
| `outputs/revision/a28/results/bootstrap_contrasts.npz` | `2f82cf13f605e7d34c82a4165ebc69f392e084be0c1756cb3633ad194aaae3e1` |
| `outputs/revision/a28/addition4/results/bootstrap_contrasts.npz` | `5524cdbbc374fbf5ddf9487ee340ed117326fd020c4bf9647f4bf1af8d1df2d3` |
| `outputs/revision/a28/addition5/results/bootstrap_contrasts.npz` | `169ddca5ea8d092d74251c6938233fcef113d38cd5c24da9b47e2576a94a7bca` |
| `outputs/revision/a28/addition7/results/bootstrap_contrasts.npz` | `cd2a0556904c5d048c071e03785a937ab2d639473a2f92984d5fda07db1fd541` |
| `outputs/revision/a28/addition8/results/bootstrap_contrasts.npz` | `e16647e7e9fda51a634333e7449880ea43558c279f444efd3231aab6d3a63042` |
| `outputs/tds/phase4/preds/ravdess_wavlm_linear.csv` | `06031cd020071309d81531c37ebc5a7bd62828918895f2701f78097e951de331` |
| `outputs/tds/phase4/preds/ravdess_wavlm_nl.csv` | `6e4da5f0ef1c8ef5032a98db0d8c203dd0f9f63682288ac1a5e2378fc13a2b3a` |
| `outputs/tds/phase4/preds/ravdess_hubert_linear.csv` | `a7c5e60d9fa4a9ad2ab47d241e560f3f68f6bae877a65fd9ca8d56beca3ec6c3` |
| `outputs/tds/phase4/preds/ravdess_hubert_nl.csv` | `deea17107211f1952284fcb88d25608648994550ca61939660031f940a845b59` |
| `outputs/tds/phase4/e2v/probs_ravdess.csv` | `9deecf6509360336bbf8ff9702686570a7500ef4f3611efbbfe72e32db8dc550` |
| `outputs/tds/phase4/preds/cremad_wavlm_linear.csv` | `c8cf6af8a78f5957b40243e151d992176dc4409bf6559fe159e9cb4690f67814` |
| `outputs/tds/phase4/preds/cremad_wavlm_nl.csv` | `60be34cce719801d7254f3f403fb28091e14feab34679f64de7e75864c917024` |
| `outputs/tds/phase4/preds/cremad_hubert_linear.csv` | `187f6f549be2edf0a677d88edf94888426c0ae294eb3398b95508ab8425a6c9e` |
| `outputs/tds/phase4/preds/cremad_hubert_nl.csv` | `95d052cddce2ad3e7452ccdcf64f66acdbaef870c8e3323ae03c7211bb7ff689` |
| `outputs/tds/phase4/e2v/probs_cremad.csv` | `feda7b437505b57696e6a0394e7102d42c6622ec7a6fcc65c6b9d1d9b51cd5af` |
| `outputs/revision/a28/addition10/dryrun/DRYRUN_A28_ADD10.md` | `ac79730d8977134041c266f302e1bf1ce41e403f41db7e99fff78be175f6f524` |
| `outputs/revision/a28/addition10/dryrun/dryrun_fold_counts.csv` | `48e585e441d8c17a68090ccb5f1262ebea51b4cf72ab22f78c09bb7a3252054f` |
| `outputs/revision/a28/addition10/dryrun/dryrun_sd_conditional.csv` | `dc936f457d7314131da297c4009113c9c81e56347cf16a9eaf81ef2ec3813266` |

## A28 addition 10 outcome -- 2026-11-26 02:07

`src/tds_a28_add10.py score` ran once (271 s; before the human audit: True). It read the RAVDESS and CREMA-D labels only. Every check passed.

- [PASS] ravdess: the 36 saved fold-wise arrays each hold 4000 replicates
- [PASS] cremad: the 36 saved fold-wise arrays each hold 4000 replicates
- [PASS] ravdess: the full-sample INT - (U+E) contrasts equal A22's (outputs/tds/phase5/contrasts.csv): max |difference| 6.9e-17
- [PASS] ravdess: every regenerated replicate equals A28's saved array, per encoder and encoder mean: max |difference| 0.0e+00
- [INFO] ravdess: 0 of 24,000 fold x replicate cells had no eligible emotion; 0 of 4,000 replicates dropped at least one fold (91 s)
- [INFO] ravdess: no fold was dropped, so Part 2 does not run for it
- [PASS] cremad: the full-sample INT - (U+E) contrasts equal A22's (outputs/tds/phase5/contrasts.csv): max |difference| 8.3e-17
- [PASS] cremad: every regenerated replicate equals A28's saved array, per encoder and encoder mean: max |difference| 0.0e+00
- [INFO] cremad: 0 of 28,000 fold x replicate cells had no eligible emotion; 0 of 4,000 replicates dropped at least one fold (179 s)
- [INFO] cremad: no fold was dropped, so Part 2 does not run for it

Post hoc diagnostic; no estimate and no reported SD changes. B = 4,000.

Part 1. Eligible emotions (at least 10 clips, more than five distinct rates) per fold, in the full sample and over the 4,000 replicates, and the replicates in which the fold had none.

| corpus | fold | actors | clips | eligible, full sample | minimum over replicates | median | replicates with none |
|---|---|---|---|---|---|---|---|
| ravdess | 0 | 4 | 240 | 6 | 1 | 6 | 0 |
| ravdess | 1 | 4 | 240 | 7 | 1 | 7 | 0 |
| ravdess | 2 | 4 | 240 | 6 | 2 | 6 | 0 |
| ravdess | 3 | 4 | 240 | 7 | 1 | 7 | 0 |
| ravdess | 4 | 4 | 240 | 7 | 2 | 7 | 0 |
| ravdess | 5 | 4 | 240 | 6 | 2 | 6 | 0 |
| cremad | 0 | 13 | 1054 | 6 | 6 | 6 | 0 |
| cremad | 1 | 13 | 1065 | 6 | 6 | 6 | 0 |
| cremad | 2 | 13 | 1065 | 6 | 6 | 6 | 0 |
| cremad | 3 | 13 | 1063 | 6 | 6 | 6 | 0 |
| cremad | 4 | 13 | 1059 | 6 | 6 | 6 | 0 |
| cremad | 5 | 13 | 1057 | 6 | 6 | 6 | 0 |
| cremad | 6 | 13 | 1064 | 6 | 6 | 6 | 0 |

Part 2 did not run: no fold was dropped in either corpus.
