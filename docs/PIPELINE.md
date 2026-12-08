# Rerunning the analyses

These steps go from the raw releases to the letter's tables, in the order we ran them. Run every command from the
repository root, after placing the data as `docs/DATA.md` describes. Each script's docstring gives its steps, inputs
and outputs in more detail.

Run each command exactly as shown. `tds_phase2.py`, `tds_a26.py` and `tds_a27.py` import the modules next to them and
need the script directory on the import path, so they run without `-I`; the other scripts set the path themselves or
need nothing from it. Steps marked GPU need a CUDA device.

## 1. VoiceMOS inputs

    python -X utf8 -I src/prepare_data.py         # work/utt_table.csv: training ratings averaged per utterance
    python -X utf8 -I src/cache_audio.py          # work/wav16k.npy and its index: the training-release audio at 16 kHz
    python -X utf8 -I src/spl_coverage_audit.py   # outputs/spl/eval_utts.csv: flags of the evaluation utterances
    python -X utf8 -I src/spl_prepare_eval.py     # work/eval_table.csv and the evaluation audio at 16 kHz
    python -X utf8 -I src/make_rows.py            # outputs/spl/probe_feats/train_rows.csv and eval_rows.csv

`make_rows.py` writes the two row tables that every VoiceMOS analysis reads: 12,746 training and 2,731 evaluation
utterances, each with its system, intended emotion and mean EMOS. It compares both tables with the SHA-256 recorded
for them and reports a mismatch. The docstring of `spl_prepare_eval.py` also asks for emotion2vec and UTMOS caches;
our challenge models needed them, and the analyses here do not.

## 2. Encoders and frozen features

    python -X utf8 -I src/convert_wavlm.py
    python -X utf8 -I src/convert_wavlm.py --repo facebook/hubert-base-ls960
    python src/tds_frozen_feats.py --encoder wavlm    # GPU
    python src/tds_frozen_feats.py --encoder hubert   # GPU

The second pair writes `outputs/tds/frozen_feats/{wavlm,hubert}_{train,eval}.npy` and rewrites the two meta files,
which then record the SHA-256 of your features beside those of the weights and the row tables.

## 3. A21: the evaluation partition

    python src/tds_phase2.py select   # the layer and the scaling, chosen by U+E on training folds
    python src/tds_phase2.py fit      # GPU for the nonlinear read-outs; the evaluation rows are predicted, not scored
    python src/tds_phase2.py gate     # scores and writes outputs/tds/phase2/PHASE2_RESULTS.md

## 4. A22: RAVDESS and CREMA-D

    python -I src/tds_phase3.py audio
    python -I src/tds_phase3.py counts
    python -I src/tds_phase3.py folds
    python3 src/tds_ext_sv56.py        # under Linux or WSL, with SoX and sv56demo; see below
    python -I src/tds_external.py cache
    python -I src/tds_external.py levels
    python -I src/tds_external.py feats --encoder wavlm   # GPU
    python -I src/tds_external.py feats --encoder hubert  # GPU
    python -I src/tds_external.py e2v                     # GPU
    python -I src/tds_external.py selftest
    python -I src/tds_external.py labels
    python -I src/tds_external.py fit --family linear
    python -I src/tds_external.py fit --family nl         # GPU
    python -I src/tds_external.py dryrun --reps 200
    python -I src/tds_external.py hash
    python -I src/tds_external.py score

`tds_phase3.py` inventories the audio and fixes the actor folds before any outcome exists. `tds_ext_sv56.py`
normalizes the level of both corpora with the tools of the VoiceMOS training release (`vmc2026-track2/STL-2009/` and
`sv56scripts/`), as the challenge audio was normalized; it reads the repository from the WSL path in its `VMC` constant
(line 36), which you set to your copy. The dry run scores synthetic labels; its contrasts are the ones the letter cites
for choosing the inside-fold statistic. The `e2v` step adds zero-shot emotion2vec+ scores, which the letter does not
report but A28 hashes as inputs; it needs the `funasr` package.

## 5. A23 and A25: post-hoc analyses

    python -I src/tds_a23.py selftest
    python -I src/tds_a23.py predict
    python -I src/tds_a23.py hash
    python -I src/tds_a23.py score
    python -I src/tds_a23.py nl                # GPU
    python -I src/tds_a23.py hash --round 2
    python -I src/tds_a23.py score-nl
    python -I src/tds_a25.py audit
    python -I src/tds_a25.py selftest
    python -I src/tds_a25.py feats
    python -I src/tds_a25.py select --egemaps
    python -I src/tds_a25.py predict
    python -I src/tds_a25.py hash
    python -I src/tds_a25.py score

## 6. A26 and A27: the development partition and the diagnostics

    python src/tds_a26.py rows
    python src/tds_a26.py verify
    python src/tds_a26.py features             # GPU
    python src/tds_a26.py predict
    python src/tds_a26.py dryrun
    python src/tds_a26.py hash
    python src/tds_a26.py score
    python src/tds_a27.py audit
    python src/tds_a27.py dryrun
    python src/tds_a27.py hash
    python src/tds_a27.py score

`verify` refits A21's read-outs and stops unless they reproduce the evaluation predictions of step 3.

## 7. A28 and its additions

    python -X utf8 src/tds_a28.py predict
    python -X utf8 src/tds_a28.py dryrun
    python -X utf8 src/tds_a28.py hash
    python -X utf8 src/tds_a28.py score --before-audit

Then each addition, in the order we scored them, with `python -X utf8 -I src/tds_a28_addN.py <step>`:

| addition | steps |
|---|---|
| 2 | `dryrun`, `hash`, `score --before-audit` |
| 3 | `dryrun`, `hash`, `score --before-audit` |
| 4 | `predict`, `dryrun`, `hash`, `score --before-audit` |
| 5 | `predict`, `dryrun`, `hash`, `score --before-audit` |
| 7 | `predict`, `dryrun`, `hash`, `score --before-audit` |
| 8 | `predict`, `dryrun`, `hash`, `score --before-audit` |
| 9 | `dryrun`, `hash`, `score --before-audit` |
| 6 | `gate`, `dryrun`, `hash`, `score --before-audit` (several hours on a CPU) |
| 10 | `dryrun`, `hash`, `score --before-audit` |

A28 replays the archived bootstraps of the earlier analyses and reports an SD only if every replayed row returns its
archived interval. Additions 3, 9 and 10 compare their replicates with arrays that A28 or an earlier addition saved,
so they run after those.

## 8. Tables and figures

    python -X utf8 -I src/tds_rev_tables.py
    python -X utf8 -I outputs/revision/checks/sd_from_replicates.py
    python -X utf8 -I outputs/revision/letter/make_fig2_panels.py
    python -X utf8 -I outputs/revision/letter/make_fig_swap.py

## Scoring again

Check out the `as-run` tag first (`git checkout as-run`): the scorers compare their inputs, their own code included,
with the SHA-256 values recorded before scoring, and later commits shortened the comments in the code. The scripts
also keep an amendment log, `voicemos_spl_plan_amendments.md` at the repository root, which is not included: create
it as an empty file before a `freeze`, `hash` or `score` step, since those steps append their entries and hash tables
to it and look for them there.

The scorers enforce the record: each was meant to run once, on inputs whose SHA-256 stands in a table in the amendment
log. In this copy they refuse to score, because their outcomes are already here. To rerun an analysis on your own copy
of the data, work in a copy of the repository and remove what stops it:

| analysis | refuses to score while this exists | its `hash` step |
|---|---|---|
| A21 | nothing: `gate` rewrites its outputs | none |
| A22 | `outputs/tds/phase5/EXTERNAL_RESULTS.md` | writes `outputs/tds/phase4/HASHES.md`; append it to the amendment log yourself |
| A23 | `outputs/final/results/A23_R1_RESULTS.md` (round 1), `A23_R2_RESULTS.md` (round 2) | appends its table, and refuses while the log already holds that round's table |
| A25 | `outputs/final/results/A25_RESULTS.md` | appends its table, and refuses while the log already holds an A25 table |
| A26, A27 | `A26_RESULTS.md` or `score.lock` in `outputs/final/a26/`; `A27_RESULTS.md` or `score.lock` in `outputs/final/a27/` | writes `HASHES_A26.md` or `HASHES_A27.md`; append it to the log yourself |
| A28 and its additions | `score.lock` in the analysis folder under `outputs/revision/a28/` | appends its table |

Four more conditions apply. A25's `select` also runs once and refuses while
`outputs/final/a25/selection/egemaps_grids.json` exists. Append any table by hand with CRLF line endings, as the log
uses them; A28 and its additions refuse a log with mixed line endings. Every analysis that reads the development labels checks the file
against the SHA-256 in `docs/DATA.md`. A28 and its additions read our sign-off file
`outputs/revision/audit/independent_human_audit.md`, which is not included; they need a file at that path, and
`--before-audit` lets them score while it says `Status: NOT STARTED`, as ours did.
