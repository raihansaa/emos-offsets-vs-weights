# Emotion offsets vs. emotion-dependent weights for emotion-similarity MOS prediction

Code, prespecified protocols and aggregate results for the letter "Emotion Offsets vs. Emotion-Dependent Weights for
Emotion-Similarity MOS Prediction" by Md Raihan, Andreas Maier and Paula Andrea Pérez-Toro.

## What we compared

An emotion-similarity mean opinion score (EMOS) measures how closely speech matches its intended emotion. We asked
whether a predictor should use the intended emotion only to shift its score or also to change the weights it gives to
acoustic features. The four read-outs are linear and use the same frozen features: hidden state 7 of WavLM Base+ and
the average of the 13 hidden states of HuBERT Base, each pooled over frames and reduced to 256 principal components.

| read-out | how it uses the intended emotion e |
|---|---|
| U | not at all: one ridge regression |
| U+E | an unpenalized offset a_e, fitted jointly with one shared weight vector w |
| T | one ridge regression per emotion |
| INT | an unpenalized offset a_e and the weights w + d_e, with the deviations d_e summing to zero and separate ridge penalties on w and on the d_e; U+E and T are special cases |

The primary metric, R_target, is the Spearman correlation between EMOS and prediction inside each intended emotion,
averaged with equal weight over the eligible emotions. Adding a constant to an emotion's predictions does not change
it. The main data are the evaluation and development partitions of VoiceMOS Challenge 2026 Track 2. Two acted-speech
corpora, RAVDESS and CREMA-D, test the same structure on a related outcome, the share of listeners who name the
intended emotion.

On the evaluation partition, which we had scored in earlier analyses, INT exceeded U+E in R_target by 0.348 (bootstrap
SD 0.113). Without the largest system, sys010, the difference was 0.146 (0.048), and on the development partition,
which was partly consulted during development, it was 0.231 (0.036). Most speaker labels recur in training, over 96%
of utterances have a transcript also found in training, and most utterances from systems absent from training come
from a single system in each partition, so generalization to new systems remains uncertain. With actors held out, INT
also exceeded U+E inside folds, the prespecified statistic, by 0.166 (0.011) on CREMA-D and 0.112 (0.029) on RAVDESS;
pooled across folds, the RAVDESS difference was −0.203 (0.047).

## What this repository holds

- `src/`: the analysis code. From A22 on, the SHA-256 of each analysis's inputs, code included, went into a hash
  table before scoring (the `HASHES*.md` files in `outputs/`), and its scorer refused to run if any of those files had
  changed. The git tag `as-run` holds the code as it ran: there, every file that such a table lists has its recorded
  hash.
  Later commits only shorten comments and docstrings in the Python files; `git diff as-run -- '*.py'` shows every
  change. One file is new: `src/make_rows.py` writes the two VoiceMOS row tables without the challenge models (see
  `docs/PIPELINE.md`).
- Protocols: each analysis, from A20 to A28 and the additions to A28, was written down before its outcome was
  computed, and each protocol states the date it was recorded (`outputs/tds/protocols/`, `outputs/final/`, and
  `outputs/revision/a28/` for A28 and its additions). The letter labels as post hoc every analysis specified after the
  primary results had been scored. Some protocols cite sections of an internal study plan and an internal amendment
  log, which are not included.
- `outputs/`: the frozen protocols, hash tables and results records of each analysis; the aggregate results
  (contrasts, scores, training-fold selection tables, archived intervals); the bootstrap replicate arrays; and the
  letter's generated tables and figures.

The repository holds no audio, rating, transcript, per-utterance prediction or feature file. The terms of the VoiceMOS
Challenge 2026 data do not allow redistribution, and the per-clip RAVDESS and CREMA-D files can be rebuilt from the
public corpora. `docs/DATA.md` says where to get each dataset.

## Checking the reported values without the data

These four scripts read only files in this repository and need only numpy, pandas and matplotlib:

    python -X utf8 -I src/tds_rev_tables.py
    python -X utf8 -I outputs/revision/checks/sd_from_replicates.py
    python -X utf8 -I outputs/revision/letter/make_fig2_panels.py
    python -X utf8 -I outputs/revision/letter/make_fig_swap.py

The first writes Tables I to III (`outputs/revision/letter/tables/`), `outputs/revision/letter/letter_values_sd.csv`
(91 estimates with their bootstrap SDs, each with the file and the line or array it comes from) and
`LETTER_NUMBERS.md`. The second recomputes every reported bootstrap SD from its 4,000 saved replicates and ends with
`ALL SDS MATCH THEIR REPLICATE ARRAYS`. The third draws Fig. 1 and the fourth Fig. 2. On our machine, with the
versions in `requirements.txt`, all four rewrote the files here byte for byte, so in a clean checkout `git status`
shows no change after them.

## Where each result is

| in the letter | file |
|---|---|
| Table I | `outputs/revision/letter/tables/tab_contrasts.tex` |
| Table II | `outputs/revision/letter/tables/tab_metrics.tex`; per encoder in `outputs/revision/a28/results/metrics_revision.csv` |
| Table III | `outputs/revision/letter/tables/tab_recl.tex` |
| Fig. 1, with per-emotion SDs and sample counts | `outputs/revision/letter/figures/fig2_per_emotion_panels.pdf`; `outputs/revision/a28/addition3/results/per_emotion.csv` |
| Fig. 2, with per-cell SDs, 95% percentile intervals and sample counts | `outputs/revision/letter/figures/fig_swap_matrix.pdf`; `outputs/revision/a28/addition9/results/swap_cells.csv` |
| encoder-specific estimates | `outputs/revision/a28/results/bootstrap_sd.csv` |
| grids and selected penalties | the A21, A22 and A25 protocols and A28 addition 7 (`outputs/tds/protocols/`, `outputs/final/A25_protocol.md`, `outputs/revision/a28/A28_addition7.md`); every selected setting with its source in `outputs/revision/freeze/selected_settings.csv`; the training-fold score of every grid point in `outputs/tds/phase2/linear_selection.csv` (VoiceMOS), `outputs/tds/phase4/selection/` (acted corpora), `outputs/final/a25/selection/` (eGeMAPSv02) and `outputs/revision/a28/addition7/preds/` (REC-L with its regularization chosen by R_target) |
| eGeMAPSv02 extraction settings | `outputs/final/a25/feats/egemaps_meta.json`, `outputs/revision/a28/addition4/feats/egemaps_dev_meta.json` |
| the archived 95% percentile intervals, including that of the prespecified VoiceMOS rule | `outputs/revision/results/archived_95pct_CIs.csv` |
| the within-emotion spread of the predictions, such as HuBERT's U+E | `outputs/revision/freeze/prediction_scale.csv` |
| the nested cross-validation within the training data (post hoc) | `outputs/revision/a28/addition6/results/` |
| the dry run on synthetic labels behind the acted-corpus statistic | `outputs/tds/phase4_dryrun/results/contrasts.csv` |

The files in `outputs/revision/freeze/` and `outputs/revision/results/` come from the inventory we took before A28:
the selected settings, the spread of the predictions, the archived intervals, the values the letter quoted when A28
was frozen and, for each replicate, how often the bootstrap drew sys010 and sys012. The script that wrote them reads
the whole project, including the data, and is not included; A28 reads its outputs as they are here.

## Rerunning the analyses

`docs/DATA.md` says where to get each dataset, where to put it and which SHA-256 our copy had. `docs/PIPELINE.md` lists
the steps from the raw releases to the tables, in the order we ran them, and what each scorer needs before it scores
again. A full rerun needs a CUDA GPU for the features and the nonlinear read-outs, and Linux or WSL with SoX and
sv56demo for the level normalization of the acted corpora.

## Environment

We ran the analyses with Python 3.11.9 on Windows 11 and CUDA 12.1. `requirements.txt` pins the package versions
recorded for the runs. `.gitattributes` keeps every file byte for byte, because the recorded SHA-256 values refer to
the exact bytes.

## License and citation

The code is released under the MIT License (`LICENSE`). The datasets keep their own terms (`docs/DATA.md`).

Citation details will be added once the letter is published.
