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
