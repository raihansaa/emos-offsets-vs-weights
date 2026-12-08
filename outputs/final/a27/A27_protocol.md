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
