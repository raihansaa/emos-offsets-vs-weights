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
