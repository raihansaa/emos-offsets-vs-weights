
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
