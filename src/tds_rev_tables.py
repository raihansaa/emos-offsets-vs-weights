"""The letter's tables and quoted values, generated from the results of A28 and its additions.

    python -X utf8 src/tds_rev_tables.py      # writes outputs/revision/letter/tables/ and LETTER_NUMBERS.md

Each entry is the full-sample estimate with its paired bootstrap SD, read at full precision and rounded once, to three
decimals, at display. Refuses to run unless the replay gates of A28 and its additions passed. Reads no label.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

A28 = ROOT / "outputs" / "revision" / "a28" / "results"
ADD2 = ROOT / "outputs" / "revision" / "a28" / "addition2" / "results"
ADD4 = ROOT / "outputs" / "revision" / "a28" / "addition4" / "results"
ADD5 = ROOT / "outputs" / "revision" / "a28" / "addition5" / "results"
ADD7 = ROOT / "outputs" / "revision" / "a28" / "addition7" / "results"
ADD8 = ROOT / "outputs" / "revision" / "a28" / "addition8" / "results"
ADD9 = ROOT / "outputs" / "revision" / "a28" / "addition9" / "results"
ADD6 = ROOT / "outputs" / "revision" / "a28" / "addition6" / "results"
OUT = ROOT / "outputs" / "revision" / "letter"
TAB = OUT / "tables"
MINUS = "−"


def fmt(v, sign=True):
    s = f"{v:+.3f}" if sign else f"{v:.3f}"
    return s.replace("-", MINUS)


def est_sd(r):
    return f"{fmt(r.observed)} ({r.boot_sd:.3f})"


def pick(g, analysis, place, view, who="encoder mean", contrast="INT - U+E"):
    hit = g[(g.analysis == analysis) & (g.place == place) & (g.view == view) & (g.who == who)
            & (g.contrast == contrast)]
    if len(hit) != 1:
        sys.exit(f"{len(hit)} rows for {analysis} {place} {view} {who} {contrast}")
    return hit.iloc[0]


def main():
    res = (A28 / "A28_RESULTS.md").read_text("utf-8") if (A28 / "A28_RESULTS.md").exists() else ""
    if "Every check passed" not in res:
        sys.exit("refused: A28's score has not passed")
    res2 = (ADD2 / "A28_ADD2_RESULTS.md").read_text("utf-8") if (ADD2 / "A28_ADD2_RESULTS.md").exists() else ""
    if "Every check passed" not in res2:
        sys.exit("refused: the score of A28 addition 2 has not passed")
    res4 = (ADD4 / "A28_ADD4_RESULTS.md").read_text("utf-8") if (ADD4 / "A28_ADD4_RESULTS.md").exists() else ""
    if "Every check passed" not in res4:
        sys.exit("refused: the score of A28 addition 4 has not passed")
    res5 = (ADD5 / "A28_ADD5_RESULTS.md").read_text("utf-8") if (ADD5 / "A28_ADD5_RESULTS.md").exists() else ""
    if "Every check passed" not in res5:
        sys.exit("refused: the score of A28 addition 5 has not passed")
    res7 = (ADD7 / "A28_ADD7_RESULTS.md").read_text("utf-8") if (ADD7 / "A28_ADD7_RESULTS.md").exists() else ""
    if "Every check passed" not in res7:
        sys.exit("refused: the score of A28 addition 7 has not passed")
    res8 = (ADD8 / "A28_ADD8_RESULTS.md").read_text("utf-8") if (ADD8 / "A28_ADD8_RESULTS.md").exists() else ""
    if "Every check passed" not in res8:
        sys.exit("refused: the score of A28 addition 8 has not passed")
    g = pd.concat([pd.read_csv(A28 / "bootstrap_sd.csv"), pd.read_csv(ADD2 / "bootstrap_sd.csv"),
                   pd.read_csv(ADD4 / "replay_sd.csv"), pd.read_csv(ADD5 / "replay_sd.csv"),
                   pd.read_csv(ADD7 / "replay_sd.csv"), pd.read_csv(ADD8 / "replay_sd.csv")], ignore_index=True)
    if not g.gate_pass.all():
        sys.exit("refused: a replayed row failed the gate")
    # addition 4, Part 2: eGeMAPSv02 on the development partition (no archived row)
    dev = pd.read_csv(ADD4 / "development.csv").rename(columns={"quantity": "contrast"})
    dev["analysis"] = "A28.4"
    dev["source"] = [f"outputs/revision/a28/addition4/results/development.csv:{i + 2}" for i in range(len(dev))]
    # addition 5: REC-L on the development partition and its encoder-mean R_target (no archived row)
    new5 = []
    for name, analysis in [("development.csv", "A28.5"), ("recl_encoder_mean.csv", "A25")]:
        t = pd.read_csv(ADD5 / name).rename(columns={"quantity": "contrast"})
        t["analysis"] = analysis
        t["source"] = [f"outputs/revision/a28/addition5/results/{name}:{i + 2}" for i in range(len(t))]
        new5.append(t)
    # addition 7: the swap's parts and REC-L' (no archived row)
    for name in ["swap_parts.csv", "recl_rtarget.csv"]:
        t = pd.read_csv(ADD7 / name).rename(columns={"quantity": "contrast"})
        t["analysis"] = "A28.7"
        t["source"] = [f"outputs/revision/a28/addition7/results/{name}:{i + 2}" for i in range(len(t))]
        new5.append(t)
    # addition 8, Part B: the nonlinear read-out on the development partition
    t = pd.read_csv(ADD8 / "development.csv").rename(columns={"quantity": "contrast"})
    t["analysis"] = "A28.8"
    t["source"] = [f"outputs/revision/a28/addition8/results/development.csv:{i + 2}" for i in range(len(t))]
    new5.append(t)
    # addition 9: the cross-application cells with their bootstrap SDs
    res9 = (ADD9 / "A28_ADD9_RESULTS.md").read_text("utf-8") if (ADD9 / "A28_ADD9_RESULTS.md").exists() else ""
    if "Every check passed" not in res9:
        sys.exit("refused: the score of A28 addition 9 has not passed")
    t = pd.read_csv(ADD9 / "swap_cells.csv")
    t["contrast"] = t.read_out + " read-out on " + t.utterances
    t["analysis"], t["place"], t["view"] = "A28.9", "evaluation", "cell"
    t["source"] = [f"outputs/revision/a28/addition9/results/swap_cells.csv:{i + 2}" for i in range(len(t))]
    new5.append(t)
    # addition 6: nested CV within training (its gates ran before the hash, so the score has none)
    gate6 = ADD6.parent / "gate.log"
    if not gate6.exists() or "[FAIL]" in gate6.read_text("utf-8") or "[PASS]" not in gate6.read_text("utf-8"):
        sys.exit("refused: the gates of A28 addition 6 have not passed")
    res6 = (ADD6 / "A28_ADD6_RESULTS.md").read_text("utf-8") if (ADD6 / "A28_ADD6_RESULTS.md").exists() else ""
    if "## A28 addition 6 outcome" not in res6:
        sys.exit("refused: the score of A28 addition 6 has not run")
    s6 = pd.read_csv(ADD6 / "summary.csv")
    t = s6.rename(columns={"quantity": "contrast"})
    t["analysis"], t["place"], t["view"] = "A28.6", "training", "held-out systems x transcripts"
    t["source"] = [f"outputs/revision/a28/addition6/results/summary.csv:{i + 2}" for i in range(len(t))]
    new5.append(t)
    g = pd.concat([g, dev, *new5], ignore_index=True)
    m = pd.read_csv(A28 / "metrics_revision.csv")
    TAB.mkdir(parents=True, exist_ok=True)

    # Table I: the controlled comparison, encoder mean (and per encoder in the wide variant)
    rows = [("\\multicolumn{2}{l}{\\emph{VoiceMOS 2026 Track 2, outcome EMOS (1 to 5)}}", None),
            ("evaluation, all 14 systems", ("A21", "evaluation", "R_target, all systems")),
            ("evaluation, without sys010", ("A21", "evaluation", "R_target, no sys010")),
            ("development, all 13 systems", ("A26", "development", "R_target, all systems")),
            ("development, without sys012", ("A26", "development", "R_target, no sys012")),
            ("\\multicolumn{2}{l}{\\emph{acted corpora, actors held out; outcome: recognition rate}}", None),
            ("CREMA-D, inside folds", ("A22", "cremad", "R_target")),
            ("RAVDESS, inside folds", ("A22", "ravdess", "R_target")),
            ("RAVDESS, pooled across folds", ("A22", "ravdess", "R_target pooled out-of-fold")),
            # A28 addition 4: one feature set, so one value per row, not an encoder mean
            ("\\multicolumn{2}{l}{\\emph{eGeMAPSv02 read-outs (post hoc)}}", None),
            ("VoiceMOS evaluation, all 14 systems", ("A25.2", "evaluation", "R_target, all systems")),
            ("VoiceMOS evaluation, without sys010", ("A25.2", "evaluation", "R_target, no sys010")),
            ("VoiceMOS development, all 13 systems", ("A28.4", "development", "R_target, all systems")),
            ("VoiceMOS development, without sys012", ("A28.4", "development", "R_target, no sys012")),
            ("CREMA-D, inside folds", ("A25.2", "cremad", "fold-wise")),
            ("RAVDESS, inside folds", ("A25.2", "ravdess", "fold-wise"))]
    narrow = ["% GENERATED by src/tds_rev_tables.py from outputs/revision/a28/results -- do not edit.",
              "% Entries: full-sample estimate (paired bootstrap SD), encoder mean of WavLM Base+ and HuBERT Base.",
              "\\begin{tabular}{@{}lr@{}}", "\\toprule", "data & INT $-$ (U+E) \\\\", "\\midrule"]
    wide = ["% GENERATED by src/tds_rev_tables.py from outputs/revision/a28/results -- do not edit.",
            "\\begin{tabular}{@{}lrrr@{}}", "\\toprule",
            "data & WavLM Base+ & HuBERT Base & encoder mean \\\\", "\\midrule"]
    for label, key in rows:
        if key is None:
            narrow.append(label + " \\\\")
            wide.append(label.replace("multicolumn{2}", "multicolumn{4}") + " \\\\")
            continue
        if key[0] in ("A25.2", "A28.4"):
            cell = est_sd(pick(g, *key, who="egemaps"))
            narrow.append(f"{label} & {cell} \\\\")
            wide.append(f"{label} & \\multicolumn{{3}}{{r}}{{{cell}}} \\\\")
            continue
        cells = [est_sd(pick(g, *key, who=w)) for w in ["wavlm", "hubert", "encoder mean"]]
        narrow.append(f"{label} & {cells[2]} \\\\")
        wide.append(f"{label} & {' & '.join(cells)} \\\\")
    for t in (narrow, wide):
        t += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "tab_contrasts.tex").write_text("\n".join(narrow) + "\n", encoding="utf-8")
    (TAB / "tab_contrasts_wide.tex").write_text("\n".join(wide) + "\n", encoding="utf-8")

    # Table III: ranking only, since REC-L's outputs are probabilities, not EMOS
    recl = [("VoiceMOS evaluation", ("A25.1", "evaluation", "R_target, all systems")),
            ("VoiceMOS development", ("A28.5", "development", "R_target, all systems")),
            ("CREMA-D, inside folds", ("A25.1", "cremad", "fold-wise")),
            ("RAVDESS, inside folds", ("A25.1", "ravdess", "fold-wise"))]
    lines = ["% GENERATED by src/tds_rev_tables.py from outputs/revision/a28/results -- do not edit.",
             "% Entries: full-sample estimate (paired bootstrap SD), encoder mean of WavLM Base+ and HuBERT Base.",
             "\\begin{tabular}{@{}lrr@{}}", "\\toprule", "data & T $-$ REC-L & INT $-$ REC-L \\\\", "\\midrule"]
    for label, key in recl:
        cells = [est_sd(pick(g, *key, contrast=c)) for c in ["T - REC-L", "INT - REC-L"]]
        lines.append(f"{label} & {' & '.join(cells)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "tab_recl.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table II: practical prediction metrics, encoder means
    lines = ["% GENERATED by src/tds_rev_tables.py from outputs/revision/a28/results -- do not edit.",
             "% Entries: encoder mean of WavLM Base+ and HuBERT Base, value (paired bootstrap SD).",
             "% R_target is the primary metric; SRCC, MAE and RMSE were computed during revision, after the",
             "% primary test, with penalties selected by training-fold R_target.",
             "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{@{}lllll@{}}", "\\toprule",
             "read-out & $R_{\\mathrm{target}}\\uparrow$ & SRCC $\\uparrow$ & MAE $\\downarrow$ & RMSE $\\downarrow$ \\\\",
             "\\midrule"]
    for part, title in [("evaluation", "VoiceMOS evaluation (2,731 utterances)"),
                        ("development", "VoiceMOS development (2,731 utterances)")]:
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for model in ["U", "U+E", "T", "INT"]:
            r = m[(m.partition == part) & (m.encoder == "encoder mean") & (m.model == model)].iloc[0]
            cells = [f"{fmt(r[k], sign=False)} ({r[k + '_boot_sd']:.3f})" for k in ["R_target", "SRCC", "MAE", "RMSE"]]
            lines.append(f"{model} & {' & '.join(cells)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "tab_metrics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # the same Table II at two-column width, for a table* float
    wide = ["% GENERATED by src/tds_rev_tables.py from outputs/revision/a28/results -- do not edit.",
            "% Entries: encoder mean of WavLM Base+ and HuBERT Base, full-sample estimate (paired bootstrap SD).",
            "\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
            "read-out & $R_{\\mathrm{target}}\\uparrow$ & utterance SRCC $\\uparrow$ & MAE $\\downarrow$ & "
            "RMSE $\\downarrow$ \\\\", "\\midrule"]
    for part, title in [("evaluation", "VoiceMOS evaluation partition (2,731 utterances)"),
                        ("development", "VoiceMOS development partition (2,731 utterances)")]:
        wide.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for model in ["U", "U+E", "T", "INT"]:
            r = m[(m.partition == part) & (m.encoder == "encoder mean") & (m.model == model)].iloc[0]
            cells = [f"{fmt(r[k], sign=False)} ({r[k + '_boot_sd']:.3f})" for k in ["R_target", "SRCC", "MAE", "RMSE"]]
            wide.append(f"{model} & {' & '.join(cells)} \\\\")
    wide += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "tab_metrics_wide.tex").write_text("\n".join(wide) + "\n", encoding="utf-8")

    # every value the text may quote, with its status
    quoted = [
        ("evaluation, all 14 systems (primary)", ("A21", "evaluation", "R_target, all systems")),
        ("evaluation, WavLM Base+", ("A21", "evaluation", "R_target, all systems", "wavlm", "INT - U+E")),
        ("evaluation, HuBERT Base", ("A21", "evaluation", "R_target, all systems", "hubert", "INT - U+E")),
        ("evaluation, without sys010", ("A21", "evaluation", "R_target, no sys010")),
        ("development, all 13 systems (prespecified)", ("A26", "development", "R_target, all systems")),
        ("development, WavLM Base+", ("A26", "development", "R_target, all systems", "wavlm", "INT - U+E")),
        ("development, HuBERT Base", ("A26", "development", "R_target, all systems", "hubert", "INT - U+E")),
        ("development, without sys012", ("A26", "development", "R_target, no sys012")),
        ("evaluation, T - U+E", ("A21", "evaluation", "R_target, all systems", "encoder mean", "T - U+E")),
        ("development, T - U+E", ("A26", "development", "R_target, all systems", "encoder mean", "T - U+E")),
        ("evaluation, INT - T", ("A21", "evaluation", "R_target, all systems", "encoder mean", "INT - T")),
        ("development, INT - T", ("A26", "development", "R_target, all systems", "encoder mean", "INT - T")),
        ("evaluation, macro system x emotion", ("A21", "evaluation", "macro-cell SRCC, all systems")),
        ("development, macro system x emotion (post hoc)", ("A27", "development", "macro-cell SRCC, all systems")),
        ("evaluation, four unseen systems (post hoc)", ("A27", "evaluation", "R_target, all unseen systems")),
        ("evaluation, sys010 alone (post hoc)", ("A27", "evaluation", "R_target, sys010 alone")),
        ("development, four unseen systems (post hoc)", ("A27", "development", "R_target, all unseen systems")),
        ("development, sys012 alone (post hoc)", ("A27", "development", "R_target, sys012 alone")),
        ("CREMA-D, inside folds (prespecified)", ("A22", "cremad", "R_target")),
        ("RAVDESS, inside folds (prespecified)", ("A22", "ravdess", "R_target")),
        ("RAVDESS, pooled across folds (secondary)", ("A22", "ravdess", "R_target pooled out-of-fold")),
        ("RAVDESS, pooled, training intercept removed (post hoc)",
         ("A23", "ravdess", "pooled, training intercept removed")),
        ("CREMA-D, after actor centring (post hoc)", ("A23", "cremad", "within actor")),
        ("RAVDESS, after actor centring (post hoc)", ("A23", "ravdess", "within actor")),
        ("VoiceMOS evaluation, T - REC-L (post hoc)", ("A25.1", "evaluation", "R_target, all systems", "encoder mean", "T - REC-L")),
        ("RAVDESS, T - REC-L inside folds (post hoc)", ("A25.1", "ravdess", "fold-wise", "encoder mean", "T - REC-L")),
        ("CREMA-D, T - REC-L inside folds (post hoc)", ("A25.1", "cremad", "fold-wise", "encoder mean", "T - REC-L")),
        ("eGeMAPSv02, VoiceMOS evaluation (post hoc)", ("A25.2", "evaluation", "R_target, all systems", "egemaps")),
        ("eGeMAPSv02, VoiceMOS development (post hoc)", ("A28.4", "development", "R_target, all systems", "egemaps")),
        ("eGeMAPSv02, VoiceMOS evaluation without sys010 (post hoc)",
         ("A25.2", "evaluation", "R_target, no sys010", "egemaps")),
        ("eGeMAPSv02, VoiceMOS development without sys012 (post hoc)",
         ("A28.4", "development", "R_target, no sys012", "egemaps")),
        ("VoiceMOS evaluation, INT - REC-L (post hoc)",
         ("A25.1", "evaluation", "R_target, all systems", "encoder mean", "INT - REC-L")),
        ("RAVDESS, INT - REC-L inside folds (post hoc)", ("A25.1", "ravdess", "fold-wise", "encoder mean", "INT - REC-L")),
        ("CREMA-D, INT - REC-L inside folds (post hoc)", ("A25.1", "cremad", "fold-wise", "encoder mean", "INT - REC-L")),
        ("VoiceMOS evaluation, REC-L R_target (post hoc)",
         ("A25", "evaluation", "R_target, all systems", "encoder mean", "REC-L")),
        ("development, REC-L R_target (post hoc)", ("A28.5", "development", "R_target, all systems", "encoder mean",
                                                    "REC-L")),
        ("development, T - REC-L (post hoc)", ("A28.5", "development", "R_target, all systems", "encoder mean",
                                               "T - REC-L")),
        ("development, INT - REC-L (post hoc)", ("A28.5", "development", "R_target, all systems", "encoder mean",
                                                 "INT - REC-L")),
        ("VoiceMOS evaluation, T - NL4-(U+E) (post hoc)",
         ("A23", "evaluation", "R_target, all systems", "encoder mean", "T - NL4-(U+E)")),
        ("RAVDESS, T - NL4-(U+E) inside folds (post hoc)", ("A23", "ravdess", "fold-wise", "encoder mean",
                                                            "T - NL4-(U+E)")),
        ("CREMA-D, T - NL4-(U+E) inside folds (post hoc)", ("A23", "cremad", "fold-wise", "encoder mean",
                                                            "T - NL4-(U+E)")),
        ("VoiceMOS evaluation, T read-out swap S (post hoc)", ("A23.1", "evaluation", "swap", "encoder mean", "S")),
        ("RAVDESS, T read-out swap S (post hoc)", ("A23.1", "ravdess", "swap", "encoder mean", "S")),
        ("CREMA-D, T read-out swap S (post hoc)", ("A23.1", "cremad", "swap", "encoder mean", "S")),
        ("eGeMAPSv02, CREMA-D inside folds (post hoc)", ("A25.2", "cremad", "fold-wise", "egemaps")),
        ("eGeMAPSv02, RAVDESS inside folds (post hoc)", ("A25.2", "ravdess", "fold-wise", "egemaps")),
        # A28 addition 7: the transcript-prior control (A27 Block 3A, replayed), the swap's parts and REC-L'
        *[(f"{part}, transcript prior, {label} (post hoc)", ("A27", part, stat, "encoder mean", "INT - U+E"))
          for part in ["evaluation", "development"]
          for label, stat in [("partial Spearman, prior held fixed", "difference in partial Spearman, prior held fixed"),
                              ("unadjusted, covered utterances", "R_target on the covered subset (unadjusted)")]],
        *[(f"{place}, T read-out swap, {q} (post hoc)", ("A28.7", place, "swap", "encoder mean", q))
          for place in ["evaluation", "development", "ravdess", "cremad"] for q in ["own", "other", "S"]],
        *[(f"{place}, {q} (post hoc)", ("A28.7", place, view, "encoder mean", q))
          for place, view in [("evaluation", "R_target, all systems"), ("development", "R_target, all systems"),
                              ("ravdess", "fold-wise"), ("cremad", "fold-wise")]
          for q in ["REC-L'", "T - REC-L'", "INT - REC-L'", "REC-L' - REC-L"]],
        # A28 addition 8: the shared nonlinear read-out against U+E (Part A replays A23 P4; Part B is new)
        ("VoiceMOS evaluation, NL4-(U+E) - U+E (post hoc)",
         ("A23", "evaluation", "R_target, all systems", "encoder mean", "NL4-(U+E) - U+E")),
        ("RAVDESS, NL4-(U+E) - U+E inside folds (post hoc)", ("A23", "ravdess", "fold-wise", "encoder mean",
                                                              "NL4-(U+E) - U+E")),
        ("CREMA-D, NL4-(U+E) - U+E inside folds (post hoc)", ("A23", "cremad", "fold-wise", "encoder mean",
                                                              "NL4-(U+E) - U+E")),
        ("development, NL4-(U+E) - U+E (post hoc)", ("A28.8", "development", "R_target, all systems", "encoder mean",
                                                     "NL4-(U+E) - U+E")),
        ("development, T - NL4-(U+E) (post hoc)", ("A28.8", "development", "R_target, all systems", "encoder mean",
                                                   "T - NL4-(U+E)")),
        # A28 addition 9: the four cells of Fig. 2 quoted in Section IV
        *[(f"Fig. 2 cell, {c} (post hoc)", ("A28.9", "evaluation", "cell", "encoder mean", c))
          for c in ["Surprise read-out on Angry", "Surprise read-out on Happy", "Sad read-out on Happy",
                    "Happy read-out on Sad"]],
        # A28 addition 6: the nested cross-validation within training quoted in Section IV (mean over 25 blocks)
        ("training, held-out systems and transcripts, INT - U+E (post hoc, within training)",
         ("A28.6", "training", "held-out systems x transcripts", "encoder mean", "INT - U+E")),
    ]
    out = []
    for name, key in quoted:
        r = pick(g, *key[:3], *(key[3:] or ()))
        out.append({"quantity": name, "contrast": r.contrast, "display": est_sd(r), "estimate": r.observed,
                    "bootstrap_sd": r.boot_sd, "bootstrap_mean": r.boot_mean, "archived_lo95": r.lo95,
                    "archived_hi95": r.hi95, "interval_excludes_zero": bool(r.lo95 > 0 or r.hi95 < 0),
                    "source": r.source})
    # addition 4, Part 3: the quoted cue (prespecified, widest within-emotion spread) at its two emotions
    cue = pd.read_csv(ADD4 / "cue_panel_sd.csv")
    cue["line"] = range(2, len(cue) + 2)
    pre = cue[cue.prespecified]
    spread = pre.groupby("cue", sort=False).rho.agg(lambda s: s.max() - s.min())
    top = pre[pre.cue == spread.idxmax()]
    hi, lo = top.loc[top.rho.idxmax()], top.loc[top.rho.idxmin()]
    for r in (hi, lo):
        out.append({"quantity": f"cue panel, {r.cue}, {r.emotion} (post hoc, training rows)",
                    "contrast": "within-emotion Spearman", "display": f"{fmt(r.rho)} ({r.boot_sd:.3f})",
                    "estimate": r.rho, "bootstrap_sd": r.boot_sd, "bootstrap_mean": r.boot_mean,
                    "archived_lo95": r.lo95, "archived_hi95": r.hi95,
                    "interval_excludes_zero": bool(r.lo95 > 0 or r.hi95 < 0),
                    "source": f"outputs/revision/a28/addition4/results/cue_panel_sd.csv:{r.line}"})
    # the paired difference of those two correlations, on the same replicates (post hoc)
    z = np.load(ADD4 / "cue_panel_boot.npz")
    d = z[f"{hi.emotion}|{hi.feature}"] - z[f"{lo.emotion}|{lo.feature}"]
    d = d[np.isfinite(d)]
    obs = hi.rho - lo.rho
    out.append({"quantity": f"cue panel, {hi.cue}, {hi.emotion} minus {lo.emotion} (post hoc, training rows)",
                "contrast": "difference of within-emotion Spearman", "display": f"{fmt(obs)} ({d.std(ddof=1):.3f})",
                "estimate": obs, "bootstrap_sd": float(d.std(ddof=1)), "bootstrap_mean": float(d.mean()),
                "archived_lo95": float(np.percentile(d, 2.5)), "archived_hi95": float(np.percentile(d, 97.5)),
                "interval_excludes_zero": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0),
                "source": f"outputs/revision/a28/addition4/results/cue_panel_boot.npz:"
                          f"{hi.emotion}|{hi.feature} - {lo.emotion}|{lo.feature}"})
    q = pd.DataFrame(out)
    q.to_csv(OUT / "letter_values_sd.csv", index=False, float_format="%.17g")
    mix = pd.read_csv(A28 / "mixture.csv")
    L = ["# Values the letter may quote (generated by `src/tds_rev_tables.py`; do not edit)\n",
         "Each value is the full-sample estimate (paired bootstrap SD), rounded once from full precision. The SD is "
         "a sampling SD, equivalent to a bootstrap standard error. It is not an across-run SD, and it is not a test. "
         "Statements such as \"did not establish a difference\" rest on the archived interval, shown here only for "
         "the record.\n",
         "| quantity | contrast | estimate (SD) | archived 95% interval | interval excludes 0 |", "|---|---|---|---|---|",
         *[f"| {r.quantity} | {r.contrast} | {r.display} | [{fmt(r.archived_lo95)}, {fmt(r.archived_hi95)}] | "
           f"{'yes' if r.interval_excludes_zero else 'no'} |" for r in q.itertuples()], "",
         "## Bootstrap mixture by dominant-system draws (A28 Part 2; describes the bootstrap, not a test)\n",
         "| partition | dominant | draws | replicates | mean | SD |", "|---|---|---|---|---|---|",
         *[f"| {r.partition} | {r.dominant} | {r.draws} | {r.replicates} | {fmt(r.mean)} | {r.sd:.3f} |"
           for r in mix.itertuples()], "",
         "## Nested cross-validation within training (A28 addition 6, post hoc)\n",
         "Mean over the blocks (two held-out systems x one held-out transcript group each), with the bootstrap SD of "
         "that mean (utterances within held-out systems, conditional on the blocks) and, beside it, the SD of the "
         "block values. Encoder means; per-encoder rows are in `outputs/revision/a28/addition6/results/summary.csv`.\n",
         "| quantity | estimate (bootstrap SD) | SD over blocks | blocks |", "|---|---|---|---|",
         *[f"| {r.quantity} | {fmt(r.observed)} ({r.boot_sd:.3f}) | {r.sd_over_blocks:.3f} | {r.blocks} |"
           for r in s6[s6.who == "encoder mean"].itertuples()], ""]
    (OUT / "LETTER_NUMBERS.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {len(list(TAB.glob('*.tex')))} tables, letter_values_sd.csv ({len(q)} values) and LETTER_NUMBERS.md")


if __name__ == "__main__":
    main()
