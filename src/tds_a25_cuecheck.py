"""A25 correction 1: the tie-exact cue panel.

Floating-point noise in the group-centred residuals breaks ties the protocol keeps; the tie-exact panel rounds both
residuals to 12 decimals before ranking.

    python -I src/tds_a25_cuecheck.py diagnose   # each cell by the scorer's path, the verifier's and tie-exact
    python -I src/tds_a25_cuecheck.py write      # outputs/final/results/a25_cue_panel_tie_exact.csv

Reads labels and eGeMAPS features only; no A25 output is changed.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script directory

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import tds_a23 as A
import tds_a25 as T
import tds_external as X
from tds_phase1 import rank_corr

ROOT = T.ROOT
OUT = ROOT / "outputs" / "final" / "a25" / "verification"
STORED = ROOT / "outputs" / "final" / "results" / "a25_cue_panel.csv"
EXACT = ROOT / "outputs" / "final" / "results" / "a25_cue_panel_tie_exact.csv"
DECIMALS = 12                              # A25 correction 1


def inputs():
    """The panel's inputs exactly as `tds_a25.run_score` builds them."""
    w = T.Where()
    names = json.loads((w.feats / "egemaps_meta.json").read_text("utf-8"))["names"]
    cj = [names.index(c) for _, c in T.CUES]
    tr, _, ytr, etr, _, _ = T.vm_train()
    out = [(T.VM, ytr, etr, tr["system"].to_numpy(),
            T.egemaps(w, "voicemos_train", tr["wav_id"])[:, cj], T.VM_CATS)]
    for corpus in X.CORPORA:
        lab, y, e, _, actor, nm = A.ext_rows(w.a23, corpus)
        out.append((corpus, y, e, actor, T.egemaps(w, corpus, lab["clip"])[:, cj], nm))
    return out


def cue_panel(corpus, y, e, group, C, names, decimals=DECIMALS):
    """`tds_a25.cue_panel` with both residuals rounded to `decimals` first; None is the stored code path."""
    rows = []
    for k, x in enumerate(names):
        r = np.flatnonzero(e == k)
        gs, inv, cnt = np.unique(group[r], return_inverse=True, return_counts=True)
        keep = cnt[inv] >= T.CUE_MIN_CLIPS
        rr, gi = r[keep], inv[keep]
        n_groups = int((cnt >= T.CUE_MIN_CLIPS).sum())
        for j, (label, col) in enumerate(T.CUES):
            if len(rr):
                xr = C[rr, j] - A.group_mean(C[rr, j], gi)
                yr = y[rr] - A.group_mean(y[rr], gi)
                if decimals is not None:
                    xr, yr = np.round(xr, decimals), np.round(yr, decimals)
            ok = len(rr) and n_groups >= T.CUE_MIN_GROUPS and np.ptp(xr) > 0 and np.ptp(yr) > 0
            rho = float(rank_corr(yr, xr[:, None])[0]) if ok else np.nan
            rows.append({"corpus": corpus, "emotion": x, "cue": label, "feature": col,
                         "rho": rho, "clips": int(len(rr)), "groups": n_groups,
                         "clips_left_out": int((~keep).sum()),
                         "groups_left_out": int((cnt < T.CUE_MIN_CLIPS).sum())})
    return rows


def three_ways(x, y, g):
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= T.CUE_MIN_CLIPS
    xs, ys, gi = x[keep], y[keep], inv[keep]
    if (cnt >= T.CUE_MIN_CLIPS).sum() < T.CUE_MIN_GROUPS:
        return np.nan, np.nan, np.nan
    xr, yr = xs - A.group_mean(xs, gi), ys - A.group_mean(ys, gi)
    if np.ptp(xr) == 0 or np.ptp(yr) == 0:
        return np.nan, np.nan, np.nan
    d = pd.DataFrame({"x": xs, "y": ys, "g": gi})
    xv = (d["x"] - d.groupby("g")["x"].transform("mean")).to_numpy()
    yv = (d["y"] - d.groupby("g")["y"].transform("mean")).to_numpy()
    scorer = float(rank_corr(yr, xr[:, None])[0])
    verifier = float(spearmanr(xv, yv).statistic)
    exact = float(spearmanr(np.round(xr, DECIMALS), np.round(yr, DECIMALS)).statistic)
    exact_v = float(spearmanr(np.round(xv, DECIMALS), np.round(yv, DECIMALS)).statistic)
    if abs(exact - exact_v) > 1e-12:
        raise SystemExit("the tie-exact statistic depends on the implementation -- stop")
    return scorer, verifier, exact


def run_diagnose():
    cue = pd.read_csv(STORED)
    rows = []
    for corpus, y, e, grp, C, names in inputs():
        for k, x in enumerate(names):
            m = e == k
            for j, (label, col) in enumerate(T.CUES):
                s, v, ex = three_ways(C[m, j], y[m], grp[m])
                stored = cue[(cue.corpus == corpus) & (cue.emotion == x)
                             & (cue.feature == col)].rho.iloc[0]
                rows.append({"corpus": corpus, "emotion": x, "cue": label, "feature": col,
                             "stored": stored, "scorer_path": s, "verifier_path": v,
                             "tie_exact": ex, "stored_minus_tie_exact": stored - ex,
                             "sign_differs": bool(np.sign(stored) != np.sign(ex)),
                             "differs_at_4_decimals": bool(round(stored, 4) != round(ex, 4))})
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "cue_panel_diagnosis.csv", index=False)
    summ = out.groupby("corpus").agg(
        cells=("stored", "size"),
        stored_equals_scorer_path=("scorer_path", lambda s: float(
            np.abs(out.loc[s.index, "stored"] - s).max())),
        max_abs_stored_minus_tie_exact=("stored_minus_tie_exact", lambda s: float(s.abs().max())),
        cells_differing_at_4_decimals=("differs_at_4_decimals", "sum"),
        sign_changes=("sign_differs", "sum")).reset_index()
    summ.to_csv(OUT / "cue_panel_diagnosis_summary.csv", index=False)
    print(summ.to_string(index=False))
    print(f"wrote {OUT / 'cue_panel_diagnosis.csv'}")


def run_write():
    stored = pd.read_csv(STORED)
    plain, exact, reference = [], [], []
    for args in inputs():
        plain += cue_panel(*args, decimals=None)
        exact += cue_panel(*args)
        reference += T.cue_panel(*args)
    plain, exact, reference = pd.DataFrame(plain), pd.DataFrame(exact), pd.DataFrame(reference)
    keys = [c for c in stored.columns if c != "rho"]
    same = lambda a, b: (a.rho.isna() == b.rho.isna()).all() and float(
        np.nanmax(np.abs(a.rho - b.rho))) == 0.0
    checks = {
        "with the rounding off, this is tds_a25.cue_panel bit for bit": same(plain, reference),
        "and it gives back the stored a25_cue_panel.csv": (
            plain[keys].equals(stored[keys])
            and float(np.nanmax(np.abs(plain.rho - stored.rho))) < 1e-15),
        "the tie-exact panel keeps the stored layout, rows and counts":
            exact[keys].equals(stored[keys]),
        "it is NA exactly where the stored panel is": (exact.rho.isna()
                                                       == stored.rho.isna()).all()}
    diag = pd.read_csv(OUT / "cue_panel_diagnosis.csv")
    checks["it equals the diagnosis's tie-exact column (scipy) within 1e-12"] = float(
        np.nanmax(np.abs(exact.rho.to_numpy() - diag.tie_exact.to_numpy()))) < 1e-12
    for k, v in checks.items():
        print(f"  [{'ok' if v else 'FAIL'}] {k}")
    if not all(checks.values()):
        raise SystemExit("the tie-exact panel is not what A25 correction 1 defines -- stop")
    exact.to_csv(EXACT, index=False)
    d = exact.rho - stored.rho
    meta = {"written_by": "src/tds_a25_cuecheck.py write", "decimals": DECIMALS,
            "file": EXACT.relative_to(ROOT).as_posix(), "sha256": T.sha(EXACT),
            "cells": int(len(exact)), "na_cells": int(exact.rho.isna().sum()),
            "max_abs_minus_stored": {c: float(d[exact.corpus == c].abs().max())
                                     for c in exact.corpus.unique()},
            "cells_differing_at_4_decimals": {
                c: int((exact.rho[exact.corpus == c].round(4)
                        != stored.rho[exact.corpus == c].round(4)).sum())
                for c in exact.corpus.unique()},
            "checks": {k: bool(v) for k, v in checks.items()}}
    (OUT / "cue_panel_tie_exact_meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
    print(f"wrote {EXACT}  sha256 {meta['sha256']}")
    print(json.dumps({k: meta[k] for k in ["max_abs_minus_stored",
                                           "cells_differing_at_4_decimals"]}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("diagnose")
    sub.add_parser("write")
    args = ap.parse_args()
    run_diagnose() if args.cmd == "diagnose" else run_write()


if __name__ == "__main__":
    main()
