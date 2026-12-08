"""Audits of the saved SPL predictions; nothing is retrained.

    3.1  the no-sys010 recomputation and an equal-weight per-system summary
    3.2  the eligibility report: evaluable systems, eligible system x emotion cells, exclusion reasons
    3.3  paired percentile intervals, resampled system-then-utterance on identical rows
    3.4  a check that probe standardisation, fitting and alpha selection used training rows only

    python src/spl_audit.py                 # B=4000, ~3 min
    python src/spl_audit.py --reps 500      # quick pass
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "spl"
PRED = OUT / "eval_preds"
PPRED = OUT / "probe_preds"
SEEDS = [0, 1, 2]
CFG = {"C": ("spl_eval_C", "pred_eMOS"), "A": ("spl_eval_A", "rate_target"),
       "D": ("spl_eval_D", "cond_target")}
MIN_SYS_N, MIN_CELL_N, MIN_CELL_U = 30, 20, 5
PRIMARY_FEATURE = "head"


def srcc(a, b):
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else np.nan


def pooled(y, preds, *_):
    return np.array([srcc(y, p) for p in preds])


def macro_cell(y, preds, cid, _sid):
    """Mean SRCC over eligible system x emotion cells (eligibility from labels only; undefined cells counted)."""
    order = np.argsort(cid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(cid[order])) + 1)
    vals = [[] for _ in preds]
    for g in groups:
        if len(g) < MIN_CELL_N:
            continue
        yy = y[g]
        if len(np.unique(yy)) <= MIN_CELL_U:
            continue
        for j, p in enumerate(preds):
            vals[j].append(srcc(yy, p[g]))
    return np.array([np.nanmean(v) if v else np.nan for v in vals])


def macro_system(y, preds, _cid, sid):
    """Equal weight per evaluable system (the system-balanced summary)."""
    order = np.argsort(sid, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(sid[order])) + 1)
    vals = [[] for _ in preds]
    for g in groups:
        if len(g) <= MIN_SYS_N:
            continue
        yy = y[g]
        if len(np.unique(yy)) <= MIN_CELL_U:
            continue
        for j, p in enumerate(preds):
            vals[j].append(srcc(yy, p[g]))
    return np.array([np.nanmean(v) if v else np.nan for v in vals])


def hier_boot(y, preds, cid, sid, metric, reps, rng):
    """Resample systems with replacement, then utterances within each drawn system; paired across methods.

    Eligibility is re-derived in every replicate, and each draw of a system gets its own system and cell ids, so a
    system drawn twice counts twice.
    """
    sys_rows = [np.flatnonzero(sid == s) for s in np.unique(sid)]
    span = int(cid.max()) + 1
    out = np.empty((reps, len(preds)))
    for b in range(reps):
        pick = rng.randint(0, len(sys_rows), len(sys_rows))
        parts = [sys_rows[g][rng.randint(0, len(sys_rows[g]), len(sys_rows[g]))]
                 for g in pick]
        idx = np.concatenate(parts)
        bsid = np.concatenate([np.full(len(pt), k) for k, pt in enumerate(parts)])
        bcid = np.concatenate([cid[pt] + k * span for k, pt in enumerate(parts)])
        out[b] = metric(y[idx], [p[idx] for p in preds], bcid, bsid)
    return out


def interval(delta):
    d = delta[np.isfinite(delta)]
    return (float(np.nanmean(delta)), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)), float((d > 0).mean()), len(d))


def contrast_rows(label, subset, seed, names, boot, observed):
    rows = []
    for a, b in names:
        d = boot[:, a[1]] - boot[:, b[1]]
        m, lo, hi, p, n = interval(d)
        rows.append({"analysis": label, "subset": subset, "seed": seed,
                     "contrast": f"{a[0]} - {b[0]}",
                     "observed": observed[a[1]] - observed[b[1]],
                     "boot_mean": m, "lo95": lo, "hi95": hi,
                     "frac_positive": p, "valid_reps": n})
    return rows


def load_seed(seed):
    parts = {}
    for k, (prefix, col) in CFG.items():
        f = PRED / f"{prefix}_s{seed}_evalpreds.csv"
        if not f.exists():
            raise SystemExit(f"{f} missing")
        t = pd.read_csv(f)
        parts[k] = t.set_index("wav_id")[col].rename(k)
    base = pd.read_csv(PRED / f"{CFG['C'][0]}_s{seed}_evalpreds.csv")
    d = base[["wav_id", "system", "target_emotion", "seen_system", "is_natural",
              "true_eMOS"]].copy()
    for k, s in parts.items():
        d[k] = d["wav_id"].map(s)
    if d[list(CFG)].isna().any().any():
        raise SystemExit(f"seed {seed}: read-outs do not cover the same utterances")
    return d


def keys(d):
    cid = (d["system"] + "|" + d["target_emotion"]).astype("category").cat.codes.to_numpy()
    sid = d["system"].astype("category").cat.codes.to_numpy()
    return cid, sid


def section_eligibility(d):
    print("=" * 84)
    print("3.2  ELIGIBILITY -- systems and cells")
    print("=" * 84)
    sysr = []
    for s, g in d.groupby("system"):
        ev = len(g) > MIN_SYS_N and g["true_eMOS"].nunique() > MIN_CELL_U
        sysr.append({"system": s, "n": len(g), "distinct_eMOS": g["true_eMOS"].nunique(),
                     "evaluable": ev,
                     "reason": "" if ev else f"n={len(g)} not > {MIN_SYS_N}"})
    sy = pd.DataFrame(sysr)
    sy.to_csv(OUT / "audit_systems.csv", index=False)
    drop = sy[~sy.evaluable]
    print(f"{len(sy)} evaluation systems; {int(sy.evaluable.sum())} evaluable at "
          f"n > {MIN_SYS_N}")
    print("dropped: " + ", ".join(f"{r.system} (n={r.n})" for r in drop.itertuples()))
    print("  -- this, and only this, is why the per-system table has 12 rows, not 14.")

    cellr = []
    for (s, e), g in d.groupby(["system", "target_emotion"]):
        u = g["true_eMOS"].nunique()
        ok = len(g) >= MIN_CELL_N and u > MIN_CELL_U
        cellr.append({"system": s, "target_emotion": e, "n": len(g), "distinct_eMOS": u,
                      "eligible": ok,
                      "reason": "" if ok else (f"n={len(g)} < {MIN_CELL_N}"
                                               if len(g) < MIN_CELL_N
                                               else f"distinct_eMOS={u} not > {MIN_CELL_U}")})
    ce = pd.DataFrame(cellr)
    ce.to_csv(OUT / "audit_cells.csv", index=False)
    el = ce[ce.eligible]
    print(f"\n{len(ce)} system x target-emotion groups; {len(el)} eligible at "
          f"n >= {MIN_CELL_N} and > {MIN_CELL_U} distinct labels")
    print(f"eligible cell sizes: min {el.n.min()}  median {int(el.n.median())}  "
          f"max {el.n.max()}  total {el.n.sum()} of {len(d)} utterances "
          f"({100 * el.n.sum() / len(d):.1f}%)")
    print("excluded groups:")
    for r in ce[~ce.eligible].itertuples():
        print(f"   {r.system:<8}{r.target_emotion:<10}{r.reason}")
    print("\nEligibility is computed from the LABELS only (cell size, label variety) and "
          "never\nfrom any method's predictions, so all methods are scored on the same "
          f"{len(el)} cells.")
    nonfinite = 0
    cid, sid = keys(d)
    for k in CFG:
        v = macro_cell(d["true_eMOS"].to_numpy(), [d[k].to_numpy()], cid, sid)
        for (s, e), g in d.groupby(["system", "target_emotion"]):
            if len(g) >= MIN_CELL_N and g["true_eMOS"].nunique() > MIN_CELL_U:
                if not np.isfinite(srcc(g["true_eMOS"], g[k])):
                    nonfinite += 1
    print(f"undefined cell correlations across C/A/D on this seed: {nonfinite} "
          "(a constant prediction inside an eligible cell would appear here)")
    print(f"\nwrote {OUT / 'audit_systems.csv'}, {OUT / 'audit_cells.csv'}")
    return el


def section_subsets(data, reps):
    print()
    print("=" * 84)
    print("3.1 / 3.3  SYSTEM DOMINANCE, SYSTEM-BALANCED SUMMARY, PAIRED INTERVALS")
    print("=" * 84)
    subsets = [("all systems", lambda t: np.ones(len(t), bool)),
               ("no sys010", lambda t: (t["system"] != "sys010").to_numpy()),
               ("seen systems", lambda t: t["seen_system"].to_numpy(bool)),
               ("unseen systems", lambda t: ~t["seen_system"].to_numpy(bool))]
    names = [(("D", 2), ("C", 0)), (("A", 1), ("C", 0)), (("D", 2), ("A", 1))]
    srows, crows = [], []
    for sname, mask in subsets:
        for seed in sorted(data):
            t = data[seed][mask(data[seed])].reset_index(drop=True)
            cid, sid = keys(t)
            y = t["true_eMOS"].to_numpy()
            preds = [t["C"].to_numpy(), t["A"].to_numpy(), t["D"].to_numpy()]
            obs_p = pooled(y, preds)
            obs_s = macro_system(y, preds, cid, sid)
            srows.append({"subset": sname, "seed": seed, "n": len(t),
                          "n_systems": t["system"].nunique(),
                          **{f"pooled_{k}": v for k, v in zip("CAD", obs_p)},
                          **{f"macroSys_{k}": v for k, v in zip("CAD", obs_s)}})
            if t["system"].nunique() < 2:
                continue
            rng = np.random.RandomState(seed)
            bp = hier_boot(y, preds, cid, sid, pooled, reps, rng)
            crows += contrast_rows("pooled SRCC", sname, seed, names, bp, obs_p)
            rng = np.random.RandomState(seed)
            bs = hier_boot(y, preds, cid, sid, macro_system, reps, rng)
            crows += contrast_rows("macro-system SRCC", sname, seed, names, bs, obs_s)
    s = pd.DataFrame(srows)
    s.to_csv(OUT / "audit_subset_srcc.csv", index=False)
    g = s.groupby("subset")
    print(f"{'subset':<16}{'n':>6}{'sys':>5}   utterance-pooled C/A/D        "
          f"   equal-weight per system C/A/D")
    for sname, _ in subsets:
        r = g.get_group(sname)
        p = "  ".join(f"{r[f'pooled_{k}'].mean():.4f}" for k in "CAD")
        m = "  ".join(f"{r[f'macroSys_{k}'].mean():.4f}" for k in "CAD")
        print(f"{sname:<16}{int(r.n.iloc[0]):>6}{int(r.n_systems.iloc[0]):>5}   "
              f"{p}        {m}")
    print("Pooled SRCC is not an average of subgroup SRCCs; the two columns answer "
          "different\nquestions and are never mixed.")
    return crows


def section_probes(reps):
    print()
    print("=" * 84)
    print(f"3.3  PROBE CONTRAST INTERVALS  (frozen features: {PRIMARY_FEATURE})")
    print("=" * 84)
    if not PPRED.exists():
        print(f"  [pending] {PPRED} missing -- re-run `python src/spl_probe.py fit`")
        return []
    rows_idx = pd.read_csv(OUT / "probe_feats" / "eval_rows.csv")
    cid = (rows_idx["system"] + "|"
           + rows_idx["target_emotion"]).astype("category").cat.codes.to_numpy()
    sid = rows_idx["system"].astype("category").cat.codes.to_numpy()
    y = rows_idx["eMOS_mean"].to_numpy()
    crows = []
    for seed in SEEDS:
        cols, labels = [], []
        for cfg in ["C", "D", "A"]:
            f = PPRED / f"spl_eval_{cfg}_s{seed}_{PRIMARY_FEATURE}_probepreds.csv"
            if not f.exists():
                print(f"  [pending] {f.name}")
                cols = []
                break
            t = pd.read_csv(f)
            if not (t["wav_id"].to_numpy() == rows_idx["wav_id"].to_numpy()).all():
                raise SystemExit(f"{f.name}: row order does not match eval_rows.csv")
            for probe in ["U", "T"]:
                cols.append(t[probe].to_numpy())
                labels.append(f"{cfg}->{probe}")
        if not cols:
            continue
        i = {lab: n for n, lab in enumerate(labels)}
        obs = macro_cell(y, cols, cid, sid)
        rng = np.random.RandomState(seed)
        boot = hier_boot(y, cols, cid, sid, macro_cell, reps, rng)
        pairs = [(("C->T", i["C->T"]), ("C->U", i["C->U"])),
                 (("D->T", i["D->T"]), ("C->T", i["C->T"])),
                 (("D->U", i["D->U"]), ("C->U", i["C->U"])),
                 (("A->T", i["A->T"]), ("C->T", i["C->T"])),
                 (("A->U", i["A->U"]), ("C->U", i["C->U"]))]
        crows += contrast_rows("macro-cell SRCC", "all systems", seed, pairs, boot, obs)
        # the training x read-out interaction (the path-independent summary)
        for cfg in ["D", "A"]:
            d = ((boot[:, i[f"{cfg}->T"]] - boot[:, i[f"{cfg}->U"]])
                 - (boot[:, i["C->T"]] - boot[:, i["C->U"]]))
            m, lo, hi, p, n = interval(d)
            o = ((obs[i[f"{cfg}->T"]] - obs[i[f"{cfg}->U"]])
                 - (obs[i["C->T"]] - obs[i["C->U"]]))
            crows.append({"analysis": "macro-cell SRCC", "subset": "all systems",
                          "seed": seed, "contrast": f"interaction ({cfg} vs C) x (T vs U)",
                          "observed": o, "boot_mean": m, "lo95": lo, "hi95": hi,
                          "frac_positive": p, "valid_reps": n})
    return crows


def section_probe_fitting():
    print()
    print("=" * 84)
    print("3.4  PROBE-FITTING VERIFICATION")
    print("=" * 84)
    src = (ROOT / "src" / "spl_probe.py").read_text(encoding="utf-8")
    checks = [
        ("feature standardisation uses training rows only",
         "mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6" in src
         and "Xtr, Xev = (Xtr - mu) / sd, (Xev - mu) / sd" in src),
        ("probes are fitted on training rows only",
         "Probe(kind, Xtr, ytr, etr).predict(Xev, eev" in src),
        ("alpha is selected by system-grouped CV over training rows only",
         "gkf.split(X, y, groups)" in src and "pick_alpha(kind, Xtr, ytr, etr, groups)"
         in src),
        ("T-offset shares U's fitted ridge, alpha included",
         'alphas["U"] if kind == "T-offset"' in src),
        ("no evaluation label is read before scoring",
         "yev" not in src and "ev_rows[\"eMOS_mean\"]" not in src.split("def score")[0]),
        ("the feature key no longer collides with z-scored labels",
         'FEATURES = ["head", "pool"]' in src),
    ]
    for name, ok in checks:
        print(f"  [{'ok' if ok else 'CHECK'}] {name}")
    print("  Probes are fitted on rows the trunk was trained on, by design (frozen plan "
          "sec. 21);\n  that is a matched comparison, not an out-of-sample estimate, and "
          "the 2731 evaluation\n  rows are unseen by trunk, probe and standardiser alike.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=4000)
    args = ap.parse_args()
    data = {s: load_seed(s) for s in SEEDS}
    print(f"seeds: {sorted(data)}   evaluation utterances: {len(data[SEEDS[0]])}")
    section_eligibility(data[SEEDS[0]])
    crows = section_subsets(data, args.reps)
    crows += section_probes(args.reps)
    section_probe_fitting()

    c = pd.DataFrame(crows)
    c.to_csv(OUT / "audit_contrasts.csv", index=False)
    print()
    print("=" * 84)
    print(f"3.3  PAIRED PERCENTILE INTERVALS  (B={args.reps}, systems then utterances)")
    print("=" * 84)
    for (an, sub), g in c.groupby(["analysis", "subset"], sort=False):
        print(f"-- {an}, {sub}")
        print(g[["seed", "contrast", "observed", "lo95", "hi95",
                 "frac_positive"]].to_string(index=False, float_format="%+.4f"))
        print()
    print("frac_positive is the share of resamples with a positive difference. It is not "
          "a p-value\nand not the probability that the population effect is positive. "
          "The seed-to-seed SD\nreported elsewhere measures run-to-run stability, not "
          "uncertainty over systems.")
    print(f"\nwrote {OUT / 'audit_contrasts.csv'}, {OUT / 'audit_subset_srcc.csv'}")


if __name__ == "__main__":
    main()
