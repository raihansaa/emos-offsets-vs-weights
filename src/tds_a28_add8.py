"""A28 addition 8 (post hoc): the shared nonlinear read-out against U+E, also on the development partition, and a
permutation test for the cue-pair differences.

Protocol: outputs/revision/a28/A28_addition8.md. Part A replays A23 P4's NL4-(U+E) - (U+E) on its archived draws and
adds SDs. Part B refits P4's selected network, requires its evaluation predictions back and scores it on the
development partition with A26's draws. Part C tests the 80 cue-by-emotion-pair differences of addition 4's cue panel
against a within-system permutation null.

    python -X utf8 -I src/tds_a28_add8.py freeze    # append the frozen addition 8 to the log
    python -X utf8 -I src/tds_a28_add8.py predict   # Part B's refit (GPU); no held-out label
    python -X utf8 -I src/tds_a28_add8.py dryrun    # synthetic labels
    python -X utf8 -I src/tds_a28_add8.py hash      # SHA-256 of every input, code file and dry-run output
    python -X utf8 -I src/tds_a28_add8.py score     # once: real labels, gates, results

`score` refuses to run twice, if a hashed file has changed, or while the audit form says NOT STARTED (unless
`--before-audit`).
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

import tds_a23 as A  # noqa: E402
import tds_a25 as T  # noqa: E402
import tds_a26 as a26  # noqa: E402
import tds_a28 as A28  # noqa: E402
import tds_external as X  # noqa: E402
import tds_phase1 as p1  # noqa: E402
import tds_phase2 as p2  # noqa: E402
from spl_audit import interval  # noqa: E402

ADDITION8 = A28.OUT / "A28_addition8.md"
OUT = A28.OUT / "addition8"
PREDS, DRY, RESULTS = OUT / "preds", OUT / "dryrun", OUT / "results"
HASHES_MD, HASHES_JSON, LOCK = OUT / "HASHES_A28_ADD8.md", OUT / "hashes_a28_add8.json", OUT / "score.lock"
STREAM = A28.RESULTS / "bootstrap_contrasts.npz"
STREAM5 = A28.OUT / "addition5" / "results" / "bootstrap_contrasts.npz"
ADD4 = A28.OUT / "addition4" / "results"
CUE_PAIRS = ROOT / "outputs" / "revision" / "checks" / "cue_pairs.csv"
R2 = A28.FIN / "results" / "r2_nonlinear.csv"
A23P = A28.FIN / "preds"
PREDICT_MD = PREDS / "PREDICT_A28_ADD8.md"

# Frozen by A28 addition 8.
DRYRUN_SEEDS = {"evaluation": 47, "development": 48, "ravdess": 49, "cremad": 50, "training": 51}
REPS, SEED, GATE_TOL = A28.REPS, A28.SEED, A28.GATE_TOL
NL_TOL, N_PERM, DECIMALS, ALPHA = 1e-5, 20000, 12, 0.05
NL = "NL4-(U+E)"

check, note, lines, fails, rel, sha256 = A28.check, A28.note, A28.lines, A28.fails, A28.rel, A28.sha256
ENCODERS = A28.ENCODERS


def require_frozen():
    text = ADDITION8.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION8)} is not frozen")
    if text.splitlines()[0].encode("utf-8") not in A28.LOG.read_bytes():
        sys.exit(f"refused: {rel(ADDITION8)} is not in the amendment log; run `freeze` first")


def synthetic_labels(name, n):
    rng = np.random.RandomState(DRYRUN_SEEDS[name])
    if name in ("evaluation", "development", "training"):
        return rng.choice(p1.load_rows()[0]["eMOS_mean"].to_numpy(np.float64), n)
    return rng.binomial(10, 0.6, n) / 10.0


def memo(fn):
    """Labels by identifier, read once per set however many parts ask for them."""
    store = {}

    def get(name, rows):
        key = "wav_id" if "wav_id" in rows.columns else "clip"
        ids = rows[key].astype(str).to_numpy()
        if name not in store:
            store[name] = pd.Series(fn(name, rows), index=ids)
        s = store[name]
        if len(s) != len(ids) or not pd.Index(ids).sort_values().equals(s.index.sort_values()):
            sys.exit(f"{name}: the rows differ from those first labeled")
        return s.loc[ids].to_numpy(np.float64)
    return get


def summary(d):
    d = np.asarray(d, np.float64)
    f = d[np.isfinite(d)]
    if len(f) < 2:
        return {"boot_mean": np.nan, "boot_sd": np.nan, "lo95": np.nan, "hi95": np.nan, "frac_positive": np.nan,
                "valid_reps": int(len(f))}
    mean, lo, hi, frac, n = interval(d)
    return {"boot_mean": mean, "boot_sd": float(np.std(f, ddof=1)), "lo95": lo, "hi95": hi, "frac_positive": frac,
            "valid_reps": int(n)}


def against(path, key, d, mode, what):
    """A saved replicate array must come back (score), or must not (dry run, a negative control)."""
    z = np.load(path)
    if key not in z.files:
        sys.exit(f"{rel(path)}: replicate array {key} is missing")
    ref = z[key]
    same_nan = bool((np.isnan(ref) == np.isnan(d)).all())
    fin = np.isfinite(ref) & np.isfinite(d)
    worst = float(np.max(np.abs(ref[fin] - d[fin]))) if fin.any() else np.inf
    if mode == "score":
        check(f"{what}: `{key}` of {rel(path)} comes back", same_nan and worst <= GATE_TOL,
              f"max |difference| {worst:.1e}")
    else:
        check(f"negative control, {what}: the synthetic array is not `{key}`", worst > 1e-6,
              f"max |difference| {worst:.2e}")


def read_cols(path, ids, key, cols):
    t = pd.read_csv(path)
    A28.same_ids(t[key], ids, rel(path))
    return [t[c].to_numpy(np.float64) for c in cols]


def dev_layer(enc):
    """A26's development dump at the layer A21 selected."""
    cfg = json.loads((A.P2DIR / "pipeline.json").read_text("utf-8"))[enc]
    return np.array(np.load(a26.FEATS / f"{enc}_dev.npy", mmap_mode="r")[:, p2.LAYERS.index(cfg["layer"])])


# Part A: NL4-(U+E) - (U+E), replayed


def partA(labels_for, reps, mode):
    rec = []
    rows, emo, cid, sid = A28.vm_rows("evaluation")
    y = labels_for("evaluation", rows)
    P, ix = A28.cols_a25("voicemos", rows)
    cols = [P]
    for i, enc in enumerate(ENCODERS):
        cols.append(read_cols(A23P / f"nl4_voicemos_{enc}.csv", rows["wav_id"], "wav_id", ["NL-(U+E)"])[0][:, None])
        ix[(enc, NL)] = P.shape[1] + i
    Pall = np.column_stack(cols)
    obs, _, _ = p1.metrics(y, Pall, cid, emo)
    bt, und = p1.boot(y, Pall, cid, sid, emo, reps, np.random.RandomState(SEED))
    O, B = obs["R_target"], bt["R_target"]
    do = [O[ix[(enc, NL)]] - O[ix[(enc, "U+E")]] for enc in ENCODERS]
    db = [B[:, ix[(enc, NL)]] - B[:, ix[(enc, "U+E")]] for enc in ENCODERS]
    for who, o, d in list(zip(ENCODERS, do, db)) + [("encoder mean", float(np.mean(do)), np.mean(db, 0))]:
        rec.append(A28.record("A23", "evaluation", "R_target, all systems", who, f"{NL} - U+E", o, d, R2,
                              corpus="voicemos", who=who, contrast=f"{NL} - U+E"))
    against(STREAM5, f"A23|evaluation|R_target, all systems|encoder mean|T - {NL}",
            np.mean([B[:, ix[(enc, "T")]] - B[:, ix[(enc, NL)]] for enc in ENCODERS], 0), mode, "Part A, evaluation")
    note(f"Part A, evaluation: {und} undefined correlations")
    for corpus in A28.CORPORA:
        lab, e, fold, actor, names = A28.acted_rows(corpus)
        y = labels_for(corpus, lab)
        P16, ix = A28.cols_a25(corpus, lab)
        cols = [P16]
        for i, enc in enumerate(ENCODERS):
            cols.append(read_cols(A23P / f"nl4_{corpus}_{enc}.csv", lab["clip"], "clip", ["NL-(U+E)"])[0][:, None])
            ix[(enc, NL)] = P16.shape[1] + i
        Pall = np.column_stack(cols)
        g = {"emotion": (e, len(names), X.FOLD_MIN_N)}
        R0, E0 = X.by_fold(y, Pall, g, fold)["emotion"]
        RB, EB = X.fold_boot(y, Pall, g, actor, fold, reps, np.random.RandomState(SEED))["emotion"]
        do = [float(X.fold_paired(R0, E0, ix[(enc, NL)], ix[(enc, "U+E")], None)) for enc in ENCODERS]
        db = [X.fold_paired(RB, EB, ix[(enc, NL)], ix[(enc, "U+E")], None) for enc in ENCODERS]
        for who, o, d in list(zip(ENCODERS, do, db)) + [("encoder mean", float(np.mean(do)), np.mean(db, 0))]:
            rec.append(A28.record("A23", corpus, "fold-wise", who, f"{NL} - U+E", o, d, R2, corpus=corpus, who=who,
                                  contrast=f"{NL} - U+E"))
        against(STREAM5, f"A23|{corpus}|fold-wise|encoder mean|T - {NL}",
                np.mean([X.fold_paired(RB, EB, ix[(enc, "T")], ix[(enc, NL)], None) for enc in ENCODERS], 0), mode,
                f"Part A, {corpus}")
        print(f"  Part A: {corpus} done", flush=True)
    gt = A28.gate(rec)
    if mode == "score":
        for r in gt.itertuples():
            check(f"Part A: {r.place}, {r.who}, {r.contrast} returns its archived row {r.source}", bool(r.gate_pass),
                  f"max |difference| {r.gate_max_abs_diff:.1e}, {r.valid_reps} valid")
    else:
        prim = gt[gt.who == "encoder mean"]
        check("negative control, Part A: no synthetic encoder-mean estimate returns its archived row",
              bool((prim.gate_max_abs_diff > 1e-6).all()), f"smallest max |difference| {prim.gate_max_abs_diff.min():.2e}")
    return gt, {f"{r['analysis']}|{r['place']}|{r['view']}|{r['who']}|{r['contrast']}": r["boot"] for r in rec}


# Part B: NL4-(U+E) on the development partition


def run_predict():
    require_frozen()
    PREDS.mkdir(parents=True, exist_ok=True)
    if any(PREDS.glob("*.csv")):
        sys.exit("refused: predictions exist; `predict` runs once")
    import torch
    if not torch.cuda.is_available():
        sys.exit("refused: Part B refits on the GPU, as P4 ran, and no GPU is visible")
    tr, ev, ytr, etr, _ = p2.train_frame()
    rows = a26.dev_rows()
    eev, edev = p1.emo_codes(ev), p1.emo_codes(rows)
    for enc in ENCODERS:
        sel = pd.read_csv(A23P / f"nl4_voicemos_{enc}_selection.csv")
        ch = sel[(sel.model == "NL-(U+E)") & (sel.inner_split.astype(str) == "chosen")]
        if len(ch) != 1:
            sys.exit(f"{enc}: P4's chosen NL-(U+E) row is missing")
        wd, steps = float(ch.weight_decay.iloc[0]), int(ch.steps.iloc[0])
        Ftr, Fev, prescale = A.vm_features(enc)
        pipe = p2.Pipeline(Ftr, prescale)
        Xtr, Xout = pipe(Ftr), np.vstack([pipe(Fev), pipe(dev_layer(enc))])
        q_tr, q_out = p1.onehot(etr), p1.onehot(np.concatenate([eev, edev]))
        out = np.asarray(p2.nl_predict("NL-(U+E)", Xtr, np.asarray(ytr, np.float64), q_tr, wd, Xout, q_out, [steps],
                                       "cuda")[steps], np.float64)
        pev, pdv = out[:len(ev)], out[len(ev):]
        ref = pd.read_csv(A23P / f"nl4_voicemos_{enc}.csv")
        A28.same_ids(ref["wav_id"], ev["wav_id"], f"P4 {enc}")
        worst = float(np.max(np.abs(pev - ref["NL-(U+E)"].to_numpy(np.float64))))
        check(f"Part B, {enc}: the refit (weight decay {wd:g}, {steps} steps, seed 0, cuda) reproduces P4's evaluation "
              f"predictions within {NL_TOL:g}", worst <= NL_TOL, f"max |difference| {worst:.1e}")
        if fails:
            sys.exit("stopped before any development prediction was written")
        if not np.isfinite(pdv).all():
            sys.exit(f"{enc}: a development prediction is not finite")
        pd.DataFrame({"wav_id": rows["wav_id"], "NL-(U+E)": pdv}).to_csv(PREDS / f"nl4_voicemos_{enc}_dev.csv",
                                                                        index=False, float_format="%.9g")
        note(f"Part B, {enc}: {len(rows)} development predictions written")
    L = ["# A28 addition 8: NL4-(U+E) refit and development predictions\n",
         "Generated by `src/tds_a28_add8.py predict`. No evaluation, development or acted-corpus label was read.\n",
         *lines, "", "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED") + "**"]
    PREDICT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def partB(labels_for, reps, mode):
    rows, emo, cid, sid = A28.vm_rows("development")
    y = labels_for("development", rows)
    Pssl, lab_ssl = A28.cols_a26(rows)
    ix = {tuple(k.split("->")): i for i, k in enumerate(lab_ssl)}
    nl = [read_cols(PREDS / f"nl4_voicemos_{enc}_dev.csv", rows["wav_id"], "wav_id", ["NL-(U+E)"])[0]
          for enc in ENCODERS]
    for i, enc in enumerate(ENCODERS):
        ix[(enc, NL)] = Pssl.shape[1] + i
    Pall = np.column_stack([Pssl] + nl)
    obs, _, _ = p1.metrics(y, Pall, cid, emo)
    bt, und = p1.boot(y, Pall, cid, sid, emo, reps, np.random.RandomState(SEED))
    O, B = obs["R_target"], bt["R_target"]
    against(STREAM, "A26|development|R_target, all systems|encoder mean|INT - U+E",
            np.mean([B[:, ix[(enc, "INT")]] - B[:, ix[(enc, "U+E")]] for enc in ENCODERS], 0), mode,
            "Part B, A26's draws")
    note(f"Part B, development: {und} undefined correlations")
    out, arrays, view = [], {}, "R_target, all systems"
    for q, pair in [(NL, None), (f"{NL} - U+E", (NL, "U+E")), (f"T - {NL}", ("T", NL))]:
        if pair is None:
            do = [float(O[ix[(enc, NL)]]) for enc in ENCODERS]
            db = [B[:, ix[(enc, NL)]] for enc in ENCODERS]
        else:
            do = [float(O[ix[(enc, pair[0])]] - O[ix[(enc, pair[1])]]) for enc in ENCODERS]
            db = [B[:, ix[(enc, pair[0])]] - B[:, ix[(enc, pair[1])]] for enc in ENCODERS]
        for who, o, d in list(zip(ENCODERS, do, db)) + [("encoder mean", float(np.mean(do)), np.mean(db, 0))]:
            out.append({"place": "development", "view": view, "who": who, "quantity": q, "observed": o, **summary(d)})
            arrays[f"A28.8|development|{view}|{who}|{q}"] = np.asarray(d, np.float64)
    return pd.DataFrame(out), arrays


# Part C: the cue pairs against a permutation null


def ranked_corr(x, y):
    """Spearman with average ranks: the Pearson correlation of the ranks (`scipy.stats.spearmanr`'s definition)."""
    a, b = rankdata(x), rankdata(y)
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else np.nan


def partC(train_y, n_perm, mode):
    w = T.Where()
    tr, _, _, emo, _, _ = T.vm_train()
    y = train_y(tr)
    names = json.loads((w.feats / "egemaps_meta.json").read_text("utf-8"))["names"]
    F = T.egemaps(w, "voicemos_train", tr["wav_id"])
    feats = [c for _, c in T.CUES]
    d = pd.DataFrame(F[:, [names.index(c) for c in feats]], columns=feats)
    d["y"] = y
    g = tr["system"].astype(str).to_numpy() + "|" + emo.astype(str)
    size = pd.Series(g).map(pd.Series(g).value_counts()).to_numpy()
    keep = size >= T.CUE_MIN_CLIPS
    res = (d - d.groupby(g).transform("mean")).round(DECIMALS)
    R, yv, system = res[feats].to_numpy(), res["y"].to_numpy(), tr["system"].to_numpy()
    K = len(T.VM_CATS)
    # the observed per-emotion correlations, against addition 4's panel
    cue = pd.read_csv(ADD4 / "cue_panel_sd.csv").set_index(["emotion", "feature"])["rho"]
    rho = np.full((K, len(feats)), np.nan)
    for k in range(K):
        m = keep & (emo == k)
        for j in range(len(feats)):
            rho[k, j] = ranked_corr(R[m, j], yv[m])
    if mode == "score":
        worst = max(abs(rho[k, j] - cue[(T.VM_CATS[k], f)]) for k in range(K) for j, f in enumerate(feats))
        check("Part C: the observed within-emotion correlations are addition 4's cue panel", worst <= GATE_TOL,
              f"max |difference| {worst:.1e}")
        ref = [float(spearmanr(R[keep & (emo == 0), j], yv[keep & (emo == 0)]).statistic) for j in range(len(feats))]
        check("Part C: the rank correlation equals scipy's spearmanr", max(abs(a - b) for a, b in zip(rho[0], ref))
              <= 1e-12, "")
    rng = np.random.RandomState(SEED)
    rows = []
    for a, b in itertools.combinations(range(K), 2):
        idx = np.flatnonzero(keep & ((emo == a) | (emo == b)))
        lab, sy = emo[idx], system[idx]
        groups = [np.flatnonzero(sy == s) for s in sorted(np.unique(sy))]
        Ra, ya = R[idx], yv[idx]
        obs = rho[a] - rho[b]
        count = np.zeros(len(feats), int)
        t0 = time.time()
        for _ in range(n_perm):
            new = lab.copy()
            for gi in groups:
                new[gi] = lab[gi][rng.permutation(len(gi))]
            ia, ib = new == a, new == b
            ra_y, rb_y = rankdata(ya[ia]), rankdata(ya[ib])
            ra_y, rb_y = ra_y - ra_y.mean(), rb_y - rb_y.mean()
            for j in range(len(feats)):
                ra, rb = rankdata(Ra[ia, j]), rankdata(Ra[ib, j])
                ra, rb = ra - ra.mean(), rb - rb.mean()
                da = ra @ ra_y / np.sqrt((ra @ ra) * (ra_y @ ra_y))
                db = rb @ rb_y / np.sqrt((rb @ rb) * (rb_y @ rb_y))
                if abs(da - db) >= abs(obs[j]) - 1e-12:
                    count[j] += 1
        for j, f in enumerate(feats):
            rows.append({"cue": dict((f_, l) for l, f_ in T.CUES)[f], "feature": f, "emotion_a": T.VM_CATS[a],
                         "emotion_b": T.VM_CATS[b], "difference": float(obs[j]), "permutations": n_perm,
                         "at_least_as_extreme": int(count[j]), "p_two_sided": (count[j] + 1) / (n_perm + 1)})
        print(f"  Part C: {T.VM_CATS[a]} - {T.VM_CATS[b]} done ({time.time() - t0:.0f} s)", flush=True)
    t = pd.DataFrame(rows)
    m = len(t)
    t["bonferroni"] = t.p_two_sided <= ALPHA / m
    order = t.p_two_sided.sort_values(kind="stable").index
    holm, stop = pd.Series(False, index=t.index), False
    for rank, i in enumerate(order):
        if not stop and t.at[i, "p_two_sided"] <= ALPHA / (m - rank):
            holm[i] = True
        else:
            stop = True
    t["holm"] = holm
    opp = pd.read_csv(CUE_PAIRS).set_index(["feature", "emotion_a", "emotion_b"])["opposite_signs_both_excluding_zero"]
    t["opposite_signs_both_excluding_zero"] = [bool(opp[(r.feature, r.emotion_a, r.emotion_b)]) for r in t.itertuples()]
    if mode == "score":
        cues = sorted(t[t.bonferroni & t.opposite_signs_both_excluding_zero].cue.unique())
        note(f"Part C: {int(t.bonferroni.sum())} of {m} pairs pass Bonferroni and {int(t.holm.sum())} pass Holm; cues "
             f"with an opposite-signed pair passing Bonferroni: {len(cues)} ({', '.join(cues) or 'none'})")
    else:
        note(f"Part C on synthetic EMOS (calibration): {int((t.p_two_sided <= 0.05).sum())} of {m} p values at or "
             f"below 0.05 (about 4 expected), {int(t.bonferroni.sum())} pass Bonferroni")
    return t


def compute(labels_for, train_y, reps, n_perm, mode):
    t0 = time.time()
    gA, arrA = partA(labels_for, reps, mode)
    print(f"  Part A done ({time.time() - t0:.0f} s)", flush=True)
    tB, arrB = partB(labels_for, reps, mode)
    print(f"  Part B done ({time.time() - t0:.0f} s)", flush=True)
    tC = partC(train_y, n_perm, mode)
    print(f"  Part C done ({time.time() - t0:.0f} s)", flush=True)
    return gA, tB, tC, {**arrA, **arrB}, time.time() - t0


def write_outputs(folder, prefix, gA, tB, tC, arrays):
    folder.mkdir(parents=True, exist_ok=True)
    gA.to_csv(folder / f"{prefix}replay_sd.csv", index=False, float_format="%.17g")
    tB.to_csv(folder / f"{prefix}development.csv", index=False, float_format="%.17g")
    tC.to_csv(folder / f"{prefix}cue_pairs_permutation.csv", index=False, float_format="%.17g")
    np.savez_compressed(folder / f"{prefix}bootstrap_contrasts.npz", **arrays)


def report(gA, tB, tC):
    f = lambda v: f"{v:+.4f}"
    L = ["Part A, NL4-(U+E) - (U+E) with its bootstrap SD:\n",
         "| set | who | estimate (SD) | 95% percentile | gate |", "|---|---|---:|---|---|"]
    for r in gA.itertuples():
        L.append(f"| {r.place} | {r.who} | {f(r.observed)} ({r.boot_sd:.4f}) | [{f(r.lo95)}, {f(r.hi95)}] | "
                 f"{'pass' if r.gate_pass else 'FAIL'} |")
    L += ["", "Part B, the development partition (P4's network refit, A26's draws):\n",
          "| who | quantity | estimate (SD) | 95% percentile |", "|---|---|---:|---|"]
    for r in tB.itertuples():
        L.append(f"| {r.who} | {r.quantity} | {f(r.observed)} ({r.boot_sd:.4f}) | [{f(r.lo95)}, {f(r.hi95)}] |")
    L += ["", f"Part C, the 80 cue-pair differences against the within-system permutation null "
              f"(N = {int(tC.permutations.iloc[0])}), sorted by p:\n",
          "| cue | pair | difference | p | Bonferroni | Holm | opposite signs |", "|---|---|---:|---:|---|---|---|"]
    for r in tC.sort_values("p_two_sided", kind="stable").itertuples():
        L.append(f"| {r.cue} | {r.emotion_a} − {r.emotion_b} | {f(r.difference)} | {r.p_two_sided:.5f} | "
                 f"{'yes' if r.bonferroni else 'no'} | {'yes' if r.holm else 'no'} | "
                 f"{'yes' if r.opposite_signs_both_excluding_zero else 'no'} |")
    return L


def run_freeze():
    text = ADDITION8.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION8)} is not frozen")
    if text.splitlines()[0].encode("utf-8") in A28.LOG.read_bytes():
        print(f"already in the log: {rel(ADDITION8)}")
        return 0
    A28.append_log(text)
    print(f"appended {rel(ADDITION8)} to {rel(A28.LOG)}")
    return 0


def run_dryrun():
    require_frozen()
    if "ALL CHECKS PASSED" not in (PREDICT_MD.read_text("utf-8") if PREDICT_MD.exists() else ""):
        sys.exit("refused: run `predict` first, and it must pass")
    DRY.mkdir(parents=True, exist_ok=True)
    gA, tB, tC, arrays, secs = compute(memo(lambda name, rows: synthetic_labels(name, len(rows))),
                                       lambda tr: synthetic_labels("training", len(tr)), REPS, N_PERM, "dryrun")
    write_outputs(DRY, "dryrun_", gA, tB, tC, arrays)
    note(f"run time {secs:.0f} s at B = {REPS}, N = {N_PERM}")
    L = [f"# A28 addition 8: dry run on synthetic labels (B = {REPS}, N = {N_PERM})\n",
         "Generated by `src/tds_a28_add8.py dryrun`. No evaluation, development or acted-corpus label was read, and "
         "Part C used synthetic training EMOS (seeds 47 to 51), so the values below mean nothing and must not match "
         "the archive.\n", *lines, "", *report(gA, tB, tC), "",
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails)) + "**"]
    (DRY / "DRYRUN_A28_ADD8.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def hashed_files():
    src = ROOT / "src"
    w = T.Where()
    files = [ADDITION8, src / "tds_a28_add8.py", src / "tds_a28.py", src / "tds_a25.py",
             *[src / f for f in ("tds_a23.py", "tds_external.py", "tds_phase1.py", "tds_phase2.py", "tds_a26.py",
                                 "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")],
             A28.PROBE / "train_rows.csv", A28.PROBE / "eval_rows.csv", A28.A26D / "dev_rows.csv", A28.DEV_LABELS,
             R2, STREAM, A28.RESULTS / "bootstrap_sd.csv", STREAM5, ADD4 / "cue_panel_sd.csv", CUE_PAIRS,
             A.P2DIR / "pipeline.json", w.feats / "egemaps_meta.json", w.feats / "egemaps_voicemos_train.npy",
             w.feats / "egemaps_voicemos_train_rows.csv", PREDICT_MD]
    for enc in ENCODERS:
        files += [A28.P2 / "preds" / f"{enc}_preds.csv", A28.A26D / "preds" / f"{enc}_dev_preds.csv",
                  a26.FEATS / f"{enc}_dev.npy", PREDS / f"nl4_voicemos_{enc}_dev.csv",
                  A23P / f"nl4_voicemos_{enc}_selection.csv"]
        for name in ["voicemos", *A28.CORPORA]:
            files += [A28.A25D / "preds" / f"recl_{name}_{enc}.csv", A28.FIN / "preds" / f"rec_{name}_{enc}.csv",
                      A23P / f"nl4_{name}_{enc}.csv"]
        files += [X.P4 / "preds" / f"{c}_{enc}_linear.csv" for c in A28.CORPORA]
    files += [A28.A25D / "preds" / f"egemaps_{n}_linear.csv" for n in ["voicemos", *A28.CORPORA]]
    files += [X.P3 / "labels" / f"labels_{c}.csv" for c in A28.CORPORA]
    return files + sorted(DRY.glob("*"))


def run_hash():
    require_frozen()
    report_ = DRY / "DRYRUN_A28_ADD8.md"
    if not report_.exists() or "ALL CHECKS PASSED" not in report_.read_text("utf-8"):
        sys.exit("refused: the dry run has not passed")
    missing = [rel(p) for p in hashed_files() if not Path(p).exists()]
    if missing:
        sys.exit(f"refused: files to hash are missing: {missing}")
    table_ = {rel(p): sha256(p) for p in hashed_files()}
    a28 = json.loads(A28.HASHES_JSON.read_text(encoding="utf-8"))
    moved = [k for k, v in table_.items() if k in a28 and a28[k] != v]
    if moved:
        sys.exit(f"refused: files A28 hashed have changed since: {moved}")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    HASHES_JSON.write_text(json.dumps(table_, indent=1), encoding="utf-8")
    L = [f"## A28 addition 8 hashes, written {stamp} before `score`\n",
         f"SHA-256 of the {len(table_)} files addition 8's `score` reads or rests on: the addition, its scorer, the "
         "hashed modules they import, the row and label files, A23 P4's archived scores and predictions, the replicate "
         "arrays of A28 and addition 5, addition 4's cue panel and the training eGeMAPS features, the new development "
         f"predictions and the dry run. The {sum(k in a28 for k in table_)} files A28 also hashed still have A28's "
         "hashes. `score` refuses if any file changes.\n", "| file | SHA-256 |", "|---|---|",
         *[f"| `{k}` | `{v}` |" for k, v in table_.items()]]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    A28.append_log("\n".join(L))
    print(f"hashed {len(table_)} files; wrote {rel(HASHES_MD)} and appended it to the amendment log")
    return 0


def run_score(before_audit):
    require_frozen()
    if LOCK.exists():
        sys.exit(f"refused: {rel(LOCK)} exists; addition 8's score runs once")
    if not HASHES_JSON.exists():
        sys.exit("refused: run `hash` first")
    if "Status: NOT STARTED" in A28.AUDIT_FORM.read_text(encoding="utf-8") and not before_audit:
        sys.exit("refused: the human audit form says NOT STARTED; as in A28, score after the audit "
                 "(or pass --before-audit, which the outcome records)")
    table_ = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    changed = [k for k, v in table_.items() if sha256(ROOT / k) != v]
    if changed:
        sys.exit(f"refused: {len(changed)} hashed files changed: {changed[:5]}")
    if HASHES_MD.read_text(encoding="utf-8").strip() not in A28.LOG.read_text(encoding="utf-8").replace("\r\n", "\n"):
        sys.exit("refused: the hash table does not stand in the amendment log")
    LOCK.write_text(f"A28 addition 8 score started {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                    f"before audit: {before_audit}\n", encoding="utf-8")
    gA, tB, tC, arrays, secs = compute(memo(A28.real_labels),
                                       lambda tr: tr["eMOS_mean"].to_numpy(np.float64), REPS, N_PERM, "score")
    stamp, ok = time.strftime("%Y-%m-%d %H:%M"), not fails
    RESULTS.mkdir(parents=True, exist_ok=True)
    L = [f"## A28 addition 8 outcome -- {stamp}\n",
         f"`src/tds_a28_add8.py score` ran once ({secs:.0f} s; before the human audit: {before_audit}). It read the "
         "evaluation labels, the acted-corpus labels, the training EMOS and, for the eleventh time, the development "
         f"labels. {'Every' if ok else 'NOT every'} check passed.\n", *lines, ""]
    if ok:
        write_outputs(RESULTS, "", gA, tB, tC, arrays)
        L += ["Post hoc. Full-sample estimate (paired bootstrap SD) and 95% percentile interval, B = 4,000; Part C's p "
              "values are (k + 1)/(N + 1) against the within-system permutation null.\n", *report(gA, tB, tC), ""]
    text = "\n".join(L)
    (RESULTS / "A28_ADD8_RESULTS.md").write_text(text + "\n", encoding="utf-8")
    A28.append_log(text)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "predict", "dryrun", "hash", "score"])
    ap.add_argument("--before-audit", action="store_true")
    a = ap.parse_args()
    return {"freeze": run_freeze, "predict": run_predict, "dryrun": run_dryrun, "hash": run_hash}.get(
        a.cmd, lambda: run_score(a.before_audit))()


if __name__ == "__main__":
    sys.exit(main())
