"""A28 addition 5 (post hoc): SDs for the recognizer, nonlinear and swap comparisons, and REC-L on the development data.

Protocol: outputs/revision/a28/A28_addition5.md. Part 1 replays INT - REC-L and REC-L's R_target (A25.1), T and INT
against the retuned nonlinear read-out (A23 P4) and the swap statistic S (A23.1) on their archived draws and adds
bootstrap SDs. Part 2 refits A25.1's VoiceMOS REC-L and scores it on the development partition with A26's draws.

    python -X utf8 -I src/tds_a28_add5.py freeze    # append the frozen addition 5 to the log
    python -X utf8 -I src/tds_a28_add5.py predict   # REC-L on the development rows; no label
    python -X utf8 -I src/tds_a28_add5.py dryrun    # B = 4000 on synthetic labels
    python -X utf8 -I src/tds_a28_add5.py hash      # SHA-256 of every input, code file and dry-run output
    python -X utf8 -I src/tds_a28_add5.py score     # once: real labels, gates, results

`score` refuses to run twice, if a hashed file has changed, or while the audit form says NOT STARTED (unless
`--before-audit`).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tds_a23 as A  # noqa: E402
import tds_a25 as T  # noqa: E402
import tds_a26 as a26  # noqa: E402
import tds_a28 as A28  # noqa: E402
import tds_external as X  # noqa: E402
import tds_phase1 as p1  # noqa: E402
import tds_phase2 as p2  # noqa: E402
from spl_audit import interval  # noqa: E402

ADDITION5 = A28.OUT / "A28_addition5.md"
OUT = A28.OUT / "addition5"
PREDS, DRY, RESULTS = OUT / "preds", OUT / "dryrun", OUT / "results"
HASHES_MD, HASHES_JSON, LOCK = OUT / "HASHES_A28_ADD5.md", OUT / "hashes_a28_add5.json", OUT / "score.lock"
STREAM = A28.RESULTS / "bootstrap_contrasts.npz"
A25_SCORES = A28.FIN / "results" / "a25_scores.csv"
R2 = A28.FIN / "results" / "r2_nonlinear.csv"
R1SWAP = A28.FIN / "results" / "r1_swap.csv"
A23P = A28.FIN / "preds"
PREDICT_MD = PREDS / "PREDICT_A28_ADD5.md"

# Frozen by A28 addition 5.
DRYRUN_SEEDS = {"evaluation": 39, "development": 40, "ravdess": 41, "cremad": 42}
REPS, SEED, GATE_TOL, PRED_TOL = A28.REPS, A28.SEED, A28.GATE_TOL, 1e-9
NL_PAIRS = [("T", "NL4-(U+E)"), ("INT", "NL4-(U+E)")]
DOMINANT = A28.DOMINANT

check, note, lines, fails, rel, sha256 = A28.check, A28.note, A28.lines, A28.fails, A28.rel, A28.sha256
ENCODERS = A28.ENCODERS
WHO = ENCODERS + ["encoder mean"]


def require_frozen():
    text = ADDITION5.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION5)} is not frozen")
    if text.splitlines()[0].encode("utf-8") not in A28.LOG.read_bytes():
        sys.exit(f"refused: {rel(ADDITION5)} is not in the amendment log; run `freeze` first")


def synthetic_labels(name, n):
    rng = np.random.RandomState(DRYRUN_SEEDS[name])
    if name in ("evaluation", "development"):
        return rng.choice(p1.load_rows()[0]["eMOS_mean"].to_numpy(np.float64), n)
    return rng.binomial(10, 0.6, n) / 10.0


def summary(d):
    d = np.asarray(d, np.float64)
    f = d[np.isfinite(d)]
    if len(f) < 2:
        return {"boot_mean": np.nan, "boot_sd": np.nan, "lo95": np.nan, "hi95": np.nan, "frac_positive": np.nan,
                "valid_reps": int(len(f))}
    mean, lo, hi, frac, n = interval(d)
    return {"boot_mean": mean, "boot_sd": float(np.std(f, ddof=1)), "lo95": lo, "hi95": hi, "frac_positive": frac,
            "valid_reps": int(n)}


def against_stream(key, d, mode, what):
    z = np.load(STREAM)
    if key not in z.files:
        sys.exit(f"A28's replicate array {key} is missing")
    ref = z[key]
    same_nan = bool((np.isnan(ref) == np.isnan(d)).all())
    fin = np.isfinite(ref) & np.isfinite(d)
    worst = float(np.max(np.abs(ref[fin] - d[fin]))) if fin.any() else np.inf
    if mode == "score":
        check(f"{what}: the draws are A28's (`{key}` comes back)", same_nan and worst <= GATE_TOL,
              f"max |difference| {worst:.1e}")
    else:
        check(f"negative control, {what}: the synthetic array is not A28's `{key}`", worst > 1e-6,
              f"max |difference| {worst:.2e}")


def read_cols(path, ids, key, cols):
    t = pd.read_csv(path)
    A28.same_ids(t[key], ids, rel(path))
    return [t[c].to_numpy(np.float64) for c in cols]


# Part 1: replays


def part1(labels_for, reps, mode):
    rec, extra, arrays = [], [], {}

    # VoiceMOS evaluation: A25's columns, the P4 columns and the swap block on one stream
    rows, emo, cid, sid = A28.vm_rows("evaluation")
    y = labels_for("evaluation", rows)
    P, ix = A28.cols_a25("voicemos", rows)
    cols, j = [P], P.shape[1]
    for enc in ENCODERS:
        for m, c in zip(["NL4-(U+E)", "NL4-INT"], read_cols(A23P / f"nl4_voicemos_{enc}.csv", rows["wav_id"],
                                                             "wav_id", ["NL-(U+E)", "NL-INT"])):
            cols.append(c[:, None])
            ix[(enc, m)] = j
            j += 1
    Pall = np.column_stack(cols)
    obs, _, _ = p1.metrics(y, Pall, cid, emo)
    bt, und = p1.boot(y, Pall, cid, sid, emo, reps, np.random.RandomState(SEED))
    O, B = obs["R_target"], bt["R_target"]
    view = "R_target, all systems"
    for a, b, path, sel in [("INT", "REC-L", A25_SCORES, {"part": "A25.1", "corpus": "voicemos", "view": view}),
                            ("T", "NL4-(U+E)", R2, {"corpus": "voicemos"}),
                            ("INT", "NL4-(U+E)", R2, {"corpus": "voicemos"})]:
        do = [O[ix[(enc, a)]] - O[ix[(enc, b)]] for enc in ENCODERS]
        db = [B[:, ix[(enc, a)]] - B[:, ix[(enc, b)]] for enc in ENCODERS]
        for who, o, d in list(zip(ENCODERS, do, db)) + [("encoder mean", float(np.mean(do)), np.mean(db, 0))]:
            rec.append(A28.record("A25.1" if b == "REC-L" else "A23", "evaluation", view, who, f"{a} - {b}", o, d,
                                  path, who=who, contrast=f"{a} - {b}", **sel))
    for enc in ENCODERS:
        jj = ix[(enc, "REC-L")]
        rec.append(A28.record("A25", "evaluation", view, enc, "REC-L", O[jj], B[:, jj], A25_SCORES, part="absolute",
                              corpus="voicemos", view=view, who=enc, model="REC-L"))
    m_o = float(np.mean([O[ix[(enc, "REC-L")]] for enc in ENCODERS]))
    m_b = np.mean([B[:, ix[(enc, "REC-L")]] for enc in ENCODERS], 0)
    extra.append({"place": "evaluation", "view": view, "who": "encoder mean", "quantity": "REC-L",
                  "observed": m_o, **summary(m_b)})
    arrays["A25|evaluation|R_target, all systems|encoder mean|REC-L"] = m_b
    d = np.mean([B[:, ix[(enc, "T")]] - B[:, ix[(enc, "REC-L")]] for enc in ENCODERS], 0)
    against_stream("A25.1|evaluation|R_target, all systems|encoder mean|T - REC-L", d, mode, "Part 1, evaluation")
    note(f"Part 1, evaluation: {und} undefined correlations")
    # the swap statistic (A23.1), on `vm_resamples`, the stream `boot` consumes
    names, K = T.VM_CATS, len(T.VM_CATS)
    Psw = np.column_stack([c for enc in ENCODERS for c in read_cols(
        A23P / f"tswap_voicemos_{enc}.csv", rows["wav_id"], "wav_id", [f"T_{nm}" for nm in names])])

    def swap_S(yy, ee, Ps):
        R, E = X.per_group(yy, Ps, ee, K, 30)
        return [A.swap_stat(R[:, i * K:(i + 1) * K], E) for i in range(len(ENCODERS))]

    so = swap_S(y, emo, Psw)
    sb = np.array([swap_S(y[idx], emo[idx], Psw[idx])
                   for idx, _ in A.vm_resamples(sid, cid, reps, np.random.RandomState(SEED))])
    for i, who in enumerate(ENCODERS):
        rec.append(A28.record("A23.1", "evaluation", "swap", who, "S", so[i], sb[:, i], R1SWAP, corpus="voicemos",
                              who=who))
    rec.append(A28.record("A23.1", "evaluation", "swap", "encoder mean", "S", float(np.mean(so)), sb.mean(1),
                          R1SWAP, corpus="voicemos", who="encoder mean"))

    # the acted corpora: A25's columns, the P4 columns and the swap block on one fold-wise stream
    for corpus in A28.CORPORA:
        lab, e, fold, actor, names = A28.acted_rows(corpus)
        y = labels_for(corpus, lab)
        K = len(names)
        P16, ix = A28.cols_a25(corpus, lab)
        cols, j = [P16], P16.shape[1]
        for enc in ENCODERS:
            for m, c in zip(["NL4-(U+E)", "NL4-INT"], read_cols(A23P / f"nl4_{corpus}_{enc}.csv", lab["clip"],
                                                                 "clip", ["NL-(U+E)", "NL-INT"])):
                cols.append(c[:, None])
                ix[(enc, m)] = j
                j += 1
        swc = {}
        for enc in ENCODERS:
            block = read_cols(A23P / f"tswap_{corpus}_{enc}.csv", lab["clip"], "clip", [f"T_{nm}" for nm in names])
            swc[enc] = list(range(j, j + K))
            cols += [c[:, None] for c in block]
            j += K
        Pall = np.column_stack(cols)
        g = {"emotion": (e, K, X.FOLD_MIN_N)}
        R0, E0 = X.by_fold(y, Pall, g, fold)["emotion"]
        RB, EB = X.fold_boot(y, Pall, g, actor, fold, reps, np.random.RandomState(SEED))["emotion"]
        for a, b, path, sel in [("INT", "REC-L", A25_SCORES, {"part": "A25.1", "corpus": corpus,
                                                               "view": "fold-wise"}),
                                ("T", "NL4-(U+E)", R2, {"corpus": corpus}),
                                ("INT", "NL4-(U+E)", R2, {"corpus": corpus})]:
            do = [float(X.fold_paired(R0, E0, ix[(enc, a)], ix[(enc, b)], None)) for enc in ENCODERS]
            db = [X.fold_paired(RB, EB, ix[(enc, a)], ix[(enc, b)], None) for enc in ENCODERS]
            for who, o, d in list(zip(ENCODERS, do, db)) + [("encoder mean", float(np.mean(do)), np.mean(db, 0))]:
                rec.append(A28.record("A25.1" if b == "REC-L" else "A23", corpus, "fold-wise", who, f"{a} - {b}", o,
                                      d, path, who=who, contrast=f"{a} - {b}", **sel))
        ms_o, ms_b = [], []
        for enc in ENCODERS:
            jj = ix[(enc, "REC-L")]
            o = float(np.asarray(X.fold_mean(R0, E0, [jj])).ravel()[0])
            d = np.asarray(X.fold_mean(RB, EB, [jj]))[:, 0]
            ms_o.append(o)
            ms_b.append(d)
            rec.append(A28.record("A25", corpus, "fold-wise", enc, "REC-L", o, d, A25_SCORES, part="absolute",
                                  corpus=corpus, view="fold-wise", who=enc, model="REC-L"))
        extra.append({"place": corpus, "view": "fold-wise", "who": "encoder mean", "quantity": "REC-L",
                      "observed": float(np.mean(ms_o)), **summary(np.mean(ms_b, 0))})
        arrays[f"A25|{corpus}|fold-wise|encoder mean|REC-L"] = np.mean(ms_b, 0)
        d = np.mean([X.fold_paired(RB, EB, ix[(enc, "T")], ix[(enc, "REC-L")], None) for enc in ENCODERS], 0)
        against_stream(f"A25.1|{corpus}|fold-wise|encoder mean|T - REC-L", d, mode, f"Part 1, {corpus}")
        folds_ = np.unique(fold)
        so, sb = [], []
        for enc in ENCODERS:
            c = swc[enc]
            so.append(float(np.nanmean([A.swap_stat(R0[fi][:, c], E0[fi]) for fi in range(len(folds_))])))
            sb.append(np.array([np.nanmean([A.swap_stat(RB[b, fi][:, c], EB[b, fi]) for fi in range(len(folds_))])
                                for b in range(RB.shape[0])]))
        for who, o, d in list(zip(ENCODERS, so, sb)) + [("encoder mean", float(np.mean(so)), np.mean(sb, 0))]:
            rec.append(A28.record("A23.1", corpus, "swap", who, "S", o, d, R1SWAP, corpus=corpus, who=who))
        print(f"  Part 1: {corpus} done", flush=True)

    gt = A28.gate(rec)
    if mode == "score":
        for r in gt.itertuples():
            check(f"Part 1: {r.place}, {r.view}, {r.who}, {r.contrast} returns its archived row {r.source}",
                  bool(r.gate_pass), f"max |difference| {r.gate_max_abs_diff:.1e}, {r.valid_reps} valid")
    else:
        prim = gt[(gt.contrast == "INT - REC-L") & (gt.who == "encoder mean")]
        check("negative control, Part 1: no synthetic INT - REC-L estimate returns its archived row",
              bool((prim.gate_max_abs_diff > 1e-6).all()),
              f"smallest max |difference| {prim.gate_max_abs_diff.min():.2e}")
    for r in rec:
        arrays[f"{r['analysis']}|{r['place']}|{r['view']}|{r['who']}|{r['contrast']}"] = r["boot"]
    return gt, pd.DataFrame(extra), arrays


# Part 2: REC-L on the development partition


def dev_layer(enc):
    """A26's development dump at the layer A21 selected (`tds_a23.vm_features` for the training and evaluation rows)."""
    cfg = json.loads((A.P2DIR / "pipeline.json").read_text("utf-8"))[enc]
    return np.array(np.load(a26.FEATS / f"{enc}_dev.npy", mmap_mode="r")[:, p2.LAYERS.index(cfg["layer"])])


def run_predict():
    require_frozen()
    PREDS.mkdir(parents=True, exist_ok=True)
    w = T.Where()
    tr, ev, _, _, folds, eev = T.vm_train()
    Q = T.vm_cat(w, tr)
    rows = a26.dev_rows()
    edev = p1.emo_codes(rows)
    for enc in ENCODERS:
        out = PREDS / f"recl_voicemos_{enc}_dev.csv"
        if out.exists():
            sys.exit(f"refused: {rel(out)} exists; `predict` runs once")
        Ftr, Fev, prescale = A.vm_features(enc)
        saved = pd.read_csv(A28.A25D / "preds" / f"recl_voicemos_{enc}_selection.csv")
        C, _ = T.select_binary(Ftr, Q, folds, prescale, [], {"corpus": T.VM, "encoder": enc, "fold": "all"})
        check(f"Part 2, {enc}: A25.1's cross-entropy selection returns the recorded C", C == saved.C.iloc[0],
              f"C = {C:g}")
        pipe = p2.Pipeline(Ftr, prescale)
        Xtr = pipe(Ftr)
        fits = [T.soft_binary(C, Xtr, Q[:, k]) for k in range(Q.shape[1])]
        pe = np.column_stack([T.binary_proba(f, pipe(Fev)) for f in fits])[np.arange(len(eev)), eev]
        ref = pd.read_csv(A28.A25D / "preds" / f"recl_voicemos_{enc}.csv")
        A28.same_ids(ref["wav_id"], ev["wav_id"], f"A25.1 REC-L {enc}")
        worst = float(np.max(np.abs(pe - ref["REC_L"].to_numpy(np.float64))))
        check(f"Part 2, {enc}: the refit reproduces A25.1's evaluation predictions", worst <= PRED_TOL,
              f"max |difference| {worst:.1e}")
        if fails:
            sys.exit("stopped before any development prediction")
        pd_ = np.column_stack([T.binary_proba(f, pipe(dev_layer(enc))) for f in fits])[np.arange(len(edev)), edev]
        if not np.isfinite(pd_).all():
            sys.exit(f"{enc}: a development REC-L prediction is not finite")
        pd.DataFrame({"wav_id": rows["wav_id"], "REC_L": pd_}).to_csv(out, index=False, float_format="%.17g")
        note(f"Part 2, {enc}: {len(rows)} development predictions written")
    L = ["# A28 addition 5: REC-L on the development rows\n",
         "Generated by `src/tds_a28_add5.py predict`. No evaluation, development or acted-corpus label was read.\n",
         *lines, "", "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED") + "**"]
    PREDICT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def part2(labels_for, reps, mode):
    rows, emo, cid, sid = A28.vm_rows("development")
    y = labels_for("development", rows)
    Pssl, lab_ssl = A28.cols_a26(rows)
    recl = [read_cols(PREDS / f"recl_voicemos_{enc}_dev.csv", rows["wav_id"], "wav_id", ["REC_L"])[0]
            for enc in ENCODERS]
    P = np.column_stack([Pssl] + recl)
    labels = lab_ssl + [f"{enc}->REC-L" for enc in ENCODERS]
    j = {k: i for i, k in enumerate(labels)}
    out, arrays = [], {}
    for sname, m in {"all systems": np.ones(len(rows), bool),
                     f"no {DOMINANT['development']}": (rows["system"] != DOMINANT["development"]).to_numpy()}.items():
        obs, u1, _ = p1.metrics(y[m], P[m], cid[m], emo[m])
        bt, u2 = p1.boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(SEED))
        O, B = obs["R_target"], bt["R_target"]
        ssl = np.mean([B[:, j[f"{enc}->INT"]] - B[:, j[f"{enc}->U+E"]] for enc in ENCODERS], 0)
        if mode == "score":
            if sname == "all systems":
                saved = (pd.read_csv(A28.A26D / "scores.csv").query("subset == 'all systems'")
                         .set_index(["encoder", "model"])["R_target"])
                worst = max(abs(O[j[f"{e_}->{m_}"]] - saved[(e_, m_)]) for (e_, m_) in saved.index
                            if f"{e_}->{m_}" in j)
                check("Part 2: the SSL read-outs' development R_target equals A26's archived values",
                      worst <= GATE_TOL, f"max |difference| {worst:.1e}")
            against_stream(f"A26|development|R_target, {sname}|encoder mean|INT - U+E", ssl, mode,
                           f"Part 2, {sname}")
        else:
            o0, _, _ = p1.metrics(y[m], Pssl[m], cid[m], emo[m])
            b0, _ = p1.boot(y[m], Pssl[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(SEED))
            w1 = float(np.max(np.abs(O[:Pssl.shape[1]] - o0["R_target"])))
            ref = np.mean([b0["R_target"][:, lab_ssl.index(f"{enc}->INT")]
                           - b0["R_target"][:, lab_ssl.index(f"{enc}->U+E")] for enc in ENCODERS], 0)
            w2 = float(np.nanmax(np.abs(ssl - ref)))
            check(f"Part 2, {sname}: adding the REC-L columns leaves the SSL estimates and draws unchanged",
                  max(w1, w2) <= GATE_TOL, f"max |difference| {max(w1, w2):.1e}")
        note(f"Part 2, {sname}: {u1 + u2} undefined correlations")
        view = f"R_target, {sname}"
        ro = [O[j[f"{enc}->REC-L"]] for enc in ENCODERS]
        rb = [B[:, j[f"{enc}->REC-L"]] for enc in ENCODERS]
        for who, o, d in list(zip(ENCODERS, ro, rb)) + [("encoder mean", float(np.mean(ro)), np.mean(rb, 0))]:
            out.append({"place": "development", "view": view, "who": who, "quantity": "REC-L", "observed": o,
                        **summary(d)})
            arrays[f"A28.5|development|{view}|{who}|REC-L"] = d
        for a in ["T", "INT"]:
            do = [O[j[f"{enc}->{a}"]] - O[j[f"{enc}->REC-L"]] for enc in ENCODERS]
            db = [B[:, j[f"{enc}->{a}"]] - B[:, j[f"{enc}->REC-L"]] for enc in ENCODERS]
            for who, o, d in list(zip(ENCODERS, do, db)) + [("encoder mean", float(np.mean(do)), np.mean(db, 0))]:
                out.append({"place": "development", "view": view, "who": who, "quantity": f"{a} - REC-L",
                            "observed": float(o), **summary(d)})
                arrays[f"A28.5|development|{view}|{who}|{a} - REC-L"] = d
    return pd.DataFrame(out), arrays


def compute(labels_for, reps, mode):
    t0 = time.time()
    g1, extra, arr1 = part1(labels_for, reps, mode)
    print(f"  Part 1 done ({time.time() - t0:.0f} s)", flush=True)
    t2, arr2 = part2(labels_for, reps, mode)
    print(f"  Part 2 done ({time.time() - t0:.0f} s)", flush=True)
    return g1, extra, t2, {**arr1, **arr2}, time.time() - t0


def write_outputs(folder, prefix, g1, extra, t2, arrays):
    folder.mkdir(parents=True, exist_ok=True)
    g1.to_csv(folder / f"{prefix}replay_sd.csv", index=False, float_format="%.17g")
    extra.to_csv(folder / f"{prefix}recl_encoder_mean.csv", index=False, float_format="%.17g")
    t2.to_csv(folder / f"{prefix}development.csv", index=False, float_format="%.17g")
    np.savez_compressed(folder / f"{prefix}bootstrap_contrasts.npz", **arrays)


def report(g1, extra, t2):
    f = lambda v: f"{v:+.4f}"
    L = ["Part 1, archived comparisons with their bootstrap SD:\n",
         "| set | view | who | quantity | estimate (SD) | 95% percentile | gate |", "|---|---|---|---|---:|---|---|"]
    for r in g1.itertuples():
        L.append(f"| {r.place} | {r.view} | {r.who} | {r.contrast} | {f(r.observed)} ({r.boot_sd:.4f}) | "
                 f"[{f(r.lo95)}, {f(r.hi95)}] | {'pass' if r.gate_pass else 'FAIL'} |")
    L += ["", "REC-L's R_target, encoder mean (no archived row; mean of the two encoders' replicate values):\n",
          "| set | estimate (SD) | 95% percentile |", "|---|---:|---|"]
    for r in extra.itertuples():
        L.append(f"| {r.place} | {f(r.observed)} ({r.boot_sd:.4f}) | [{f(r.lo95)}, {f(r.hi95)}] |")
    L += ["", "Part 2, the development partition (A25.1's REC-L refit, A26's draws):\n",
          "| view | who | quantity | estimate (SD) | 95% percentile |", "|---|---|---|---:|---|"]
    for r in t2.itertuples():
        L.append(f"| {r.view} | {r.who} | {r.quantity} | {f(r.observed)} ({r.boot_sd:.4f}) | "
                 f"[{f(r.lo95)}, {f(r.hi95)}] |")
    return L


def run_freeze():
    text = ADDITION5.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION5)} is not frozen")
    if text.splitlines()[0].encode("utf-8") in A28.LOG.read_bytes():
        print(f"already in the log: {rel(ADDITION5)}")
        return 0
    A28.append_log(text)
    print(f"appended {rel(ADDITION5)} to {rel(A28.LOG)}")
    return 0


def run_dryrun():
    require_frozen()
    if "ALL CHECKS PASSED" not in (PREDICT_MD.read_text("utf-8") if PREDICT_MD.exists() else ""):
        sys.exit("refused: run `predict` first, and it must pass")
    DRY.mkdir(parents=True, exist_ok=True)
    g1, extra, t2, arrays, secs = compute(lambda name, rows: synthetic_labels(name, len(rows)), REPS, "dryrun")
    write_outputs(DRY, "dryrun_", g1, extra, t2, arrays)
    note(f"run time {secs:.0f} s at B = {REPS}")
    L = [f"# A28 addition 5: dry run on synthetic labels (B = {REPS})\n",
         "Generated by `src/tds_a28_add5.py dryrun`. No evaluation, development or acted-corpus label was read "
         "(seeds 39 to 42), so the values below mean nothing and must not match the archive.\n", *lines, "",
         *report(g1, extra, t2), "",
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails)) + "**"]
    (DRY / "DRYRUN_A28_ADD5.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def hashed_files():
    src = ROOT / "src"
    files = [ADDITION5, src / "tds_a28_add5.py", src / "tds_a28.py", src / "tds_a25.py",
             *[src / f for f in ("tds_a23.py", "tds_external.py", "tds_phase1.py", "tds_phase2.py", "tds_a26.py",
                                 "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")],
             A28.PROBE / "train_rows.csv", A28.PROBE / "eval_rows.csv", A28.A26D / "dev_rows.csv", A28.DEV_LABELS,
             A25_SCORES, R2, R1SWAP, STREAM, A28.RESULTS / "bootstrap_sd.csv", A28.A26D / "scores.csv",
             A.P2DIR / "pipeline.json", PREDICT_MD]
    for enc in ENCODERS:
        files += [A28.P2 / "preds" / f"{enc}_preds.csv", A28.A26D / "preds" / f"{enc}_dev_preds.csv",
                  a26.FEATS / f"{enc}_dev.npy", PREDS / f"recl_voicemos_{enc}_dev.csv",
                  A28.A25D / "preds" / f"recl_voicemos_{enc}_selection.csv"]
        for name in ["voicemos", *A28.CORPORA]:
            files += [A28.A25D / "preds" / f"recl_{name}_{enc}.csv", A28.FIN / "preds" / f"rec_{name}_{enc}.csv",
                      A23P / f"nl4_{name}_{enc}.csv", A23P / f"tswap_{name}_{enc}.csv"]
        files += [X.P4 / "preds" / f"{c}_{enc}_linear.csv" for c in A28.CORPORA]
    files += [A28.A25D / "preds" / f"egemaps_{n}_linear.csv" for n in ["voicemos", *A28.CORPORA]]
    files += [X.P3 / "labels" / f"labels_{c}.csv" for c in A28.CORPORA]
    return files + sorted(DRY.glob("*"))


def run_hash():
    require_frozen()
    report_ = DRY / "DRYRUN_A28_ADD5.md"
    if not report_.exists() or "ALL CHECKS PASSED" not in report_.read_text("utf-8"):
        sys.exit("refused: the B = 4000 dry run has not passed")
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
    L = [f"## A28 addition 5 hashes, written {stamp} before `score`\n",
         f"SHA-256 of the {len(table_)} files addition 5's `score` reads or rests on: the addition, its scorer, the "
         "hashed modules they import, the row and label files, the archived scores, A28's replicate arrays, the "
         "prediction files (A21, A22, A23, A25, A26 and the new development REC-L) and the B = 4000 dry run. The "
         f"{sum(k in a28 for k in table_)} files A28 also hashed still have A28's hashes. `score` refuses if any file "
         "changes.\n", "| file | SHA-256 |", "|---|---|", *[f"| `{k}` | `{v}` |" for k, v in table_.items()]]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    A28.append_log("\n".join(L))
    print(f"hashed {len(table_)} files; wrote {rel(HASHES_MD)} and appended it to the amendment log")
    return 0


def run_score(before_audit):
    require_frozen()
    if LOCK.exists():
        sys.exit(f"refused: {rel(LOCK)} exists; addition 5's score runs once")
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
    LOCK.write_text(f"A28 addition 5 score started {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                    f"before audit: {before_audit}\n", encoding="utf-8")
    g1, extra, t2, arrays, secs = compute(A28.real_labels, REPS, "score")
    stamp, ok = time.strftime("%Y-%m-%d %H:%M"), not fails
    RESULTS.mkdir(parents=True, exist_ok=True)
    L = [f"## A28 addition 5 outcome -- {stamp}\n",
         f"`src/tds_a28_add5.py score` ran once ({secs:.0f} s; before the human audit: {before_audit}). It read the "
         "evaluation labels, the acted-corpus labels and, for the ninth time, the development labels. "
         f"{'Every' if ok else 'NOT every'} check passed.\n", *lines, ""]
    if ok:
        write_outputs(RESULTS, "", g1, extra, t2, arrays)
        L += ["Post hoc. Full-sample estimate (paired bootstrap SD) and 95% percentile interval, B = 4,000.\n",
              *report(g1, extra, t2), ""]
    text = "\n".join(L)
    (RESULTS / "A28_ADD5_RESULTS.md").write_text(text + "\n", encoding="utf-8")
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
