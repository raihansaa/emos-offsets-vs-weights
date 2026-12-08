"""A28 addition 7 (post hoc): SDs for the transcript-prior control and the swap's two parts, the swap on the development
partition, and REC-L selected by R_target.

Protocol: outputs/revision/a28/A28_addition7.md. Part 1 replays A27 Block 3A on its archived draws and adds SDs. Part 2
splits the swap statistic S into its own and other parts on addition 5's draws. Part 3 runs the swap on the development
partition with A26's draws. Part 4 refits REC-L with C chosen by held-out R_target (REC-L') and compares T and INT
with it.

    python -X utf8 -I src/tds_a28_add7.py freeze    # append the frozen addition 7 to the log
    python -X utf8 -I src/tds_a28_add7.py predict   # Parts 3 and 4 predictions; no held-out label
    python -X utf8 -I src/tds_a28_add7.py dryrun    # B = 4000 on synthetic labels
    python -X utf8 -I src/tds_a28_add7.py hash      # SHA-256 of every input, code file and dry-run output
    python -X utf8 -I src/tds_a28_add7.py score     # once: real labels, gates, results

`score` refuses to run twice, if a hashed file has changed, or while the audit form says NOT STARTED (unless
`--before-audit`).
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tds_a23 as A  # noqa: E402
import tds_a25 as T  # noqa: E402
import tds_a26 as a26  # noqa: E402
import tds_a27 as a27  # noqa: E402
import tds_a28 as A28  # noqa: E402
import tds_external as X  # noqa: E402
import tds_phase1 as p1  # noqa: E402
import tds_phase2 as p2  # noqa: E402
from spl_audit import interval  # noqa: E402

ADDITION7 = A28.OUT / "A28_addition7.md"
OUT = A28.OUT / "addition7"
PREDS, DRY, RESULTS = OUT / "preds", OUT / "dryrun", OUT / "results"
HASHES_MD, HASHES_JSON, LOCK = OUT / "HASHES_A28_ADD7.md", OUT / "hashes_a28_add7.json", OUT / "score.lock"
STREAM = A28.RESULTS / "bootstrap_contrasts.npz"
ADD5 = A28.OUT / "addition5"
STREAM5, REPLAY5 = ADD5 / "results" / "bootstrap_contrasts.npz", ADD5 / "results" / "replay_sd.csv"
B3A_CON, B3A_COV = a27.OUT / "results" / "b3a_con.csv", a27.OUT / "results" / "b3a_cov.csv"
METRICS = A28.RESULTS / "metrics_revision.csv"
A23P = A28.FIN / "preds"
PREDICT_MD = PREDS / "PREDICT_A28_ADD7.md"

# Frozen by A28 addition 7.
DRYRUN_SEEDS = {"evaluation": 43, "development": 44, "ravdess": 45, "cremad": 46}
REPS, SEED, GATE_TOL, PRED_TOL = A28.REPS, A28.SEED, A28.GATE_TOL, 1e-9
VM_MIN_N = 30                                   # A23.1's VoiceMOS swap groups (`per_group`, as addition 5)

check, note, lines, fails, rel, sha256 = A28.check, A28.note, A28.lines, A28.fails, A28.rel, A28.sha256
ENCODERS = A28.ENCODERS
WHO = ENCODERS + ["encoder mean"]
RECL2 = "REC-L'"


def require_frozen():
    text = ADDITION7.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION7)} is not frozen")
    if text.splitlines()[0].encode("utf-8") not in A28.LOG.read_bytes():
        sys.exit(f"refused: {rel(ADDITION7)} is not in the amendment log; run `freeze` first")


def synthetic_labels(name, n):
    rng = np.random.RandomState(DRYRUN_SEEDS[name])
    if name in ("evaluation", "development"):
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


def swap_parts(M, elig):
    """`tds_a23.swap_stat` split into own (mean diagonal) and other (mean of finite off-diagonal means).

    S = own - other.
    """
    own, other = [], []
    for k in range(M.shape[0]):
        if not elig[k] or not np.isfinite(M[k, k]):
            continue
        off = np.delete(M[k], k)
        off = off[np.isfinite(off)]
        if len(off):
            own.append(M[k, k])
            other.append(off.mean())
    return (float(np.mean(own)), float(np.mean(other))) if own else (np.nan, np.nan)


def vm_parts(y, emo, Psw, K):
    R, E = X.per_group(y, Psw, emo, K, VM_MIN_N)
    return [swap_parts(R[:, i * K:(i + 1) * K], E) for i in range(len(ENCODERS))]


# Part 1: A27 Block 3A


def part1(labels_for, reps, mode):
    train, _ = a27.train_info()
    text = a27.transcripts()
    pri = a27.prior(train, text)
    cov_ref = pd.read_csv(B3A_COV).set_index("partition")
    rec = []
    for part in a27.PARTITIONS:
        rows, P, labels = a27.voicemos(part)
        keys = list(zip(rows["wav_id"].map(text), rows["target_emotion"]))
        covered = np.array([k in pri.index for k in keys])
        got = {"utterances": len(rows), "covered utterances": int(covered.sum()), "held-out pairs": len(set(keys)),
               "covered pairs": len({k for k, c in zip(keys, covered) if c})}
        check(f"Part 1, {part}: the coverage counts are A27's",
              all(int(cov_ref.at[part, k]) == v for k, v in got.items()),
              ", ".join(f"{k} {v}" for k, v in got.items()))
        y = labels_for(part, rows)
        p = np.array([pri[k] for k, c in zip(keys, covered) if c])
        emo, _, sid = a27.codes(rows)
        yy, PP, ee, ss = y[covered], P[covered], emo[covered], sid[covered]
        names, W = a27.weights(labels, *a27.PRIMARY)
        r0, q0, und, _ = a27.by_emotion(yy, PP, p, ee)
        RB, QB = np.empty((reps, P.shape[1])), np.empty((reps, P.shape[1]))
        for b, idx in enumerate(a27.hier_draws(ss, reps, np.random.RandomState(a27.BOOT_SEED))):
            RB[b], QB[b], u, _ = a27.by_emotion(yy[idx], PP[idx], p[idx], ee[idx])
            und += u
        note(f"Part 1, {part}: {und} undefined correlations")
        for stat, o, D in [("R_target on the covered subset (unadjusted)", r0 @ W, RB @ W),
                           ("difference in partial Spearman, prior held fixed", q0 @ W, QB @ W)]:
            for j, who in enumerate(names):
                rec.append(A28.record("A27", part, stat, who, "INT - U+E", o[j], D[:, j], B3A_CON, partition=part,
                                      statistic=stat, who=who))
        print(f"  Part 1: {part} done", flush=True)
    gt = A28.gate(rec)
    if mode == "score":
        for r in gt.itertuples():
            check(f"Part 1: {r.place}, {r.view}, {r.who} returns its archived row {r.source}", bool(r.gate_pass),
                  f"max |difference| {r.gate_max_abs_diff:.1e}, {r.valid_reps} valid")
    else:
        prim = gt[gt.who == "encoder mean"]
        check("negative control, Part 1: no synthetic encoder-mean estimate returns its archived row",
              bool((prim.gate_max_abs_diff > 1e-6).all()), f"smallest max |difference| {prim.gate_max_abs_diff.min():.2e}")
    arrays = {f"{r['analysis']}|{r['place']}|{r['view']}|{r['who']}|{r['contrast']}": r["boot"] for r in rec}
    return gt, arrays


# Parts 2 and 3: the swap's parts


def swap_rows(place, po, pb, out, arrays):
    """Rows and arrays for own, other and S; po is (encoders, 2), pb (replicates, encoders, 2)."""
    for i, who in enumerate(WHO):
        if who == "encoder mean":
            o_own, o_oth = float(np.mean(po[:, 0])), float(np.mean(po[:, 1]))
            b_own, b_oth = pb[:, :, 0].mean(1), pb[:, :, 1].mean(1)
        else:
            o_own, o_oth, b_own, b_oth = po[i, 0], po[i, 1], pb[:, i, 0], pb[:, i, 1]
        for q, o, d in [("own", o_own, b_own), ("other", o_oth, b_oth), ("S", o_own - o_oth, b_own - b_oth)]:
            out.append({"place": place, "view": "swap", "who": who, "quantity": q, "observed": float(o), **summary(d)})
            arrays[f"A28.7|{place}|swap|{who}|{q}"] = np.asarray(d, np.float64)


def against_add5(place, po, pb, mode):
    """S = own - other must return addition 5's S: every replicate, and the full-sample estimate."""
    r5 = pd.read_csv(REPLAY5)
    for i, who in enumerate(WHO):
        d = pb[:, :, 0].mean(1) - pb[:, :, 1].mean(1) if who == "encoder mean" else pb[:, i, 0] - pb[:, i, 1]
        o = float(np.mean(po[:, 0]) - np.mean(po[:, 1])) if who == "encoder mean" else po[i, 0] - po[i, 1]
        against(STREAM5, f"A23.1|{place}|swap|{who}|S", d, mode, f"Part 2, {place}, {who}")
        if mode == "score":
            ref = r5[(r5.place == place) & (r5.view == "swap") & (r5.who == who) & (r5.contrast == "S")]
            check(f"Part 2, {place}, {who}: the full-sample S is addition 5's", len(ref) == 1
                  and abs(o - float(ref.observed.iloc[0])) <= GATE_TOL,
                  f"|difference| {abs(o - float(ref.observed.iloc[0])):.1e}" if len(ref) == 1 else "no row")


def own_is_t(y, PT, cid, sid, emo, po, pb, reps, what):
    """Structural check: the own part is T's R_target from `tds_phase1` on the same draws."""
    obs, _, _ = p1.metrics(y, PT, cid, emo)
    bt, _ = p1.boot(y, PT, cid, sid, emo, reps, np.random.RandomState(SEED))
    w = max(float(np.max(np.abs(obs["R_target"] - po[:, 0]))), float(np.nanmax(np.abs(bt["R_target"] - pb[:, :, 0]))))
    check(f"{what}: the own part equals T's R_target from tds_phase1 on the same draws", w <= GATE_TOL,
          f"max |difference| {w:.1e}")
    return obs


def part2(labels_for, reps, mode):
    out, arrays = [], {}
    rows, emo, cid, sid = A28.vm_rows("evaluation")
    y = labels_for("evaluation", rows)
    names, K = T.VM_CATS, len(T.VM_CATS)
    Psw = np.column_stack([c for enc in ENCODERS for c in read_cols(
        A23P / f"tswap_voicemos_{enc}.csv", rows["wav_id"], "wav_id", [f"T_{nm}" for nm in names])])
    po = np.array(vm_parts(y, emo, Psw, K))
    pb = np.array([vm_parts(y[idx], emo[idx], Psw[idx], K)
                   for idx, _ in A.vm_resamples(sid, cid, reps, np.random.RandomState(SEED))])
    PT = np.column_stack([Psw[np.arange(len(rows)), i * K + emo] for i in range(len(ENCODERS))])
    own_is_t(y, PT, cid, sid, emo, po, pb, reps, "Part 2, evaluation")
    if mode == "score":
        m = pd.read_csv(METRICS)
        ref = [float(m[(m.partition == "evaluation") & (m.encoder == enc) & (m.model == "T")].R_target.iloc[0])
               for enc in ENCODERS]
        w = float(np.max(np.abs(po[:, 0] - ref)))
        check("Part 2, evaluation: the own part is T's R_target in metrics_revision.csv", w <= GATE_TOL,
              f"max |difference| {w:.1e}")
    against_add5("evaluation", po, pb, mode)
    swap_rows("evaluation", po, pb, out, arrays)
    print("  Part 2: evaluation done", flush=True)
    for corpus in A28.CORPORA:
        lab, e, fold, actor, names = A28.acted_rows(corpus)
        y = labels_for(corpus, lab)
        K = len(names)
        Psw = np.column_stack([c for enc in ENCODERS for c in read_cols(
            A23P / f"tswap_{corpus}_{enc}.csv", lab["clip"], "clip", [f"T_{nm}" for nm in names])])
        g = {"emotion": (e, K, X.FOLD_MIN_N)}
        R0, E0 = X.by_fold(y, Psw, g, fold)["emotion"]
        RB, EB = X.fold_boot(y, Psw, g, actor, fold, reps, np.random.RandomState(SEED))["emotion"]

        def fold_parts(R, E):
            res = []
            for i in range(len(ENCODERS)):
                c = list(range(i * K, (i + 1) * K))
                pf = np.array([swap_parts(R[fi][:, c], E[fi]) for fi in range(R.shape[0])])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    res.append([np.nanmean(pf[:, 0]), np.nanmean(pf[:, 1])])
            return res

        po = np.array(fold_parts(R0, E0))
        pb = np.array([fold_parts(RB[b], EB[b]) for b in range(RB.shape[0])])
        against_add5(corpus, po, pb, mode)
        swap_rows(corpus, po, pb, out, arrays)
        print(f"  Part 2: {corpus} done", flush=True)
    return out, arrays


def part3(labels_for, reps, mode):
    out, arrays = [], {}
    rows, emo, cid, sid = A28.vm_rows("development")
    y = labels_for("development", rows)
    names, K = T.VM_CATS, len(T.VM_CATS)
    Psw = np.column_stack([c for enc in ENCODERS for c in read_cols(
        PREDS / f"tswap_dev_{enc}.csv", rows["wav_id"], "wav_id", [f"T_{nm}" for nm in names])])
    po = np.array(vm_parts(y, emo, Psw, K))
    pb = np.array([vm_parts(y[idx], emo[idx], Psw[idx], K)
                   for idx, _ in A.vm_resamples(sid, cid, reps, np.random.RandomState(SEED))])
    # A26's draws: the SSL INT - (U+E) array on the same seed, and the own part against T's R_target there
    Pssl, lab_ssl = A28.cols_a26(rows)
    PT = np.column_stack([Psw[np.arange(len(rows)), i * K + emo] for i in range(len(ENCODERS))])
    Pall = np.column_stack([Pssl, PT])
    obs, _, _ = p1.metrics(y, Pall, cid, emo)
    bt, _ = p1.boot(y, Pall, cid, sid, emo, reps, np.random.RandomState(SEED))
    ssl = np.mean([bt["R_target"][:, lab_ssl.index(f"{enc}->INT")] - bt["R_target"][:, lab_ssl.index(f"{enc}->U+E")]
                   for enc in ENCODERS], 0)
    against(STREAM, "A26|development|R_target, all systems|encoder mean|INT - U+E", ssl, mode, "Part 3, A26's draws")
    nt = Pssl.shape[1]
    w = max(float(np.max(np.abs(obs["R_target"][nt:] - po[:, 0]))),
            float(np.nanmax(np.abs(bt["R_target"][:, nt:] - pb[:, :, 0]))))
    check("Part 3: the own part equals T's R_target from tds_phase1 on A26's draws", w <= GATE_TOL,
          f"max |difference| {w:.1e}")
    tw = max(float(np.max(np.abs(obs["R_target"][lab_ssl.index(f"{enc}->T")] - obs["R_target"][nt + i])))
             for i, enc in enumerate(ENCODERS))
    note(f"Part 3: A26's T and the rebuilt own column give the same development R_target within {tw:.1e}")
    swap_rows("development", po, pb, out, arrays)
    print("  Part 3: development done", flush=True)
    return out, arrays


# Part 4: REC-L' (C by R_target)


def recl2_rows(place, view, O, B, ix, out, arrays):
    """REC-L''s R_target, T - REC-L', INT - REC-L' and REC-L' - REC-L, per encoder and encoder mean."""
    specs = [(RECL2, None)] + [(f"{a} - {RECL2}", (a, RECL2)) for a in ("T", "INT")] + \
        [(f"{RECL2} - REC-L", (RECL2, "REC-L"))]
    for q, pair in specs:
        if pair is None:
            do = [float(O[ix[(enc, RECL2)]]) for enc in ENCODERS]
            db = [B[:, ix[(enc, RECL2)]] for enc in ENCODERS]
        else:
            do = [float(O[ix[(enc, pair[0])]] - O[ix[(enc, pair[1])]]) for enc in ENCODERS]
            db = [B[:, ix[(enc, pair[0])]] - B[:, ix[(enc, pair[1])]] for enc in ENCODERS]
        for who, o, d in list(zip(ENCODERS, do, db)) + [("encoder mean", float(np.mean(do)), np.mean(db, 0))]:
            out.append({"place": place, "view": view, "who": who, "quantity": q, "observed": o, **summary(d)})
            arrays[f"A28.7|{place}|{view}|{who}|{q}"] = np.asarray(d, np.float64)


def part4(labels_for, reps, mode):
    out, arrays = [], {}
    view = "R_target, all systems"
    # VoiceMOS evaluation, on A28's draws
    rows, emo, cid, sid = A28.vm_rows("evaluation")
    y = labels_for("evaluation", rows)
    P, ix = A28.cols_a25("voicemos", rows)
    r2 = [read_cols(PREDS / f"recl2_voicemos_{enc}.csv", rows["wav_id"], "wav_id", ["REC_L2"])[0] for enc in ENCODERS]
    for i, enc in enumerate(ENCODERS):
        ix[(enc, RECL2)] = P.shape[1] + i
    Pall = np.column_stack([P] + r2)
    obs, _, _ = p1.metrics(y, Pall, cid, emo)
    bt, und = p1.boot(y, Pall, cid, sid, emo, reps, np.random.RandomState(SEED))
    O, B = obs["R_target"], bt["R_target"]
    against(STREAM, f"A25.1|evaluation|{view}|encoder mean|T - REC-L",
            np.mean([B[:, ix[(enc, "T")]] - B[:, ix[(enc, "REC-L")]] for enc in ENCODERS], 0), mode,
            "Part 4, evaluation")
    note(f"Part 4, evaluation: {und} undefined correlations")
    recl2_rows("evaluation", view, O, B, ix, out, arrays)
    print("  Part 4: evaluation done", flush=True)
    # the development partition, on A26's draws
    rows, emo, cid, sid = A28.vm_rows("development")
    y = labels_for("development", rows)
    Pssl, lab_ssl = A28.cols_a26(rows)
    ix = {tuple(k.split("->")): i for i, k in enumerate(lab_ssl)}
    extra = []
    for enc in ENCODERS:
        ix[(enc, "REC-L")] = Pssl.shape[1] + len(extra)
        extra += read_cols(ADD5 / "preds" / f"recl_voicemos_{enc}_dev.csv", rows["wav_id"], "wav_id", ["REC_L"])
    for enc in ENCODERS:
        ix[(enc, RECL2)] = Pssl.shape[1] + len(extra)
        extra += read_cols(PREDS / f"recl2_voicemos_{enc}_dev.csv", rows["wav_id"], "wav_id", ["REC_L2"])
    Pall = np.column_stack([Pssl] + extra)
    obs, _, _ = p1.metrics(y, Pall, cid, emo)
    bt, und = p1.boot(y, Pall, cid, sid, emo, reps, np.random.RandomState(SEED))
    O, B = obs["R_target"], bt["R_target"]
    against(STREAM, f"A26|development|{view}|encoder mean|INT - U+E",
            np.mean([B[:, ix[(enc, "INT")]] - B[:, ix[(enc, "U+E")]] for enc in ENCODERS], 0), mode,
            "Part 4, development, A26's draws")
    against(STREAM5, f"A28.5|development|{view}|encoder mean|T - REC-L",
            np.mean([B[:, ix[(enc, "T")]] - B[:, ix[(enc, "REC-L")]] for enc in ENCODERS], 0), mode,
            "Part 4, development, addition 5's REC-L")
    note(f"Part 4, development: {und} undefined correlations")
    recl2_rows("development", view, O, B, ix, out, arrays)
    print("  Part 4: development done", flush=True)
    # the acted corpora, fold-wise, on A28's draws
    for corpus in A28.CORPORA:
        lab, e, fold, actor, names = A28.acted_rows(corpus)
        y = labels_for(corpus, lab)
        P16, ix = A28.cols_a25(corpus, lab)
        r2 = [read_cols(PREDS / f"recl2_{corpus}_{enc}.csv", lab["clip"], "clip", ["REC_L2"])[0] for enc in ENCODERS]
        for i, enc in enumerate(ENCODERS):
            ix[(enc, RECL2)] = P16.shape[1] + i
        Pall = np.column_stack([P16] + r2)
        g = {"emotion": (e, len(names), X.FOLD_MIN_N)}
        R0, E0 = X.by_fold(y, Pall, g, fold)["emotion"]
        RB, EB = X.fold_boot(y, Pall, g, actor, fold, reps, np.random.RandomState(SEED))["emotion"]
        against(STREAM, f"A25.1|{corpus}|fold-wise|encoder mean|T - REC-L",
                np.mean([X.fold_paired(RB, EB, ix[(enc, "T")], ix[(enc, "REC-L")], None) for enc in ENCODERS], 0),
                mode, f"Part 4, {corpus}")
        # REC-L''s own R_target by `fold_mean`, the contrasts fold-paired, as A25 and addition 5 computed them
        do = [float(np.asarray(X.fold_mean(R0, E0, [ix[(enc, RECL2)]])).ravel()[0]) for enc in ENCODERS]
        db = [np.asarray(X.fold_mean(RB, EB, [ix[(enc, RECL2)]]))[:, 0] for enc in ENCODERS]
        for who, o, d in list(zip(ENCODERS, do, db)) + [("encoder mean", float(np.mean(do)), np.mean(db, 0))]:
            out.append({"place": corpus, "view": "fold-wise", "who": who, "quantity": RECL2, "observed": o,
                        **summary(d)})
            arrays[f"A28.7|{corpus}|fold-wise|{who}|{RECL2}"] = np.asarray(d, np.float64)
        for a, b_ in [("T", RECL2), ("INT", RECL2), (RECL2, "REC-L")]:
            do = [float(X.fold_paired(R0, E0, ix[(enc, a)], ix[(enc, b_)], None)) for enc in ENCODERS]
            db = [X.fold_paired(RB, EB, ix[(enc, a)], ix[(enc, b_)], None) for enc in ENCODERS]
            for who, o, d in list(zip(ENCODERS, do, db)) + [("encoder mean", float(np.mean(do)), np.mean(db, 0))]:
                out.append({"place": corpus, "view": "fold-wise", "who": who, "quantity": f"{a} - {b_}",
                            "observed": o, **summary(d)})
                arrays[f"A28.7|{corpus}|fold-wise|{who}|{a} - {b_}"] = np.asarray(d, np.float64)
        print(f"  Part 4: {corpus} done", flush=True)
    return out, arrays


def predict_swap_dev():
    from spl_probe import Probe
    tr, ev, ytr, etr, _ = p2.train_frame()
    rows = a26.dev_rows()
    edev = p1.emo_codes(rows)
    sel = pd.read_csv(A.P2DIR / "linear_selected.csv")
    names = T.VM_CATS
    for enc in ENCODERS:
        out = PREDS / f"tswap_dev_{enc}.csv"
        Ftr, Fev, prescale = A.vm_features(enc)
        alpha = float(sel[(sel.encoder == enc) & (sel.model == "T")].lambda_delta.iloc[0])
        pipe = p2.Pipeline(Ftr, prescale)
        t = Probe("T", pipe(Ftr), np.asarray(ytr, np.float64), etr)
        Xev = pipe(Fev)
        ref = pd.read_csv(A23P / f"tswap_voicemos_{enc}.csv")
        A28.same_ids(ref["wav_id"], ev["wav_id"], f"A23.1 swap {enc}")
        worst = max(float(np.max(np.abs(t.predict(Xev, np.full(len(Xev), j), alpha) - ref[f"T_{nm}"].to_numpy())))
                    for j, nm in enumerate(names))
        check(f"Part 3, {enc}: the rebuilt T heads reproduce A23.1's evaluation swap file (all five columns)",
              worst <= PRED_TOL, f"alpha {alpha:g}, max |difference| {worst:.1e}")
        Xdev = pipe(dev_layer(enc))
        M = np.column_stack([t.predict(Xdev, np.full(len(Xdev), j), alpha) for j in range(len(names))])
        a26t = pd.read_csv(A28.A26D / "preds" / f"{enc}_dev_preds.csv")
        A28.same_ids(a26t["wav_id"], rows["wav_id"], f"A26 {enc}")
        worst = float(np.max(np.abs(M[np.arange(len(rows)), edev] - a26t["T"].to_numpy(np.float64))))
        check(f"Part 3, {enc}: each development utterance's own-emotion column equals A26's T prediction",
              worst <= PRED_TOL, f"max |difference| {worst:.1e}")
        if fails:
            sys.exit("stopped before any development swap column was written")
        if not np.isfinite(M).all():
            sys.exit(f"{enc}: a development swap prediction is not finite")
        pd.DataFrame({"wav_id": rows["wav_id"], **{f"T_{nm}": M[:, j] for j, nm in enumerate(names)}}).to_csv(
            out, index=False, float_format="%.17g")
        note(f"Part 3, {enc}: {len(rows)} x {len(names)} development swap predictions written")


def first_max(mean):
    return max(mean, key=lambda c: mean[c])     # first maximum in grid order


def predict_recl2():
    w = T.Where()
    tr, ev, ytr, etr, folds, eev = T.vm_train()
    Q = T.vm_cat(w, tr)
    rows = a26.dev_rows()
    edev = p1.emo_codes(rows)
    warn = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for enc in ENCODERS:
            Ftr, Fev, prescale = A.vm_features(enc)
            C0 = float(pd.read_csv(A28.A25D / "preds" / f"recl_voicemos_{enc}_selection.csv").C.iloc[0])
            pipe = p2.Pipeline(Ftr, prescale)
            Xtr, Xev = pipe(Ftr), pipe(Fev)

            def read_at(C, Xout, e_out):
                fits = [T.soft_binary(C, Xtr, Q[:, k]) for k in range(Q.shape[1])]
                return np.column_stack([T.binary_proba(f, Xout) for f in fits])[np.arange(len(e_out)), e_out]

            ref = pd.read_csv(A28.A25D / "preds" / f"recl_voicemos_{enc}.csv")
            A28.same_ids(ref["wav_id"], ev["wav_id"], f"A25.1 REC-L {enc}")
            worst = float(np.max(np.abs(read_at(C0, Xev, eev) - ref["REC_L"].to_numpy(np.float64))))
            check(f"Part 4, voicemos {enc}: at the recorded C = {C0:g}, the code reproduces A25.1's evaluation REC-L",
                  worst <= PRED_TOL, f"max |difference| {worst:.1e}")
            if fails:
                sys.exit("stopped before REC-L' was selected")
            scores = {C: [] for C in T.REC_C}
            for a, b in folds:
                pp = p2.Pipeline(Ftr[a], prescale)
                Xa, Xb = pp(Ftr[a]), pp(Ftr[b])
                for C in T.REC_C:
                    fits = [T.soft_binary(C, Xa, Q[a, k]) for k in range(Q.shape[1])]
                    s = np.column_stack([T.binary_proba(f, Xb) for f in fits])[np.arange(len(b)), etr[b]]
                    scores[C].append(p1.r_target_1(ytr[b], s, etr[b]))
            mean = {C: float(np.nanmean(v)) for C, v in scores.items()}
            C1 = first_max(mean)
            note(f"Part 4, voicemos {enc}: R_target selects C = {C1:g} (cross-entropy chose {C0:g}); mean held-out "
                 f"R_target by C: " + ", ".join(f"{c:g}: {v:.4f}" for c, v in mean.items()))
            pd.DataFrame({"wav_id": ev["wav_id"], "REC_L2": read_at(C1, Xev, eev)}).to_csv(
                PREDS / f"recl2_voicemos_{enc}.csv", index=False, float_format="%.17g")
            pd.DataFrame({"wav_id": rows["wav_id"], "REC_L2": read_at(C1, pipe(dev_layer(enc)), edev)}).to_csv(
                PREDS / f"recl2_voicemos_{enc}_dev.csv", index=False, float_format="%.17g")
            pd.DataFrame([{"fold": "all", "C_cross_entropy": C0, "C": C1,
                           **{f"r_target_C={c:g}": v for c, v in mean.items()}}]).to_csv(
                PREDS / f"recl2_voicemos_{enc}_selection.csv", index=False, float_format="%.17g")
        for corpus in A28.CORPORA:
            lab, y, e, fold, _, names = A.ext_rows(w.a23, corpus)
            Q2, _, _ = T.response_shares(w, corpus, lab, names)
            y = np.asarray(y, np.float64)
            for enc in ENCODERS:
                F, prescale, _ = X.features(enc, corpus, lab["clip"])
                saved = pd.read_csv(A28.A25D / "preds" / f"recl_{corpus}_{enc}_selection.csv")
                ref = pd.read_csv(A28.A25D / "preds" / f"recl_{corpus}_{enc}.csv")
                A28.same_ids(ref["clip"], lab["clip"], f"A25.1 REC-L {corpus} {enc}")
                outer = []
                for f in sorted(set(fold)):
                    tr_, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                    pipe = p2.Pipeline(F[tr_], prescale)
                    outer.append((f, tr_, te, pipe(F[tr_]), pipe(F[te])))

                def at(C, tr_, te, Xtr_, Xte_):
                    P = T.multinomial_proba(T.soft_multinomial(C, Xtr_, Q2[tr_]), Xte_, Q2.shape[1])
                    return A.rec_score(P[:, :len(names)], e[te], names)

                score0 = np.full(len(lab), np.nan)
                for f, tr_, te, Xtr_, Xte_ in outer:
                    score0[te] = at(float(saved[saved.fold == f].C.iloc[0]), tr_, te, Xtr_, Xte_)
                worst = float(np.max(np.abs(score0 - ref["REC_L"].to_numpy(np.float64))))
                check(f"Part 4, {corpus} {enc}: at the recorded C, the code reproduces A25.1's held-out REC-L in "
                      "every outer fold", worst <= PRED_TOL, f"max |difference| {worst:.1e}")
                if fails:
                    sys.exit("stopped before REC-L' was selected")
                score1, sel = np.full(len(lab), np.nan), []
                for f, tr_, te, Xtr_, Xte_ in outer:
                    splits = [(tr_[fold[tr_] != g], tr_[fold[tr_] == g]) for g in sorted(set(fold[tr_]))]
                    scores = {C: [] for C in T.REC_C}
                    for a, b in splits:
                        pp = p2.Pipeline(F[a], prescale)
                        Xa, Xb = pp(F[a]), pp(F[b])
                        for C in T.REC_C:
                            P = T.multinomial_proba(T.soft_multinomial(C, Xa, Q2[a]), Xb, Q2.shape[1])
                            scores[C].append(p1.r_target_1(y[b], A.rec_score(P[:, :len(names)], e[b], names), e[b]))
                    mean = {C: float(np.nanmean(v)) for C, v in scores.items()}
                    C1 = first_max(mean)
                    score1[te] = at(C1, tr_, te, Xtr_, Xte_)
                    sel.append({"fold": int(f), "C_cross_entropy": float(saved[saved.fold == f].C.iloc[0]), "C": C1,
                                **{f"r_target_C={c:g}": v for c, v in mean.items()}})
                if not np.isfinite(score1).all():
                    sys.exit(f"REC-L' {corpus} {enc}: a held-out score is missing")
                lab[["clip", "actor", "fold", "emotion"]].assign(REC_L2=score1).to_csv(
                    PREDS / f"recl2_{corpus}_{enc}.csv", index=False, float_format="%.17g")
                pd.DataFrame(sel).to_csv(PREDS / f"recl2_{corpus}_{enc}_selection.csv", index=False,
                                         float_format="%.17g")
                note(f"Part 4, {corpus} {enc}: R_target selects C = {[s['C'] for s in sel]} (cross-entropy chose "
                     f"{[s['C_cross_entropy'] for s in sel]})")
        warn = sum("converge" in str(c.message).lower() for c in caught)
    note(f"Part 4: {warn} convergence warnings")


def run_predict():
    require_frozen()
    PREDS.mkdir(parents=True, exist_ok=True)
    if any(PREDS.glob("*.csv")):
        sys.exit("refused: predictions exist; `predict` runs once")
    t0 = time.time()
    predict_swap_dev()
    predict_recl2()
    note(f"run time {time.time() - t0:.0f} s")
    L = ["# A28 addition 7: the development swap columns and REC-L' (C by R_target)\n",
         "Generated by `src/tds_a28_add7.py predict`. No evaluation or development label was read. REC-L' selection "
         "read training EMOS and, inside each outer fold, the training actors' rates (A22's nested design).\n",
         *lines, "", "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED") + "**"]
    PREDICT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def compute(labels_for, reps, mode):
    t0 = time.time()
    g1, arr1 = part1(labels_for, reps, mode)
    print(f"  Part 1 done ({time.time() - t0:.0f} s)", flush=True)
    s2, arr2 = part2(labels_for, reps, mode)
    print(f"  Part 2 done ({time.time() - t0:.0f} s)", flush=True)
    s3, arr3 = part3(labels_for, reps, mode)
    print(f"  Part 3 done ({time.time() - t0:.0f} s)", flush=True)
    r4, arr4 = part4(labels_for, reps, mode)
    print(f"  Part 4 done ({time.time() - t0:.0f} s)", flush=True)
    return g1, pd.DataFrame(s2 + s3), pd.DataFrame(r4), {**arr1, **arr2, **arr3, **arr4}, time.time() - t0


def write_outputs(folder, prefix, g1, sw, r4, arrays):
    folder.mkdir(parents=True, exist_ok=True)
    g1.to_csv(folder / f"{prefix}replay_sd.csv", index=False, float_format="%.17g")
    sw.to_csv(folder / f"{prefix}swap_parts.csv", index=False, float_format="%.17g")
    r4.to_csv(folder / f"{prefix}recl_rtarget.csv", index=False, float_format="%.17g")
    np.savez_compressed(folder / f"{prefix}bootstrap_contrasts.npz", **arrays)


def report(g1, sw, r4):
    f = lambda v: f"{v:+.4f}"
    L = ["Part 1, A27 Block 3A with its bootstrap SD (INT - (U+E)):\n",
         "| partition | statistic | who | estimate (SD) | 95% percentile | gate |", "|---|---|---|---:|---|---|"]
    for r in g1.itertuples():
        L.append(f"| {r.place} | {r.view} | {r.who} | {f(r.observed)} ({r.boot_sd:.4f}) | [{f(r.lo95)}, {f(r.hi95)}] | "
                 f"{'pass' if r.gate_pass else 'FAIL'} |")
    L += ["", "Parts 2 and 3, the T read-out swap split into own and other read-outs (S = own - other):\n",
          "| set | who | quantity | estimate (SD) | 95% percentile |", "|---|---|---|---:|---|"]
    for r in sw.itertuples():
        L.append(f"| {r.place} | {r.who} | {r.quantity} | {f(r.observed)} ({r.boot_sd:.4f}) | "
                 f"[{f(r.lo95)}, {f(r.hi95)}] |")
    L += ["", "Part 4, REC-L' (C chosen by held-out R_target):\n",
          "| set | who | quantity | estimate (SD) | 95% percentile |", "|---|---|---|---:|---|"]
    for r in r4.itertuples():
        L.append(f"| {r.place} | {r.who} | {r.quantity} | {f(r.observed)} ({r.boot_sd:.4f}) | "
                 f"[{f(r.lo95)}, {f(r.hi95)}] |")
    return L


def run_freeze():
    text = ADDITION7.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION7)} is not frozen")
    if text.splitlines()[0].encode("utf-8") in A28.LOG.read_bytes():
        print(f"already in the log: {rel(ADDITION7)}")
        return 0
    A28.append_log(text)
    print(f"appended {rel(ADDITION7)} to {rel(A28.LOG)}")
    return 0


def run_dryrun():
    require_frozen()
    if "ALL CHECKS PASSED" not in (PREDICT_MD.read_text("utf-8") if PREDICT_MD.exists() else ""):
        sys.exit("refused: run `predict` first, and it must pass")
    DRY.mkdir(parents=True, exist_ok=True)
    g1, sw, r4, arrays, secs = compute(memo(lambda name, rows: synthetic_labels(name, len(rows))), REPS, "dryrun")
    write_outputs(DRY, "dryrun_", g1, sw, r4, arrays)
    note(f"run time {secs:.0f} s at B = {REPS}")
    L = [f"# A28 addition 7: dry run on synthetic labels (B = {REPS})\n",
         "Generated by `src/tds_a28_add7.py dryrun`. No evaluation, development or acted-corpus label was read "
         "(seeds 43 to 46), so the values below mean nothing and must not match the archive.\n", *lines, "",
         *report(g1, sw, r4), "",
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails)) + "**"]
    (DRY / "DRYRUN_A28_ADD7.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def hashed_files():
    src = ROOT / "src"
    files = [ADDITION7, src / "tds_a28_add7.py", src / "tds_a28.py", src / "tds_a27.py", src / "tds_a25.py",
             *[src / f for f in ("tds_a23.py", "tds_external.py", "tds_phase1.py", "tds_phase2.py", "tds_a26.py",
                                 "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")],
             A28.PROBE / "train_rows.csv", A28.PROBE / "eval_rows.csv", A28.A26D / "dev_rows.csv", A28.DEV_LABELS,
             a27.TRACK / "metadata.csv", a27.EVAL_KIT / "metadata.csv", B3A_CON, B3A_COV, STREAM,
             A28.RESULTS / "bootstrap_sd.csv", METRICS, STREAM5, REPLAY5, A.P2DIR / "pipeline.json",
             A.P2DIR / "linear_selected.csv", T.WORKDIR / "utt_table.csv", PREDICT_MD]
    for enc in ENCODERS:
        files += [A28.P2 / "preds" / f"{enc}_preds.csv", A28.A26D / "preds" / f"{enc}_dev_preds.csv",
                  a26.FEATS / f"{enc}_dev.npy", ADD5 / "preds" / f"recl_voicemos_{enc}_dev.csv",
                  PREDS / f"tswap_dev_{enc}.csv", PREDS / f"recl2_voicemos_{enc}.csv",
                  PREDS / f"recl2_voicemos_{enc}_dev.csv", PREDS / f"recl2_voicemos_{enc}_selection.csv"]
        for name in ["voicemos", *A28.CORPORA]:
            files += [A28.A25D / "preds" / f"recl_{name}_{enc}.csv", A28.A25D / "preds" / f"recl_{name}_{enc}_selection.csv",
                      A28.FIN / "preds" / f"rec_{name}_{enc}.csv", A23P / f"tswap_{name}_{enc}.csv"]
        for c in A28.CORPORA:
            files += [X.P4 / "preds" / f"{c}_{enc}_linear.csv", PREDS / f"recl2_{c}_{enc}.csv",
                      PREDS / f"recl2_{c}_{enc}_selection.csv"]
    files += [A28.A25D / "preds" / f"egemaps_{n}_linear.csv" for n in ["voicemos", *A28.CORPORA]]
    files += [X.P3 / "labels" / f"labels_{c}.csv" for c in A28.CORPORA]
    return files + sorted(DRY.glob("*"))


def run_hash():
    require_frozen()
    report_ = DRY / "DRYRUN_A28_ADD7.md"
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
    L = [f"## A28 addition 7 hashes, written {stamp} before `score`\n",
         f"SHA-256 of the {len(table_)} files addition 7's `score` reads or rests on: the addition, its scorer, the "
         "hashed modules they import, the row, transcript and label files, A27's Block 3A results, the replicate "
         "arrays of A28 and addition 5, the prediction files (A21, A22, A23, A25, A26, addition 5 and the new "
         "development swap columns and REC-L') and the B = 4000 dry run. The "
         f"{sum(k in a28 for k in table_)} files A28 also hashed still have A28's hashes. `score` refuses if any file "
         "changes.\n", "| file | SHA-256 |", "|---|---|", *[f"| `{k}` | `{v}` |" for k, v in table_.items()]]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    A28.append_log("\n".join(L))
    print(f"hashed {len(table_)} files; wrote {rel(HASHES_MD)} and appended it to the amendment log")
    return 0


def run_score(before_audit):
    require_frozen()
    if LOCK.exists():
        sys.exit(f"refused: {rel(LOCK)} exists; addition 7's score runs once")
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
    LOCK.write_text(f"A28 addition 7 score started {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                    f"before audit: {before_audit}\n", encoding="utf-8")
    g1, sw, r4, arrays, secs = compute(memo(A28.real_labels), REPS, "score")
    stamp, ok = time.strftime("%Y-%m-%d %H:%M"), not fails
    RESULTS.mkdir(parents=True, exist_ok=True)
    L = [f"## A28 addition 7 outcome -- {stamp}\n",
         f"`src/tds_a28_add7.py score` ran once ({secs:.0f} s; before the human audit: {before_audit}). It read the "
         "evaluation labels, the acted-corpus labels and, for the tenth time, the development labels. "
         f"{'Every' if ok else 'NOT every'} check passed.\n", *lines, ""]
    if ok:
        write_outputs(RESULTS, "", g1, sw, r4, arrays)
        L += ["Post hoc. Full-sample estimate (paired bootstrap SD) and 95% percentile interval, B = 4,000.\n",
              *report(g1, sw, r4), ""]
    text = "\n".join(L)
    (RESULTS / "A28_ADD7_RESULTS.md").write_text(text + "\n", encoding="utf-8")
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
