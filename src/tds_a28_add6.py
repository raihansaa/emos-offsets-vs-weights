"""A28 addition 6 (post hoc): nested cross-validation on the training data, holding out systems and transcripts.

Protocol: outputs/revision/a28/A28_addition6.md. Crosses A21's five system folds with five transcript groups; in each
of the 25 blocks it reselects on the block's training rows everything A21 selected (layer, scaling, penalties) and
REC-L's C, refits, and scores R_target on the held-out systems' rows that use the held-out transcripts.

    python -X utf8 -I src/tds_a28_add6.py freeze    # append the frozen addition 6 to the log
    python -X utf8 -I src/tds_a28_add6.py gate      # the selection code reproduces A21's and A25.1's records
    python -X utf8 -I src/tds_a28_add6.py dryrun    # block (0, 0) on synthetic labels, with timing
    python -X utf8 -I src/tds_a28_add6.py hash      # SHA-256 of every input, code file, gate and dry-run output
    python -X utf8 -I src/tds_a28_add6.py score --before-audit   # once; hours of CPU

Reads training labels only. `score` refuses to run twice or if a hashed file has changed.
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
from sklearn.model_selection import GroupKFold  # noqa: E402

import tds_a25 as T  # noqa: E402
import tds_a27 as a27  # noqa: E402
import tds_a28 as A28  # noqa: E402
import tds_external as X  # noqa: E402
import tds_phase1 as p1  # noqa: E402
import tds_phase2 as p2  # noqa: E402
from spl_audit import interval  # noqa: E402

ADDITION6 = A28.OUT / "A28_addition6.md"
OUT = A28.OUT / "addition6"
DRY, RESULTS = OUT / "dryrun", OUT / "results"
GATE_MD = OUT / "GATE_A28_ADD6.md"
HASHES_MD, HASHES_JSON, LOCK = OUT / "HASHES_A28_ADD6.md", OUT / "hashes_a28_add6.json", OUT / "score.lock"
SEL21, PSEL21, CHOSEN21 = p2.OUT / "linear_selection.csv", p2.OUT / "pipeline_selection.csv", p2.OUT / "linear_selected.csv"

# Frozen by A28 addition 6.
REPS, SEED, DRY_REPS, DRY_SEED = 4000, 0, 200, 52
N_TGROUPS, N_INNER, MIN_N, TOL = 5, 4, 30, 1e-9
MODELS = ["U", "U+E", "T", "INT", "REC-L"]
PAIRS = [("INT", "U+E"), ("T", "U+E"), ("INT", "T"), ("T", "REC-L"), ("INT", "REC-L")]

check, note, lines, fails, rel, sha256 = A28.check, A28.note, A28.lines, A28.fails, A28.rel, A28.sha256
ENCODERS = A28.ENCODERS
QUANTS = MODELS + [f"{a} - {b}" for a, b in PAIRS]


def require_frozen():
    text = ADDITION6.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION6)} is not frozen")
    if text.splitlines()[0].encode("utf-8") not in A28.LOG.read_bytes():
        sys.exit(f"refused: {rel(ADDITION6)} is not in the amendment log; run `freeze` first")


def features(enc):
    """A21's training dump, (rows, 14 layers, 1536), in the row order of `train_rows.csv`."""
    return np.load(p2.FEAT / f"{enc}_train.npy")


def blocks(tr, folds):
    text = a27.transcripts()
    t = tr["wav_id"].map(text)
    if t.isna().any():
        sys.exit("a training row has no transcript")
    texts = np.array(sorted(t.unique()))
    tg = {s: k for k, (_, te) in enumerate(GroupKFold(n_splits=N_TGROUPS).split(texts, groups=texts)) for s in texts[te]}
    g = t.map(tg).to_numpy()
    system = tr["system"].to_numpy()
    out = []
    for i, (_, b) in enumerate(folds):
        held = np.isin(system, np.unique(system[b]))
        for k in range(N_TGROUPS):
            out.append({"block": f"{i}.{k}", "systems": sorted(np.unique(system[b])),
                        "train": np.flatnonzero(~held & (g != k)), "test": np.flatnonzero(held & (g == k))})
    return out


def inner_splits(rows, system):
    """`GroupKFold(4)` by system over a block's training rows, as index pairs into all rows."""
    return [(rows[a], rows[b]) for a, b in GroupKFold(n_splits=N_INNER).split(rows, rows, system[rows])]


def select_layer(Fe, y, e, splits):
    """`tds_phase2.run_select` on the given splits: U+E's best lambda per (layer, scaling), first maximum."""
    rows, best = [], {}
    for li, name in enumerate(p2.LAYERS):
        F = Fe[:, li]
        for prescale in p2.PRESCALE:
            held = {lw: [] for lw in p2.LAMBDA_W2}
            for a, b in splits:
                pipe = p2.Pipeline(F[a], prescale)
                w, Xb = p1.Within(pipe(F[a]), y[a], e[a]), pipe(F[b])
                for lw in p2.LAMBDA_W2:
                    held[lw].append(p1.r_target_1(y[b], w.predict(Xb, e[b], [w.ue_coef(lw)] * p1.K), e[b]))
            mean = {lw: float(np.nanmean(v)) for lw, v in held.items()}
            lw = p2.first_max(mean)
            best[(name, prescale)] = mean[lw]
            rows.append({"layer": name, "prescale": prescale, "lambda_w": lw, "cv_r_target_ue": mean[lw]})
    name, prescale = p2.first_max(best)
    return name, prescale, pd.DataFrame(rows)


def select_penalties(F, prescale, y, e, splits):
    """`tds_phase2.run_fit`'s linear selection on the given splits: every candidate, `tds_phase1.choose`."""
    rows = []
    for fold, (a, b) in enumerate(splits):
        pipe = p2.Pipeline(F[a], prescale)
        fit, Xb = p1.Fitted(pipe(F[a]), y[a], e[a]), pipe(F[b])
        for cand, (model, lw, ld, p) in enumerate(p2.candidates(fit, Xb, e[b])):
            rows.append({"fold": fold, "cand": cand, "model": model, "lambda_w": lw, "lambda_delta": ld,
                         "r_target": p1.r_target_1(y[b], p, e[b])})
    cv = pd.DataFrame(rows)
    return cv, {m: p1.choose(cv, m, "r_target") for m in p1.LINEAR}


def fit_block(Fe, y, e, Q, system, blk, enc, events):
    splits = inner_splits(blk["train"], system)
    name, prescale, lay = select_layer(Fe, y, e, splits)
    F = Fe[:, p2.LAYERS.index(name)]
    cv, chosen = select_penalties(F, prescale, y, e, splits)
    tr_, te = blk["train"], blk["test"]
    pipe = p2.Pipeline(F[tr_], prescale)
    Xtr, Xte = pipe(F[tr_]), pipe(F[te])
    final = p1.Fitted(Xtr, y[tr_], e[tr_])
    pred = {m: final.predict(m, c.lambda_w, c.lambda_delta, Xte, e[te]) for m, c in chosen.items()}
    C, _ = T.select_binary(F, Q, splits, prescale, events, {"corpus": "voicemos", "encoder": enc, "fold": blk["block"]})
    fits = [T.soft_binary(C, Xtr, Q[tr_, k]) for k in range(Q.shape[1])]
    pred["REC-L"] = np.column_stack([T.binary_proba(f, Xte) for f in fits])[np.arange(len(te)), e[te]]
    sel = {"block": blk["block"], "encoder": enc, "layer": name, "prescale": prescale, "C": C,
           **{f"{m} {k}": getattr(c, k) for m, c in chosen.items() for k in ("lambda_w", "lambda_delta")}}
    return pred, sel, lay.assign(block=blk["block"], encoder=enc), cv.assign(block=blk["block"], encoder=enc)


def values(y, e, P):
    """Every quantity for one set of rows: R_target per column, then the paired contrasts, per encoder."""
    R, E = X.per_group(y, P, e, p1.K, MIN_N)
    out = np.full((len(ENCODERS), len(QUANTS)), np.nan)
    with np.errstate(invalid="ignore"):
        for i in range(len(ENCODERS)):
            col = {m: i * len(MODELS) + j for j, m in enumerate(MODELS)}
            for j, m in enumerate(MODELS):
                v = R[E, col[m]]
                out[i, j] = np.nanmean(v) if np.isfinite(v).any() else np.nan
            for j, (a, b) in enumerate(PAIRS):
                d = R[E, col[a]] - R[E, col[b]]
                out[i, len(MODELS) + j] = np.nanmean(d) if np.isfinite(d).any() else np.nan
    return out


def run(y, Q, tr, which, reps, seed):
    """Fit the chosen blocks for both encoders, score them, and bootstrap within held-out systems."""
    _, _, _, e, folds = p2.train_frame()
    system = tr["system"].to_numpy()
    bl = [b for b in blocks(tr, folds) if which is None or b["block"] in which]
    preds = {b["block"]: {} for b in bl}
    sels, lays, cvs, events, t0 = [], [], [], [], time.time()
    for enc in ENCODERS:
        Fe = features(enc)
        for b in bl:
            t1 = time.time()
            pred, sel, lay, cv = fit_block(Fe, y, e, Q, system, b, enc, events)
            preds[b["block"]][enc] = pred
            sels.append({**sel, "seconds": time.time() - t1})
            lays.append(lay)
            cvs.append(cv)
            print(f"  {enc} block {b['block']}: {sel['layer']}, prescale={sel['prescale']}, C={sel['C']:g} "
                  f"[{time.time() - t1:.0f} s; {time.time() - t0:.0f} s in all]", flush=True)
        del Fe
    fit_secs = time.time() - t0
    rng = np.random.RandomState(seed)
    obs, boot, t2 = [], [], time.time()
    for b in bl:
        te = b["test"]
        P = np.column_stack([preds[b["block"]][enc][m] for enc in ENCODERS for m in MODELS])
        yt, et, st = y[te], e[te], system[te]
        obs.append(values(yt, et, P))
        rows_of = [np.flatnonzero(st == s) for s in b["systems"]]
        bb = np.empty((reps, len(ENCODERS), len(QUANTS)))
        for r in range(reps):
            idx = np.concatenate([g[rng.randint(0, len(g), len(g))] for g in rows_of])
            bb[r] = values(yt[idx], et[idx], P[idx])
        boot.append(bb)
    obs, boot = np.array(obs), np.stack(boot, 1)               # (blocks, enc, q) and (reps, blocks, enc, q)
    test_rows = pd.concat([pd.DataFrame({"block": b["block"], "wav_id": tr["wav_id"].iloc[b["test"]].to_numpy(),
                                         **{f"{enc} {m}": preds[b["block"]][enc][m] for enc in ENCODERS
                                            for m in MODELS}}) for b in bl])
    return {"blocks": bl, "obs": obs, "boot": boot, "sels": pd.DataFrame(sels), "lays": pd.concat(lays),
            "cvs": pd.concat(cvs), "events": len(events), "fit_secs": fit_secs, "boot_secs": time.time() - t2,
            "test_rows": test_rows}


def summarize(res):
    """Mean over blocks (per encoder, then the encoder mean), the SD over blocks, and the bootstrap of the mean."""
    rows, arrays = [], {}
    with np.errstate(invalid="ignore"):
        for qi, q in enumerate(QUANTS):
            for wi, who in enumerate(ENCODERS + ["encoder mean"]):
                if who == "encoder mean":
                    per_block = np.nanmean(res["obs"][:, :, qi], 1)
                    d = np.nanmean(np.nanmean(res["boot"][:, :, :, qi], 1), 1)
                else:
                    per_block = res["obs"][:, wi, qi]
                    d = np.nanmean(res["boot"][:, :, wi, qi], 1)
                f = d[np.isfinite(d)]
                mean, lo, hi, frac, n = interval(d) if len(f) > 1 else (np.nan,) * 4 + (0,)
                rows.append({"who": who, "quantity": q, "observed": float(np.nanmean(per_block)),
                             "sd_over_blocks": float(np.nanstd(per_block, ddof=1)), "blocks": int(np.isfinite(per_block).sum()),
                             "boot_mean": mean, "boot_sd": float(np.std(f, ddof=1)) if len(f) > 1 else np.nan,
                             "lo95": lo, "hi95": hi, "frac_positive": frac, "valid_reps": int(n)})
                arrays[f"A28.6|training, held-out systems x transcripts|{who}|{q}"] = d
    per = [{"block": b["block"], "encoder": enc, "quantity": q, "value": res["obs"][bi, ei, qi]}
           for bi, b in enumerate(res["blocks"]) for ei, enc in enumerate(ENCODERS) for qi, q in enumerate(QUANTS)]
    return pd.DataFrame(rows), pd.DataFrame(per), arrays


def run_freeze():
    text = ADDITION6.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION6)} is not frozen")
    if text.splitlines()[0].encode("utf-8") in A28.LOG.read_bytes():
        print(f"already in the log: {rel(ADDITION6)}")
        return 0
    A28.append_log(text)
    print(f"appended {rel(ADDITION6)} to {rel(A28.LOG)}")
    return 0


def run_gate():
    require_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    tr, _, y, e, folds = p2.train_frame()
    Q = T.vm_cat(T.Where(), tr)
    psel, lsel, chosen = pd.read_csv(PSEL21), pd.read_csv(SEL21), pd.read_csv(CHOSEN21)
    cfg = json.loads((p2.OUT / "pipeline.json").read_text("utf-8"))
    t0 = time.time()
    for enc in ENCODERS:
        Fe = features(enc)
        name, prescale, lay = select_layer(Fe, y, e, folds)
        ref = psel[psel.encoder == enc].set_index(["layer", "prescale"])
        worst = max(abs(r.cv_r_target_ue - ref.at[(r.layer, r.prescale), "cv_r_target_ue"]) for r in lay.itertuples())
        same_lw = all(r.lambda_w == ref.at[(r.layer, r.prescale), "lambda_w"] for r in lay.itertuples())
        check(f"gate 1, {enc}: the layer-and-scaling scores and lambdas are A21's (pipeline_selection.csv)",
              worst <= TOL and same_lw, f"max |difference| {worst:.1e}")
        check(f"gate 1, {enc}: the chosen layer and scaling are A21's", (name, prescale) ==
              (cfg[enc]["layer"], cfg[enc]["prescale"]), f"{name}, prescale={prescale}")
        F = Fe[:, p2.LAYERS.index(cfg[enc]["layer"])]
        cv, ch = select_penalties(F, cfg[enc]["prescale"], y, e, folds)
        ref = lsel[lsel.encoder == enc].set_index(["fold", "cand"])["r_target"]
        worst = float(np.nanmax(np.abs(cv.set_index(["fold", "cand"])["r_target"] - ref.loc[cv.set_index(["fold", "cand"]).index])))
        check(f"gate 2, {enc}: every training-fold held-out R_target is A21's (linear_selection.csv)", worst <= TOL,
              f"{len(cv)} rows, max |difference| {worst:.1e}")
        cs = chosen[chosen.encoder == enc].set_index("model")
        same = all(ch[m].lambda_w == cs.at[m, "lambda_w"] and (ch[m].lambda_delta == cs.at[m, "lambda_delta"] or
                   (np.isnan(ch[m].lambda_delta) and np.isnan(cs.at[m, "lambda_delta"]))) for m in p1.LINEAR)
        check(f"gate 2, {enc}: the chosen penalties are A21's (linear_selected.csv)", same, "")
        C, _ = T.select_binary(F, Q, folds, cfg[enc]["prescale"], [], {"corpus": "voicemos", "encoder": enc,
                                                                       "fold": "all"})
        C0 = float(pd.read_csv(A28.A25D / "preds" / f"recl_voicemos_{enc}_selection.csv").C.iloc[0])
        check(f"gate 3, {enc}: REC-L's cross-entropy selection returns A25.1's C", C == C0, f"C = {C:g}")
        del Fe
        print(f"  gate: {enc} done [{time.time() - t0:.0f} s]", flush=True)
    note(f"run time {time.time() - t0:.0f} s")
    L = ["# A28 addition 6: gates\n", "Generated by `src/tds_a28_add6.py gate`. Training labels only; every check "
         "reproduces an archived value (A21's selection tables, A25.1's C).\n", *lines, "",
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED") + "**"]
    GATE_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def run_dryrun():
    require_frozen()
    if "ALL CHECKS PASSED" not in (GATE_MD.read_text("utf-8") if GATE_MD.exists() else ""):
        sys.exit("refused: run `gate` first, and it must pass")
    DRY.mkdir(parents=True, exist_ok=True)
    tr, _, y_real, _, _ = p2.train_frame()
    y = np.random.RandomState(DRY_SEED).choice(y_real, len(y_real))        # synthetic, independent of the audio
    Q = T.vm_cat(T.Where(dry=True), tr)                                     # A25's synthetic category rates
    res = run(y, Q, tr, {"0.0"}, DRY_REPS, SEED)
    s, per, _ = summarize(res)
    ok = bool(np.isfinite(res["test_rows"].drop(columns=["block", "wav_id"]).to_numpy()).all())
    check("dry run: block (0, 0) ran every step for both encoders, and every test prediction is finite", ok,
          f"{len(res['test_rows'])} test rows")
    block = res["fit_secs"]
    boot_full = res["boot_secs"] * (REPS / DRY_REPS) * 25
    note(f"block (0, 0) took {block:.0f} s to fit for both encoders; the bootstrap of one block at B = {DRY_REPS} "
         f"took {res['boot_secs']:.0f} s")
    note(f"estimated full run: 25 blocks x {block:.0f} s + bootstrap {boot_full:.0f} s = about "
         f"{(25 * block + boot_full) / 3600:.1f} hours")
    s.to_csv(DRY / "dryrun_summary.csv", index=False, float_format="%.17g")
    res["sels"].to_csv(DRY / "dryrun_selections.csv", index=False, float_format="%.17g")
    L = ["# A28 addition 6: dry run and timing (block (0, 0), synthetic labels)\n",
         "Generated by `src/tds_a28_add6.py dryrun`. Synthetic training EMOS (seed 52) and synthetic category rates, so "
         "the values mean nothing.\n", *lines, "",
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED") + "**"]
    (DRY / "DRYRUN_A28_ADD6.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def hashed_files():
    src = ROOT / "src"
    files = [ADDITION6, src / "tds_a28_add6.py", src / "tds_a28.py", src / "tds_a27.py", src / "tds_a25.py",
             *[src / f for f in ("tds_a23.py", "tds_external.py", "tds_phase1.py", "tds_phase2.py", "tds_a26.py",
                                 "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")],
             A28.PROBE / "train_rows.csv", a27.TRACK / "metadata.csv", a27.EVAL_KIT / "metadata.csv",
             T.WORKDIR / "utt_table.csv", SEL21, PSEL21, CHOSEN21, p2.OUT / "pipeline.json", GATE_MD,
             *[p2.FEAT / f"{enc}_train.npy" for enc in ENCODERS],
             *[A28.A25D / "preds" / f"recl_voicemos_{enc}_selection.csv" for enc in ENCODERS]]
    return files + sorted(DRY.glob("*"))


def run_hash():
    require_frozen()
    report_ = DRY / "DRYRUN_A28_ADD6.md"
    if not report_.exists() or "ALL CHECKS PASSED" not in report_.read_text("utf-8"):
        sys.exit("refused: the dry run has not passed")
    missing = [rel(p) for p in hashed_files() if not Path(p).exists()]
    if missing:
        sys.exit(f"refused: files to hash are missing: {missing}")
    table_ = {rel(p): sha256(p) for p in hashed_files()}
    stamp = time.strftime("%Y-%m-%d %H:%M")
    HASHES_JSON.write_text(json.dumps(table_, indent=1), encoding="utf-8")
    L = [f"## A28 addition 6 hashes, written {stamp} before `score`\n",
         f"SHA-256 of the {len(table_)} files addition 6's `score` reads or rests on: the addition, its scorer, the "
         "hashed modules they import, the training rows, transcripts and category rates, A21's frozen training "
         "features and selection tables, A25.1's REC-L selections, the gate report and the dry run. `score` refuses "
         "if any file changes.\n", "| file | SHA-256 |", "|---|---|", *[f"| `{k}` | `{v}` |" for k, v in table_.items()]]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    A28.append_log("\n".join(L))
    print(f"hashed {len(table_)} files; wrote {rel(HASHES_MD)} and appended it to the amendment log")
    return 0


def run_score(before_audit):
    require_frozen()
    if LOCK.exists():
        sys.exit(f"refused: {rel(LOCK)} exists; addition 6's score runs once")
    if not HASHES_JSON.exists():
        sys.exit("refused: run `hash` first")
    if "Status: NOT STARTED" in A28.AUDIT_FORM.read_text(encoding="utf-8") and not before_audit:
        sys.exit("refused: the human audit form says NOT STARTED; pass --before-audit, which the outcome records")
    table_ = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    changed = [k for k, v in table_.items() if sha256(ROOT / k) != v]
    if changed:
        sys.exit(f"refused: {len(changed)} hashed files changed: {changed[:5]}")
    if HASHES_MD.read_text(encoding="utf-8").strip() not in A28.LOG.read_text(encoding="utf-8").replace("\r\n", "\n"):
        sys.exit("refused: the hash table does not stand in the amendment log")
    LOCK.write_text(f"A28 addition 6 score started {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                    f"before audit: {before_audit}\n", encoding="utf-8")
    tr, _, y, _, _ = p2.train_frame()
    Q = T.vm_cat(T.Where(), tr)
    res = run(y, Q, tr, None, REPS, SEED)
    s, per, arrays = summarize(res)
    RESULTS.mkdir(parents=True, exist_ok=True)
    s.to_csv(RESULTS / "summary.csv", index=False, float_format="%.17g")
    per.to_csv(RESULTS / "block_values.csv", index=False, float_format="%.17g")
    res["sels"].to_csv(RESULTS / "selections.csv", index=False, float_format="%.17g")
    res["lays"].to_csv(RESULTS / "layer_selection.csv", index=False, float_format="%.17g")
    res["cvs"].to_csv(RESULTS / "penalty_selection.csv", index=False, float_format="%.17g")
    res["test_rows"].to_csv(RESULTS / "test_predictions.csv", index=False, float_format="%.17g")
    np.savez_compressed(RESULTS / "bootstrap.npz", **arrays)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    f = lambda v: f"{v:+.4f}"
    L = [f"## A28 addition 6 outcome -- {stamp}\n",
         f"`src/tds_a28_add6.py score` ran once ({res['fit_secs'] + res['boot_secs']:.0f} s; before the human audit: "
         f"{before_audit}). It read the training EMOS and category rates only. {res['events']} constant-category "
         "events in REC-L's selection.\n",
         "Post hoc; a within-training check. Mean over the 25 blocks (held-out systems x held-out transcripts), with "
         "the bootstrap SD of that mean (utterances within held-out systems) and the SD over blocks.\n",
         "| who | quantity | estimate (bootstrap SD) | 95% percentile | SD over blocks |", "|---|---|---:|---|---:|",
         *[f"| {r.who} | {r.quantity} | {f(r.observed)} ({r.boot_sd:.4f}) | [{f(r.lo95)}, {f(r.hi95)}] | "
           f"{r.sd_over_blocks:.4f} |" for r in s.itertuples()], "",
         "Selections per block and encoder: `results/selections.csv`.", ""]
    text = "\n".join(L)
    (RESULTS / "A28_ADD6_RESULTS.md").write_text(text + "\n", encoding="utf-8")
    A28.append_log(text)
    print(text)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "gate", "dryrun", "hash", "score"])
    ap.add_argument("--before-audit", action="store_true")
    a = ap.parse_args()
    return {"freeze": run_freeze, "gate": run_gate, "dryrun": run_dryrun, "hash": run_hash}.get(
        a.cmd, lambda: run_score(a.before_audit))()


if __name__ == "__main__":
    sys.exit(main())
