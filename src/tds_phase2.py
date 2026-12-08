"""Phase 2: the frozen-feature VoiceMOS gate (amendment A21).

Features: one hidden state of WavLM Base+ or HuBERT Base (or the uniform average of all 13), mean and std over time,
optionally z-scored, PCA to 256, z-scored. Read-outs: U, U+E, T, INT and their nonlinear versions. Metric: R_target.
On the training rows, with five system-grouped folds, the layer and pre-PCA scaling are chosen by U+E alone and each
read-out's penalty by its own held-out R_target.

Gate: PASS iff the lower end of the paired 95% percentile interval of the encoder-mean R_target(INT) - R_target(U+E)
on the 2,731 evaluation utterances is above 0 (hierarchical bootstrap, B = 4000).

    python src/tds_phase2.py select     # CPU, ~6 min: layer and scaling, chosen by U+E
    python src/tds_phase2.py fit        # GPU, ~10 min: eight read-outs, evaluation rows predicted
    python src/tds_phase2.py gate       # CPU, ~3 min: scores once, writes PHASE2_RESULTS.md

Only `gate` reads an evaluation label.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import eigh
from sklearn.model_selection import GroupKFold

from spl_audit import interval
from spl_nlprobe import HIDDEN, N_FOLDS, STEP_GRID, WEIGHT_DECAYS, fit as nl_fit, srcc
from tds_phase1 import (K, LINEAR, REPS, Fitted, Within, boot, choose, emo_codes, fit_emo,
                        load_rows, metrics, onehot, r_target_1, sha16, table)

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "outputs" / "tds" / "frozen_feats"
OUT = ROOT / "outputs" / "tds" / "phase2"
PRED = OUT / "preds"

# Frozen by amendment A21.
ENCODERS = ["wavlm", "hubert"]
LAYERS = [f"L{i}" for i in range(13)] + ["AVG"]     # the dump's second axis, in order
PRESCALE = [False, True]                            # z-score the 1536 inputs before the PCA?
N_PC = 256
CRITERION = "r_target"                              # selects pipeline and every penalty
# Phase 1's grids, two decades wider at the top: U+E sat on Phase 1's upper edge in 39 of 56 pipeline
# candidates (training folds only), so the grids were widened before any evaluation row was predicted
ALPHAS2 = [10.0 ** k for k in range(7)]             # U and T: 1 ... 1e6
LAMBDA_W2 = sorted(set(ALPHAS2) | {K * a for a in ALPHAS2})   # U+E, and INT's lambda_w
LAMBDA_D2 = ALPHAS2 + [1e7, 1e8, np.inf]            # inf is U+E; lambda_w = K lambda_delta is T
# name -> (target enters the hidden layer, per-emotion output bias solved in closed form)
NL = {"NL-U": (False, False), "NL-(U+E)": (False, True),
      "NL-T": (True, False), "NL-INT": (True, True)}
NL_SEED = 0
BOOT_SEED = 0


class Pipeline:
    """centre [and scale] -> PCA -> standardise; every statistic from the rows passed in."""

    def __init__(self, F, prescale):
        F = F.astype(np.float64)
        self.mu = F.mean(0)
        self.sd = F.std(0) + 1e-6 if prescale else 1.0
        Z = (F - self.mu) / self.sd
        d = Z.shape[1]
        # contiguous: a reversed view sends later products down numpy's ~100x slower non-BLAS path
        self.V = np.ascontiguousarray(
            eigh(Z.T @ Z, subset_by_index=[d - N_PC, d - 1])[1][:, ::-1])
        self.s = (Z @ self.V).std(0) + 1e-6

    def __call__(self, F):
        return ((F.astype(np.float64) - self.mu) / self.sd) @ self.V / self.s


def train_frame():
    tr, ev = load_rows()
    y = tr["eMOS_mean"].to_numpy(np.float64)
    folds = list(GroupKFold(n_splits=N_FOLDS).split(y, y, tr["system"].to_numpy()))
    return tr, ev, y, emo_codes(tr), folds


def layer(enc, split, name):
    return np.array(np.load(FEAT / f"{enc}_{split}.npy", mmap_mode="r")[:, LAYERS.index(name)])


def first_max(scores):
    """Key of the largest value; the first one in insertion order wins a tie."""
    return max(scores, key=lambda k: scores[k])


def candidates(fit, Xn, en):
    """`tds_phase1.Fitted.candidates` over this phase's grids; same order, same nesting."""
    for a in ALPHAS2:
        yield "U", a, np.nan, fit.u.predict(Xn, en, a)
    for a in ALPHAS2:
        yield "T", K * a, a, fit.t.predict(Xn, en, a)
    for lw in LAMBDA_W2:
        yield "U+E", lw, np.inf, fit.w.predict(Xn, en, [fit.w.ue_coef(lw)] * K)
    for ld in LAMBDA_D2:
        for lw, coefs in fit.w.int_coefs(ld, LAMBDA_W2).items():
            yield "INT", lw, ld, fit.w.predict(Xn, en, coefs)


def where(model, lw, ld):
    """Name a selected point that coincides with a nested model or sits on a grid edge."""
    grid = ALPHAS2 if model in ("U", "T") else LAMBDA_W2
    key = ld if model == "T" else lw
    notes = ["grid edge"] if key in (grid[0], grid[-1]) else []
    if model == "INT":
        if np.isinf(ld):
            notes.insert(0, "is U+E")
        elif lw == K * ld:
            notes.insert(0, "is T")
        if ld == LAMBDA_D2[0]:
            notes.append("lambda_delta edge")
    return ", ".join(notes)


def run_select():
    _, _, y, e, folds = train_frame()
    rows, chosen, t0 = [], {}, time.time()
    for enc in ENCODERS:
        best = {}
        for name in LAYERS:
            F = layer(enc, "train", name)
            for prescale in PRESCALE:
                held = {lw: [] for lw in LAMBDA_W2}
                for tr, te in folds:
                    pipe = Pipeline(F[tr], prescale)
                    w, Xb = Within(pipe(F[tr]), y[tr], e[tr]), pipe(F[te])
                    for lw in LAMBDA_W2:
                        p = w.predict(Xb, e[te], [w.ue_coef(lw)] * K)
                        held[lw].append(r_target_1(y[te], p, e[te]))
                mean = {lw: float(np.nanmean(v)) for lw, v in held.items()}
                lw = first_max(mean)
                best[(name, prescale)] = mean[lw]
                rows.append({"encoder": enc, "layer": name, "prescale": prescale,
                             "lambda_w": lw, "cv_r_target_ue": mean[lw]})
                print(f"  {enc:<7}{name:<5}prescale={str(prescale):<6}U+E lw={lw:<7g}"
                      f"cv R_target {mean[lw]:.4f}  [{time.time() - t0:.0f}s]", flush=True)
        name, prescale = first_max(best)
        chosen[enc] = {"layer": name, "prescale": prescale,
                       "cv_r_target_ue": best[(name, prescale)]}
        print(f"  {enc}: U+E selects {name}, prescale={prescale}\n", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "pipeline_selection.csv", index=False)
    (OUT / "pipeline.json").write_text(json.dumps(chosen, indent=2), "utf-8")
    print(f"wrote {OUT / 'pipeline.json'}")


def nl_predict(name, A, y, Q, wd, B, Qb, steps_at, device):
    """One read-out of the nonlinear family at one weight decay: {step: predictions on B}."""
    t = lambda v: torch.as_tensor(np.ascontiguousarray(v, dtype=np.float32), device=device)
    if NL[name][1]:
        return fit_emo(t(A), t(y), t(Q), wd, NL_SEED, t(B), t(Qb), steps_at)[0]
    return nl_fit(t(A), t(y), wd, NL_SEED, t(B), steps_at)[0]


def run_fit(device):
    tr, ev, y, e, folds = train_frame()
    eev, q, qev = emo_codes(ev), onehot(emo_codes(tr)), onehot(emo_codes(ev))
    cfg = json.loads((OUT / "pipeline.json").read_text("utf-8"))
    PRED.mkdir(parents=True, exist_ok=True)
    lin_cv, lin_sel, nl_cv, nl_sel, t0 = [], [], [], [], time.time()
    for enc in ENCODERS:
        name, prescale = cfg[enc]["layer"], cfg[enc]["prescale"]
        Ftr, Fev = layer(enc, "train", name), layer(enc, "eval", name)
        feats = []
        for a, b in folds:
            pipe = Pipeline(Ftr[a], prescale)
            feats.append((a, b, pipe(Ftr[a]), pipe(Ftr[b])))
        pipe = Pipeline(Ftr, prescale)
        Xtr, Xev = pipe(Ftr), pipe(Fev)
        preds = {"wav_id": ev["wav_id"]}

        rows = []
        for fold, (a, b, Xa, Xb) in enumerate(feats):
            fit = Fitted(Xa, y[a], e[a])
            for cand, (model, lw, ld, p) in enumerate(candidates(fit, Xb, e[b])):
                rows.append({"fold": fold, "cand": cand, "model": model, "lambda_w": lw,
                             "lambda_delta": ld, "pooled": srcc(y[b], p),
                             "r_target": r_target_1(y[b], p, e[b])})
        cv = pd.DataFrame(rows)
        lin_cv.append(cv.assign(encoder=enc))
        final = Fitted(Xtr, y, e)
        for model in LINEAR:
            c = choose(cv, model, CRITERION)
            preds[model] = final.predict(model, c.lambda_w, c.lambda_delta, Xev, eev)
            lin_sel.append({"encoder": enc, "model": model, "lambda_w": c.lambda_w,
                            "lambda_delta": c.lambda_delta, "cv_r_target": c.score,
                            "note": where(model, c.lambda_w, c.lambda_delta)})
            print(f"  {enc:<7}{model:<9}lw={c.lambda_w:<7g}ld={c.lambda_delta:<7g}"
                  f"cv R_target {c.score:.4f}  {lin_sel[-1]['note']}", flush=True)

        for model, (target_in, _) in NL.items():
            aug = lambda X, Q: np.hstack([X, Q]) if target_in else X
            held = {(wd, s): [] for wd in WEIGHT_DECAYS for s in STEP_GRID}
            for fold, (a, b, Xa, Xb) in enumerate(feats):
                for wd in WEIGHT_DECAYS:
                    p = nl_predict(model, aug(Xa, q[a]), y[a], q[a], wd, aug(Xb, q[b]), q[b],
                                   STEP_GRID, device)
                    for s in STEP_GRID:
                        v = r_target_1(y[b], p[s], e[b])
                        held[(wd, s)].append(v)
                        nl_cv.append({"encoder": enc, "model": model, "fold": fold,
                                      "weight_decay": wd, "steps": s, "r_target": v})
            mean = {k: float(np.nanmean(v)) for k, v in held.items()}
            wd, steps = first_max(mean)
            preds[model] = nl_predict(model, aug(Xtr, q), y, q, wd, aug(Xev, qev), qev,
                                      [steps], device)[steps]
            d = Xtr.shape[1] + (K if target_in else 0)
            nl_sel.append({"encoder": enc, "model": model, "weight_decay": wd, "steps": steps,
                           "cv_r_target": mean[(wd, steps)],
                           "n_params": HIDDEN * d + 2 * HIDDEN + 1 + (K if NL[model][1] else 0)})
            print(f"  {enc:<7}{model:<9}wd={wd:<7g}steps={steps:<5}"
                  f"cv R_target {mean[(wd, steps)]:.4f}  [{time.time() - t0:.0f}s]", flush=True)
        pd.DataFrame(preds).to_csv(PRED / f"{enc}_preds.csv", index=False)

    pd.concat(lin_cv).to_csv(OUT / "linear_selection.csv", index=False)
    pd.DataFrame(lin_sel).to_csv(OUT / "linear_selected.csv", index=False)
    pd.DataFrame(nl_cv).to_csv(OUT / "nl_selection.csv", index=False)
    pd.DataFrame(nl_sel).to_csv(OUT / "nl_selected.csv", index=False)
    print(f"evaluation rows predicted, not scored.  elapsed {time.time() - t0:.0f}s; "
          f"wrote {OUT}")


PAIRS = [("U+E", "U"), ("T", "U+E"), ("INT", "U+E"), ("INT", "T"), ("NL-(U+E)", "NL-U"),
         ("NL-INT", "NL-(U+E)"), ("NL-T", "NL-(U+E)"), ("NL-INT", "NL-T")]
GATE = "encoder mean: INT - U+E"
E2V = {"Neutral": "neutral", "Angry": "angry", "Happy": "happy", "Sad": "sad",
       "Surprise": "surprised"}


def zero_shot(ev):
    """emotion2vec+ posterior of the intended emotion: no fitted parameter, context only, not used in the gate."""
    p = pd.read_csv(ROOT / "work" / "emotion2vec_eval" / "probs.csv").set_index("wav_id")
    p = p.loc[ev["wav_id"]]
    return p.to_numpy()[np.arange(len(ev)), [p.columns.get_loc(E2V[t])
                                             for t in ev["target_emotion"]]]


def run_gate(reps):
    _, ev = load_rows(eval_labels=True)
    y, emo = ev["eMOS_mean"].to_numpy(), emo_codes(ev)
    cid = (ev["system"] + "|" + ev["target_emotion"]).astype("category").cat.codes.to_numpy()
    sid = ev["system"].astype("category").cat.codes.to_numpy()
    cols = {}
    for enc in ENCODERS:
        t = pd.read_csv(PRED / f"{enc}_preds.csv")
        if not (t["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
            raise SystemExit(f"{enc}: prediction rows do not match eval_rows.csv")
        cols.update({f"{enc}->{c}": t[c].to_numpy(np.float64) for c in t.columns.drop("wav_id")})
    labels = list(cols)
    P = np.column_stack([cols[k] for k in labels])
    specs = {f"{enc}: {a} - {b}": {f"{enc}->{a}": 1.0, f"{enc}->{b}": -1.0}
             for enc in ENCODERS for a, b in PAIRS}
    for a, b in PAIRS:
        specs[f"encoder mean: {a} - {b}"] = {f"{enc}->{m}": s / len(ENCODERS)
                                             for enc in ENCODERS for m, s in ((a, 1.0), (b, -1.0))}
    W = np.array([[s.get(k, 0.0) for k in labels] for s in specs.values()]).T

    scores, crows, undefined, counts = [], [], 0, {}
    subsets = {"all systems": np.ones(len(ev), bool),
               "no sys010": (ev["system"] != "sys010").to_numpy()}
    zs = zero_shot(ev)[:, None]
    for sname, m in subsets.items():
        scores += [{"subset": sname, "metric": metric, "encoder": "emotion2vec+",
                    "model": "zero-shot target posterior", "value": v[0]}
                   for metric, v in metrics(y[m], zs[m], cid[m], emo[m])[0].items()]
        obs, u, counts[sname] = metrics(y[m], P[m], cid[m], emo[m])
        bt, u2 = boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(BOOT_SEED))
        undefined += u + u2
        for metric, v in obs.items():
            scores += [{"subset": sname, "metric": metric, "encoder": lab.split("->")[0],
                        "model": lab.split("->")[1], "value": val} for lab, val in zip(labels, v)]
        for metric, B in bt.items():
            D, o = B @ W, obs[metric] @ W
            for j, name in enumerate(specs):
                mean, lo, hi, frac, n = interval(D[:, j])
                crows.append({"analysis": metric, "subset": sname, "contrast": name,
                              "observed": o[j], "boot_mean": mean, "lo95": lo, "hi95": hi,
                              "frac_positive": frac, "valid_reps": n})
    sc, con = pd.DataFrame(scores), pd.DataFrame(crows)
    sc.to_csv(OUT / "scores.csv", index=False)
    con.to_csv(OUT / "contrasts.csv", index=False)

    g = con[(con.analysis == "R_target") & (con.subset == "all systems")
            & (con.contrast == GATE)].iloc[0]
    if undefined or reps != REPS:
        verdict = (f"NOT A GATE RESULT: {undefined} undefined correlations, B={reps}; the "
                   f"plan requires none unresolved and B={REPS}")
    elif g.lo95 > 0:
        verdict = "GATE PASSES: the lower end of the paired 95% interval of Delta_bar is above zero"
    elif g.observed > 0:
        verdict = ("GATE FAILS: the point estimate is positive but the interval includes zero. "
                   "Plan sec. 25: frozen generic-feature evidence is inconclusive; do not claim "
                   "that frozen features lack the interaction; stop the direct frozen external "
                   "replication")
    else:
        verdict = "GATE FAILS: the point estimate is not positive"
    path = write_record(sc, con, g, verdict, undefined, counts, reps)
    print(f"Delta_bar = {g.observed:+.4f}  [{g.lo95:+.4f}, {g.hi95:+.4f}]  "
          f"frac>0 {g.frac_positive:.3f}\n{verdict}\nwrote {path}")


def write_record(sc, con, g, verdict, undefined, counts, reps):
    cfg = json.loads((OUT / "pipeline.json").read_text("utf-8"))
    lin, nl = pd.read_csv(OUT / "linear_selected.csv"), pd.read_csv(OUT / "nl_selected.csv")

    def row(metric, subset, name):
        r = con[(con.analysis == metric) & (con.subset == subset) & (con.contrast == name)].iloc[0]
        return [name, f"{r.observed:+.4f}", f"[{r.lo95:+.4f}, {r.hi95:+.4f}]",
                f"{r.frac_positive:.3f}"]

    L = ["# Phase 2 -- frozen-feature VoiceMOS gate\n",
         "Generated by `src/tds_phase2.py gate`. Do not edit by hand; regenerate.\n",
         f"## Gate\n\n**{verdict}.**\n",
         f"`Delta_bar = (Delta_wavlm + Delta_hubert) / 2`, `Delta = R_target(INT) - "
         f"R_target(U+E)`, all {counts['all systems'][1]} target emotions over the 2,731 "
         f"evaluation utterances; paired 95% percentile interval from one hierarchical "
         f"bootstrap (systems, then utterances; B={reps}; seed {BOOT_SEED}) shared by every "
         "read-out and both encoders.\n",
         table(["contrast", "observed", "95% interval", "frac>0"],
               [row("R_target", "all systems", n) for n in
                [GATE] + [f"{enc}: INT - U+E" for enc in ENCODERS]]),
         f"Undefined correlations over every read-out, subset and replicate: **{undefined}**. "
         f"Eligible macro-cells: {counts['all systems'][0]} (all systems), "
         f"{counts['no sys010'][0]} (without sys010).\n",
         "## Feature pipeline, chosen by U+E on training rows only\n",
         table(["encoder", "hidden state", "z-scored before PCA", "U+E held-out R_target"],
               [[enc, c["layer"], c["prescale"], f"{c['cv_r_target_ue']:.4f}"]
                for enc, c in cfg.items()]),
         "## Read-outs on the evaluation set\n"]
    views = [("R_target", "all systems"), ("R_target", "no sys010"),
             ("macro-cell SRCC", "all systems"), ("pooled SRCC", "all systems")]
    for enc in ENCODERS:
        rows = []
        for model in LINEAR + list(NL):
            v = [sc[(sc.encoder == enc) & (sc.model == model) & (sc.metric == m)
                    & (sc.subset == s)].value.iloc[0] for m, s in views]
            rows.append([model] + [f"{x:.4f}" for x in v])
        L.append(f"### {enc}\n")
        L.append(table(["read-out", "R_target", "R_target excl. sys010", "macro-cell",
                        "pooled"], rows))
    z = [sc[(sc.encoder == "emotion2vec+") & (sc.metric == m) & (sc.subset == s)].value.iloc[0]
         for m, s in views]
    L.append("### Context only: zero-shot target-indexed score (plan sec. 47)\n")
    L.append("The emotion2vec+ posterior of the intended emotion, with nothing fitted. It "
             "takes no part in the gate, in any selection or in any contrast.\n")
    L.append(table(["score", "R_target", "R_target excl. sys010", "macro-cell", "pooled"],
                   [["emotion2vec+ target posterior"] + [f"{x:.4f}" for x in z]]))
    names = [f"{who}: {a} - {b}" for who in ENCODERS + ["encoder mean"] for a, b in PAIRS]
    for title, metric, subset in [("R_target, all systems (primary)", "R_target", "all systems"),
                                  ("R_target, without sys010 (sensitivity)", "R_target",
                                   "no sys010"),
                                  ("macro system x target-emotion SRCC, all systems (secondary)",
                                   "macro-cell SRCC", "all systems")]:
        L.append(f"## Contrasts -- {title}\n")
        L.append(table(["contrast", "observed", "95% interval", "frac>0"],
                       [row(metric, subset, n) for n in names]))
    L.append("## Selected settings (held-out R_target, five folds grouped by training system)\n")
    L.append(table(["encoder", "read-out", "lambda_w", "lambda_delta", "CV R_target", "note"],
                   [[r.encoder, r.model, f"{r.lambda_w:g}", f"{r.lambda_delta:g}",
                     f"{r.cv_r_target:.4f}", r.note if isinstance(r.note, str) else ""]
                    for r in lin.itertuples()]))
    L.append(table(["encoder", "read-out", "parameters", "weight decay", "steps", "CV R_target"],
                   [[r.encoder, r.model, f"{r.n_params:,}", f"{r.weight_decay:g}", r.steps,
                     f"{r.cv_r_target:.4f}"] for r in nl.itertuples()]))
    L.append("## Files\n")
    files = (sorted(OUT.glob("*.csv")) + [OUT / "pipeline.json"] + sorted(PRED.glob("*.csv"))
             + sorted(FEAT.glob("*_meta.json")) + [Path(__file__).resolve()])
    L.append(table(["file", "sha256"],
                   [[f"`{f.relative_to(ROOT).as_posix()}`", f"`{sha16(f)}`"] for f in files]))
    path = OUT / "PHASE2_RESULTS.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select", help="layer and scaling, chosen by U+E on training rows")
    f = sub.add_parser("fit", help="eight read-outs; evaluation rows predicted, unscored")
    f.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g = sub.add_parser("gate", help="score once and apply the numeric gate")
    g.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "select":
        run_select()
    elif args.cmd == "fit":
        run_fit(args.device)
    else:
        run_gate(args.reps)


if __name__ == "__main__":
    main()
