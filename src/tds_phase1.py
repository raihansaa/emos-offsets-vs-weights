"""Phase 1: additive shift or changed mapping?

Read-outs on the frozen `head` features (amendment A20):

    U+E        y = a_e + w'h              shared direction, unpenalised offset per emotion
    INT        y = a_e + (w + d_e)'h      sum_e d_e = 0, penalties lambda_w and lambda_delta
    NL-(U+E)   NL-U's MLP plus an unpenalised per-emotion output bias
    NL-INT     NL-(U+E) with the target also fed to the hidden layer

U+E = INT at lambda_delta = inf and T = INT at lambda_w = K * lambda_delta. INT is solved in the v_e = w + d_e form with
the intercepts profiled out by centring inside each emotion; on the T diagonal the code path is T's. The nonlinear
offsets are the per-emotion mean training residuals, recomputed in closed form at every step.

    python src/tds_phase1.py selftest      # solver, nesting and scorer checks, ~1 min
    python src/tds_phase1.py linear        # U, U+E, T, INT on every dumped trunk, ~1 min
    python src/tds_phase1.py nonlinear     # NL-(U+E), NL-INT on the C and D trunks (GPU)
    python src/tds_phase1.py report        # contrasts and PHASE1_RESULTS.md, ~6 min

Only `report` reads an evaluation label.
"""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold

from spl_audit import MIN_CELL_N, MIN_CELL_U, MIN_SYS_N, hier_boot, interval, macro_cell
from spl_nlprobe import (HIDDEN, LR, N_FOLDS, STEP_GRID, WEIGHT_DECAYS, NLHead,
                         fit as nl_fit, srcc)
from spl_probe import ALPHAS, MIN_EMO_ROWS, Probe, RidgeFit
from train import EMOTIONS

ROOT = Path(__file__).resolve().parents[1]
SPL = ROOT / "outputs" / "spl"
FEAT = SPL / "probe_feats"
PPRED = SPL / "probe_preds"
OUT = ROOT / "outputs" / "tds" / "phase1"
PRED = OUT / "preds"

# Frozen by amendment A20.
SEEDS = [0, 1, 2]
K = len(EMOTIONS)
FEATURE = "head"                                           # what U, T, NL-U and NL-T read
LAMBDA_W = sorted(set(ALPHAS) | {K * a for a in ALPHAS})   # U+E's grid and INT's lambda_w
LAMBDA_D = ALPHAS + [1e5, 1e6, np.inf]                     # inf is U+E exactly
LINEAR = ["U", "U+E", "T", "INT"]
NL_CONFIGS = ["C", "D"]                                    # where NL-U and NL-T exist
NL_NEW = {"NL-(U+E)": False, "NL-INT": True}               # name -> target enters the hidden layer
CRITERIA = {"pooled": "", "r_target": "@rt"}               # primary selection, sensitivity
REPS = 4000


def emo_codes(frame):
    return np.array([EMOTIONS.index(x) for x in frame["target_emotion"]])


def load_rows(eval_labels=False):
    """Row indices of the dumped features.  Evaluation labels load only on request."""
    tr = pd.read_csv(FEAT / "train_rows.csv")
    ev = pd.read_csv(FEAT / "eval_rows.csv", usecols=None if eval_labels else
                     ["wav_id", "system", "target_emotion"])
    return tr, ev


def load_feats(tag, feat):
    """Standardised with training-row statistics only, exactly as `spl_probe.fit_all`."""
    Xtr = np.load(FEAT / f"{tag}_train_{feat}.npy").astype(np.float32)
    Xev = np.load(FEAT / f"{tag}_eval_{feat}.npy").astype(np.float32)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return (Xtr - mu) / sd, (Xev - mu) / sd


def trunk_tags():
    tags = sorted({p.name.split("_train_")[0] for p in FEAT.glob(f"*_train_{FEATURE}.npy")})
    if not tags:
        raise SystemExit(f"no dumped features in {FEAT} -- run `python src/spl_probe.py dump`")
    return tags


def cfg_seed(tag):
    return tag.split("_")[2], int(tag.split("_s")[-1])


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]


class Within:
    """U+E and INT from per-emotion centred statistics; one fit serves every grid point (intercepts unpenalised)."""

    def __init__(self, X, y, e):
        self.f = []
        Xc, yc = np.empty_like(X), np.empty(len(y), np.float64)
        for k in range(K):
            s = e == k
            if s.sum() < MIN_EMO_ROWS:
                raise SystemExit(f"{EMOTIONS[k]}: {s.sum()} training rows -- too few to fit")
            f = RidgeFit(X[s], y[s])
            self.f.append(f)
            Xc[s], yc[s] = X[s] - f.mx, y[s] - f.my
        self.s, self.V = np.linalg.eigh((Xc.T @ Xc).astype(np.float64))
        self.Vtb = self.V.T @ (Xc.T @ yc).astype(np.float64)

    def ue_coef(self, lam):
        """U+E: one ridge direction on the within-emotion scatter pooled over emotions."""
        return self.V @ (self.Vtb / (self.s + lam))

    def int_coefs(self, ld, lws=LAMBDA_W):
        """{lambda_w: [v_e]} at one lambda_delta."""
        if np.isinf(ld):
            return {lw: [self.ue_coef(lw)] * K for lw in lws}
        Mb = [f.V @ (f.Vtb / (f.w + ld)) for f in self.f]          # M_e^-1 b_e, T's own line
        Mi = [(f.V / (f.w + ld)) @ f.V.T for f in self.f]          # M_e^-1
        S, r = sum(Mi) / K, sum(Mb) / K
        # I + c S is built as Q + (lambda_w / K) S with Q from the eigenvalues: subtraction loses every digit
        # once lambda_delta dwarfs the scatter, i.e. at the U+E end of the grid
        Q = sum((f.V * (f.w / (f.w + ld))) @ f.V.T for f in self.f) / K
        out = {}
        for lw in lws:
            c = lw / K - ld
            if c == 0:                                             # the T diagonal, exactly
                out[lw] = Mb
                continue
            vbar = np.linalg.solve(Q + (lw / K) * S, r)
            out[lw] = [mb - c * (mi @ vbar) for mb, mi in zip(Mb, Mi)]
        return out

    def predict(self, Xn, en, coefs):
        out = np.empty(len(Xn), dtype=np.float64)
        for k, f in enumerate(self.f):
            s = en == k
            if s.any():
                out[s] = (Xn[s] - f.mx) @ coefs[k] + f.my
        return out


class Fitted:
    """The four linear read-outs on one training set.  U and T are `spl_probe.Probe`."""

    def __init__(self, X, y, e):
        self.u, self.t, self.w = Probe("U", X, y, e), Probe("T", X, y, e), Within(X, y, e)

    def candidates(self, Xn, en):
        """(model, lambda_w, lambda_delta, predictions) over every grid point, in tie-break order (first max wins)."""
        for a in ALPHAS:
            yield "U", a, np.nan, self.u.predict(Xn, en, a)
        for a in ALPHAS:
            yield "T", K * a, a, self.t.predict(Xn, en, a)
        for lw in LAMBDA_W:
            yield "U+E", lw, np.inf, self.w.predict(Xn, en, [self.w.ue_coef(lw)] * K)
        for ld in LAMBDA_D:
            for lw, coefs in self.w.int_coefs(ld).items():
                yield "INT", lw, ld, self.w.predict(Xn, en, coefs)

    def predict(self, model, lw, ld, Xn, en):
        if model == "U":
            return self.u.predict(Xn, en, lw)
        if model == "T":
            return self.t.predict(Xn, en, ld)
        if model == "U+E":
            return self.w.predict(Xn, en, [self.w.ue_coef(lw)] * K)
        return self.w.predict(Xn, en, self.w.int_coefs(ld, [lw])[lw])


def r_target_1(y, p, e):
    """Mean over target emotions of the within-emotion SRCC, for one column."""
    return float(np.nanmean([srcc(y[e == k], p[e == k]) for k in np.unique(e)]))


def cv_table(X, y, e, groups):
    """System-grouped CV over training rows only -- the folds `pick_alpha` and `select` use."""
    gkf = GroupKFold(n_splits=min(N_FOLDS, len(np.unique(groups))))
    rows = []
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        fit = Fitted(X[tr], y[tr], e[tr])
        for cand, (model, lw, ld, p) in enumerate(fit.candidates(X[te], e[te])):
            rows.append({"fold": fold, "cand": cand, "model": model, "lambda_w": lw,
                         "lambda_delta": ld, "pooled": srcc(y[te], p),
                         "r_target": r_target_1(y[te], p, e[te])})
    return pd.DataFrame(rows)


def choose(cv, model, criterion):
    """The grid point with the best fold-mean held-out score; first maximum in grid order."""
    m = (cv[cv.model == model].groupby("cand", sort=True)
         .agg(lambda_w=("lambda_w", "first"), lambda_delta=("lambda_delta", "first"),
              score=(criterion, lambda v: np.nanmean(v))))
    return m.loc[m.score.idxmax()]


def where(model, lw, ld):
    """Name the selected INT point when it coincides with a nested model or a grid edge."""
    if model != "INT":
        return ""
    if np.isinf(ld):
        return "is U+E"
    notes = ["is T"] if lw == K * ld else []
    if lw in (LAMBDA_W[0], LAMBDA_W[-1]):
        notes.append("lambda_w edge")
    if ld == LAMBDA_D[0]:
        notes.append("lambda_delta edge")
    return ", ".join(notes)


def run_linear():
    tr, ev = load_rows()
    ytr = tr["eMOS_mean"].to_numpy(np.float64)
    etr, eev, groups = emo_codes(tr), emo_codes(ev), tr["system"].to_numpy()
    pub = pd.read_csv(SPL / "probe_results.csv")
    PRED.mkdir(parents=True, exist_ok=True)
    print(f"{len(tr)} training rows fitted, {len(ev)} evaluation rows predicted (unscored)")
    print(f"lambda_w grid     {LAMBDA_W}\nlambda_delta grid {LAMBDA_D}\n")

    results, sel, worst, t0 = [], [], 0.0, time.time()
    for tag in trunk_tags():
        cfg, seed = cfg_seed(tag)
        Xtr, Xev = load_feats(tag, FEATURE)
        cv = cv_table(Xtr, ytr, etr, groups)
        sel.append(cv.assign(config=cfg, seed=seed))
        final = Fitted(Xtr, ytr, etr)
        preds, picked = {"wav_id": ev["wav_id"]}, {}
        for crit, suffix in CRITERIA.items():
            for model in LINEAR:
                c = choose(cv, model, crit)
                preds[model + suffix] = final.predict(model, c.lambda_w, c.lambda_delta,
                                                      Xev, eev)
                picked[model + suffix] = c
                results.append({"config": cfg, "seed": seed, "model": model,
                                "selected_by": crit, "lambda_w": c.lambda_w,
                                "lambda_delta": c.lambda_delta, "cv_score": c.score,
                                "note": where(model, c.lambda_w, c.lambda_delta)})
        # "reproduce existing U / T": same alpha chosen, same predictions on disk
        old = pd.read_csv(PPRED / f"{tag}_{FEATURE}_probepreds.csv")
        if not (old["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
            raise SystemExit(f"{tag}: saved probe rows are in a different order")
        for model, a_now in [("U", picked["U"].lambda_w), ("T", picked["T"].lambda_delta)]:
            a_pub = float(pub[(pub.config == cfg) & (pub.seed == seed)
                              & (pub.feature == FEATURE) & (pub.probe == model)].alpha.iloc[0])
            gap = float(np.abs(old[model].to_numpy() - preds[model]).max())
            worst = max(worst, gap)
            if a_now != a_pub or gap > 1e-6:
                raise SystemExit(f"{tag}: {model} does not reproduce -- alpha {a_now:g} vs "
                                 f"published {a_pub:g}, max |prediction diff| {gap:.2e}")
        pd.DataFrame(preds).to_csv(PRED / f"{tag}_{FEATURE}_linear.csv", index=False)
        ue, t, it = picked["U+E"], picked["T"], picked["INT"]
        print(f"  {tag:<16}U+E lw={ue.lambda_w:<7g}INT lw={it.lambda_w:<7g}"
              f"ld={it.lambda_delta:<7g}{where('INT', it.lambda_w, it.lambda_delta):<20}"
              f"cv U+E {ue.score:.4f}  T {t.score:.4f}  INT {it.score:.4f}", flush=True)

    pd.DataFrame(results).to_csv(OUT / "linear_selected.csv", index=False)
    pd.concat(sel).to_csv(OUT / "linear_selection.csv", index=False)
    print(f"\n[ok] U and T reproduce the published probes: same alpha on every trunk, "
          f"max |prediction diff| {worst:.1e}")
    print(f"elapsed {time.time() - t0:.0f}s; wrote {OUT}")


def onehot(codes):
    q = np.zeros((len(codes), K), np.float32)
    q[np.arange(len(codes)), codes] = 1.0
    return q


def fit_emo(Xtr, ytr, Qtr, wd, seed, Xout, Qout, steps_at):
    """`spl_nlprobe.fit` plus a per-emotion output bias solved in closed form (mean training residual), unpenalised."""
    torch.manual_seed(seed)
    model = NLHead(Xtr.shape[1]).to(Xtr.device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=wd)
    n_e = Qtr.sum(0)
    want, preds, loss = set(steps_at), {}, float("nan")
    for step in range(1, max(steps_at) + 1):
        opt.zero_grad(set_to_none=True)
        out = model(Xtr)
        l = torch.nn.functional.mse_loss(out + Qtr @ (((ytr - out) @ Qtr) / n_e), ytr)
        l.backward()
        opt.step()
        if step in want:
            loss = float(l.detach())
            with torch.no_grad():
                bias = ((ytr - model(Xtr)) @ Qtr) / n_e
                preds[step] = (model(Xout) + Qout @ bias).detach().cpu().numpy()
    return preds, loss


def select_emo(X, y, Q, groups, seed, device):
    """`spl_nlprobe.select` for a read-out with the solved bias: same folds, grids, rule."""
    gkf = GroupKFold(n_splits=min(N_FOLDS, len(np.unique(groups))))
    scores = {(wd, s): [] for wd in WEIGHT_DECAYS for s in STEP_GRID}
    rows = []
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        Xa, ya, Qa = (torch.as_tensor(v[tr], device=device) for v in (X, y, Q))
        Xb, Qb = (torch.as_tensor(v[te], device=device) for v in (X, Q))
        for wd in WEIGHT_DECAYS:
            preds, _ = fit_emo(Xa, ya, Qa, wd, seed, Xb, Qb, STEP_GRID)
            for s in STEP_GRID:
                v = srcc(y[te], preds[s])
                scores[(wd, s)].append(v)
                rows.append({"fold": fold, "weight_decay": wd, "steps": s, "held_out_srcc": v})
    mean = {k: float(np.nanmean(v)) for k, v in scores.items()}
    best = max(mean, key=lambda k: mean[k])
    return best, mean[best], rows


def reproduce_nl(tag, seed, Xtr, ytr, Xev, qtr, qev, ev, device):
    """"Keep NL-T unchanged": refit NL-U and NL-T at their recorded settings and compare."""
    cfg = cfg_seed(tag)[0]
    worst = 0.0
    for name, table, suffix, A, B in [
            ("NL-U", SPL / "nlprobe_results.csv", "nlprobepreds", Xtr, Xev),
            ("NL-T", SPL / "revision" / "conditional_probe" / "conditional_readout_results.csv",
             "nltprobepreds", np.hstack([Xtr, qtr]), np.hstack([Xev, qev]))]:
        t = pd.read_csv(table)
        row = t[(t.config == cfg) & (t.seed == seed) & (t.probe == name)].iloc[0]
        preds, _ = nl_fit(torch.as_tensor(A, device=device), torch.as_tensor(ytr, device=device),
                          float(row.weight_decay), seed, torch.as_tensor(B, device=device),
                          [int(row.steps)])
        old = pd.read_csv(PPRED / f"{tag}_{FEATURE}_{suffix}.csv")
        if not (old["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
            raise SystemExit(f"{tag}: saved {name} rows are in a different order")
        worst = max(worst, float(np.abs(old[name].to_numpy() - preds[int(row.steps)]).max()))
    return worst


def run_nonlinear(device):
    tr, ev = load_rows()
    ytr = tr["eMOS_mean"].to_numpy(np.float32)
    groups = tr["system"].to_numpy()
    qtr, qev = onehot(emo_codes(tr)), onehot(emo_codes(ev))
    device = torch.device(device)
    PRED.mkdir(parents=True, exist_ok=True)
    print(f"device {device}; {len(tr)} training rows, {len(ev)} evaluation rows (unscored)\n")

    results, sel, worst, t0 = [], [], 0.0, time.time()
    for cfg in NL_CONFIGS:
        for seed in SEEDS:
            tag = f"spl_eval_{cfg}_s{seed}"
            Xtr, Xev = load_feats(tag, FEATURE)
            worst = max(worst, reproduce_nl(tag, seed, Xtr, ytr, Xev, qtr, qev, ev, device))
            preds = {"wav_id": ev["wav_id"]}
            for name, target_in in NL_NEW.items():
                A = np.hstack([Xtr, qtr]) if target_in else Xtr
                B = np.hstack([Xev, qev]) if target_in else Xev
                (wd, steps), cv, rows = select_emo(A, ytr, qtr, groups, seed, device)
                sel += [dict(r, config=cfg, seed=seed, model=name) for r in rows]
                p, loss = fit_emo(*(torch.as_tensor(v, device=device) for v in (A, ytr, qtr)),
                                  wd, seed, *(torch.as_tensor(v, device=device) for v in (B, qev)),
                                  [steps])
                preds[name] = p[steps]
                results.append({"config": cfg, "seed": seed, "model": name, "dim": A.shape[1],
                                "n_params": HIDDEN * A.shape[1] + 2 * HIDDEN + 1 + K,
                                "weight_decay": wd, "steps": steps, "cv_srcc": cv,
                                "final_train_mse": loss})
                print(f"  {tag:<16}{name:<10} wd={wd:<7g} steps={steps:<5} cv={cv:.4f}  "
                      f"train mse={loss:.4f}  [{time.time() - t0:.0f}s]", flush=True)
            pd.DataFrame(preds).to_csv(PRED / f"{tag}_{FEATURE}_nl.csv", index=False)

    pd.DataFrame(results).to_csv(OUT / "nl_selected.csv", index=False)
    pd.DataFrame(sel).to_csv(OUT / "nl_selection.csv", index=False)
    print(f"\nNL-U and NL-T refitted at their recorded settings: max |prediction diff| "
          f"against the saved files {worst:.1e}")
    n_sel = len(sel) // len(STEP_GRID)
    print(f"fit accounting: {n_sel} selection fits + {len(results)} final fits, no encoder "
          f"training.  elapsed {time.time() - t0:.0f}s; wrote {OUT}")


def group_slices(codes):
    order = np.argsort(codes, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)


def rank_corr(y, P):
    """Spearman of y against every column of P (average ranks); nan where either side is constant."""
    a, B = rankdata(y), rankdata(P, axis=0)
    a, B = a - a.mean(), B - B.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a @ B) / np.sqrt((a @ a) * np.einsum("ij,ij->j", B, B))


def grouped(y, P, codes, min_n):
    """Per-method mean of rank_corr over eligible groups (labels only), and the count of undefined correlations."""
    vals = [rank_corr(y[g], P[g]) for g in group_slices(codes)
            if len(g) >= min_n and len(np.unique(y[g])) > MIN_CELL_U]
    if not vals:
        return np.full(P.shape[1], np.nan), 0, 0
    V = np.array(vals)
    with np.errstate(invalid="ignore"):
        return np.nanmean(V, 0), int(np.isnan(V).sum()), len(vals)


def metrics(y, P, cid, emo):
    """macro system x target-emotion SRCC, R_target and pooled SRCC for every column."""
    cell, u1, n_cells = grouped(y, P, cid, MIN_CELL_N)
    rt, u2, n_emo = grouped(y, P, emo, MIN_SYS_N)
    return {"macro-cell SRCC": cell, "R_target": rt, "pooled SRCC": rank_corr(y, P)}, \
        u1 + u2, (n_cells, n_emo)


def boot(y, P, cid, sid, emo, reps, rng):
    """`spl_audit.hier_boot`'s resamples scored on both ranking metrics; the random stream is consumed as there."""
    sys_rows = [np.flatnonzero(sid == s) for s in np.unique(sid)]
    span = int(cid.max()) + 1
    out = {m: np.empty((reps, P.shape[1])) for m in ("macro-cell SRCC", "R_target")}
    undefined = 0
    for b in range(reps):
        pick = rng.randint(0, len(sys_rows), len(sys_rows))
        parts = [sys_rows[g][rng.randint(0, len(sys_rows[g]), len(sys_rows[g]))]
                 for g in pick]
        idx = np.concatenate(parts)
        bcid = np.concatenate([cid[pt] + k * span for k, pt in enumerate(parts)])
        out["macro-cell SRCC"][b], u1, _ = grouped(y[idx], P[idx], bcid, MIN_CELL_N)
        out["R_target"][b], u2, _ = grouped(y[idx], P[idx], emo[idx], MIN_SYS_N)
        undefined += u1 + u2
    return out, undefined


def seed_columns(seed, ev):
    """Every read-out's evaluation predictions for one seed, as {label: column}."""
    cols = {}
    for cfg in ["C", "D", "A"]:
        tag = f"spl_eval_{cfg}_s{seed}"
        frames = [pd.read_csv(PRED / f"{tag}_{FEATURE}_linear.csv")]
        if cfg in NL_CONFIGS:
            frames += [pd.read_csv(PPRED / f"{tag}_{FEATURE}_nlprobepreds.csv"),
                       pd.read_csv(PPRED / f"{tag}_{FEATURE}_nltprobepreds.csv"),
                       pd.read_csv(PRED / f"{tag}_{FEATURE}_nl.csv")]
        for t in frames:
            if not (t["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
                raise SystemExit(f"{tag}: prediction rows do not match eval_rows.csv")
            for c in t.columns.drop("wav_id"):
                cols[f"{cfg}->{c}"] = t[c].to_numpy(np.float64)
    return cols


def contrast_specs(labels):
    """{name: {column: weight}}: the prespecified contrasts, plus those checked against the published probe tables."""
    def diff(a, b):
        return {a: 1.0, b: -1.0}
    specs = {}
    for sfx in CRITERIA.values():
        for cfg in ["C", "D", "A"]:
            c = lambda m: f"{cfg}->{m}{sfx}"
            specs[f"{cfg}->U+E{sfx} - {cfg}->U{sfx}"] = diff(c("U+E"), c("U"))
            specs[f"{cfg}->T{sfx} - {cfg}->U+E{sfx}"] = diff(c("T"), c("U+E"))
            specs[f"{cfg}->INT{sfx} - {cfg}->U+E{sfx}"] = diff(c("INT"), c("U+E"))
            specs[f"{cfg}->INT{sfx} - {cfg}->T{sfx}"] = diff(c("INT"), c("T"))
            specs[f"{cfg}->T{sfx} - {cfg}->U{sfx}"] = diff(c("T"), c("U"))
        for cfg in ["D", "A"]:
            for hi, lo in [("INT", "U+E"), ("T", "U+E"), ("T", "U")]:
                specs[f"interaction ({cfg} vs C) x ({hi}{sfx} vs {lo}{sfx})"] = {
                    f"{cfg}->{hi}{sfx}": 1.0, f"{cfg}->{lo}{sfx}": -1.0,
                    f"C->{hi}{sfx}": -1.0, f"C->{lo}{sfx}": 1.0}
    for cfg in NL_CONFIGS:
        c = lambda m: f"{cfg}->{m}"
        specs[f"{cfg}->NL-(U+E) - {cfg}->NL-U"] = diff(c("NL-(U+E)"), c("NL-U"))
        specs[f"{cfg}->NL-INT - {cfg}->NL-(U+E)"] = diff(c("NL-INT"), c("NL-(U+E)"))
        specs[f"{cfg}->NL-T - {cfg}->NL-(U+E)"] = diff(c("NL-T"), c("NL-(U+E)"))
        specs[f"{cfg}->NL-INT - {cfg}->NL-T"] = diff(c("NL-INT"), c("NL-T"))
        specs[f"{cfg}->NL-T - {cfg}->NL-U"] = diff(c("NL-T"), c("NL-U"))
    specs["interaction (D vs C) x (NL-INT vs NL-(U+E))"] = {
        "D->NL-INT": 1.0, "D->NL-(U+E)": -1.0, "C->NL-INT": -1.0, "C->NL-(U+E)": 1.0}
    missing = {k for s in specs.values() for k in s} - set(labels)
    if missing:
        raise SystemExit(f"predictions missing for {sorted(missing)}")
    return specs


def check_published(con):
    """The bootstrap here must return the intervals already on record for shared contrasts."""
    ref = pd.concat([pd.read_csv(SPL / "audit_contrasts.csv"),
                     pd.read_csv(SPL / "revision" / "conditional_probe"
                                 / "readout_contrasts.csv")])
    ref = ref[(ref.analysis == "macro-cell SRCC") & (ref.subset == "all systems")]
    mine = con[(con.analysis == "macro-cell SRCC") & (con.subset == "all systems")]
    m = mine.merge(ref, on=["seed", "contrast"], suffixes=("", "_pub"))
    if len(m) != 5 * len(SEEDS):        # T-U, two T-vs-U interactions, NL-T - NL-U on C and D
        raise SystemExit(f"{len(m)} contrasts shared with the published tables, expected 15")
    gap = max(float(np.abs(m[c] - m[c + "_pub"]).max()) for c in ("observed", "lo95", "hi95"))
    if gap > 1e-9:
        raise SystemExit(f"bootstrap disagrees with the published contrasts by {gap:.2e}")
    return len(m), gap


def run_report(reps):
    tr, ev = load_rows(eval_labels=True)
    y = ev["eMOS_mean"].to_numpy()
    emo = emo_codes(ev)
    cid = (ev["system"] + "|" + ev["target_emotion"]).astype("category").cat.codes.to_numpy()
    sid = ev["system"].astype("category").cat.codes.to_numpy()
    subsets = {"all systems": np.ones(len(ev), bool),
               "no sys010": (ev["system"] != "sys010").to_numpy()}

    scores, crows, undefined, counts, t0 = [], [], 0, {}, time.time()
    for seed in SEEDS:
        cols = seed_columns(seed, ev)
        labels = list(cols)
        P = np.column_stack([cols[k] for k in labels])
        specs = contrast_specs(labels)
        W = np.array([[s.get(k, 0.0) for k in labels] for s in specs.values()]).T
        for sname, m in subsets.items():
            obs, u, counts[sname] = metrics(y[m], P[m], cid[m], emo[m])
            undefined += u
            for metric, v in obs.items():
                for lab, val in zip(labels, v):
                    cfg, model = lab.split("->")
                    scores.append({"subset": sname, "metric": metric, "seed": seed,
                                   "config": cfg, "model": model, "value": val})
            bt, u = boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(seed))
            undefined += u
            for metric, B in bt.items():
                D, o = B @ W, obs[metric] @ W
                for j, name in enumerate(specs):
                    mean, lo, hi, frac, n = interval(D[:, j])
                    crows.append({"analysis": metric, "subset": sname, "seed": seed,
                                  "contrast": name, "observed": o[j], "boot_mean": mean,
                                  "lo95": lo, "hi95": hi, "frac_positive": frac,
                                  "valid_reps": n})
            print(f"  seed {seed}  {sname:<12} {len(labels)} read-outs, B={reps}  "
                  f"[{time.time() - t0:.0f}s]", flush=True)

    sc, con = pd.DataFrame(scores), pd.DataFrame(crows)
    sc.to_csv(OUT / "scores.csv", index=False)
    con.to_csv(OUT / "contrasts.csv", index=False)
    if reps == REPS:
        n, gap = check_published(con)
        gate = (f"{n} contrasts shared with `audit_contrasts.csv` and `readout_contrasts.csv` "
                f"reproduce to {gap:.1e} (observed and both interval ends)")
    else:
        gate = f"NOT CHECKED against the published contrasts: B={reps}, not {REPS}"
    path = write_record(sc, con, undefined, counts, gate, reps)
    print(f"\n{gate}\nundefined correlations, observed and bootstrap: {undefined}")
    print(f"wrote {path}")


def summarise(con, metric, subset, name):
    g = con[(con.analysis == metric) & (con.subset == subset) & (con.contrast == name)]
    out = int(((g.lo95 > 0) | (g.hi95 < 0)).sum())
    return (f"{g.observed.mean():+.4f}", f"[{g.lo95.min():+.4f}, {g.hi95.max():+.4f}]",
            f"{out}/{len(g)}", f"{g.frac_positive.min():.3f}")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def write_record(sc, con, undefined, counts, gate, reps):
    lin = pd.read_csv(OUT / "linear_selected.csv")
    nl = pd.read_csv(OUT / "nl_selected.csv")
    L = ["# Phase 1 -- additive shift or changed mapping?\n",
         "Generated by `src/tds_phase1.py report`. Do not edit by hand; regenerate.\n",
         f"Frozen `{FEATURE}` features of the trained trunks, read-outs fitted on the 12,746 "
         "training rows and scored on the 2,731 released evaluation utterances. Values are "
         "means of the three seed-specific statistics; brackets are the span from the "
         "smallest lower to the largest upper end of the three seed-specific paired 95% "
         f"hierarchical-bootstrap intervals (systems, then utterances; B={reps}), not a "
         "calibrated interval for the mean. `excl. 0` counts the seeds whose own interval "
         "excludes zero.\n",
         f"Bootstrap check: {gate}.\n",
         f"Undefined correlations across every read-out, seed, subset and replicate: "
         f"**{undefined}**. Eligible groups, all systems: {counts['all systems'][0]} cells, "
         f"{counts['all systems'][1]} target emotions; without sys010: "
         f"{counts['no sys010'][0]} cells, {counts['no sys010'][1]} target emotions.\n"]

    L.append("## Read-outs\n")
    order = LINEAR + ["NL-U", "NL-(U+E)", "NL-T", "NL-INT"]
    views = [("macro-cell SRCC", "all systems"), ("R_target", "all systems"),
             ("R_target", "no sys010"), ("pooled SRCC", "all systems")]
    for cfg in ["C", "D", "A"]:
        rows = []
        for model in order:
            cells = []
            for metric, sub in views:
                v = sc[(sc.config == cfg) & (sc.model == model) & (sc.metric == metric)
                       & (sc.subset == sub)].value
                cells.append(f"{v.mean():.4f} ± {v.std():.3f}" if len(v) else "")
            if any(cells):
                rows.append([model] + cells)
        L.append(f"### {cfg} trunk\n")
        L.append(table(["read-out", "macro-cell", "R_target", "R_target excl. sys010",
                        "pooled"], rows))

    def block(title, names, metric, subset):
        L.append(f"### {title}\n")
        L.append(table(["contrast", "mean", "span of seed intervals", "excl. 0", "min frac>0"],
                       [[n, *summarise(con, metric, subset, n)] for n in names]))

    L.append("## Contrasts -- macro-cell SRCC, all systems (the metric of the published "
             "probe study)\n")
    for cfg in ["C", "D", "A"]:
        block(f"{cfg} trunk, linear",
              [f"{cfg}->U+E - {cfg}->U", f"{cfg}->T - {cfg}->U+E",
               f"{cfg}->INT - {cfg}->U+E", f"{cfg}->INT - {cfg}->T", f"{cfg}->T - {cfg}->U"],
              "macro-cell SRCC", "all systems")
    for cfg in NL_CONFIGS:
        block(f"{cfg} trunk, nonlinear",
              [f"{cfg}->NL-(U+E) - {cfg}->NL-U", f"{cfg}->NL-INT - {cfg}->NL-(U+E)",
               f"{cfg}->NL-T - {cfg}->NL-(U+E)", f"{cfg}->NL-INT - {cfg}->NL-T",
               f"{cfg}->NL-T - {cfg}->NL-U"], "macro-cell SRCC", "all systems")
    inter = ["interaction (D vs C) x (INT vs U+E)", "interaction (D vs C) x (T vs U+E)",
             "interaction (D vs C) x (T vs U)", "interaction (A vs C) x (INT vs U+E)",
             "interaction (A vs C) x (T vs U+E)", "interaction (A vs C) x (T vs U)",
             "interaction (D vs C) x (NL-INT vs NL-(U+E))"]
    block("Training x read-out interaction", inter, "macro-cell SRCC", "all systems")

    L.append("## How much of the old gap the additive term closes\n")
    rows = []
    for cfg, lo, mid, hi in [(c, "U", "U+E", "T") for c in ["C", "D", "A"]] + \
                            [(c, "NL-U", "NL-(U+E)", "NL-T") for c in NL_CONFIGS]:
        for metric in ["macro-cell SRCC", "R_target"]:
            g = con[(con.analysis == metric) & (con.subset == "all systems")]
            a = g[g.contrast == f"{cfg}->{mid} - {cfg}->{lo}"].observed.mean()
            b = g[g.contrast == f"{cfg}->{hi} - {cfg}->{lo}"].observed.mean()
            rows.append([cfg, metric, f"{hi} - {lo}", f"{b:+.4f}", f"{mid} - {lo}",
                         f"{a:+.4f}", f"{100 * a / b:.0f}%"])
    L.append(table(["trunk", "metric", "old gap", "value", "additive part", "value",
                    "share closed"], rows))

    L.append("## The same contrasts on R_target (plan sec. 19), all systems and without "
             "sys010\n")
    main = [f"{cfg}->{a} - {cfg}->{b}" for cfg in ["C", "D", "A"]
            for a, b in [("U+E", "U"), ("T", "U+E"), ("INT", "U+E"), ("INT", "T")]]
    main += [f"{cfg}->{a} - {cfg}->{b}" for cfg in NL_CONFIGS
             for a, b in [("NL-(U+E)", "NL-U"), ("NL-INT", "NL-(U+E)")]] + inter[:1] + inter[-1:]
    block("R_target, all systems", main, "R_target", "all systems")
    block("R_target, without sys010", main, "R_target", "no sys010")
    block("macro-cell SRCC, without sys010", main, "macro-cell SRCC", "no sys010")

    L.append("## Sensitivity: linear read-outs selected by held-out R_target instead of "
             "held-out pooled SRCC\n")
    L.append("Every linear read-out re-chooses its penalty under the plan's Phase 2 "
             "criterion. Declared in A20 as a sensitivity analysis, not an alternative "
             "primary.\n")
    rt = [f"{cfg}->{a}@rt - {cfg}->{b}@rt" for cfg in ["C", "D", "A"]
          for a, b in [("U+E", "U"), ("T", "U+E"), ("INT", "U+E"), ("INT", "T")]]
    rt.append("interaction (D vs C) x (INT@rt vs U+E@rt)")
    block("macro-cell SRCC, all systems", rt, "macro-cell SRCC", "all systems")
    block("R_target, all systems", rt, "R_target", "all systems")

    L.append("## Selected settings\n")
    L.append("Chosen by five-fold cross-validation grouped by training system, on training "
             "rows only. `lambda_delta = inf` is U+E; `lambda_w = 5 lambda_delta` is T.\n")
    rows = []
    for r in lin[lin.model.isin(["U+E", "T", "INT"])].itertuples():
        rows.append([r.config, r.seed, r.model, r.selected_by, f"{r.lambda_w:g}",
                     f"{r.lambda_delta:g}", f"{r.cv_score:.4f}",
                     r.note if isinstance(r.note, str) else ""])
    L.append(table(["trunk", "seed", "read-out", "selected by", "lambda_w", "lambda_delta",
                    "CV score", "note"], rows))
    L.append(table(["trunk", "seed", "read-out", "parameters", "weight decay", "steps",
                    "CV SRCC", "train MSE"],
                   [[r.config, r.seed, r.model, f"{r.n_params:,}", f"{r.weight_decay:g}",
                     r.steps, f"{r.cv_srcc:.4f}", f"{r.final_train_mse:.4f}"]
                    for r in nl.itertuples()]))

    L.append("## Files\n")
    files = (sorted(OUT.glob("*.csv")) + sorted(PRED.glob("*.csv"))
             + [Path(__file__).resolve()])
    L.append(table(["file", "sha256"],
                   [[f"`{f.relative_to(ROOT).as_posix()}`", f"`{sha16(f)}`"] for f in files]))
    path = OUT / "PHASE1_RESULTS.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def dense_int(X, y, e, lw, ld, Xn, en):
    """INT by brute force: explicit (a_e, w, d_e), d_K eliminated by the sum-to-zero rule."""
    n, d = X.shape
    Z = np.zeros((n, K + d + (K - 1) * d))
    Zn = np.zeros((len(Xn), Z.shape[1]))
    for M, A, c in [(Z, X, e), (Zn, Xn, en)]:
        M[np.arange(len(A)), c] = 1.0
        M[:, K:K + d] = A
        for k in range(K - 1):
            M[c == k, K + d + k * d:K + d + (k + 1) * d] = A[c == k]
            M[c == K - 1, K + d + k * d:K + d + (k + 1) * d] = -A[c == K - 1]
    pen = np.zeros((Z.shape[1], Z.shape[1]))
    pen[K:K + d, K:K + d] = lw * np.eye(d)
    pen[K + d:, K + d:] = ld * np.kron(np.eye(K - 1) + np.ones((K - 1, K - 1)), np.eye(d))
    return Zn @ np.linalg.solve(Z.T @ Z + pen, Z.T @ y)


def run_selftest():
    rng = np.random.RandomState(0)
    n, d = 900, 7
    X = rng.randn(n, d).astype(np.float64)
    e = rng.randint(0, K, n)
    y = X @ rng.randn(d) + (X * rng.randn(K, d)[e]).sum(1) + rng.randn(K)[e] + rng.randn(n)
    Xn, en = rng.randn(300, d), rng.randint(0, K, 300)
    w = Within(X, y, e)

    gap = max(float(np.abs(w.predict(Xn, en, w.int_coefs(ld, [lw])[lw])
                           - dense_int(X, y, e, lw, ld, Xn, en)).max())
              for lw, ld in [(1, 1), (50, 10), (5, 1000), (5e4, 1), (1, 1e6), (500, 100)])
    print(f"  INT solver vs dense constrained solve          max |diff| {gap:.1e}")
    assert gap < 1e-8

    # U+E against a ridge on [dummies, X] with the dummies left unpenalised
    Z, Zn = np.hstack([np.eye(K)[e], X]), np.hstack([np.eye(K)[en], Xn])
    pen = np.diag([0.0] * K + [30.0] * d)
    ue = w.predict(Xn, en, [w.ue_coef(30.0)] * K)
    gap = float(np.abs(ue - Zn @ np.linalg.solve(Z.T @ Z + pen, Z.T @ y)).max())
    print(f"  U+E vs dummy-variable ridge, dummies free      max |diff| {gap:.1e}")
    assert gap < 1e-8

    shift = rng.randn(K) * 3
    w2 = Within(X, y + shift[e], e)
    gap = max(float(np.abs(w2.ue_coef(30.0) - w.ue_coef(30.0)).max()),
              float(np.abs(w2.predict(Xn, en, [w2.ue_coef(30.0)] * K) - ue - shift[en]).max()))
    print(f"  U+E under a per-emotion label shift: direction unchanged, "
          f"prediction moves by the shift    {gap:.1e}")
    assert gap < 1e-8

    gap = float(np.abs(w.predict(Xn, en, w.int_coefs(1e13, [30.0])[30.0]) - ue).max())
    print(f"  INT at lambda_delta=1e13 vs U+E                max |diff| {gap:.1e}")
    assert gap < 1e-6

    # nesting on the real features, all training rows; no evaluation label is read
    tr, ev = load_rows()
    ytr, etr, eev = tr["eMOS_mean"].to_numpy(np.float64), emo_codes(tr), emo_codes(ev)
    tag = trunk_tags()[0]
    Xtr, Xev = load_feats(tag, FEATURE)
    fit = Fitted(Xtr, ytr, etr)
    gap = max(float(np.abs(fit.predict("INT", K * a, a, Xev, eev)
                           - fit.predict("T", K * a, a, Xev, eev)).max()) for a in ALPHAS)
    print(f"  INT on the T diagonal vs spl_probe's T         max |diff| {gap:.1e}  ({tag})")
    assert gap < 1e-9
    gap = max(float(np.abs(fit.predict("INT", lw, np.inf, Xev, eev)
                           - fit.predict("U+E", lw, np.inf, Xev, eev)).max())
              for lw in LAMBDA_W)
    print(f"  INT at lambda_delta=inf vs U+E                 max |diff| {gap:.1e}")
    assert gap == 0.0

    # the scorer and the bootstrap, against the published implementations
    yv = rng.randint(1, 9, 400) / 2.0
    Pv = np.column_stack([yv + rng.randn(400), rng.randint(0, 5, 400).astype(float),
                          np.zeros(400)])
    ref = np.array([srcc(yv, Pv[:, j]) for j in range(3)])
    got = rank_corr(yv, Pv)
    assert np.isnan(got[2]) and np.isnan(ref[2])
    print(f"  rank_corr vs scipy.stats.spearmanr, with ties  max |diff| "
          f"{np.abs(got[:2] - ref[:2]).max():.1e}")
    assert np.abs(got[:2] - ref[:2]).max() < 1e-12

    _, evl = load_rows(eval_labels=True)
    yy = evl["eMOS_mean"].to_numpy()
    cid = (evl["system"] + "|" + evl["target_emotion"]).astype("category").cat.codes.to_numpy()
    sid = evl["system"].astype("category").cat.codes.to_numpy()
    old = pd.read_csv(PPRED / f"{tag}_{FEATURE}_probepreds.csv")      # published U and T only
    P = old[["U", "T"]].to_numpy()
    a = hier_boot(yy, [P[:, 0], P[:, 1]], cid, sid, macro_cell, 25, np.random.RandomState(7))
    b, _ = boot(yy, P, cid, sid, emo_codes(evl), 25, np.random.RandomState(7))
    gap = float(np.abs(a - b["macro-cell SRCC"]).max())
    print(f"  bootstrap vs spl_audit.hier_boot, 25 resamples max |diff| {gap:.1e}")
    assert gap < 1e-12
    print("SELFTEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest", help="solver, nesting and scorer checks")
    sub.add_parser("linear", help="U, U+E, T, INT (CPU)")
    nl = sub.add_parser("nonlinear", help="NL-(U+E), NL-INT (GPU)")
    nl.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    rep = sub.add_parser("report", help="contrasts and PHASE1_RESULTS.md")
    rep.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "selftest":
        run_selftest()
    elif args.cmd == "linear":
        run_linear()
    elif args.cmd == "nonlinear":
        run_nonlinear(args.device)
    else:
        run_report(args.reps)


if __name__ == "__main__":
    main()
