"""Amendment A23: post hoc analyses for the SPL letter (outputs/final/A23_protocol.md).

    P1     RAVDESS pooled vs fold-wise discrepancy, CREMA-D beside it
    A23.4  CREMA-D cut to RAVDESS's shape: 25 draws of 12 + 12 actors
    P2     an intended-category recognizer (multinomial logistic regression on the A21 features)
    P3     pooled VoiceMOS scores, system influence, D's index swap, the T read-out swap (A23.1), within actor (A23.3)
    P4     one retune of NL-(U+E) and NL-INT on a widened grid

Steps: selftest, dryrun, freeze, predict (--part rec | swap | small), hash (--round 1 | 2), score (round 1, once),
nl (GPU), score-nl (round 2, once). New bootstraps consume the registered random streams, so new columns are paired
with the registered read-outs.
"""

import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script directory

import numpy as np
import pandas as pd

import tds_external as X

ROOT = X.ROOT
TDS = X.TDS
FINAL = ROOT / "outputs" / "final"
PROTOCOL = FINAL / "A23_protocol.md"
DRAFT = FINAL / "A23_draft.md"
A24_PROTOCOL = FINAL / "A24_protocol.md"
A24_DRAFT = FINAL / "A24_draft.md"
LOG = ROOT / "voicemos_spl_plan_amendments.md"
P2DIR = TDS / "phase2"
EVAL_PREDS = ROOT / "outputs" / "spl" / "eval_preds"
VM = "voicemos"

# Frozen by amendment A23.
REPS, SEED = 4000, 0
LINEAR = ["U", "U+E", "T", "INT"]
SMALL_DRAWS, SMALL_SEED0, SMALL_PER_SEX, SMALL_CLIPS, SMALL_FOLDS = 25, 2300, 12, 8, 6
REC_C = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
REC_MAX_ITER = 5000
NL4_MODELS = ["NL-(U+E)", "NL-INT"]
NL4_WD = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
NL4_STEPS = [60, 125, 250, 500, 1000, 2000]
D_TRUNKS = {"WavLM D": "spl_eval_D", "HuBERT D": "spl_hub_D"}


class Where:
    """A real run under outputs/final/, or a dry run on synthetic labels under final_dryrun/."""

    def __init__(self, dry=False):
        self.dry = dry
        self.root = ROOT / "outputs" / ("final_dryrun" if dry else "final")
        self.preds = self.root / "preds"
        self.results = self.root / "results"
        self.ext = X.Paths(dry=dry)
        self.ext_results = TDS / "phase4_dryrun" / "results" if dry else X.P5


def frozen(w):
    if not w.dry and not PROTOCOL.exists():
        raise SystemExit(f"{PROTOCOL.relative_to(ROOT)} does not exist: A23 must be frozen "
                         "before any of its steps reads a label")


def sha(path):
    return X.sha(path)


def interval(d):
    from spl_audit import interval as iv
    d = np.asarray(d, float)
    if not np.isfinite(d).any():
        return np.nan, np.nan, np.nan, np.nan, 0
    return iv(d)


def append_log(text):
    """Append to the CRLF amendment log; the existing bytes must come back unchanged."""
    raw = LOG.read_bytes()
    if raw.count(b"\n") != raw.count(b"\r\n") or not raw.endswith(b"\r\n"):
        raise SystemExit("the amendment log is not uniformly CRLF")
    body = ("\n" + text.replace("\r\n", "\n").strip("\n") + "\n").replace("\n", "\r\n")
    LOG.write_bytes(raw + body.encode("utf-8"))
    new = LOG.read_bytes()
    if new[:len(raw)] != raw or new.count(b"\n") != new.count(b"\r\n"):
        raise SystemExit("appending to the amendment log went wrong")


def ext_rows(w, corpus):
    lab = X.corpus_rows(w.ext, corpus)
    names = X.CORPORA[corpus]["emotions"]
    e = np.array([names.index(v) for v in lab["emotion"]])
    return lab, lab["y"].to_numpy(np.float64), e, lab["fold"].to_numpy(), \
        lab["actor"].to_numpy(), names


def ext_registered(w, corpus, lab, family="linear"):
    out = {}
    for enc in X.ENCODERS:
        t = pd.read_csv(w.ext.preds / f"{corpus}_{enc}_{family}.csv")
        if not (t["clip"].to_numpy() == lab["clip"].to_numpy()).all():
            raise SystemExit(f"{corpus} {enc} {family}: rows do not match the labels")
        out[enc] = t
    return out


def vm_rows(w):
    """VoiceMOS training rows, folds and labels, and evaluation rows and labels (synthetic EMOS in a dry run)."""
    import tds_phase1 as p1
    import tds_phase2 as p2
    tr, ev, y_tr, e_tr, folds = p2.train_frame()
    if w.dry:
        rng = np.random.RandomState(12345)
        y_tr = 1 + 4 * rng.rand(len(tr))
        y_ev = np.round(1 + 4 * rng.rand(len(ev)), 1)
    else:
        _, evl = p1.load_rows(eval_labels=True)
        if not (evl["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
            raise SystemExit("evaluation rows and labels disagree")
        y_ev = evl["eMOS_mean"].to_numpy(np.float64)
    cid = (ev["system"] + "|" + ev["target_emotion"]).astype("category").cat.codes.to_numpy()
    sid = ev["system"].astype("category").cat.codes.to_numpy()
    return {"tr": tr, "ev": ev, "y_tr": np.asarray(y_tr, np.float64), "e_tr": e_tr,
            "folds": folds, "y": y_ev, "e": p1.emo_codes(ev), "cid": cid, "sid": sid}


def vm_registered(ev):
    cols = {}
    for enc in X.ENCODERS:
        t = pd.read_csv(P2DIR / "preds" / f"{enc}_preds.csv")
        if not (t["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
            raise SystemExit(f"{enc}: Phase 2 predictions do not match the evaluation rows")
        cols.update({(enc, m): t[m].to_numpy(np.float64) for m in t.columns.drop("wav_id")})
    return cols


def vm_features(enc):
    import tds_phase2 as p2
    cfg = json.loads((P2DIR / "pipeline.json").read_text("utf-8"))[enc]
    return (p2.layer(enc, "train", cfg["layer"]), p2.layer(enc, "eval", cfg["layer"]),
            cfg["prescale"])


def vm_resamples(sid, cid, reps, rng):
    """`tds_phase1.boot`'s resamples (systems, then utterances; own cell ids per draw), from the same stream."""
    sys_rows = [np.flatnonzero(sid == s) for s in np.unique(sid)]
    span = int(cid.max()) + 1
    for _ in range(reps):
        pick = rng.randint(0, len(sys_rows), len(sys_rows))
        parts = [sys_rows[g][rng.randint(0, len(sys_rows[g]), len(sys_rows[g]))]
                 for g in pick]
        yield (np.concatenate(parts),
               np.concatenate([cid[pt] + k * span for k, pt in enumerate(parts)]))


def fold_resamples(actor, fold, reps, rng):
    """A22's `fold_boot` resamples, one index array per outer fold, from the same stream."""
    rows_of = [[np.flatnonzero((fold == f) & (actor == a)) for a in np.unique(actor[fold == f])]
               for f in np.unique(fold)]
    for _ in range(reps):
        yield [np.concatenate([rows[j] for j in rng.randint(0, len(rows), len(rows))])
               for rows in rows_of]


def partial_pair(y, a, b):
    """A24: rho(y, a | b) and rho(y, b | a), from Pearson correlations of average ranks."""
    import tds_phase1 as p1
    rya, ryb = p1.rank_corr(y, np.column_stack([a, b]))
    rab = p1.rank_corr(a, b[:, None])[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((rya - ryb * rab) / np.sqrt((1 - ryb ** 2) * (1 - rab ** 2)),
                (ryb - rya * rab) / np.sqrt((1 - rya ** 2) * (1 - rab ** 2)))


def partial_mean(y, a, b, codes, K, min_n):
    """Mean over the eligible groups of the two partials, and the number of groups where a partial is undefined."""
    vals, undefined = [], 0
    for k in range(K):
        r = np.flatnonzero(codes == k)
        if len(r) >= min_n and len(np.unique(y[r])) > X.MIN_DISTINCT:
            v = np.array(partial_pair(y[r], a[r], b[r]), float)
            undefined += int(np.isnan(v).sum())
            vals.append(v)
    if not vals:
        return np.full(2, np.nan), undefined
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.array(vals), axis=0), undefined


def swap_stat(M, elig):
    """S: over eligible targets e, M[e, e] minus the mean of M[e, j] over the other j (undefined cells skipped)."""
    vals = []
    for k in range(M.shape[0]):
        if not elig[k] or not np.isfinite(M[k, k]):
            continue
        off = np.delete(M[k], k)
        off = off[np.isfinite(off)]
        if len(off):
            vals.append(M[k, k] - off.mean())
    return float(np.mean(vals)) if vals else np.nan


def rec_score(prob, e, names):
    """p(target | clip); for RAVDESS neutral and calm clips p(neutral) + p(calm)."""
    s = prob[np.arange(len(e)), e].copy()
    if "neutral" in names and "calm" in names:
        low = [names.index("neutral"), names.index("calm")]
        m = np.isin(e, low)
        s[m] = prob[m][:, low].sum(1)
    return s


def group_mean(v, codes):
    """Mean of v (rows x columns) inside each code, broadcast back to the rows."""
    _, inv = np.unique(codes, return_inverse=True)
    v = np.asarray(v, float)
    v2 = v[:, None] if v.ndim == 1 else v
    sums = np.zeros((inv.max() + 1, v2.shape[1]))
    np.add.at(sums, inv, v2)
    means = sums / np.bincount(inv)[:, None]
    out = means[inv]
    return out[:, 0] if v.ndim == 1 else out


def within_actor(y, P, e, cell, K):
    """A23.3: per target, Spearman of rates and predictions centred inside actor x emotion cells of 2+ clips."""
    import tds_phase1 as p1
    _, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= 2
    y, P, e, cell = y[keep], P[keep], e[keep], cell[keep]
    yc, Pc = y - group_mean(y, cell), P - group_mean(P, cell)
    R, elig = np.full((K, P.shape[1]), np.nan), np.zeros(K, bool)
    for k in range(K):
        r = np.flatnonzero(e == k)
        if len(r) >= X.EMO_MIN_N and len(np.unique(y[r])) > X.MIN_DISTINCT:
            elig[k] = True
            R[k] = p1.rank_corr(yc[r], Pc[r])
    return R, elig


def within_actor_boot(y, P, e, actor, K, reps, rng):
    """Actors with replacement, as A22's `actor_boot`; each drawn copy of an actor forms its own cells."""
    acts = np.unique(actor)
    rows_of = [np.flatnonzero(actor == a) for a in acts]
    R = np.empty((reps, K, P.shape[1]))
    E = np.empty((reps, K), bool)
    for b in range(reps):
        draws = rng.randint(0, len(acts), len(acts))
        idx = np.concatenate([rows_of[i] for i in draws])
        cell = np.concatenate([k * K + e[rows_of[i]] for k, i in enumerate(draws)])
        R[b], E[b] = within_actor(y[idx], P[idx], e[idx], cell, K)
    return R, E


def zscore_within(P, fold, e):
    """P1.4b: predictions standardised inside each test fold x emotion, from themselves."""
    Z = np.full_like(P, np.nan, dtype=float)
    for f in np.unique(fold):
        for k in np.unique(e):
            r = (fold == f) & (e == k)
            if r.any():
                v = P[r]
                sd = v.std(0)
                Z[r] = (v - v.mean(0)) / np.where(sd > 0, sd, np.nan)
    return Z


def training_intercepts(y, e, fold, models):
    """P1.4c: each registered prediction's intercept, the mean outer-training rate of its emotion (all clips for U)."""
    out = np.empty((len(y), len(models)))
    for f in np.unique(fold):
        te, tr = fold == f, fold != f
        for j, m in enumerate(models):
            if m == "U":
                out[te, j] = y[tr].mean()
            else:
                for k in np.unique(e[te]):
                    out[te & (e == k), j] = y[tr & (e == k)].mean()
    return out


def small_design(w, n_draws=SMALL_DRAWS):
    """CREMA-D draws: 12 + 12 eligible actors, 8 clips per actor and emotion, folds dealt by sex. Reads no rate."""
    lab, _, _, _, _, names = ext_rows(w, "cremad")
    counts = (lab.groupby(["actor", "emotion"]).size().unstack(fill_value=0)
              .reindex(columns=names, fill_value=0))
    eligible = counts.index[(counts >= SMALL_CLIPS).all(axis=1)]
    sex = lab.drop_duplicates("actor").set_index("actor")["sex"]
    males = sorted(a for a in eligible if sex[a] == "M")
    females = sorted(a for a in eligible if sex[a] == "F")
    clips = lab.groupby(["actor", "emotion"])["clip"].apply(sorted)
    frames = []
    for d in range(n_draws):
        rng = np.random.RandomState(SMALL_SEED0 + d)
        pm = sorted(rng.choice(males, SMALL_PER_SEX, replace=False))
        pf = sorted(rng.choice(females, SMALL_PER_SEX, replace=False))
        fold = {a: i % SMALL_FOLDS for i, a in enumerate(pm)}
        fold.update({a: i % SMALL_FOLDS for i, a in enumerate(pf)})
        rows = []
        for a in sorted(pm + pf):
            for emo in names:
                for c in rng.choice(clips[(a, emo)], SMALL_CLIPS, replace=False):
                    rows.append({"draw": d, "actor": a, "sex": sex[a], "emotion": emo,
                                 "clip": c, "fold": fold[a]})
        frames.append(pd.DataFrame(rows))
    return counts, males, females, pd.concat(frames, ignore_index=True)


def fit_linear(F, prescale, y, e, fold, names):
    """A22's linear procedure: penalties by mean inner R_target, first maximum; PCA and scaling from training rows."""
    import tds_phase1 as p1
    from tds_phase2 import Pipeline
    pred = {m: np.full(len(y), np.nan) for m in LINEAR}
    chosen = []
    with X.emotion_set(names) as k:
        for f in sorted(set(fold)):
            tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            rows = []
            for g in sorted(set(fold[tr])):
                a, b = tr[fold[tr] != g], tr[fold[tr] == g]
                pipe = Pipeline(F[a], prescale)
                fit = p1.Fitted(pipe(F[a]), y[a], e[a])
                for cand, (m, lw, ld, p) in enumerate(X.candidates(fit, pipe(F[b]), e[b], k)):
                    rows.append({"outer_fold": f, "inner_fold": g, "cand": cand, "model": m,
                                 "lambda_w": lw, "lambda_delta": ld,
                                 "r_target": p1.r_target_1(y[b], p, e[b])})
            cv = pd.DataFrame(rows)
            pipe = Pipeline(F[tr], prescale)
            final = p1.Fitted(pipe(F[tr]), y[tr], e[tr])
            Xte = pipe(F[te])
            for m in LINEAR:
                c = p1.choose(cv, m, "r_target")
                pred[m][te] = final.predict(m, c.lambda_w, c.lambda_delta, Xte, e[te])
                chosen.append({"outer_fold": f, "model": m, "lambda_w": c.lambda_w,
                               "lambda_delta": c.lambda_delta, "inner_r_target": c.score})
    return pred, chosen


def logistic(C):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=REC_MAX_ITER)


def rec_fit(Fa, ea, Fb_list, K, prescale):
    """Inner log-loss of every C over the given (train, held-out) splits."""
    from sklearn.metrics import log_loss
    from tds_phase2 import Pipeline
    losses = {C: [] for C in REC_C}
    for a_rows, b_rows in Fb_list:
        pipe = Pipeline(Fa[a_rows], prescale)
        Xa, Xb = pipe(Fa[a_rows]), pipe(Fa[b_rows])
        for C in REC_C:
            m = logistic(C).fit(Xa, ea[a_rows])
            losses[C].append(log_loss(ea[b_rows], m.predict_proba(Xb), labels=list(range(K))))
    mean = {C: float(np.mean(v)) for C, v in losses.items()}
    return min(mean, key=lambda c: mean[c]), mean


def predict_rec(w):
    """P2: the recognizer's held-out p(target | clip) on all three corpora."""
    from tds_phase2 import Pipeline
    w.preds.mkdir(parents=True, exist_ok=True)
    warn = []
    for corpus in [VM] + list(X.CORPORA):
        for enc in X.ENCODERS:
            out = w.preds / f"rec_{corpus}_{enc}.csv"
            if out.exists():
                print(f"[skip] {out.name} exists")
                continue
            t0, sel = time.time(), []
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if corpus == VM:
                    d = vm_rows(w)
                    Ftr, Fev, prescale = vm_features(enc)
                    K = 5
                    C, mean = rec_fit(Ftr, d["e_tr"], d["folds"], K, prescale)
                    pipe = Pipeline(Ftr, prescale)
                    m = logistic(C).fit(pipe(Ftr), d["e_tr"])
                    prob = m.predict_proba(pipe(Fev))
                    if list(m.classes_) != list(range(K)):
                        raise SystemExit("VoiceMOS: a class is missing from training")
                    frame = pd.DataFrame({"wav_id": d["ev"]["wav_id"],
                                          "REC": rec_score(prob, d["e"], ["x"] * K)})
                    sel.append({"fold": "all", "C": C, **{f"loss_C={c:g}": v
                                                          for c, v in mean.items()}})
                else:
                    lab, _, e, fold, _, names = ext_rows(w, corpus)
                    K = len(names)
                    F, prescale, _ = X.features(enc, corpus, lab["clip"])
                    score = np.full(len(lab), np.nan)
                    for f in sorted(set(fold)):
                        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                        splits = [(tr[fold[tr] != g], tr[fold[tr] == g])
                                  for g in sorted(set(fold[tr]))]
                        C, mean = rec_fit(F, e, splits, K, prescale)
                        pipe = Pipeline(F[tr], prescale)
                        m = logistic(C).fit(pipe(F[tr]), e[tr])
                        if list(m.classes_) != list(range(K)):
                            raise SystemExit(f"{corpus} fold {f}: a class is missing")
                        score[te] = rec_score(m.predict_proba(pipe(F[te])), e[te], names)
                        sel.append({"fold": f, "C": C, **{f"loss_C={c:g}": v
                                                          for c, v in mean.items()}})
                    frame = lab[["clip", "actor", "fold", "emotion"]].assign(REC=score)
            n_warn = sum("converge" in str(c.message).lower() for c in caught)
            warn.append({"corpus": corpus, "encoder": enc, "convergence_warnings": n_warn})
            frame.to_csv(out, index=False)
            pd.DataFrame(sel).to_csv(w.preds / f"rec_{corpus}_{enc}_selection.csv", index=False)
            print(f"  P2 {corpus} {enc}: chosen C {[s['C'] for s in sel]}; convergence "
                  f"warnings {n_warn}  [{time.time() - t0:.0f}s]", flush=True)
    if warn:
        pd.DataFrame(warn).to_csv(w.preds / "rec_warnings.csv", index=False)


def predict_swap(w):
    """A23.1: rebuild T at its recorded penalties, check it, and score every clip with every target's read-out."""
    from spl_probe import Probe
    from tds_phase2 import Pipeline
    w.preds.mkdir(parents=True, exist_ok=True)
    checks = []
    for corpus in [VM] + list(X.CORPORA):
        for enc in X.ENCODERS:
            out = w.preds / f"tswap_{corpus}_{enc}.csv"
            if out.exists():
                print(f"[skip] {out.name} exists")
                continue
            t0 = time.time()
            if corpus == VM:
                d = vm_rows(w)
                Ftr, Fev, prescale = vm_features(enc)
                sel = pd.read_csv(P2DIR / "linear_selected.csv")
                alpha = float(sel[(sel.encoder == enc) & (sel.model == "T")].lambda_delta.iloc[0])
                pipe = Pipeline(Ftr, prescale)
                t = Probe("T", pipe(Ftr), d["y_tr"], d["e_tr"])
                Xev = pipe(Fev)
                diag = t.predict(Xev, d["e"], alpha)
                worst = (np.nan if w.dry else
                         float(np.abs(diag - vm_registered(d["ev"])[(enc, "T")]).max()))
                names = ["Neutral", "Angry", "Happy", "Sad", "Surprise"]
                frame = pd.DataFrame({"wav_id": d["ev"]["wav_id"]})
                for j, nm in enumerate(names):
                    frame[f"T_{nm}"] = t.predict(Xev, np.full(len(Xev), j), alpha)
            else:
                lab, y, e, fold, _, names = ext_rows(w, corpus)
                F, prescale, _ = X.features(enc, corpus, lab["clip"])
                reg = ext_registered(w, corpus, lab)[enc]["T"].to_numpy()
                chosen = pd.read_csv(w.ext.sel / f"{corpus}_{enc}_linear_chosen.csv")
                M = np.full((len(lab), len(names)), np.nan)
                worst = 0.0
                with X.emotion_set(names):
                    for f in sorted(set(fold)):
                        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                        alpha = float(chosen[(chosen.outer_fold == f)
                                             & (chosen.model == "T")].lambda_delta.iloc[0])
                        pipe = Pipeline(F[tr], prescale)
                        t = Probe("T", pipe(F[tr]), y[tr], e[tr])
                        Xte = pipe(F[te])
                        worst = max(worst, float(np.abs(t.predict(Xte, e[te], alpha)
                                                        - reg[te]).max()))
                        for j in range(len(names)):
                            M[te, j] = t.predict(Xte, np.full(len(te), j), alpha)
                frame = lab[["clip", "actor", "fold", "emotion"]].copy()
                for j, nm in enumerate(names):
                    frame[f"T_{nm}"] = M[:, j]
            checks.append({"corpus": corpus, "encoder": enc, "max_abs_diff_vs_registered": worst})
            print(f"  A23.1 {corpus} {enc}: rebuilt T against the registered predictions, "
                  f"max |diff| {worst:.1e}  [{time.time() - t0:.0f}s]", flush=True)
            if np.isfinite(worst) and worst > 1e-8:
                raise SystemExit(f"{corpus} {enc}: the rebuilt T does not reproduce the "
                                 "registered predictions -- stop and look")
            frame.to_csv(out, index=False)
    if checks:
        prev = w.preds / "tswap_checks.csv"
        old = pd.read_csv(prev) if prev.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(checks)]).to_csv(prev, index=False)


def predict_small(w, n_draws=SMALL_DRAWS):
    """A23.4: A22's linear procedure on every draw, both encoders; resumable per draw."""
    w.preds.mkdir(parents=True, exist_ok=True)
    counts, males, females, draws = small_design(w, n_draws)
    counts.to_csv(w.preds / "small_actor_emotion_counts.csv")
    draws.to_csv(w.preds / "small_draws.csv", index=False)
    print(f"  A23.4: {len(males)} male and {len(females)} female actors with at least "
          f"{SMALL_CLIPS} included clips in every emotion", flush=True)
    lab, y_all, _, _, _, names = ext_rows(w, "cremad")
    y_of = pd.Series(y_all, index=lab["clip"])
    full = {enc: X.features(enc, "cremad", lab["clip"]) for enc in X.ENCODERS}
    pos = pd.Series(np.arange(len(lab)), index=lab["clip"])
    for d, g in draws.groupby("draw"):
        for enc in X.ENCODERS:
            out = w.preds / f"small_d{d:02d}_{enc}.csv"
            if out.exists():
                continue
            t0 = time.time()
            F, prescale, _ = full[enc]
            Fd = F[pos.loc[g["clip"]].to_numpy()]
            y = y_of.loc[g["clip"]].to_numpy(np.float64)
            e = np.array([names.index(v) for v in g["emotion"]])
            pred, chosen = fit_linear(Fd, prescale, y, e, g["fold"].to_numpy(), names)
            g[["clip", "actor", "fold", "emotion"]].assign(**pred).to_csv(out, index=False)
            pd.DataFrame(chosen).to_csv(w.preds / f"small_d{d:02d}_{enc}_chosen.csv",
                                        index=False)
            print(f"  A23.4 draw {d:02d} {enc}: {len(g)} clips  [{time.time() - t0:.0f}s]",
                  flush=True)


def predict_nl(w, device, wds=NL4_WD, steps=NL4_STEPS, only=None):
    """P4: NL-(U+E) and NL-INT on the widened grid; each held-out set predicted once at the selected point."""
    import tds_phase1 as p1
    from tds_phase2 import NL, Pipeline, first_max, nl_predict
    w.preds.mkdir(parents=True, exist_ok=True)

    def run(F, prescale, y, e, splits, final_tr, final_te):
        q = p1.onehot(e)
        inner = []
        for a, b in splits:                     # each split's PCA once, shared by both models
            pipe = Pipeline(F[a], prescale)
            inner.append((a, b, pipe(F[a]), pipe(F[b])))
        pipe = Pipeline(F[final_tr], prescale)
        Xtr, Xte = pipe(F[final_tr]), pipe(F[final_te])
        out, sel = {}, []
        for m in NL4_MODELS:
            target_in = NL[m][0]
            held = {(wd, s): [] for wd in wds for s in steps}
            for gi, (a, b, Xa, Xb) in enumerate(inner):
                A = np.hstack([Xa, q[a]]) if target_in else Xa
                B = np.vstack([A, np.hstack([Xb, q[b]]) if target_in else Xb])
                Qb = np.vstack([q[a], q[b]])
                for wd in wds:
                    p = nl_predict(m, A, y[a], q[a], wd, B, Qb, steps, device)
                    for s in steps:
                        v = p1.r_target_1(y[b], p[s][len(a):], e[b])
                        held[(wd, s)].append(v)
                        sel.append({"model": m, "inner_split": gi, "weight_decay": wd,
                                    "steps": s, "r_target": v,
                                    "train_mse": float(np.mean((p[s][:len(a)] - y[a]) ** 2))})
            mean = {key: float(np.nanmean(v)) for key, v in held.items()}
            wd, s = first_max(mean)
            A = np.hstack([Xtr, q[final_tr]]) if target_in else Xtr
            Bt = np.hstack([Xte, q[final_te]]) if target_in else Xte
            out[m] = nl_predict(m, A, y[final_tr], q[final_tr], wd, Bt, q[final_te], [s],
                                device)[s]
            sel.append({"model": m, "inner_split": "chosen", "weight_decay": wd, "steps": s,
                        "r_target": mean[(wd, s)], "train_mse": np.nan})
        return out, sel

    for corpus in [VM] + list(X.CORPORA):
        if only and corpus not in only:
            continue
        for enc in X.ENCODERS:
            if only and enc not in only.get(corpus, X.ENCODERS):
                continue
            out = w.preds / f"nl4_{corpus}_{enc}.csv"
            if out.exists():
                print(f"[skip] {out.name} exists")
                continue
            t0 = time.time()
            if corpus == VM:
                d = vm_rows(w)
                Ftr, Fev, prescale = vm_features(enc)
                F = np.vstack([Ftr, Fev])
                y = np.concatenate([d["y_tr"], np.zeros(len(Fev))])   # eval rows never fitted
                e = np.concatenate([d["e_tr"], d["e"]])
                n = len(Ftr)
                pred, sel = run(F, prescale, y, e, d["folds"], np.arange(n),
                                np.arange(n, len(F)))
                frame = pd.DataFrame({"wav_id": d["ev"]["wav_id"], **pred})
            else:
                lab, y, e, fold, _, names = ext_rows(w, corpus)
                F, prescale, _ = X.features(enc, corpus, lab["clip"])
                pred = {m: np.full(len(lab), np.nan) for m in NL4_MODELS}
                sel = []
                with X.emotion_set(names):
                    for f in sorted(set(fold)):
                        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                        splits = [(tr[fold[tr] != g], tr[fold[tr] == g])
                                  for g in sorted(set(fold[tr]))]
                        p, s = run(F, prescale, y, e, splits, tr, te)
                        for m in NL4_MODELS:
                            pred[m][te] = p[m]
                        sel += [dict(r, outer_fold=f) for r in s]
                frame = lab[["clip", "actor", "fold", "emotion"]].assign(**pred)
            frame.to_csv(out, index=False)
            pd.DataFrame(sel).to_csv(w.preds / f"nl4_{corpus}_{enc}_selection.csv", index=False)
            print(f"  P4 {corpus} {enc}  [{time.time() - t0:.0f}s]", flush=True)


def hashed_inputs(w, rnd):
    reg = []
    if rnd == 1:
        reg += sorted(w.ext.labels.glob("labels_*.csv"))
        reg += sorted(w.ext.preds.glob("*_linear.csv"))
        reg += sorted(w.ext.sel.glob("*_linear_chosen.csv"))
        reg += sorted(EVAL_PREDS.glob("spl_eval_D_s*_evalpreds.csv"))
        reg += sorted(EVAL_PREDS.glob("spl_hub_D_s*_evalpreds.csv"))
    else:
        reg += sorted(w.ext.preds.glob("*.csv"))
    reg += [P2DIR / "preds" / f"{enc}_preds.csv" for enc in X.ENCODERS]
    reg += [P2DIR / "linear_selected.csv", P2DIR / "pipeline.json",
            ROOT / "outputs" / "spl" / "probe_feats" / "eval_rows.csv",
            ROOT / "outputs" / "spl" / "probe_feats" / "train_rows.csv"]
    reg += sorted((TDS / "phase4" / "feats").glob("*_meta.json"))
    reg += sorted((TDS / "frozen_feats").glob("*_meta.json"))
    code = [ROOT / "src" / f for f in ["tds_a23.py", "tds_external.py", "tds_phase1.py",
                                      "tds_phase2.py", "spl_probe.py", "spl_nlprobe.py",
                                      "spl_audit.py", "train.py"]]
    new = sorted(p for p in w.preds.glob("*")
                 if (p.name.startswith("nl4_") if rnd == 2 else not p.name.startswith("nl4_")))
    return new, reg, code


def run_hash(w, rnd):
    new, reg, code = hashed_inputs(w, rnd)
    if not new:
        raise SystemExit(f"round {rnd}: no new predictions to hash")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    lines = [f"## A23 hashes, round {rnd}, written {stamp} before `score"
             f"{'' if rnd == 1 else '-nl'}`", "",
             "| file | sha256 |", "|---|---|"]
    for group in (new, reg, code):
        lines += [f"| `{p.relative_to(ROOT).as_posix()}` | `{sha(p)}` |" for p in group]
    text = "\n".join(lines) + "\n"
    out = w.root / f"HASHES_A23_R{rnd}.md"
    w.root.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("utf-8"))
    if not w.dry:
        if f"## A23 hashes, round {rnd}," in LOG.read_text("utf-8"):
            raise SystemExit(f"round {rnd} hashes stand in the log already")
        append_log(text)
    print(f"{len(new)} new, {len(reg)} registered and {len(code)} code files hashed -> {out}"
          + ("" if w.dry else "; appended to the amendment log"))


def score_guard(w, rnd, reps, marker):
    if w.dry:
        return
    if reps != REPS:
        raise SystemExit(f"A23 scores once, at B = {REPS}; not at {reps}")
    if marker.exists():
        raise SystemExit(f"{marker.name} exists: round {rnd} has been scored once already")
    h = (w.root / f"HASHES_A23_R{rnd}.md").read_text("utf-8").strip()
    if h.replace("\r\n", "\n") not in LOG.read_text("utf-8").replace("\r\n", "\n"):
        raise SystemExit(f"HASHES_A23_R{rnd}.md does not stand in the amendment log")
    pairs = re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", h)
    changed = [p for p, d in pairs if sha(ROOT / p) != d]
    if changed:
        raise SystemExit(f"changed since they were hashed: {changed}")
    print(f"score guard: {len(pairs)} hashed files unchanged; round {rnd} hashes stand in "
          "the log", flush=True)


def ci(obs, boot):
    _, lo, hi, frac, n = interval(boot)
    return {"observed": float(obs), "lo95": lo, "hi95": hi, "frac_positive": frac,
            "valid_reps": n}


def contrast_rows(base, kind, R0, E0, RB, EB, ix, pairs, groups=None):
    """Paired contrasts per encoder and encoder mean, fold-wise or pooled."""
    pair_fn = X.fold_paired if kind == "fold" else X.paired
    rows = []
    for a, b in pairs:
        obs, bt = [], []
        for enc in X.ENCODERS:
            o = float(pair_fn(R0, E0, ix[(enc, a)], ix[(enc, b)], groups))
            d = pair_fn(RB, EB, ix[(enc, a)], ix[(enc, b)], groups)
            obs.append(o)
            bt.append(d)
            rows.append({**base, "who": enc, "contrast": f"{a} - {b}", **ci(o, d)})
        rows.append({**base, "who": "encoder mean", "contrast": f"{a} - {b}",
                     **ci(np.mean(obs), np.mean(bt, 0))})
    return rows


def absolute_rows(base, kind, R0, E0, RB, EB, ix, models, groups=None):
    mean_fn = X.fold_mean if kind == "fold" else (lambda R, E, c, g=None: X.mean_over(R, E, c, g))
    rows = []
    for enc in X.ENCODERS:
        for m in models:
            j = ix[(enc, m)]
            o = float(np.asarray(mean_fn(R0, E0, [j], groups)).ravel()[0])
            d = np.asarray(mean_fn(RB, EB, [j], groups))[:, 0]
            rows.append({**base, "who": enc, "model": m, **ci(o, d)})
    return rows


def undefined(R, E, cols):
    return int(np.isnan(R[E][:, cols]).sum()) if E.any() else 0


def score_external(w, corpus, reps):
    """P1, P2 and A23.1 on one corpus, from one fold-stratified and one pooled bootstrap."""
    lab, y, e, fold, actor, names = ext_rows(w, corpus)
    K = len(names)
    reg = ext_registered(w, corpus, lab)
    chosen = {enc: pd.read_csv(w.ext.sel / f"{corpus}_{enc}_linear_chosen.csv")
              for enc in X.ENCODERS}
    cols, labels = [], []
    for enc in X.ENCODERS:
        for m in LINEAR:
            cols.append(reg[enc][m].to_numpy(np.float64))
            labels.append((enc, m))
    P = np.column_stack(cols)
    models = [m for _, m in labels]
    Pz = zscore_within(P, fold, e)
    Pi = P - training_intercepts(y, e, fold, models)
    rec, swap = {}, {}
    for enc in X.ENCODERS:
        r = pd.read_csv(w.preds / f"rec_{corpus}_{enc}.csv")
        s = pd.read_csv(w.preds / f"tswap_{corpus}_{enc}.csv")
        for t in (r, s):
            if not (t["clip"].to_numpy() == lab["clip"].to_numpy()).all():
                raise SystemExit(f"{corpus} {enc}: A23 predictions do not match the labels")
        rec[enc] = r["REC"].to_numpy(np.float64)
        swap[enc] = s[[f"T_{nm}" for nm in names]].to_numpy(np.float64)

    # one column layout for the fold-wise bootstrap: registered, recognizer, T swaps
    Pf = np.column_stack([P] + [rec[enc] for enc in X.ENCODERS]
                         + [swap[enc] for enc in X.ENCODERS])
    ixf = {lab_: j for j, lab_ in enumerate(labels)}
    ixf.update({(enc, "REC"): len(labels) + i for i, enc in enumerate(X.ENCODERS)})
    sw0 = len(labels) + len(X.ENCODERS)
    swap_cols = {enc: list(range(sw0 + i * K, sw0 + (i + 1) * K))
                 for i, enc in enumerate(X.ENCODERS)}
    # and for the pooled one: registered, standardised, intercept removed, recognizer
    Pp = np.column_stack([P, Pz, Pi] + [rec[enc] for enc in X.ENCODERS])
    n = len(labels)
    ixp = {"raw": {lab_: j for j, lab_ in enumerate(labels)},
           "std": {lab_: n + j for j, lab_ in enumerate(labels)},
           "icpt": {lab_: 2 * n + j for j, lab_ in enumerate(labels)}}
    for key in ixp:
        ixp[key].update({(enc, "REC"): 3 * n + i for i, enc in enumerate(X.ENCODERS)})

    gfold = {"emotion": (e, K, X.FOLD_MIN_N)}
    gpool = {"emotion": (e, K, X.EMO_MIN_N)}
    R0, E0 = X.by_fold(y, Pf, gfold, fold)["emotion"]
    RB, EB = X.fold_boot(y, Pf, gfold, actor, fold, reps, np.random.RandomState(SEED))["emotion"]
    Rp, Ep = X.per_group(y, Pp, e, K, X.EMO_MIN_N)
    RpB, EpB = X.actor_boot(y, Pp, gpool, actor, reps, np.random.RandomState(SEED))["emotion"]
    und = {"fold-wise": undefined(R0, E0, list(range(Pf.shape[1])))
           + undefined(RB.reshape(-1, K, Pf.shape[1]), EB.reshape(-1, K), list(range(Pf.shape[1]))),
           "pooled": undefined(Rp[None], Ep[None], list(range(Pp.shape[1])))
           + undefined(RpB, EpB, list(range(Pp.shape[1])))}

    # P1.1 support
    sup = []
    for k, x in enumerate(names):
        r = e == k
        sup.append({"corpus": corpus, "emotion": x, "fold": "pooled", "clips": int(r.sum()),
                    "distinct_rates": int(len(np.unique(y[r]))), "eligible": bool(Ep[k])})
        for fi, f in enumerate(np.unique(fold)):
            rf = r & (fold == f)
            sup.append({"corpus": corpus, "emotion": x, "fold": int(f), "clips": int(rf.sum()),
                        "distinct_rates": int(len(np.unique(y[rf]))),
                        "eligible": bool(E0[fi, k])})
    estar = [k for k in range(K) if Ep[k] and E0[:, k].all()]

    # P1.2: per-emotion values, the registered summaries checked, matched support
    per = []
    for (enc, m), j in ixf.items():
        if m == "REC":
            continue
        for k, x in enumerate(names):
            per.append({"corpus": corpus, "encoder": enc, "model": m, "emotion": x,
                        "fold": "pooled", "rho": Rp[k, ixp["raw"][(enc, m)]]})
            for fi, f in enumerate(np.unique(fold)):
                per.append({"corpus": corpus, "encoder": enc, "model": m, "emotion": x,
                            "fold": int(f), "rho": R0[fi, k, j]})
    sc = pd.read_csv(w.ext_results / "scores.csv")
    worst = 0.0
    for (enc, m), j in ixf.items():
        if m == "REC":
            continue
        got = {"R_target": float(X.fold_mean(R0, E0, [j])[0]),
               "R_target pooled out-of-fold": float(X.mean_over(Rp, Ep, [ixp["raw"][(enc, m)]])[0])}
        for view, v in got.items():
            ref = sc[(sc.corpus == corpus) & (sc.view == view) & (sc.encoder == enc)
                     & (sc.model == m)].value.iloc[0]
            worst = max(worst, abs(v - ref))
    if worst > 1e-12:
        raise SystemExit(f"{corpus}: the registered R_target does not come back "
                         f"(max |diff| {worst:.1e}) -- stop and look")
    print(f"  {corpus}: registered fold-wise and pooled R_target recomputed, max |diff| "
          f"{worst:.1e}; matched support {[names[k] for k in estar]}", flush=True)

    pairs = [("INT", "U+E"), ("T", "U+E")]
    p1rows, p1abs = [], []
    for support, groups in [("registered", None), ("matched", estar)]:
        base = {"corpus": corpus, "support": support}
        p1abs += absolute_rows({**base, "view": "fold-wise"}, "fold", R0, E0, RB, EB, ixf,
                               LINEAR, groups)
        p1rows += contrast_rows({**base, "view": "fold-wise"}, "fold", R0, E0, RB, EB, ixf,
                                pairs, groups)
        for key, view in [("raw", "pooled"), ("std", "pooled, test-fold standardised"),
                          ("icpt", "pooled, training intercept removed")]:
            p1abs += absolute_rows({**base, "view": view}, "pool", Rp, Ep, RpB, EpB,
                                   ixp[key], LINEAR, groups)
            p1rows += contrast_rows({**base, "view": view}, "pool", Rp, Ep, RpB, EpB,
                                    ixp[key], pairs, groups)
    # the intercept cannot move a fold-wise value
    Ri, Ei = X.by_fold(y, Pi, gfold, fold)["emotion"]
    if np.nanmax(np.abs(Ri - R0[..., :n])) > 1e-12:
        raise SystemExit(f"{corpus}: removing the intercept changed a fold-wise value")

    # P1.3 scale audit (no labels) and P1.4a fold means
    scale, fmeans = [], []
    for enc in X.ENCODERS:
        for m in LINEAR:
            p = P[:, ixf[(enc, m)]]
            pen = chosen[enc][chosen[enc].model == m].sort_values("outer_fold")
            for k, x in enumerate(names):
                sds, mus, ys = [], [], []
                for f in np.unique(fold):
                    r = (fold == f) & (e == k)
                    sds.append(p[r].std())
                    mus.append(p[r].mean())
                    ys.append(y[r].mean())
                    fmeans.append({"corpus": corpus, "encoder": enc, "model": m, "emotion": x,
                                   "fold": int(f), "mean_prediction": mus[-1],
                                   "mean_rate": ys[-1]})
                within, between = float(np.mean(sds)), float(np.std(mus))
                scale.append({"corpus": corpus, "encoder": enc, "model": m, "emotion": x,
                              "within_fold_sd": within, "sd_of_fold_means": between,
                              "ratio": between / within if within > 0 else np.nan,
                              "fold_mean_vs_rate_r": float(np.corrcoef(mus, ys)[0, 1])
                              if np.std(mus) > 0 and np.std(ys) > 0 else np.nan,
                              "penalties": ", ".join(
                                  f"{v:g}" for v in (pen.lambda_delta if m == "T"
                                                     else pen.lambda_w))})

    # P2: recognizer, fold-wise and pooled
    p2rows = []
    for kind, (Ra, Ea, Rb, Eb, ix) in {"fold-wise": (R0, E0, RB, EB, ixf),
                                       "pooled": (Rp, Ep, RpB, EpB, ixp["raw"])}.items():
        base = {"corpus": corpus, "view": kind}
        k_ = "fold" if kind == "fold-wise" else "pool"
        p2rows += absolute_rows(base, k_, Ra, Ea, Rb, Eb, ix, ["REC"])
        p2rows += contrast_rows(base, k_, Ra, Ea, Rb, Eb, ix,
                                [("T", "REC"), ("INT", "REC"), ("REC", "U+E")])

    # A23.1: T read-out swap, fold-wise
    swaprows, matrices = [], []
    S_obs, S_bt = {}, {}
    folds_ = np.unique(fold)
    for enc in X.ENCODERS:
        c = swap_cols[enc]
        S_obs[enc] = float(np.nanmean([swap_stat(R0[fi][:, c], E0[fi])
                                       for fi in range(len(folds_))]))
        S_bt[enc] = np.array([np.nanmean([swap_stat(RB[b, fi][:, c], EB[b, fi])
                                          for fi in range(len(folds_))])
                              for b in range(RB.shape[0])])
        Mbar = np.nanmean(np.where(E0[..., None], R0[..., c], np.nan), axis=0)
        for k, x in enumerate(names):
            matrices.append({"corpus": corpus, "encoder": enc, "target": x,
                             **{f"readout {nm}": Mbar[k, j] for j, nm in enumerate(names)}})
        swaprows.append({"corpus": corpus, "who": enc, **ci(S_obs[enc], S_bt[enc])})
    swaprows.append({"corpus": corpus, "who": "encoder mean",
                     **ci(np.mean(list(S_obs.values())), np.mean(list(S_bt.values()), 0))})

    # A23.3 within actor
    cell = np.array([f"{a}|{k}" for a, k in zip(actor, e)])
    Rw, Ew = within_actor(y, P, e, cell, K)
    RwB, EwB = within_actor_boot(y, P, e, actor, K, reps, np.random.RandomState(SEED))
    ixw = {lab_: j for j, lab_ in enumerate(labels)}
    base = {"corpus": corpus, "view": "within actor"}
    w3 = (absolute_rows(base, "pool", Rw, Ew, RwB, EwB, ixw, LINEAR)
          + contrast_rows(base, "pool", Rw, Ew, RwB, EwB, ixw, pairs))
    und["within actor"] = undefined(Rw[None], Ew[None], list(range(P.shape[1]))) \
        + undefined(RwB, EwB, list(range(P.shape[1])))
    return {"support": sup, "per_emotion": per, "p1_abs": p1abs, "p1": p1rows,
            "scale": scale, "fold_means": fmeans, "p2": p2rows, "swap": swaprows,
            "swap_matrix": matrices, "within": w3,
            "undefined": [{"corpus": corpus, "part": k, "undefined": v} for k, v in und.items()]}


def score_small(w):
    draws = pd.read_csv(w.preds / "small_draws.csv", dtype={"actor": str})
    lab, y_all, _, _, _, names = ext_rows(w, "cremad")
    y_of = pd.Series(y_all, index=lab["clip"])
    K = len(names)
    rows, flips = [], []
    for d, g in draws.groupby("draw"):
        enc_res = {}
        for enc in X.ENCODERS:
            p = pd.read_csv(w.preds / f"small_d{d:02d}_{enc}.csv", dtype={"actor": str})
            if not (p["clip"].to_numpy() == g["clip"].to_numpy()).all():
                raise SystemExit(f"draw {d} {enc}: rows do not match the draw")
            y = y_of.loc[p["clip"]].to_numpy(np.float64)
            e = np.array([names.index(v) for v in p["emotion"]])
            fold = p["fold"].to_numpy()
            P = p[LINEAR].to_numpy(np.float64)
            R0, E0 = X.by_fold(y, P, {"emotion": (e, K, X.FOLD_MIN_N)}, fold)["emotion"]
            Rp, Ep = X.per_group(y, P, e, K, X.EMO_MIN_N)
            res = {}
            for j, m in enumerate(LINEAR):
                res[("fold-wise", m)] = float(X.fold_mean(R0, E0, [j])[0])
                res[("pooled", m)] = float(X.mean_over(Rp, Ep, [j])[0])
                sds = [P[(fold == f) & (e == k), j].std() for f in np.unique(fold)
                       for k in range(K)]
                mus = [[P[(fold == f) & (e == k), j].mean() for f in np.unique(fold)]
                       for k in range(K)]
                res[("scale ratio", m)] = float(np.mean([np.std(v) for v in mus])
                                                / np.mean(sds))
            for a, b in [("INT", "U+E"), ("T", "U+E"), ("INT", "T")]:
                ia, ib = LINEAR.index(a), LINEAR.index(b)
                res[("fold-wise", f"{a} - {b}")] = float(X.fold_paired(R0, E0, ia, ib))
                res[("pooled", f"{a} - {b}")] = float(X.paired(Rp, Ep, ia, ib))
            ch = pd.read_csv(w.preds / f"small_d{d:02d}_{enc}_chosen.csv")
            res[("T alpha", "max")] = float(ch[ch.model == "T"].lambda_delta.max())
            enc_res[enc] = res
            rows += [{"draw": d, "encoder": enc, "view": v, "quantity": q, "value": x}
                     for (v, q), x in res.items()]
        mean = {key: np.mean([enc_res[enc][key] for enc in X.ENCODERS])
                for key in enc_res[X.ENCODERS[0]]}
        rows += [{"draw": d, "encoder": "encoder mean", "view": v, "quantity": q, "value": x}
                 for (v, q), x in mean.items()]
        flips.append({"draw": d,
                      "fold-wise INT - U+E": mean[("fold-wise", "INT - U+E")],
                      "pooled INT - U+E": mean[("pooled", "INT - U+E")],
                      "reversal": bool(mean[("pooled", "INT - U+E")] < 0
                                       < mean[("fold-wise", "INT - U+E")])})
    return pd.DataFrame(rows), pd.DataFrame(flips)


def score_voicemos(w, reps):
    """P2, P3.a, A23.1 and P3.b on the 2,731 evaluation utterances, on A21's resamples."""
    import tds_phase1 as p1
    d = vm_rows(w)
    y, e, cid, sid, ev = d["y"], d["e"], d["cid"], d["sid"], d["ev"]
    names = ["Neutral", "Angry", "Happy", "Sad", "Surprise"]
    K = len(names)
    reg = vm_registered(ev)
    labels = list(reg)
    rec, swap = {}, {}
    for enc in X.ENCODERS:
        r = pd.read_csv(w.preds / f"rec_{VM}_{enc}.csv")
        s = pd.read_csv(w.preds / f"tswap_{VM}_{enc}.csv")
        for t in (r, s):
            if not (t["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
                raise SystemExit(f"VoiceMOS {enc}: A23 predictions do not match the rows")
        rec[enc] = r["REC"].to_numpy(np.float64)
        swap[enc] = s[[f"T_{nm}" for nm in names]].to_numpy(np.float64)
    P = np.column_stack([reg[k] for k in labels] + [rec[enc] for enc in X.ENCODERS])
    ix = {k: j for j, k in enumerate(labels)}
    ix.update({(enc, "REC"): len(labels) + i for i, enc in enumerate(X.ENCODERS)})

    p2rows, und = [], 0
    subsets = {"all systems": np.ones(len(y), bool), "no sys010": (ev["system"] != "sys010").to_numpy()}
    for sname, m in subsets.items():
        obs, u, _ = p1.metrics(y[m], P[m], cid[m], e[m])
        bt, u2 = p1.boot(y[m], P[m], cid[m], sid[m], e[m], reps, np.random.RandomState(SEED))
        und += u + u2
        for metric in ["R_target", "macro-cell SRCC"]:
            O, B = obs[metric], bt[metric]
            for enc in X.ENCODERS:
                j = ix[(enc, "REC")]
                p2rows.append({"corpus": VM, "view": f"{metric}, {sname}", "who": enc,
                               "model": "REC", **ci(O[j], B[:, j])})
            for a, b in [("T", "REC"), ("INT", "REC"), ("REC", "U+E")]:
                ds_o = [O[ix[(enc, a)]] - O[ix[(enc, b)]] for enc in X.ENCODERS]
                ds_b = [B[:, ix[(enc, a)]] - B[:, ix[(enc, b)]] for enc in X.ENCODERS]
                for enc, o, bb in zip(X.ENCODERS, ds_o, ds_b):
                    p2rows.append({"corpus": VM, "view": f"{metric}, {sname}", "who": enc,
                                   "contrast": f"{a} - {b}", **ci(o, bb)})
                p2rows.append({"corpus": VM, "view": f"{metric}, {sname}",
                               "who": "encoder mean", "contrast": f"{a} - {b}",
                               **ci(np.mean(ds_o), np.mean(ds_b, 0))})

    # P3.a pooled UTT-SRCC (descriptive) and A23.1 swap, on the all-systems stream
    P16 = np.column_stack([reg[k] for k in labels])
    Psw = np.column_stack([swap[enc] for enc in X.ENCODERS])
    pooled_o = p1.rank_corr(y, P16)
    pooled_b = np.empty((reps, P16.shape[1]))

    def swap_S(yy, ee, Ps):
        out = {}
        R, E = X.per_group(yy, Ps, ee, K, 30)
        for i, enc in enumerate(X.ENCODERS):
            out[enc] = swap_stat(R[:, i * K:(i + 1) * K], E)
        return out, R, E

    So, Ro, Eo = swap_S(y, e, Psw)
    Sb = {enc: np.empty(reps) for enc in X.ENCODERS}
    for b, (idx, _) in enumerate(vm_resamples(sid, cid, reps, np.random.RandomState(SEED))):
        pooled_b[b] = p1.rank_corr(y[idx], P16[idx])
        s, _, _ = swap_S(y[idx], e[idx], Psw[idx])
        for enc in X.ENCODERS:
            Sb[enc][b] = s[enc]
    pooled_rows = [{"corpus": VM, "view": "pooled UTT-SRCC, all systems", "who": enc, "model": mm,
                    **ci(pooled_o[j], pooled_b[:, j])} for j, (enc, mm) in enumerate(labels)]
    swaprows = [{"corpus": VM, "who": enc, **ci(So[enc], Sb[enc])} for enc in X.ENCODERS]
    swaprows.append({"corpus": VM, "who": "encoder mean",
                     **ci(np.mean(list(So.values())), np.mean(list(Sb.values()), 0))})
    matrices = []
    for i, enc in enumerate(X.ENCODERS):
        for k, x in enumerate(names):
            matrices.append({"corpus": VM, "encoder": enc, "target": x,
                             **{f"readout {nm}": Ro[k, i * K + j] for j, nm in enumerate(names)}})

    # P3.a system influence: no refit, A21 eligibility
    loso = []
    for s in sorted(ev["system"].unique()):
        m = (ev["system"] != s).to_numpy()
        rt = p1.metrics(y[m], P16[m], cid[m], e[m])[0]["R_target"]
        dlt = [rt[labels.index((enc, "INT"))] - rt[labels.index((enc, "U+E"))]
               for enc in X.ENCODERS]
        loso.append({"left_out": s, "utterances_left": int(m.sum()),
                     **{f"{enc}: INT - U+E": v for enc, v in zip(X.ENCODERS, dlt)},
                     "encoder mean: INT - U+E": float(np.mean(dlt))})

    # P3.b D's index swap, per trunk and seed
    drows = []
    for trunk, tag in D_TRUNKS.items():
        for seed in [0, 1, 2]:
            t = pd.read_csv(EVAL_PREDS / f"{tag}_s{seed}_evalpreds.csv").set_index("wav_id")
            t = t.loc[ev["wav_id"]]
            if not w.dry and np.abs(t["true_eMOS"].to_numpy() - y).max() > 1e-9:
                raise SystemExit(f"{tag}_s{seed}: its EMOS labels are not the evaluation labels")
            Pd = t[[f"pred_eMOS_cond_{nm}" for nm in names]].to_numpy(np.float64)
            R, E = X.per_group(y, Pd, e, K, 30)
            so = swap_stat(R, E)
            sb = np.empty(reps)
            for b, (idx, _) in enumerate(vm_resamples(sid, cid, reps, np.random.RandomState(SEED))):
                Rb, Eb = X.per_group(y[idx], Pd[idx], e[idx], K, 30)
                sb[b] = swap_stat(Rb, Eb)
            drows.append({"trunk": trunk, "seed": seed, **ci(so, sb)})
            for k, x in enumerate(names):
                matrices.append({"corpus": f"{VM} {trunk} s{seed}", "encoder": trunk,
                                 "target": x, **{f"readout {nm}": R[k, j]
                                                 for j, nm in enumerate(names)}})
    return {"p2": p2rows, "pooled": pooled_rows, "swap": swaprows, "swap_matrix": matrices,
            "loso": loso, "dswap": drows, "undefined": [{"corpus": VM, "part": "P2", "undefined": und}]}


def pick(rows, **want):
    for r in rows:
        if all(r.get(k) == v for k, v in want.items()):
            return r
    raise SystemExit(f"no row {want}")


def fmt(r):
    return f"{r['observed']:+.4f} [{r['lo95']:+.4f}, {r['hi95']:+.4f}]"


def run_score(w, reps):
    marker = w.results / "A23_R1_RESULTS.md"
    score_guard(w, 1, reps, marker)
    w.results.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ext = {c: score_external(w, c, reps) for c in X.CORPORA}
    print(f"  external corpora scored  [{time.time() - t0:.0f}s]", flush=True)
    vm = score_voicemos(w, reps)
    print(f"  VoiceMOS scored  [{time.time() - t0:.0f}s]", flush=True)
    small, flips = score_small(w)
    tables = {k: pd.DataFrame([r for c in ext.values() for r in c[k]])
              for k in ["support", "per_emotion", "p1_abs", "p1", "scale", "fold_means",
                        "within"]}
    tables["p2"] = pd.DataFrame([r for c in ext.values() for r in c["p2"]] + vm["p2"])
    tables["swap"] = pd.DataFrame([r for c in ext.values() for r in c["swap"]] + vm["swap"])
    tables["swap_matrix"] = pd.DataFrame([r for c in ext.values() for r in c["swap_matrix"]]
                                         + vm["swap_matrix"])
    tables["pooled_voicemos"] = pd.DataFrame(vm["pooled"])
    tables["loso"] = pd.DataFrame(vm["loso"])
    tables["dswap"] = pd.DataFrame(vm["dswap"])
    tables["small"] = small
    tables["small_reversals"] = flips
    tables["undefined"] = pd.DataFrame([r for c in ext.values() for r in c["undefined"]]
                                       + vm["undefined"])
    for k, t in tables.items():
        t.to_csv(w.results / f"r1_{k}.csv", index=False)

    # decision rules, as frozen
    p1r = ext["ravdess"]["p1"]
    icpt = pick(p1r, corpus="ravdess", support="registered",
                view="pooled, training intercept removed", who="encoder mean",
                contrast="INT - U+E")
    rec_state = {}
    for corpus in [VM] + list(X.CORPORA):
        rows = vm["p2"] if corpus == VM else ext[corpus]["p2"]
        view = "R_target, all systems" if corpus == VM else "fold-wise"
        r = pick(rows, corpus=corpus, view=view, who="encoder mean", contrast="T - REC")
        rec_state[corpus] = ("T ahead" if r["lo95"] > 0 else
                             "recognizer ahead" if r["hi95"] < 0 else "tie")
    wavlm_d = tables["dswap"][tables["dswap"].trunk == "WavLM D"]
    tspec = {r["corpus"]: bool(r["lo95"] > 0) for r in
             ext["ravdess"]["swap"] + ext["cremad"]["swap"] + vm["swap"]
             if r["who"] == "encoder mean"}
    loso_min = float(tables["loso"]["encoder mean: INT - U+E"].min())
    verdict = {
        "valid_run": reps == REPS, "reps": reps,
        "ravdess_pooled_reversal_explained": bool(icpt["lo95"] > 0),
        "ravdess_pooled_INT-U+E_intercept_removed": [icpt["observed"], icpt["lo95"], icpt["hi95"]],
        "recognizer": rec_state,
        "reframe_as_measurement": bool(rec_state[VM] != "T ahead"
                                       or all(rec_state[c] != "T ahead" for c in X.CORPORA)),
        "wavlm_D_seeds_with_S_above_zero": int((wavlm_d.lo95 > 0).sum()),
        "D_index_semantics_supported": bool((wavlm_d.lo95 > 0).sum() >= 2),
        "T_readout_specific": tspec,
        "voicemos_loso_min_INT-U+E": loso_min,
        "one_system_carries_voicemos": bool(loso_min <= 0),
        "small_design_reversal_share": float(flips["reversal"].mean()),
        "undefined_correlations": int(tables["undefined"]["undefined"].sum()),
    }
    (w.results / "verdict_r1.json").write_text(json.dumps(verdict, indent=2), "utf-8")
    write_r1(w, tables, verdict, reps)
    print(json.dumps(verdict, indent=2))
    print(f"wrote {marker}  [{time.time() - t0:.0f}s]")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def write_r1(w, t, v, reps):
    def c(frame, **want):
        sub = frame
        for k, val in want.items():
            sub = sub[sub[k] == val]
        if len(sub) != 1:
            return "--"
        r = sub.iloc[0]
        return f"{r.observed:+.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}]"

    def a(frame, **want):
        sub = frame
        for k, val in want.items():
            sub = sub[sub[k] == val]
        return f"{sub.iloc[0].observed:.4f}" if len(sub) == 1 else "--"

    L = ["# A23 round 1 -- post-hoc analyses for the SPL letter\n",
         "Generated by `src/tds_a23.py score`. Do not edit by hand. Everything here is "
         "post-hoc and exploratory under A23; nothing here moves an A20-A22 endpoint or the "
         "A22 branch C.\n",
         ("**DRY RUN ON SYNTHETIC LABELS -- these numbers mean nothing.**\n" if w.dry else ""),
         f"B = {reps}; undefined correlations: {v['undefined_correlations']}.\n",
         "## Decision rules (A23), as frozen\n",
         table(["question", "outcome"], [
             ["RAVDESS pooled reversal explained (training intercept removed, encoder-mean "
              "INT - (U+E) above zero)",
              f"{v['ravdess_pooled_reversal_explained']}: "
              f"{v['ravdess_pooled_INT-U+E_intercept_removed'][0]:+.4f} "
              f"[{v['ravdess_pooled_INT-U+E_intercept_removed'][1]:+.4f}, "
              f"{v['ravdess_pooled_INT-U+E_intercept_removed'][2]:+.4f}]"],
             ["recognizer against T, per corpus",
              ", ".join(f"{k} {x}" for k, x in v["recognizer"].items())],
             ["reframe as measurement / decomposition", str(v["reframe_as_measurement"])],
             ["WavLM D seeds with S above zero (of 3)",
              f"{v['wavlm_D_seeds_with_S_above_zero']} -> index semantics supported: "
              f"{v['D_index_semantics_supported']}"],
             ["T read-out specific (encoder-mean S above zero)",
              ", ".join(f"{k} {x}" for k, x in v["T_readout_specific"].items())],
             ["smallest leave-one-system-out INT - (U+E), VoiceMOS",
              f"{v['voicemos_loso_min_INT-U+E']:+.4f} -> one system carries it: "
              f"{v['one_system_carries_voicemos']}"],
             ["A23.4 draws with pooled < 0 < fold-wise (encoder mean)",
              f"{v['small_design_reversal_share']:.2f}"]]),
         "## P1 -- INT - (U+E), encoder mean\n"]
    p1 = t["p1"]
    rows = []
    for corpus in X.CORPORA:
        for support in ["registered", "matched"]:
            for view in ["fold-wise", "pooled", "pooled, test-fold standardised",
                         "pooled, training intercept removed"]:
                rows.append([corpus, support, view,
                             c(p1, corpus=corpus, support=support, view=view,
                               who="encoder mean", contrast="INT - U+E"),
                             c(p1, corpus=corpus, support=support, view=view,
                               who="encoder mean", contrast="T - U+E")])
    L.append(table(["corpus", "support", "view", "INT - (U+E)", "T - (U+E)"], rows))
    sup = t["support"]
    short = "; ".join(f"{r.corpus} {r.emotion}" for r in
                      sup[(sup.fold != "pooled") & ~sup.eligible.astype(bool)]
                      .drop_duplicates(["corpus", "emotion"]).itertuples())
    L.append("Matched support = emotions eligible pooled and in every fold. Emotions not "
             f"eligible in every fold: {short or 'none'}.\n")
    sc = t["scale"]
    L.append("## P1.3 scale audit -- SD of fold means over within-fold SD, mean over emotions\n")
    L.append(table(["corpus", "encoder"] + LINEAR,
                   [[corpus, enc] + [f"{sc[(sc.corpus == corpus) & (sc.encoder == enc) & (sc.model == m)].ratio.mean():.3f}"
                                     for m in LINEAR]
                    for corpus in X.CORPORA for enc in X.ENCODERS]))
    sm = t["small"]
    L.append("## A23.4 -- CREMA-D in RAVDESS's shape, encoder mean over the draws\n")
    rows = []
    for view in ["fold-wise", "pooled"]:
        for q in ["INT - U+E", "T - U+E", "INT - T"]:
            vals = sm[(sm.encoder == "encoder mean") & (sm.view == view) & (sm.quantity == q)].value
            rows.append([view, q, f"{vals.mean():+.4f}", f"{vals.min():+.4f}", f"{vals.max():+.4f}"])
    L.append(table(["view", "contrast", "mean over draws", "smallest", "largest"], rows))
    p2 = t["p2"]
    L.append("## P2 -- intended-category recognizer (REC), encoder mean\n")
    rows = []
    for corpus, view in [(VM, "R_target, all systems"), (VM, "R_target, no sys010"),
                         ("ravdess", "fold-wise"), ("cremad", "fold-wise"),
                         ("ravdess", "pooled"), ("cremad", "pooled")]:
        rows.append([corpus, view] + [a(p2, corpus=corpus, view=view, who=enc, model="REC")
                                      for enc in X.ENCODERS]
                    + [c(p2, corpus=corpus, view=view, who="encoder mean", contrast=k)
                       for k in ["T - REC", "INT - REC", "REC - U+E"]])
    L.append(table(["corpus", "view", "REC WavLM", "REC HuBERT", "T - REC", "INT - REC",
                    "REC - (U+E)"], rows))
    sw = t["swap"]
    L.append("## A23.1 -- T read-out swap S (diagonal minus mean off-diagonal)\n")
    L.append(table(["corpus", "WavLM", "HuBERT", "encoder mean"],
                   [[corpus] + [c(sw, corpus=corpus, who=who) for who in X.ENCODERS + ["encoder mean"]]
                    for corpus in [VM] + list(X.CORPORA)]))
    ds = t["dswap"]
    L.append("## P3.b -- D's index swap S, per seed\n")
    L.append(table(["trunk", "seed", "S"], [[r.trunk, r.seed, f"{r.observed:+.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}]"]
                                            for r in ds.itertuples()]))
    L.append("## P3.a -- VoiceMOS pooled UTT-SRCC (descriptive) and system influence\n")
    po = t["pooled_voicemos"]
    L.append(table(["encoder"] + list(po.model.drop_duplicates()),
                   [[enc] + [a(po, who=enc, model=m) for m in po.model.drop_duplicates()]
                    for enc in X.ENCODERS]))
    lo = t["loso"]
    L.append(table(["left out", "utterances", "encoder mean INT - (U+E)"],
                   [[r["left_out"], r["utterances_left"], f"{r['encoder mean: INT - U+E']:+.4f}"]
                    for _, r in lo.iterrows()]))
    wi = t["within"]
    L.append("## A23.3 -- within actor, encoder mean\n")
    L.append(table(["corpus", "INT - (U+E)", "T - (U+E)"],
                   [[corpus, c(wi, corpus=corpus, who="encoder mean", contrast="INT - U+E"),
                     c(wi, corpus=corpus, who="encoder mean", contrast="T - U+E")]
                    for corpus in X.CORPORA]))
    L.append("## Files\n")
    files = sorted(w.results.glob("r1_*.csv")) + [w.results / "verdict_r1.json"]
    L.append(table(["file", "sha256"], [[f"`{f.relative_to(ROOT).as_posix()}`", f"`{sha(f)[:16]}`"]
                                         for f in files]))
    (w.results / "A23_R1_RESULTS.md").write_text("\n".join(L), encoding="utf-8")


def run_score_nl(w, reps):
    import tds_phase1 as p1
    marker = w.results / "A23_R2_RESULTS.md"
    score_guard(w, 2, reps, marker)
    w.results.mkdir(parents=True, exist_ok=True)
    rows, state = [], {}
    pairs = [("NL4-INT", "NL4-(U+E)"), ("T", "NL4-(U+E)"), ("INT", "NL4-(U+E)"),
             ("NL4-(U+E)", "U+E")]
    for corpus in [VM] + list(X.CORPORA):
        if not all((w.preds / f"nl4_{corpus}_{enc}.csv").exists() for enc in X.ENCODERS):
            continue
        cols, labels = [], []
        if corpus == VM:
            d = vm_rows(w)
            reg = vm_registered(d["ev"])
            for enc in X.ENCODERS:
                t = pd.read_csv(w.preds / f"nl4_{VM}_{enc}.csv")
                for m in ["U+E", "T", "INT"]:
                    cols.append(reg[(enc, m)])
                    labels.append((enc, m))
                for m in NL4_MODELS:
                    cols.append(t[m].to_numpy(np.float64))
                    labels.append((enc, m.replace("NL-", "NL4-")))
            P = np.column_stack(cols)
            ix = {k: j for j, k in enumerate(labels)}
            obs, _, _ = p1.metrics(d["y"], P, d["cid"], d["e"])
            bt, _ = p1.boot(d["y"], P, d["cid"], d["sid"], d["e"], reps, np.random.RandomState(SEED))
            O, B = obs["R_target"], bt["R_target"]
            for a, b in pairs:
                ds_o = [O[ix[(enc, a)]] - O[ix[(enc, b)]] for enc in X.ENCODERS]
                ds_b = [B[:, ix[(enc, a)]] - B[:, ix[(enc, b)]] for enc in X.ENCODERS]
                for enc, o, bb in zip(X.ENCODERS, ds_o, ds_b):
                    rows.append({"corpus": VM, "who": enc, "contrast": f"{a} - {b}", **ci(o, bb)})
                rows.append({"corpus": VM, "who": "encoder mean", "contrast": f"{a} - {b}",
                             **ci(np.mean(ds_o), np.mean(ds_b, 0))})
            for (enc, m), j in ix.items():
                rows.append({"corpus": VM, "who": enc, "model": m, **ci(O[j], B[:, j])})
        else:
            lab, y, e, fold, actor, names = ext_rows(w, corpus)
            reg = ext_registered(w, corpus, lab)
            for enc in X.ENCODERS:
                t = pd.read_csv(w.preds / f"nl4_{corpus}_{enc}.csv")
                if not (t["clip"].to_numpy() == lab["clip"].to_numpy()).all():
                    raise SystemExit(f"{corpus} {enc}: P4 rows do not match the labels")
                for m in ["U+E", "T", "INT"]:
                    cols.append(reg[enc][m].to_numpy(np.float64))
                    labels.append((enc, m))
                for m in NL4_MODELS:
                    cols.append(t[m].to_numpy(np.float64))
                    labels.append((enc, m.replace("NL-", "NL4-")))
            P = np.column_stack(cols)
            ix = {k: j for j, k in enumerate(labels)}
            K = len(names)
            g = {"emotion": (e, K, X.FOLD_MIN_N)}
            R0, E0 = X.by_fold(y, P, g, fold)["emotion"]
            RB, EB = X.fold_boot(y, P, g, actor, fold, reps, np.random.RandomState(SEED))["emotion"]
            rows += contrast_rows({"corpus": corpus}, "fold", R0, E0, RB, EB, ix, pairs)
            rows += absolute_rows({"corpus": corpus}, "fold", R0, E0, RB, EB, ix,
                                  ["U+E", "T", "INT", "NL4-(U+E)", "NL4-INT"])
        r = pick(rows, corpus=corpus, who="encoder mean", contrast="T - NL4-(U+E)")
        state[corpus] = "gap stands" if r["lo95"] > 0 else "limit the claim to linear shared read-outs"
    out = pd.DataFrame(rows)
    out.to_csv(w.results / "r2_nonlinear.csv", index=False)
    verdict = {"valid_run": reps == REPS, "reps": reps, "shared_nonlinear": state}
    (w.results / "verdict_r2.json").write_text(json.dumps(verdict, indent=2), "utf-8")
    L = ["# A23 round 2 -- the nonlinear retune (P4)\n",
         "Generated by `src/tds_a23.py score-nl`. Post-hoc under A23.\n",
         ("**DRY RUN ON SYNTHETIC LABELS -- these numbers mean nothing.**\n" if w.dry else ""),
         table(["corpus"] + [f"{a} - {b}" for a, b in pairs] + ["decision"],
               [[corpus] + [fmt(pick(rows, corpus=corpus, who="encoder mean", contrast=f"{a} - {b}"))
                            for a, b in pairs] + [state[corpus]] for corpus in state])]
    marker.write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    print(f"wrote {marker}")


A24_STATS = ["rho(y, M | REC)", "rho(y, REC | M)"]


def a24_rows(corpus, view, obs, boot):
    """Rows per encoder and encoder mean for both partials of every read-out M."""
    rows = []
    for model in ["T", "INT"]:
        for s, name in enumerate(A24_STATS):
            for enc in X.ENCODERS:
                rows.append({"corpus": corpus, "view": view, "model": model, "who": enc,
                             "statistic": name.replace("M", model),
                             **ci(obs[(enc, model)][s], boot[(enc, model)][:, s])})
            rows.append({"corpus": corpus, "view": view, "model": model, "who": "encoder mean",
                         "statistic": name.replace("M", model),
                         **ci(np.mean([obs[(enc, model)][s] for enc in X.ENCODERS]),
                              np.mean([boot[(enc, model)][:, s] for enc in X.ENCODERS], 0))})
    return rows


def a24_voicemos(w, reps):
    d = vm_rows(w)
    y, e, cid, sid, ev = d["y"], d["e"], d["cid"], d["sid"], d["ev"]
    reg = vm_registered(ev)
    rec = {}
    for enc in X.ENCODERS:
        r = pd.read_csv(w.preds / f"rec_{VM}_{enc}.csv")
        if not (r["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
            raise SystemExit(f"VoiceMOS {enc}: REC rows do not match the evaluation rows")
        rec[enc] = r["REC"].to_numpy(np.float64)
    keys = [(enc, m) for m in ["T", "INT"] for enc in X.ENCODERS]
    rows, und = [], 0
    for sname, m in {"all systems": np.ones(len(y), bool),
                     "no sys010": (ev["system"] != "sys010").to_numpy()}.items():
        ym, em = y[m], e[m]
        cols = {k: reg[k][m] for k in keys}
        recm = {enc: rec[enc][m] for enc in X.ENCODERS}

        def stat(idx):
            out, u = {}, 0
            for (enc, model), a in cols.items():
                out[(enc, model)], ui = partial_mean(ym[idx], a[idx], recm[enc][idx], em[idx],
                                                     5, 30)
                u += ui
            return out, u

        obs, u0 = stat(np.arange(len(ym)))
        boot = {k: np.empty((reps, 2)) for k in keys}
        for b, (idx, _) in enumerate(vm_resamples(sid[m], cid[m], reps,
                                                  np.random.RandomState(SEED))):
            o, u = stat(idx)
            und += u
            for k in keys:
                boot[k][b] = o[k]
        und += u0
        rows += a24_rows(VM, f"R_target, {sname}", obs, boot)
    return rows, und


def a24_external(w, corpus, reps):
    lab, y, e, fold, actor, names = ext_rows(w, corpus)
    K = len(names)
    reg = ext_registered(w, corpus, lab)
    rec = {}
    for enc in X.ENCODERS:
        r = pd.read_csv(w.preds / f"rec_{corpus}_{enc}.csv")
        if not (r["clip"].to_numpy() == lab["clip"].to_numpy()).all():
            raise SystemExit(f"{corpus} {enc}: REC rows do not match the labels")
        rec[enc] = r["REC"].to_numpy(np.float64)
    keys = [(enc, m) for m in ["T", "INT"] for enc in X.ENCODERS]
    cols = {k: reg[k[0]][k[1]].to_numpy(np.float64) for k in keys}

    def stat(idx_per_fold):
        out, u = {}, 0
        for (enc, model), a in cols.items():
            per = []
            for idx in idx_per_fold:
                v, ui = partial_mean(y[idx], a[idx], rec[enc][idx], e[idx], K, X.FOLD_MIN_N)
                per.append(v)
                u += ui
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[(enc, model)] = np.nanmean(np.array(per), axis=0)
        return out, u

    obs, und = stat([np.flatnonzero(fold == f) for f in np.unique(fold)])
    boot = {k: np.empty((reps, 2)) for k in keys}
    for b, idx_per_fold in enumerate(fold_resamples(actor, fold, reps,
                                                    np.random.RandomState(SEED))):
        o, u = stat(idx_per_fold)
        und += u
        for k in keys:
            boot[k][b] = o[k]
    return a24_rows(corpus, "fold-wise", obs, boot), und


def run_score_a24(w, reps):
    marker = w.results / "A24_RESULTS.md"
    if not w.dry:
        if not A24_PROTOCOL.exists():
            raise SystemExit(f"{A24_PROTOCOL.relative_to(ROOT)} does not exist: A24 must be "
                             "frozen first")
        if not (w.results / "A23_R1_RESULTS.md").exists():
            raise SystemExit("A23's round 1 must be scored before A24")
    score_guard(w, 1, reps, marker)
    w.results.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, und = a24_voicemos(w, reps)
    for corpus in X.CORPORA:
        r, u = a24_external(w, corpus, reps)
        rows += r
        und += u
    out = pd.DataFrame(rows)
    out.to_csv(w.results / "r_a24.csv", index=False)
    beyond = {}
    for corpus, view in [(VM, "R_target, all systems"), ("ravdess", "fold-wise"),
                         ("cremad", "fold-wise")]:
        r = pick(rows, corpus=corpus, view=view, model="T", who="encoder mean",
                 statistic="rho(y, T | REC)")
        beyond[corpus] = bool(r["lo95"] > 0)
    verdict = {"valid_run": reps == REPS, "reps": reps, "undefined_partials": int(und),
               "T_ranks_beyond_recognisability": beyond}
    (w.results / "verdict_a24.json").write_text(json.dumps(verdict, indent=2), "utf-8")
    trows = []
    for corpus, view in [(VM, "R_target, all systems"), (VM, "R_target, no sys010"),
                         ("ravdess", "fold-wise"), ("cremad", "fold-wise")]:
        for model in ["T", "INT"]:
            trows.append([corpus, view, model] + [
                fmt(pick(rows, corpus=corpus, view=view, model=model, who="encoder mean",
                         statistic=s.replace("M", model))) for s in A24_STATS])
    L = ["# A24 -- does T rank beyond recognisability?\n",
         "Generated by `src/tds_a23.py score-a24`. Post-hoc, registered before any score "
         "involving REC existed; nothing here moves an A20-A23 endpoint or the A22 branch.\n",
         ("**DRY RUN ON SYNTHETIC LABELS -- these numbers mean nothing.**\n" if w.dry else ""),
         f"B = {reps}; undefined partial correlations: {und}.\n",
         "Encoder mean; within-target partial Spearman, registered aggregation.\n",
         table(["corpus", "view", "M", "rho(y, M | REC)", "rho(y, REC | M)"], trows),
         "T ranks beyond recognisability (encoder-mean rho(y, T | REC) interval above zero): "
         + ", ".join(f"{k} {v}" for k, v in beyond.items()) + ".\n"]
    marker.write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    print(f"wrote {marker}  [{time.time() - t0:.0f}s]")


def run_selftest():
    import tds_phase1 as p1
    from spl_probe import Probe
    rng = np.random.RandomState(7)
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f" -- {extra}" if extra else ""))

    # 1. the VoiceMOS resample generator consumes the stream as tds_phase1.boot does
    n = 3000
    sid = rng.randint(0, 9, n)
    emo = rng.randint(0, 5, n)
    cid = sid * 5 + emo
    y = np.round(1 + 4 * rng.rand(n), 1)
    P = rng.randn(n, 3) + y[:, None] * [0.5, 0.2, 0.0]
    ref, _ = p1.boot(y, P, cid, sid, emo, 15, np.random.RandomState(0))
    cells, rts = [], []
    for i, c in vm_resamples(sid, cid, 15, np.random.RandomState(0)):
        cells.append(p1.grouped(y[i], P[i], c, p1.MIN_CELL_N)[0])
        rts.append(p1.grouped(y[i], P[i], emo[i], p1.MIN_SYS_N)[0])
    check("vm_resamples reproduces tds_phase1.boot's resamples",
          np.isfinite(ref["macro-cell SRCC"]).all()
          and np.allclose(cells, ref["macro-cell SRCC"])
          and np.allclose(rts, ref["R_target"]))

    # 2. the swap statistic on matrices with a known answer
    M = np.array([[0.9, 0.1, 0.2], [0.0, 0.8, 0.1], [0.3, 0.2, 0.7]])
    check("swap S on a known matrix", abs(swap_stat(M, np.ones(3, bool))
                                          - np.mean([0.9 - 0.15, 0.8 - 0.05, 0.7 - 0.25])) < 1e-12)
    check("swap S is zero on a constant matrix", swap_stat(np.full((3, 3), 0.4),
                                                           np.ones(3, bool)) == 0)

    # 3. every linear read-out's intercept is the mean training rate removed in P1.4c
    Xtr = rng.randn(300, 6)
    e3 = rng.randint(0, 5, 300)
    y3 = Xtr[:, 0] + e3 * 0.3 + rng.randn(300) * 0.1
    t = Probe("T", Xtr, y3, e3)
    u = Probe("U", Xtr, y3, e3)
    wv = p1.Within(Xtr, y3, e3)
    gaps = []
    for k in range(5):
        s = e3 == k
        mx = Xtr[s].mean(0, keepdims=True)
        gaps.append(abs(t.predict(mx, np.array([k]), 10.0)[0] - y3[s].mean()))
        gaps.append(abs(wv.predict(mx, np.array([k]), [wv.ue_coef(10.0)] * 5)[0] - y3[s].mean()))
    gaps.append(abs(u.predict(Xtr.mean(0, keepdims=True), np.array([0]), 10.0)[0] - y3.mean()))
    check("T, U+E and U predict their training mean rate at the training feature mean",
          max(gaps) < 1e-10, f"max |diff| {max(gaps):.1e}")
    ti = training_intercepts(y3, e3, np.arange(300) % 3, ["U", "T"])
    check("training_intercepts uses outer-training rows only",
          abs(ti[0, 0] - y3[np.arange(300) % 3 != 0].mean()) < 1e-12)

    # 4. the T swap's diagonal is T's own prediction
    Xn = rng.randn(40, 6)
    en = rng.randint(0, 5, 40)
    diag = np.array([t.predict(Xn[i:i + 1], np.array([en[i]]), 10.0)[0] for i in range(40)])
    sw = np.column_stack([t.predict(Xn, np.full(40, j), 10.0) for j in range(5)])
    check("T swap diagonal equals T's prediction", np.allclose(sw[np.arange(40), en], diag))

    # 5. matched support aggregation equals a plain loop
    Rf = rng.rand(4, 5, 2)
    Ef = rng.rand(4, 5) > 0.2
    groups = [0, 2, 3]
    plain = np.nanmean([np.mean([Rf[f, g, 1] for g in groups if Ef[f, g]]) if any(Ef[f, g] for g in groups)
                        else np.nan for f in range(4)])
    check("fold_mean on a subset of emotions equals a plain loop",
          abs(X.fold_mean(Rf, Ef, [1], groups)[0] - plain) < 1e-12)

    # 6. within-actor centring, and a drawn actor's copies kept apart
    cell = np.array(["a|0"] * 3 + ["a|1"] * 2 + ["b|0"] * 4 + ["c|0"])
    v = rng.rand(10)
    c0 = v - group_mean(v, cell)
    keep = cell != "c|0"
    check("centred values sum to zero in every cell", all(
        abs(c0[cell == g].sum()) < 1e-12 for g in np.unique(cell[keep])))
    act = np.array(["a"] * 5 + ["b"] * 5)
    ee = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    draws = np.array([0, 0])
    rows_of = [np.flatnonzero(act == a) for a in np.unique(act)]
    cellb = np.concatenate([k * 5 + ee[rows_of[i]] for k, i in enumerate(draws)])
    check("an actor drawn twice becomes two sets of cells", len(np.unique(cellb)) == 4)

    # 7. the recognizer's score, and neutral + calm
    prob = rng.dirichlet(np.ones(8), 6)
    names = X.CORPORA["ravdess"]["emotions"]
    e7 = np.array([0, 1, 2, 3, 4, 5])
    s = rec_score(prob, e7, names)
    check("p(neutral) + p(calm) for neutral and calm clips, p(target) otherwise",
          np.allclose(s[:2], prob[:2, 0] + prob[:2, 1]) and np.allclose(s[2:], prob[[2, 3, 4, 5], [2, 3, 4, 5]]))

    # 8. the A23.4 draw is deterministic, balanced, and folds keep 2 + 2 actors
    wdry = Where(dry=True)
    _, males, females, d1 = small_design(wdry, 2)
    _, _, _, d2 = small_design(wdry, 2)
    g = d1[d1.draw == 0]
    per_fold = g.drop_duplicates("actor").groupby(["fold", "sex"]).size()
    check("draws repeat exactly from their seeds", d1.equals(d2))
    check("12 male + 12 female actors, 8 clips per actor and emotion, folds of 2 + 2",
          g.drop_duplicates("actor").sex.value_counts().to_dict() == {"M": 12, "F": 12}
          and (g.groupby(["actor", "emotion"]).size() == SMALL_CLIPS).all()
          and (per_fold == 2).all() and len(per_fold) == 12)

    # 9. A24's fold resampler consumes the stream as A22's fold_boot does
    fold9 = np.repeat(np.arange(3), 120)
    actor9 = np.array([f"f{f}a{i % 4}" for i, f in enumerate(fold9)])
    e9 = rng.randint(0, 3, len(fold9))
    y9 = np.round(rng.rand(len(fold9)), 1)
    P9 = rng.randn(len(fold9), 2) + y9[:, None]
    ref = X.fold_boot(y9, P9, {"emotion": (e9, 3, 10)}, actor9, fold9, 6,
                      np.random.RandomState(0))["emotion"][0]
    mine = np.array([[X.per_group(y9[i], P9[i], e9[i], 3, 10)[0] for i in idxs]
                     for idxs in fold_resamples(actor9, fold9, 6, np.random.RandomState(0))])
    check("fold_resamples reproduces A22's fold_boot resamples",
          np.isfinite(ref).any() and np.allclose(mine, ref, equal_nan=True))

    # 10. the partial Spearman equals the correlation of rank residuals
    from scipy.stats import rankdata
    y10 = np.round(rng.rand(200), 1)
    a10 = y10 + rng.randn(200)
    b10 = y10 + a10 + rng.randn(200)
    ry, ra, rb = rankdata(y10), rankdata(a10), rankdata(b10)
    B = np.column_stack([np.ones(200), rb])
    res = lambda v: v - B @ np.linalg.lstsq(B, v, rcond=None)[0]
    direct = np.corrcoef(res(ry), res(ra))[0, 1]
    check("rho(y, a | b) equals the correlation of rank residuals",
          abs(partial_pair(y10, a10, b10)[0] - direct) < 1e-10)
    print("\nSELFTEST PASSED" if ok else "\nSELFTEST FAILED")
    return ok


def run_dryrun(device, reps):
    w = Where(dry=True)
    t0 = time.time()
    predict_rec(w)
    print(f"[dry] P2 predictions  [{time.time() - t0:.0f}s]", flush=True)
    predict_swap(w)
    print(f"[dry] A23.1 rebuilds  [{time.time() - t0:.0f}s]", flush=True)
    predict_small(w, n_draws=2)
    print(f"[dry] A23.4, 2 of {SMALL_DRAWS} draws  [{time.time() - t0:.0f}s]", flush=True)
    run_hash(w, 1)
    run_score(w, reps)
    print(f"[dry] round 1 scored at B = {reps}  [{time.time() - t0:.0f}s]", flush=True)
    run_score_a24(w, reps)
    print(f"[dry] A24 scored at B = {reps}  [{time.time() - t0:.0f}s]", flush=True)
    t1 = time.time()
    predict_nl(w, device, wds=[1e-1], steps=[60, 250], only={"ravdess": X.ENCODERS})
    print(f"[dry] P4 on RAVDESS, one weight decay instead of {len(NL4_WD)}  "
          f"[{time.time() - t1:.0f}s]", flush=True)
    run_hash(w, 2)
    run_score_nl(w, reps)
    print(f"[dry] done  [{time.time() - t0:.0f}s]")


def run_freeze(tag):
    """The approved draft, verbatim, into the log (CRLF) and outputs/final/<tag>_protocol.md."""
    draft, protocol = {"A23": (DRAFT, PROTOCOL), "A24": (A24_DRAFT, A24_PROTOCOL)}[tag]
    if protocol.exists():
        raise SystemExit(f"{protocol} exists already")
    text = draft.read_text("utf-8").replace("\r\n", "\n")
    if "DRAFT" in text.split("\n## ")[0]:
        raise SystemExit("the draft still carries its DRAFT header; write the approval first")
    if re.search(rf"(?m)^# {tag} ", LOG.read_text("utf-8")):
        raise SystemExit(f"the log already holds an {tag} entry")
    frozen_text = "\n" + text.strip("\n") + "\n"
    protocol.write_bytes(frozen_text.encode("utf-8"))
    append_log(frozen_text)
    log = LOG.read_text("utf-8").replace("\r\n", "\n")
    if frozen_text.strip() not in log:
        raise SystemExit("the protocol does not stand in the log verbatim")
    print(f"{tag} frozen: {protocol.relative_to(ROOT)} sha256 {sha(protocol)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    s = sub.add_parser("dryrun")
    s.add_argument("--device", default="cuda")
    s.add_argument("--reps", type=int, default=50)
    s = sub.add_parser("freeze")
    s.add_argument("--entry", required=True, choices=["A23", "A24"])
    s = sub.add_parser("predict")
    s.add_argument("--part", choices=["rec", "swap", "small"])
    s = sub.add_parser("hash")
    s.add_argument("--round", type=int, choices=[1, 2], default=1)
    s = sub.add_parser("score")
    s.add_argument("--reps", type=int, default=REPS)
    s = sub.add_parser("nl")
    s.add_argument("--device", default="cuda")
    s = sub.add_parser("score-nl")
    s.add_argument("--reps", type=int, default=REPS)
    s = sub.add_parser("score-a24")
    s.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    w = Where()
    if args.cmd == "selftest":
        sys.exit(0 if run_selftest() else 1)
    if args.cmd == "dryrun":
        run_dryrun(args.device, args.reps)
    elif args.cmd == "freeze":
        run_freeze(args.entry)
    elif args.cmd == "predict":
        frozen(w)
        if args.part in (None, "rec"):
            predict_rec(w)
        if args.part in (None, "swap"):
            predict_swap(w)
        if args.part in (None, "small"):
            predict_small(w)
    elif args.cmd == "hash":
        frozen(w)
        run_hash(w, args.round)
    elif args.cmd == "score":
        frozen(w)
        run_score(w, args.reps)
    elif args.cmd == "nl":
        frozen(w)
        predict_nl(w, args.device)
    elif args.cmd == "score-a24":
        frozen(w)
        run_score_a24(w, args.reps)
    else:
        frozen(w)
        run_score_nl(w, args.reps)


if __name__ == "__main__":
    main()
