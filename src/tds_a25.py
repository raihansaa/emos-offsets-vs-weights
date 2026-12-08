"""Amendment A25: post hoc follow-up analyses for the SPL letter (outputs/final/A25_protocol.md).

    A25.0  audit of the hashes and code facts behind the registered intervals (labels only)
    A25.1  REC-L: a recognizer trained on listener perceptions, read at the target emotion
    A25.2  U, U+E, T and INT on the 88 eGeMAPSv02 functionals, and an eight-cue panel
    A25.3  leave-one-actor-out, and A22's fold-wise intervals with the original eligibility held fixed

Steps: audit, selftest, feats, select --egemaps, dryrun, freeze, predict, hash, score (once). New bootstraps consume
the registered random streams, so new columns are paired with the registered read-outs.
"""

import argparse
import hashlib
import inspect
import json
import re
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script directory

import numpy as np
import pandas as pd

import tds_a23 as A
import tds_external as X

ROOT = X.ROOT
TDS = X.TDS
FINAL = ROOT / "outputs" / "final"
PROTOCOL = FINAL / "A25_protocol.md"
DRAFT = FINAL / "A25_draft.md"
LOG = X.LOG
P2DIR = TDS / "phase2"
PROBE_ROWS = ROOT / "outputs" / "spl" / "probe_feats"
WORKDIR = ROOT / "work"
VM = "voicemos"

# Frozen by amendment A25.
REPS, SEED = 4000, 0
LINEAR = ["U", "U+E", "T", "INT"]
REC_C = list(A.REC_C)                     # P2's grid; first minimum in grid order
REC_MAX_ITER = A.REC_MAX_ITER             # P2's solver: scikit-learn lbfgs, default tolerance
EPS = float(np.finfo(np.float64).eps)     # the probability clip inside every loss
VM_CATS = ["Neutral", "Angry", "Happy", "Sad", "Surprise"]
RAV_NONE = "none of these"                # S5 response code 9
OPENSMILE = "2.6.0"
EGEMAPS_N = 88
EGEMAPS_NAMES_SHA = "09a99dccd5995f20d3979302ad705c0d07d45c5a3e339f27d0cfd20e9893a3d5"
CUES = [("F0 mean", "F0semitoneFrom27.5Hz_sma3nz_amean"),
        ("F0 variability", "F0semitoneFrom27.5Hz_sma3nz_stddevNorm"),
        ("alpha ratio", "alphaRatioV_sma3nz_amean"),          # replaces mean loudness (choice 2)
        ("loudness 20-80th pct range", "loudness_sma3_pctlrange0-2"),
        ("spectral flux", "spectralFlux_sma3_amean"),
        ("jitter", "jitterLocal_sma3nz_amean"),
        ("shimmer", "shimmerLocaldB_sma3nz_amean"),
        ("HNR", "HNRdBACF_sma3nz_amean")]
CUE_MIN_CLIPS, CUE_MIN_GROUPS = 2, 3
DECADES = {"alpha": range(0, 7), "lw": range(0, 7), "ld": range(0, 9)}   # A21/A22's grids
# one-time widening: two decades on a side, so INT still contains T's and U+E's grids
WIDEN = {"alpha-low": {"alpha": (-1, -2), "lw": (-1, -2), "ld": (-1, -2)},
         "alpha-high": {"alpha": (7, 8), "lw": (7, 8)},
         "lw-low": {"lw": (-1, -2)},
         "lw-high": {"lw": (7, 8)},
         "ld-low": {"ld": (-1, -2)}}
EDGE_SHARE = 0.5                          # an edge in more than half of a read-out's fits
REGISTERED_SHA = {
    "src/tds_external.py": "74d4ed2a78d9cc2265cb3b18380f74cfc46402f15bee26d8acd84659e75df299",
    "src/tds_phase1.py": "2e53273308f486e8c0dace3d8ec487abd64cfd3e97b4c6c32365133e10fae391",
    "src/tds_phase2.py": "db148e110ad1592f90005c8990d014c5895955cbdc1c2d40346894d61e93224b",
    "src/tds_a23.py": "7ecb4f28555b7c1fb540a74c4ef35b02fa7e7c0a1372d97b763ea3c1394b16e4"}
HASH_TABLES = [TDS / "phase4" / "HASHES.md", FINAL / "HASHES_A23_R1.md",
               FINAL / "HASHES_A23_R2.md"]
DRY_WORLD_REPS = 200                      # the B of A22's dry-run world (its contrasts.csv)


class Where:
    """A real run under outputs/final/a25/, or a dry run on synthetic labels under outputs/final_dryrun/a25/."""

    def __init__(self, dry=False):
        self.dry = dry
        base = ROOT / "outputs" / ("final_dryrun" if dry else "final")
        self.root = base / "a25"
        self.audit = self.root / "audit"
        self.sel = self.root / "selection"
        self.preds = self.root / "preds"
        self.results = self.root / "results" if dry else base / "results"
        self.feats = FINAL / "a25" / "feats"         # audio only: one extraction serves both
        self.a23 = A.Where(dry=dry)                  # A23's REC (REC-I here) and A22's paths
        self.ext = self.a23.ext


def frozen(w):
    if not w.dry and not PROTOCOL.exists():
        raise SystemExit(f"{PROTOCOL.relative_to(ROOT)} does not exist: A25 must be approved "
                         "and frozen before this step")


def sha(path):
    return X.sha(path)


def sha_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def md(rows):
    """A markdown table of dict rows, floats to four decimals (`tds_a23.table`'s format)."""
    if not rows:
        return "(none)\n"
    head = list(rows[0])
    cell = lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)
    return A.table(head, [[cell(r[h]) for h in head] for r in rows])


def vm_train():
    """A21's training rows, labels and five system folds, and the evaluation rows without labels."""
    import tds_phase1 as p1
    import tds_phase2 as p2
    tr, ev, y, e, folds = p2.train_frame()
    return tr, ev, np.asarray(y, np.float64), e, folds, p1.emo_codes(ev)


def vm_cat(w, tr):
    """The five listener category rates of each training row (multi-label, not normalised); random in a dry run."""
    if w.dry:
        rng = np.random.RandomState(2501)
        return np.round(8 * rng.rand(len(tr), len(VM_CATS))) / 8
    cols = [f"perceived_{c}" for c in VM_CATS]
    u = pd.read_csv(WORKDIR / "utt_table.csv", usecols=["wav_id"] + cols).set_index("wav_id")
    if not tr["wav_id"].isin(u.index).all():
        raise SystemExit("VoiceMOS: a training row has no category rates")
    return u.loc[tr["wav_id"], cols].to_numpy(np.float64)


def correct_cats(corpus, names, emotion):
    """Response categories that count as a hit for a clip of this intended emotion."""
    if corpus == "ravdess" and emotion in ("neutral", "calm"):
        return [names.index("neutral"), names.index("calm")]
    return [names.index(emotion)]


def ravdess_counts():
    """Per clip, its ten S5 responses counted over codes 1-9 (A22 reads the same sheet)."""
    R = [f"R{i}" for i in range(1, 11)]
    d = pd.read_excel(X.RAV_S5, sheet_name="Speech_EmoCategory", header=2)
    d = d[d["Filename"].astype(str).str.startswith("03-01-")]
    d = d.assign(clip=d["Filename"].str.rsplit(".", n=1).str[0]).set_index("clip")
    codes = d[R].to_numpy(float)
    if not np.isfinite(codes).all() or not np.isin(codes, np.arange(1, 10)).all():
        raise SystemExit("RAVDESS: a response code outside 1-9")
    return pd.DataFrame(np.stack([(codes == c).sum(1) for c in range(1, 10)], 1),
                        index=d.index)


def cremad_counts(names):
    """A22's tabulation keeping the letters: voice-only responses in {A, D, F, H, N, S}, first click within 10 s."""
    cols = ["localid", "queryType", "clipNum", "questNum", "sessionNums", "respEmo", "dispEmo"]
    fr = pd.read_csv(X.CRE / "finishedResponses.csv", usecols=cols,
                     dtype={"respEmo": str, "dispEmo": str})
    emo = pd.read_csv(X.CRE / "finishedEmoResponses.csv",
                      usecols=["sessionNums", "queryType", "questNum", "ttr"])
    fn = pd.read_csv(X.CRE / "SentenceFilenames.csv")
    vo = fr[fr["queryType"] == 1].copy()
    vo["clip"] = vo["clipNum"].map(dict(zip(fn["Stimulus_Number"], fn["Filename"])))
    key = lambda d: d["sessionNums"] * 1000 + d["queryType"] * 100 + d["questNum"]
    slow = set(key(emo[pd.to_numeric(emo["ttr"], errors="coerce") > 10000]))
    vo = vo[vo["respEmo"].isin(set(X.CRE_LETTER.values())) & ~key(vo).isin(slow)]
    letters = [X.CRE_LETTER[x] for x in names]
    return pd.crosstab(vo["clip"], vo["respEmo"]).reindex(columns=letters, fill_value=0)


def synthetic_counts(corpus, lab, names, n_cats, rng):
    """Dry run: synthetic hits on the correct categories, misses spread at random over the others."""
    out = np.zeros((len(lab), n_cats), int)
    for i, (emo, n, h) in enumerate(zip(lab["emotion"], lab["n_valid"], lab["hits"])):
        ok = correct_cats(corpus, names, emo)
        rest = [c for c in range(n_cats) if c not in ok]
        np.add.at(out[i], rng.choice(ok, h), 1)
        np.add.at(out[i], rng.choice(rest, n - h), 1)
    return out


def response_shares(w, corpus, lab, names):
    """(clips, categories) response shares and category names; counts must equal A22's n_valid and hits."""
    cats = list(names) + ([RAV_NONE] if corpus == "ravdess" else [])
    if w.dry:
        counts = synthetic_counts(corpus, lab, names, len(cats), np.random.RandomState(2502))
    else:
        table = ravdess_counts() if corpus == "ravdess" else cremad_counts(names)
        if not lab["clip"].isin(table.index).all():
            raise SystemExit(f"{corpus}: an included clip has no responses")
        counts = table.loc[lab["clip"]].to_numpy(int)
    n = counts.sum(1)
    hits = np.array([counts[i, correct_cats(corpus, names, x)].sum()
                     for i, x in enumerate(lab["emotion"])])
    checks = {"response counts equal A22's n_valid, clip by clip":
              bool((n == lab["n_valid"].to_numpy()).all()),
              "correct-response counts equal A22's hits, clip by clip":
              bool((hits == lab["hits"].to_numpy()).all())}
    if not all(checks.values()):
        raise SystemExit(f"{corpus}: the response shares do not reproduce A22's labels {checks}")
    return counts / n[:, None], cats, checks


def logistic(C, tol=None):
    from sklearn.linear_model import LogisticRegression
    kw = {} if tol is None else {"tol": tol, "max_iter": 100000}
    return LogisticRegression(C=C, **{"max_iter": REC_MAX_ITER, **kw})


def soft_binary(C, X_, q, tol=None):
    """Soft binary logistic regression (rows weighted q and 1 - q); a constant category gets probability mean(q)."""
    pos, neg = q > 0, q < 1
    if not pos.any() or not neg.any():
        return ("constant", float(q.mean()))
    Xs = np.vstack([X_[pos], X_[neg]])
    ys = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]
    return ("lr", logistic(C, tol).fit(Xs, ys, sample_weight=np.r_[q[pos], 1 - q[neg]]))


def binary_proba(model, X_):
    kind, m = model
    return np.full(len(X_), m) if kind == "constant" else m.predict_proba(X_)[:, 1]


def soft_multinomial(C, X_, Q, tol=None):
    """Multinomial logistic regression on soft targets; a category without weight gets probability 0."""
    present = np.flatnonzero(Q.sum(0) > 0)
    if len(present) == 1:
        return ("constant", present), present
    r, c = np.nonzero(Q[:, present] > 0)
    m = logistic(C, tol).fit(X_[r], present[c], sample_weight=Q[r, present[c]])
    return ("lr", m), present


def multinomial_proba(model, X_, n_cats):
    (kind, m), present = model
    P = np.zeros((len(X_), n_cats))
    if kind == "constant":
        P[:, present[0]] = 1.0
    else:
        P[:, m.classes_] = m.predict_proba(X_)
    return P


def soft_ce(Q, P):
    """Mean over clips of -sum_c q_c log p_c, probabilities clipped at machine epsilon."""
    return float(-(Q * np.log(np.clip(P, EPS, 1.0))).sum(1).mean())


def soft_bce(q, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-(q * np.log(p) + (1 - q) * np.log(1 - p)).mean())


def select_binary(F, Q, splits, prescale, events, where):
    """Mean inner held-out soft binary cross-entropy of every C; first minimum in grid order."""
    from tds_phase2 import Pipeline
    loss = {C: [] for C in REC_C}
    for s, (a, b) in enumerate(splits):
        pipe = Pipeline(F[a], prescale)
        Xa, Xb = pipe(F[a]), pipe(F[b])
        for k in range(Q.shape[1]):
            if Q[a, k].min() == Q[a, k].max() and Q[a, k].min() in (0.0, 1.0):
                events.append({**where, "inner": s, "category": VM_CATS[k],
                               "event": "constant-probability fallback"})
        for C in REC_C:
            per = [soft_bce(Q[b, k], binary_proba(soft_binary(C, Xa, Q[a, k]), Xb))
                   for k in range(Q.shape[1])]
            loss[C].append(float(np.mean(per)))
    mean = {C: float(np.mean(v)) for C, v in loss.items()}
    return min(mean, key=lambda c: mean[c]), mean


def select_multinomial(F, Q, splits, prescale, events, where, cats):
    from tds_phase2 import Pipeline
    loss = {C: [] for C in REC_C}
    for s, (a, b) in enumerate(splits):
        pipe = Pipeline(F[a], prescale)
        Xa, Xb = pipe(F[a]), pipe(F[b])
        for k in np.flatnonzero(Q[a].sum(0) == 0):
            events.append({**where, "inner": s, "category": cats[k],
                           "event": "no weight in the training set; probability 0"})
        for C in REC_C:
            loss[C].append(soft_ce(Q[b], multinomial_proba(soft_multinomial(C, Xa, Q[a]),
                                                           Xb, Q.shape[1])))
    mean = {C: float(np.mean(v)) for C, v in loss.items()}
    return min(mean, key=lambda c: mean[c]), mean


def predict_recl(w):
    """A25.1: REC-L's held-out score on all three corpora; nothing is scored here."""
    from tds_phase2 import Pipeline
    w.preds.mkdir(parents=True, exist_ok=True)
    events, warn = [], []
    for corpus in [VM] + list(X.CORPORA):
        for enc in X.ENCODERS:
            out = w.preds / f"recl_{corpus}_{enc}.csv"
            if out.exists():
                print(f"[skip] {out.name} exists")
                continue
            t0, sel = time.time(), []
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if corpus == VM:
                    tr, ev, _, _, folds, eev = vm_train()
                    Q = vm_cat(w, tr)
                    Ftr, Fev, prescale = A.vm_features(enc)
                    where = {"corpus": corpus, "encoder": enc, "fold": "all"}
                    C, mean = select_binary(Ftr, Q, folds, prescale, events, where)
                    pipe = Pipeline(Ftr, prescale)
                    Xtr, Xev = pipe(Ftr), pipe(Fev)
                    for k in range(Q.shape[1]):
                        if not (Q[:, k] > 0).any() or not (Q[:, k] < 1).any():
                            events.append({**where, "inner": "final", "category": VM_CATS[k],
                                           "event": "constant-probability fallback"})
                    probs = np.column_stack([binary_proba(soft_binary(C, Xtr, Q[:, k]), Xev)
                                             for k in range(Q.shape[1])])
                    frame = pd.DataFrame({"wav_id": ev["wav_id"],
                                          "REC_L": probs[np.arange(len(eev)), eev]})
                    sel.append({"fold": "all", "C": C,
                                **{f"loss_C={c:g}": v for c, v in mean.items()}})
                else:
                    lab, _, e, fold, _, names = A.ext_rows(w.a23, corpus)
                    Q, cats, _ = response_shares(w, corpus, lab, names)
                    F, prescale, _ = X.features(enc, corpus, lab["clip"])
                    score = np.full(len(lab), np.nan)
                    for f in sorted(set(fold)):
                        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                        splits = [(tr[fold[tr] != g], tr[fold[tr] == g])
                                  for g in sorted(set(fold[tr]))]
                        where = {"corpus": corpus, "encoder": enc, "fold": int(f)}
                        C, mean = select_multinomial(F, Q, splits, prescale, events, where, cats)
                        pipe = Pipeline(F[tr], prescale)
                        for k in np.flatnonzero(Q[tr].sum(0) == 0):
                            events.append({**where, "inner": "final", "category": cats[k],
                                           "event": "no weight in the training set; "
                                                    "probability 0"})
                        P = multinomial_proba(soft_multinomial(C, pipe(F[tr]), Q[tr]),
                                              pipe(F[te]), Q.shape[1])
                        score[te] = A.rec_score(P[:, :len(names)], e[te], names)
                        sel.append({"fold": int(f), "C": C,
                                    **{f"loss_C={c:g}": v for c, v in mean.items()}})
                    frame = lab[["clip", "actor", "fold", "emotion"]].assign(REC_L=score)
            n_warn = sum("converge" in str(c.message).lower() for c in caught)
            warn.append({"corpus": corpus, "encoder": enc, "convergence_warnings": n_warn})
            if not np.isfinite(frame["REC_L"]).all():
                raise SystemExit(f"REC-L {corpus} {enc}: a held-out score is missing")
            frame.to_csv(out, index=False)
            pd.DataFrame(sel).to_csv(w.preds / f"recl_{corpus}_{enc}_selection.csv",
                                     index=False)
            print(f"  REC-L {corpus} {enc}: chosen C {[s['C'] for s in sel]}; convergence "
                  f"warnings {n_warn}  [{time.time() - t0:.0f}s]", flush=True)
    if warn:
        pd.DataFrame(warn).to_csv(w.preds / "recl_warnings.csv", index=False)
    pd.DataFrame(events, columns=["corpus", "encoder", "fold", "inner", "category",
                                  "event"]).to_csv(w.preds / "recl_events.csv", index=False)


def egemaps_extractor():
    import opensmile
    if opensmile.__version__ != OPENSMILE:
        raise SystemExit(f"openSMILE {opensmile.__version__} is installed; A25 pins {OPENSMILE}")
    s = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                        feature_level=opensmile.FeatureLevel.Functionals)
    names = list(s.feature_names)
    if len(names) != EGEMAPS_N or sha_text("\n".join(names)) != EGEMAPS_NAMES_SHA:
        raise SystemExit("the eGeMAPSv02 feature list is not the pinned one")
    return s, names


def feature_jobs():
    """(name, waveform cache, index, ordered row ids): the audio the SSL features read."""
    jobs = []
    for split, rows in [("train", "train_rows.csv"), ("eval", "eval_rows.csv")]:
        npy, idx = ("wav16k.npy", "wav16k_index.csv") if split == "train" else \
            ("wav16k_eval.npy", "wav16k_eval_index.csv")
        ids = pd.read_csv(PROBE_ROWS / rows, usecols=["wav_id"])["wav_id"]
        index = pd.read_csv(WORKDIR / idx).set_index("wav_id").loc[ids]
        jobs.append((f"voicemos_{split}", WORKDIR / npy, index, ids))
    for corpus in X.CORPORA:
        _, index = X.cache_frame(corpus)
        jobs.append((corpus, X.WORK / f"wav16k_{corpus}.npy", index.set_index("clip"),
                     index["clip"]))
    return jobs


def run_feats(w):
    s, names = egemaps_extractor()
    w.feats.mkdir(parents=True, exist_ok=True)
    meta_path = w.feats / "egemaps_meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    meta.update({"opensmile": OPENSMILE, "feature_set": "eGeMAPSv02",
                 "feature_level": "Functionals", "names": names,
                 "names_sha256": EGEMAPS_NAMES_SHA,
                 "input": "the cached SV56-normalised 16 kHz float32 waveforms the SSL "
                          "features read; whole clips; one process_signal call per clip"})
    meta.setdefault("files", {})
    voiced = names.index("VoicedSegmentsPerSec")
    for name, npy, index, ids in feature_jobs():
        out = w.feats / f"egemaps_{name}.npy"
        if out.exists():
            print(f"[skip] {out.name} exists")
            continue
        wav = np.load(npy, mmap_mode="r")
        F = np.empty((len(ids), EGEMAPS_N))
        t0 = time.time()
        for i, (o, n) in enumerate(zip(index["offset"].to_numpy(), index["length"].to_numpy())):
            frame = s.process_signal(np.asarray(wav[o:o + n], dtype=np.float32), X.SR)
            if i == 0 and list(frame.columns) != names:
                raise SystemExit("openSMILE returned columns in another order")
            F[i] = frame.to_numpy(np.float64)[0]
            if (i + 1) % 2000 == 0:
                print(f"  {name}: {i + 1}/{len(ids)}  [{time.time() - t0:.0f}s]", flush=True)
        bad = np.argwhere(~np.isfinite(F))
        if len(bad):
            where = [(str(ids.iloc[r]), names[c]) for r, c in bad[:20]]
            raise SystemExit(f"{name}: non-finite eGeMAPS values, e.g. {where} -- stop; a new "
                             "attempt needs a dated correction")
        unvoiced = [str(v) for v in ids[F[:, voiced] == 0]]
        rows_path = w.feats / f"egemaps_{name}_rows.csv"
        pd.DataFrame({"id": ids.to_numpy()}).to_csv(rows_path, index=False)
        tmp = out.with_suffix(".partial.npy")
        np.save(tmp, F)
        tmp.replace(out)
        meta["files"][name] = {"rows": int(len(ids)), "sha256": sha(out),
                               "rows_sha256": sha(rows_path),
                               "waveforms": npy.relative_to(ROOT).as_posix(),
                               "no_voiced_frames": unvoiced,
                               "seconds": round(time.time() - t0, 1)}
        meta_path.write_text(json.dumps(meta, indent=2), "utf-8")
        print(f"  {name}: {len(ids)} clips, {len(unvoiced)} without voiced frames  "
              f"[{time.time() - t0:.0f}s]", flush=True)
    print(f"wrote {meta_path}")


def egemaps(w, name, ids=None):
    """The stored eGeMAPS matrix of one job, optionally reordered to `ids`."""
    F = np.load(w.feats / f"egemaps_{name}.npy")
    if ids is None:
        return F
    rows = pd.read_csv(w.feats / f"egemaps_{name}_rows.csv")["id"].astype(str)
    pos = pd.Series(np.arange(len(rows)), index=rows.to_numpy())
    ids = pd.Series(ids).astype(str)
    if not ids.isin(pos.index).all():
        raise SystemExit(f"egemaps_{name}: a requested row was not extracted")
    return F[pos.loc[ids].to_numpy()]


class Standardise:
    """z-score every column with the statistics of the rows passed in; no PCA (A25.2)."""

    def __init__(self, F):
        F = np.asarray(F, np.float64)
        self.mu = F.mean(0)
        self.sd = F.std(0) + 1e-6

    def __call__(self, F):
        return (np.asarray(F, np.float64) - self.mu) / self.sd


def grids(k, widen=()):
    """The A21/A22 grid family at this K, widened once on the named sides."""
    dec = {axis: set(r) for axis, r in DECADES.items()}
    for side in widen:
        for axis, add in WIDEN[side].items():
            dec[axis] |= set(add)
    alphas = [10.0 ** j for j in sorted(dec["alpha"])]
    lw_base = [10.0 ** j for j in sorted(dec["lw"])]
    lws = sorted(set(lw_base) | {k * a for a in lw_base})
    lds = [10.0 ** j for j in sorted(dec["ld"])] + [np.inf]
    return alphas, lws, lds


def candidates(fit, Xn, en, k, g):
    """`tds_external.candidates` / `tds_phase2.candidates` over the grids `g`: same order, so ties break as there."""
    alphas, lws, lds = g
    for a in alphas:
        yield "U", a, np.nan, fit.u.predict(Xn, en, a)
    for a in alphas:
        yield "T", k * a, a, fit.t.predict(Xn, en, a)
    for lw in lws:
        yield "U+E", lw, np.inf, fit.w.predict(Xn, en, [fit.w.ue_coef(lw)] * k)
    for ld in lds:
        for lw, coefs in fit.w.int_coefs(ld, lws).items():
            yield "INT", lw, ld, fit.w.predict(Xn, en, coefs)


def cv_rows(F, y, e, splits, make_pipe, g, k, tag):
    import tds_phase1 as p1
    rows = []
    for s, (a, b) in enumerate(splits):
        pipe = make_pipe(F[a])
        fit = p1.Fitted(pipe(F[a]), y[a], e[a])
        for cand, (m, lw, ld, p) in enumerate(candidates(fit, pipe(F[b]), e[b], k, g)):
            rows.append({**tag, "inner_fold": s, "cand": cand, "model": m, "lambda_w": lw,
                         "lambda_delta": ld, "r_target": p1.r_target_1(y[b], p, e[b])})
    return rows


def choose_all(cv):
    import tds_phase1 as p1
    return {m: p1.choose(cv, m, "r_target") for m in LINEAR}


def vm_linear(F, y, e, folds, make_pipe, g):
    """A21's selection: each read-out by mean held-out R_target over the five system folds (training rows only)."""
    import tds_phase1 as p1
    cv = pd.DataFrame(cv_rows(F, y, e, folds, make_pipe, g, p1.K, {"outer_fold": "all"}))
    return cv, {"all": choose_all(cv)}


def ext_linear(F, y, e, fold, make_pipe, g, k):
    """A22's inner selection inside every outer-training set; no outer-test row is predicted."""
    rows, chosen = [], {}
    for f in sorted(set(fold)):
        tr = np.flatnonzero(fold != f)
        splits = [(tr[fold[tr] != g_], tr[fold[tr] == g_]) for g_ in sorted(set(fold[tr]))]
        r = cv_rows(F, y, e, splits, make_pipe, g, k, {"outer_fold": int(f)})
        rows += r
        chosen[int(f)] = choose_all(pd.DataFrame(r))
    return pd.DataFrame(rows), chosen


def vm_linear_predict(Ftr, Fev, y, e, eev, chosen, make_pipe):
    import tds_phase1 as p1
    pipe = make_pipe(Ftr)
    final = p1.Fitted(pipe(Ftr), y, e)
    Xev = pipe(Fev)
    return {m: final.predict(m, c.lambda_w, c.lambda_delta, Xev, eev)
            for m, c in chosen["all"].items()}


def ext_linear_predict(F, y, e, fold, chosen, make_pipe):
    import tds_phase1 as p1
    pred = {m: np.full(len(y), np.nan) for m in LINEAR}
    for f in sorted(set(fold)):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        pipe = make_pipe(F[tr])
        final = p1.Fitted(pipe(F[tr]), y[tr], e[tr])
        Xte = pipe(F[te])
        for m, c in chosen[int(f)].items():
            pred[m][te] = final.predict(m, c.lambda_w, c.lambda_delta, Xte, e[te])
    return pred


def edge_sides(model, lw, ld, g):
    """Grid edges a chosen point sits on; lambda_delta = inf (U+E) and the largest finite lambda_delta are not edges."""
    alphas, lws, lds = g
    if model in ("U", "T"):
        a = lw if model == "U" else ld
        return [s for s, hit in [("alpha-low", a == alphas[0]),
                                 ("alpha-high", a == alphas[-1])] if hit]
    out = [s for s, hit in [("lw-low", lw == lws[0]), ("lw-high", lw == lws[-1])] if hit]
    if model == "INT" and np.isfinite(ld) and ld == min(d for d in lds if np.isfinite(d)):
        out.append("ld-low")
    return out


def chosen_rows(corpus, chosen, g, rnd):
    rows = []
    for fit, per in chosen.items():
        for m, c in per.items():
            rows.append({"corpus": corpus, "round": rnd, "outer_fold": fit, "model": m,
                         "lambda_w": c.lambda_w, "lambda_delta": c.lambda_delta,
                         "inner_r_target": c.score,
                         "edges": "+".join(edge_sides(m, c.lambda_w, c.lambda_delta, g))})
    return rows


def widen_sides(rows):
    """Sides on which some read-out sits on the grid edge in more than half of its fits."""
    out = set()
    for m in LINEAR:
        r = [x for x in rows if x["model"] == m]
        for side in WIDEN:
            if sum(side in x["edges"].split("+") for x in r) > EDGE_SHARE * len(r):
                out.add(side)
    return sorted(out)


def selection_inputs(w, corpus):
    """Training labels and eGeMAPS rows for one corpus; never an evaluation label."""
    if corpus == VM:
        tr, ev, y, e, folds, eev = vm_train()
        if w.dry:
            y = 1 + 4 * np.random.RandomState(12345).rand(len(tr))   # as tds_a23.vm_rows
        return {"F": egemaps(w, "voicemos_train", tr["wav_id"]), "y": y, "e": e,
                "folds": folds, "k": 5, "names": None}
    lab, y, e, fold, _, names = A.ext_rows(w.a23, corpus)
    return {"F": egemaps(w, corpus, lab["clip"]), "y": y, "e": e, "fold": fold,
            "k": len(names), "names": names}


def select_corpus(d, g, corpus):
    if corpus == VM:
        return vm_linear(d["F"], d["y"], d["e"], d["folds"], Standardise, g)
    with X.emotion_set(d["names"]) as k:
        return ext_linear(d["F"], d["y"], d["e"], d["fold"], Standardise, g, k)


def run_select(w):
    """A25.2's training-fold selection on eGeMAPS, the grid-edge audit and its one-time widening; no held-out row."""
    out = w.sel / "egemaps_grids.json"
    if out.exists():
        raise SystemExit(f"{out.relative_to(ROOT)} exists: the selection runs once")
    w.sel.mkdir(parents=True, exist_ok=True)
    final, all_chosen = {}, []
    for corpus in [VM] + list(X.CORPORA):
        t0 = time.time()
        d = selection_inputs(w, corpus)
        k = d["k"]
        g = grids(k)
        cv, chosen = select_corpus(d, g, corpus)
        rows = chosen_rows(corpus, chosen, g, 1)
        cv.to_csv(w.sel / f"egemaps_{corpus}_inner_round1.csv", index=False)
        write_csv(rows, w.sel / f"egemaps_{corpus}_chosen_round1.csv")
        sides = widen_sides(rows)
        entry = {"k": k, "round1_edges": sorted({s for r in rows for s in r["edges"].split("+")
                                                 if s}), "widened": sides}
        print(f"  {corpus}: round 1 [{time.time() - t0:.0f}s]; edges "
              f"{[(r['outer_fold'], r['model'], r['edges']) for r in rows if r['edges']]}; "
              f"widen {sides or 'nothing'}", flush=True)
        if sides:
            g = grids(k, sides)
            cv, chosen = select_corpus(d, g, corpus)
            rows2 = chosen_rows(corpus, chosen, g, 2)
            cv.to_csv(w.sel / f"egemaps_{corpus}_inner_round2.csv", index=False)
            write_csv(rows2, w.sel / f"egemaps_{corpus}_chosen_round2.csv")
            entry["round2_edges_left"] = sorted({s for r in rows2 for s in r["edges"].split("+")
                                                 if s})
            rows += rows2
            print(f"  {corpus}: round 2 [{time.time() - t0:.0f}s]; edges left "
                  f"{entry['round2_edges_left'] or 'none'}", flush=True)
        entry.update({"alphas": g[0], "lambda_w": g[1],
                      "lambda_delta": [("inf" if np.isinf(v) else v) for v in g[2]],
                      "final_round": 2 if sides else 1})
        final[corpus] = entry
        all_chosen += rows
    out.write_text(json.dumps(final, indent=2), "utf-8")
    write_csv(all_chosen, w.sel / "egemaps_chosen_all.csv")
    print(f"wrote {out}")


def final_grids(w, corpus):
    d = json.loads((w.sel / "egemaps_grids.json").read_text("utf-8"))[corpus]
    return grids(d["k"], d["widened"]), d["final_round"]


def same_choice(chosen, saved):
    for fit, per in chosen.items():
        for m, c in per.items():
            s = saved[(saved["outer_fold"].astype(str) == str(fit)) & (saved["model"] == m)]
            if len(s) != 1 or s.lambda_w.iloc[0] != c.lambda_w or not (
                    s.lambda_delta.iloc[0] == c.lambda_delta
                    or (np.isnan(s.lambda_delta.iloc[0]) and np.isnan(c.lambda_delta))):
                return False
    return True


def reproduce_registered(w):
    """The generic fitting code must return the registered WavLM linear predictions (A21, A22) within 1e-8."""
    from tds_phase2 import Pipeline
    worst = {}
    if not w.dry:
        tr, ev, y, e, folds, eev = vm_train()
        Ftr, Fev, prescale = A.vm_features("wavlm")
        mk = lambda F: Pipeline(F, prescale)
        _, chosen = vm_linear(Ftr, y, e, folds, mk, grids(5))
        pred = vm_linear_predict(Ftr, Fev, y, e, eev, chosen, mk)
        reg = pd.read_csv(P2DIR / "preds" / "wavlm_preds.csv")
        worst["voicemos wavlm"] = max(float(np.abs(reg[m].to_numpy() - pred[m]).max())
                                      for m in LINEAR)
    lab, y, e, fold, _, names = A.ext_rows(w.a23, "ravdess")
    F, prescale, _ = X.features("wavlm", "ravdess", lab["clip"])
    mk = lambda F_: Pipeline(F_, prescale)
    with X.emotion_set(names) as k:
        _, chosen = ext_linear(F, y, e, fold, mk, grids(k), k)
        pred = ext_linear_predict(F, y, e, fold, chosen, mk)
    reg = A.ext_registered(w.a23, "ravdess", lab)["wavlm"]
    worst["ravdess wavlm"] = max(float(np.abs(reg[m].to_numpy() - pred[m]).max())
                                 for m in LINEAR)
    if max(worst.values()) > 1e-8:
        raise SystemExit(f"the generic linear code does not reproduce the registered "
                         f"predictions: {worst} -- stop and look")
    print(f"  registered linear predictions reproduced, max |diff| {worst}", flush=True)
    return worst


def predict_egemaps(w):
    """A25.2's read-outs on the grids `select` fixed; held-out rows are written, not scored."""
    w.preds.mkdir(parents=True, exist_ok=True)
    for corpus in [VM] + list(X.CORPORA):
        out = w.preds / f"egemaps_{corpus}_linear.csv"
        if out.exists():
            print(f"[skip] {out.name} exists")
            continue
        g, rnd = final_grids(w, corpus)
        saved = pd.read_csv(w.sel / f"egemaps_{corpus}_chosen_round{rnd}.csv")
        d = selection_inputs(w, corpus)
        _, chosen = select_corpus(d, g, corpus)
        if not same_choice(chosen, saved):
            raise SystemExit(f"{corpus}: the selection does not come back as recorded")
        if corpus == VM:
            tr, ev, _, _, _, eev = vm_train()
            pred = vm_linear_predict(d["F"], egemaps(w, "voicemos_eval", ev["wav_id"]),
                                     d["y"], d["e"], eev, chosen, Standardise)
            frame = pd.DataFrame({"wav_id": ev["wav_id"], **pred})
        else:
            lab = A.ext_rows(w.a23, corpus)[0]
            with X.emotion_set(d["names"]):
                pred = ext_linear_predict(d["F"], d["y"], d["e"], d["fold"], chosen,
                                          Standardise)
            frame = lab[["clip", "actor", "fold", "emotion"]].assign(**pred)
        if not np.isfinite(frame[LINEAR].to_numpy()).all():
            raise SystemExit(f"{corpus}: an eGeMAPS prediction is missing")
        frame.to_csv(out, index=False)
        print(f"  eGeMAPS {corpus}: read-outs written (round {rnd} grids)", flush=True)


def run_predict(w):
    reproduce_registered(w)
    predict_recl(w)
    predict_egemaps(w)


def parse_hash_table(path):
    return re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", path.read_text("utf-8"))


def eligibility_drop(y, e, fold, actor, K, reps):
    """How often A22's fold-stratified bootstrap drops an originally eligible (fold, emotion) cell; no predictions."""
    g = {"emotion": (e, K, X.FOLD_MIN_N)}
    P = y[:, None]
    E0 = X.by_fold(y, P, g, fold)["emotion"][1]
    EB = X.fold_boot(y, P, g, actor, fold, reps, np.random.RandomState(X.BOOT_SEED))["emotion"][1]
    return E0, EB


def run_audit(w):
    """A25.0: hashes and code facts behind the registered intervals, training-target provenance, eligibility drops."""
    import tds_phase1 as p1
    import tds_phase2 as p2
    w.audit.mkdir(parents=True, exist_ok=True)
    report, ok = [], True

    def check(name, cond, extra=""):
        nonlocal ok
        ok = ok and bool(cond)
        line = f"[{'ok' if cond else 'FAIL'}] {name}" + (f" -- {extra}" if extra else "")
        report.append(line)
        print("  " + line, flush=True)

    # 1. identity: the registered scripts and every file in the A22 / A23 hash tables
    for rel, digest in REGISTERED_SHA.items():
        check(f"{rel} has its logged sha256", sha(ROOT / rel) == digest)
    log = LOG.read_text("utf-8").replace("\r\n", "\n")
    rows = []
    for table in HASH_TABLES:
        body = table.read_text("utf-8").replace("\r\n", "\n").strip()
        check(f"{table.relative_to(ROOT).as_posix()} stands in the amendment log", body in log)
        for rel, digest in parse_hash_table(table):
            p = ROOT / rel
            now = sha(p) if p.exists() else "missing"
            rows.append({"table": table.relative_to(ROOT).as_posix(), "file": rel,
                         "logged": digest, "now": now, "same": now == digest})
    write_csv(rows, w.audit / "hash_check.csv")
    check(f"all {len(rows)} files of the A22 and A23 hash tables are unchanged",
          all(r["same"] for r in rows))

    # 2. code facts behind the registered intervals
    facts = {}
    for mod, names in [(X, ["fold_boot", "actor_boot", "per_group", "fold_mean", "fold_paired",
                            "by_fold"]),
                       (p1, ["boot", "grouped"]), (p2, ["train_frame"]),
                       (A, ["rec_fit", "predict_rec", "fold_resamples", "vm_resamples"])]:
        for nm in names:
            src, line = inspect.getsourcelines(getattr(mod, nm))
            facts[f"{mod.__name__}.{nm}"] = {"line": line, "length": len(src)}
    consts = {"tds_external.REPS": X.REPS, "tds_external.BOOT_SEED": X.BOOT_SEED,
              "tds_external.FOLD_MIN_N": X.FOLD_MIN_N, "tds_external.EMO_MIN_N": X.EMO_MIN_N,
              "tds_external.MIN_DISTINCT": X.MIN_DISTINCT, "tds_phase1.REPS": p1.REPS,
              "tds_phase2.BOOT_SEED": p2.BOOT_SEED, "tds_a23.REPS": A.REPS,
              "tds_a23.SEED": A.SEED}
    check("registered bootstrap constants: B = 4000, seed 0, fold minimum 10 clips, more "
          "than 5 distinct rates", consts == {
              "tds_external.REPS": 4000, "tds_external.BOOT_SEED": 0,
              "tds_external.FOLD_MIN_N": 10, "tds_external.EMO_MIN_N": 30,
              "tds_external.MIN_DISTINCT": 5, "tds_phase1.REPS": 4000,
              "tds_phase2.BOOT_SEED": 0, "tds_a23.REPS": 4000, "tds_a23.SEED": 0})
    fb = inspect.getsource(X.fold_boot)
    check("A22's fold_boot draws each fold's own actors with replacement and re-derives "
          "eligibility inside every replicate",
          "rng.randint(0, len(rows), len(rows))" in fb and "per_group(y[idx], P[idx]" in fb)
    pb = inspect.getsource(p1.boot)
    check("A21's boot draws systems, then utterances inside each drawn system, each draw "
          "with its own cell ids", "cid[pt] + k * span" in pb)
    (w.audit / "code_facts.json").write_text(json.dumps({"functions": facts, "constants": consts},
                                                        indent=2), "utf-8")

    # 3. provenance of REC-L's training targets
    labels = {}
    import prepare_data as pdx
    tr, _, _, _, folds, _ = vm_train()
    Q = vm_cat(w, tr)
    agg = pdx.aggregate_ratings()[0].set_index("wav_id")
    re_q = agg.loc[tr["wav_id"], [f"perceived_{c}" for c in VM_CATS]].to_numpy(np.float64)
    diff = float(np.abs(re_q - Q).max())
    check("VoiceMOS category rates recomputed from sets/train.csv equal work/utt_table.csv "
          "on all 12,746 training rows", len(tr) == 12746 and diff <= 1e-12, f"max |diff| {diff:.1e}")
    const = []
    for s, (a, _) in enumerate(list(folds) + [(np.arange(len(tr)), None)]):
        for k, c in enumerate(VM_CATS):
            q = Q[a, k]
            if not (q > 0).any() or not (q < 1).any():
                const.append({"split": s if s < len(folds) else "all", "category": c})
    labels["voicemos"] = {"training_rows": int(len(tr)),
                          "share_rates_sum_above_one": float((Q.sum(1) > 1 + 1e-12).mean()),
                          "mean_rate": dict(zip(VM_CATS, Q.mean(0).round(4).tolist())),
                          "constant_category_cases": const, "max_abs_diff_recomputed": diff}
    check("no VoiceMOS training split has a constant category (no fallback needed)", not const)

    cat_rows = []
    for corpus in X.CORPORA:
        lab, y, e, fold, actor, names = A.ext_rows(w.a23, corpus)
        Qc, cats, chk = response_shares(w, corpus, lab, names)
        for name, v in chk.items():
            check(f"{corpus}: {name}", v)
        for f in sorted(set(fold)):
            tr_ = fold != f
            sets = [("outer-training", f, None, tr_)] + [
                ("inner-training", f, g_, tr_ & (fold != g_)) for g_ in sorted(set(fold[tr_]))]
            for kind, ff, gg, m in sets:
                tot = Qc[m].sum(0)
                cat_rows += [{"corpus": corpus, "set": kind, "outer_fold": int(ff),
                              "inner_fold": "" if gg is None else int(gg), "category": c,
                              "weight": float(t)} for c, t in zip(cats, tot)]
        zero = [r for r in cat_rows if r["corpus"] == corpus and r["weight"] == 0]
        labels[corpus] = {"clips": int(len(lab)), "categories": cats,
                          "response_share_total": dict(zip(cats, Qc.mean(0).round(4).tolist())),
                          "categories_without_weight_in_a_training_set": len(zero)}
        check(f"{corpus}: every response category has weight in every training set",
              not zero, f"{len(zero)} empty")
    write_csv(cat_rows, w.audit / "category_weights.csv")
    (w.audit / "labels_check.json").write_text(json.dumps(labels, indent=2), "utf-8")

    # 4. A25.0-b: how often A22's per-replicate eligibility drops a cell
    drop_rows, cell_rows = [], []
    for corpus in X.CORPORA:
        t0 = time.time()
        lab, y, e, fold, actor, names = A.ext_rows(w.a23, corpus)
        K = len(names)
        E0, EB = eligibility_drop(y, e, fold, actor, K, REPS)
        dropped = E0[None] & ~EB
        entered = ~E0[None] & EB
        check(f"{corpus}: no ineligible cell ever enters a replicate", not entered.any())
        n_elig = int(E0.sum())
        drop_rows.append({"corpus": corpus, "eligible_cells": n_elig,
                          "replicates": REPS,
                          "share_of_replicates_dropping_any_cell": float(dropped.any((1, 2)).mean()),
                          "mean_cells_dropped_per_replicate": float(dropped.sum((1, 2)).mean()),
                          "max_cells_dropped_in_a_replicate": int(dropped.sum((1, 2)).max()),
                          "share_of_eligible_cell_draws_dropped": float(dropped.sum() / (REPS * n_elig))})
        for fi, f in enumerate(sorted(set(fold))):
            for k, x in enumerate(names):
                cell_rows.append({"corpus": corpus, "fold": int(f), "emotion": x,
                                  "eligible": bool(E0[fi, k]),
                                  "share_dropped": float(dropped[:, fi, k].mean()) if E0[fi, k]
                                  else np.nan})
        print(f"  {corpus}: eligibility drop counted  [{time.time() - t0:.0f}s]", flush=True)
    write_csv(drop_rows, w.audit / "eligibility_drop.csv")
    write_csv(cell_rows, w.audit / "eligibility_drop_cells.csv")

    # 5. the human-readable record
    L = ["# A25.0 audit -- generated by `src/tds_a25.py audit`\n",
         "Read-only: code, records and labels; no prediction is read and nothing is scored.\n",
         "## Checks\n", *[f"- {r}" for r in report], "",
         "## Eligibility drop in A22's fold-stratified bootstrap (labels only)\n",
         md(drop_rows), "",
         "Per cell (share of the 4,000 replicates in which an originally eligible cell "
         "drops out):\n",
         md([r for r in cell_rows if r["eligible"]]), "",
         "## Label provenance\n", "```json", json.dumps(labels, indent=2), "```", "",
         "## Code facts\n", "```json", json.dumps({"functions": facts, "constants": consts},
                                                  indent=2), "```", ""]
    (w.audit / "AUDIT.md").write_text("\n".join(L), encoding="utf-8")
    print(("\nAUDIT PASSED" if ok else "\nAUDIT FAILED") + f" -> {w.audit / 'AUDIT.md'}")
    return ok


def ci(obs, boot):
    return A.ci(obs, boot)


def per_group_fixed(y, P, codes, n_groups, elig):
    """Spearman inside every group the original mask calls eligible; an undefined correlation stays nan."""
    from tds_phase1 import rank_corr
    R = np.full((n_groups, P.shape[1]), np.nan)
    for g, rows in enumerate(X.group_index(codes, n_groups)):
        if elig[g] and len(rows):
            R[g] = rank_corr(y[rows], P[rows])
    return R


def fold_boot_fixed(y, P, e, K, actor, fold, reps, rng, E0):
    """A22's resamples (consumed exactly as `fold_boot`), with eligibility held at E0."""
    F = len(np.unique(fold))
    R = np.empty((reps, F, K, P.shape[1]))
    for b, idx_per_fold in enumerate(A.fold_resamples(actor, fold, reps, rng)):
        for i, idx in enumerate(idx_per_fold):
            R[b, i] = per_group_fixed(y[idx], P[idx], e[idx], K, E0[i])
    return R, np.broadcast_to(E0, (reps,) + E0.shape)


def loao(y, P, e, fold, actor, K, a_col, b_col):
    """Each actor left out of its fold in turn: fold-wise mean of (a - b) over A22-eligible cells, no refit."""
    g = {"emotion": (e, K, X.FOLD_MIN_N)}
    _, E0 = X.by_fold(y, P, g, fold)["emotion"]
    out = []
    for act in sorted(np.unique(actor)):
        keep = actor != act
        R, E = X.by_fold(y[keep], P[keep], {"emotion": (e[keep], K, X.FOLD_MIN_N)},
                         fold[keep])["emotion"]
        vals = [float(X.fold_paired(R, E, a, b)) for a, b in zip(a_col, b_col)]
        und = int(sum(np.isnan(R[E][:, a]).sum() + np.isnan(R[E][:, b]).sum()
                      for a, b in zip(a_col, b_col)))
        out.append({"actor": act, "fold": int(fold[~keep][0]), "values": vals,
                    "dropped_cells": int((E0 & ~E).sum()), "undefined": und})
    return out


def cue_panel(corpus, y, e, group, C, names):
    """Per emotion and cue: Spearman of cue and outcome residuals after removing each (group, emotion) mean.

    Groups under two clips are left out; NA with fewer than three groups or a constant residual.
    """
    from tds_phase1 import rank_corr
    rows = []
    for k, x in enumerate(names):
        r = np.flatnonzero(e == k)
        gs, inv, cnt = np.unique(group[r], return_inverse=True, return_counts=True)
        keep = cnt[inv] >= CUE_MIN_CLIPS
        rr, gi = r[keep], inv[keep]
        n_groups = int((cnt >= CUE_MIN_CLIPS).sum())
        for j, (label, col) in enumerate(CUES):
            if len(rr):
                xr = C[rr, j] - A.group_mean(C[rr, j], gi)
                yr = y[rr] - A.group_mean(y[rr], gi)
            ok = len(rr) and n_groups >= CUE_MIN_GROUPS and np.ptp(xr) > 0 and np.ptp(yr) > 0
            rho = float(rank_corr(yr, xr[:, None])[0]) if ok else np.nan
            rows.append({"corpus": corpus, "emotion": x, "cue": label, "feature": col,
                         "rho": rho, "clips": int(len(rr)), "groups": n_groups,
                         "clips_left_out": int((~keep).sum()),
                         "groups_left_out": int((cnt < CUE_MIN_CLIPS).sum())})
    return rows


def score_voicemos(w, reps):
    import tds_phase1 as p1
    d = A.vm_rows(w.a23)
    y, e, cid, sid, ev = d["y"], d["e"], d["cid"], d["sid"], d["ev"]
    reg = A.vm_registered(ev)
    if not w.dry:                                            # A21's R_target comes back
        sc = pd.read_csv(P2DIR / "scores.csv")
        obs = p1.metrics(y, np.column_stack([reg[(enc, m)] for enc in X.ENCODERS
                                             for m in LINEAR]), cid, e)[0]["R_target"]
        refs = [sc[(sc.subset == "all systems") & (sc.metric == "R_target") & (sc.encoder == enc)
                   & (sc.model == m)].value.iloc[0] for enc in X.ENCODERS for m in LINEAR]
        worst = float(np.abs(obs - np.array(refs)).max())
        if worst > 1e-12:
            raise SystemExit(f"VoiceMOS: A21's R_target does not come back ({worst:.1e})")
        print(f"  voicemos: A21's R_target recomputed, max |diff| {worst:.1e}", flush=True)
    cols, ix = [], {}

    def add(key, v):
        ix[key] = len(cols)
        cols.append(np.asarray(v, np.float64))

    for enc in X.ENCODERS:
        for m in LINEAR:
            add((enc, m), reg[(enc, m)])
    for enc in X.ENCODERS:
        for tag, path, col in [("REC-I", w.a23.preds / f"rec_{VM}_{enc}.csv", "REC"),
                               ("REC-L", w.preds / f"recl_{VM}_{enc}.csv", "REC_L")]:
            t = pd.read_csv(path)
            if not (t["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
                raise SystemExit(f"VoiceMOS {enc} {tag}: rows do not match")
            add((enc, tag), t[col])
    eg = pd.read_csv(w.preds / f"egemaps_{VM}_linear.csv")
    if not (eg["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
        raise SystemExit("VoiceMOS eGeMAPS: rows do not match")
    for m in LINEAR:
        add(("egemaps", m), eg[m])
    P = np.column_stack(cols)

    rows, und = [], 0
    subsets = {"all systems": np.ones(len(y), bool),
               "no sys010": (ev["system"] != "sys010").to_numpy()}
    for sname, msk in subsets.items():
        obs, u, _ = p1.metrics(y[msk], P[msk], cid[msk], e[msk])
        bt, u2 = p1.boot(y[msk], P[msk], cid[msk], sid[msk], e[msk], reps,
                         np.random.RandomState(SEED))
        und += u + u2
        for metric in ["R_target", "macro-cell SRCC"]:
            O, B = obs[metric], bt[metric]
            view = f"{metric}, {sname}"
            for key, j in ix.items():
                rows.append({"part": "absolute", "corpus": VM, "view": view, "who": key[0],
                             "model": key[1], **ci(O[j], B[:, j])})
            for a, b in [("T", "REC-L"), ("INT", "REC-L"), ("REC-L", "U+E"), ("REC-L", "REC-I")]:
                do = [O[ix[(enc, a)]] - O[ix[(enc, b)]] for enc in X.ENCODERS]
                db = [B[:, ix[(enc, a)]] - B[:, ix[(enc, b)]] for enc in X.ENCODERS]
                for enc, o, bb in zip(X.ENCODERS, do, db):
                    rows.append({"part": "A25.1", "corpus": VM, "view": view, "who": enc,
                                 "contrast": f"{a} - {b}", **ci(o, bb)})
                rows.append({"part": "A25.1", "corpus": VM, "view": view,
                             "who": "encoder mean", "contrast": f"{a} - {b}",
                             **ci(np.mean(do), np.mean(db, 0))})
            for a, b in [("INT", "U+E"), ("T", "U+E"), ("INT", "T"), ("U+E", "U")]:
                ja, jb = ix[("egemaps", a)], ix[("egemaps", b)]
                rows.append({"part": "A25.2", "corpus": VM, "view": view, "who": "egemaps",
                             "contrast": f"{a} - {b}", **ci(O[ja] - O[jb], B[:, ja] - B[:, jb])})
            for m in LINEAR:
                je = ix[("egemaps", m)]
                do = np.mean([O[je] - O[ix[(enc, m)]] for enc in X.ENCODERS])
                db = np.mean([B[:, je] - B[:, ix[(enc, m)]] for enc in X.ENCODERS], 0)
                rows.append({"part": "A25.2", "corpus": VM, "view": view,
                             "who": "egemaps vs SSL encoder mean",
                             "contrast": f"{m} (eGeMAPS) - {m} (SSL)", **ci(do, db)})

    # A24's statistic with REC-L in place of REC
    prow = []
    keys = [(enc, m) for m in ["T", "INT"] for enc in X.ENCODERS]
    for sname, msk in subsets.items():
        ym, em = y[msk], e[msk]
        colm = {k: P[msk, ix[k]] for k in keys}
        recm = {enc: P[msk, ix[(enc, "REC-L")]] for enc in X.ENCODERS}

        def stat(idx):
            out, u_ = {}, 0
            for (enc, model), a in colm.items():
                out[(enc, model)], ui = A.partial_mean(ym[idx], a[idx], recm[enc][idx], em[idx],
                                                       5, 30)
                u_ += ui
            return out, u_

        obs, u0 = stat(np.arange(len(ym)))
        bootp = {k: np.empty((reps, 2)) for k in keys}
        for b, (idx, _) in enumerate(A.vm_resamples(sid[msk], cid[msk], reps,
                                                    np.random.RandomState(SEED))):
            o, u_ = stat(idx)
            und += u_
            for k in keys:
                bootp[k][b] = o[k]
        und += u0
        prow += partial_rows(VM, f"R_target, {sname}", obs, bootp)
    return rows, prow, und


def partial_rows(corpus, view, obs, boot):
    rows = []
    for model in ["T", "INT"]:
        for s, name in enumerate(["rho(y, M | REC-L)", "rho(y, REC-L | M)"]):
            stat = name.replace("M", model)
            for enc in X.ENCODERS:
                rows.append({"part": "A25.1 partial", "corpus": corpus, "view": view,
                             "model": model, "who": enc, "statistic": stat,
                             **ci(obs[(enc, model)][s], boot[(enc, model)][:, s])})
            rows.append({"part": "A25.1 partial", "corpus": corpus, "view": view, "model": model,
                         "who": "encoder mean", "statistic": stat,
                         **ci(np.mean([obs[(enc, model)][s] for enc in X.ENCODERS]),
                              np.mean([boot[(enc, model)][:, s] for enc in X.ENCODERS], 0))})
    return rows


def score_external(w, corpus, reps):
    lab, y, e, fold, actor, names = A.ext_rows(w.a23, corpus)
    K = len(names)
    reg = A.ext_registered(w.a23, corpus, lab)
    cols, ix = [], {}

    def add(key, v):
        ix[key] = len(cols)
        cols.append(np.asarray(v, np.float64))

    for enc in X.ENCODERS:
        for m in LINEAR:
            add((enc, m), reg[enc][m])
    for enc in X.ENCODERS:
        for tag, path, col in [("REC-I", w.a23.preds / f"rec_{corpus}_{enc}.csv", "REC"),
                               ("REC-L", w.preds / f"recl_{corpus}_{enc}.csv", "REC_L")]:
            t = pd.read_csv(path)
            if not (t["clip"].to_numpy() == lab["clip"].to_numpy()).all():
                raise SystemExit(f"{corpus} {enc} {tag}: rows do not match the labels")
            add((enc, tag), t[col])
    eg = pd.read_csv(w.preds / f"egemaps_{corpus}_linear.csv")
    if not (eg["clip"].to_numpy() == lab["clip"].to_numpy()).all():
        raise SystemExit(f"{corpus} eGeMAPS: rows do not match the labels")
    for m in LINEAR:
        add(("egemaps", m), eg[m])
    P = np.column_stack(cols)

    gfold = {"emotion": (e, K, X.FOLD_MIN_N)}
    gpool = {"emotion": (e, K, X.EMO_MIN_N)}
    R0, E0 = X.by_fold(y, P, gfold, fold)["emotion"]
    RB, EB = X.fold_boot(y, P, gfold, actor, fold, reps, np.random.RandomState(SEED))["emotion"]
    Rp, Ep = X.per_group(y, P, e, K, X.EMO_MIN_N)
    RpB, EpB = X.actor_boot(y, P, gpool, actor, reps, np.random.RandomState(SEED))["emotion"]
    und = (A.undefined(R0, E0, list(range(P.shape[1])))
           + A.undefined(RB.reshape(-1, K, P.shape[1]), EB.reshape(-1, K),
                         list(range(P.shape[1])))
           + A.undefined(Rp[None], Ep[None], list(range(P.shape[1])))
           + A.undefined(RpB, EpB, list(range(P.shape[1]))))

    # the registered R_target comes back first (A23 P1.2)
    sc = pd.read_csv(w.a23.ext_results / "scores.csv")
    worst = 0.0
    for enc in X.ENCODERS:
        for m in LINEAR:
            got = {"R_target": float(X.fold_mean(R0, E0, [ix[(enc, m)]])[0]),
                   "R_target pooled out-of-fold": float(X.mean_over(Rp, Ep, [ix[(enc, m)]])[0])}
            for view, v in got.items():
                ref = sc[(sc.corpus == corpus) & (sc.view == view) & (sc.encoder == enc)
                         & (sc.model == m)].value.iloc[0]
                worst = max(worst, abs(v - ref))
    if worst > 1e-12:
        raise SystemExit(f"{corpus}: the registered R_target does not come back ({worst:.1e})")
    print(f"  {corpus}: registered fold-wise and pooled R_target recomputed, max |diff| "
          f"{worst:.1e}", flush=True)

    rows = []
    for view, kind, O, Eo, B, Eb in [("fold-wise", "fold", R0, E0, RB, EB),
                                     ("pooled", "pool", Rp, Ep, RpB, EpB)]:
        base = {"corpus": corpus, "view": view}
        for r in A.absolute_rows(base, kind, O, Eo, B, Eb, ix, LINEAR + ["REC-I", "REC-L"]):
            rows.append({"part": "absolute", **r})
        for r in A.contrast_rows(base, kind, O, Eo, B, Eb, ix,
                                 [("T", "REC-L"), ("INT", "REC-L"), ("REC-L", "U+E"),
                                  ("REC-L", "REC-I")]):
            rows.append({"part": "A25.1", **r})
        mean_fn = X.fold_mean if kind == "fold" else (lambda R, E, c, g=None: X.mean_over(R, E, c, g))
        pair_fn = X.fold_paired if kind == "fold" else X.paired
        for m in LINEAR:
            j = ix[("egemaps", m)]
            rows.append({"part": "absolute", **base, "who": "egemaps", "model": m,
                         **ci(float(np.asarray(mean_fn(O, Eo, [j])).ravel()[0]),
                              np.asarray(mean_fn(B, Eb, [j]))[:, 0])})
        for a, b in [("INT", "U+E"), ("T", "U+E"), ("INT", "T"), ("U+E", "U")]:
            ja, jb = ix[("egemaps", a)], ix[("egemaps", b)]
            rows.append({"part": "A25.2", **base, "who": "egemaps", "contrast": f"{a} - {b}",
                         **ci(float(pair_fn(O, Eo, ja, jb)), pair_fn(B, Eb, ja, jb))})
        for m in LINEAR:
            je = ix[("egemaps", m)]
            do = np.mean([float(pair_fn(O, Eo, je, ix[(enc, m)])) for enc in X.ENCODERS])
            db = np.mean([pair_fn(B, Eb, je, ix[(enc, m)]) for enc in X.ENCODERS], 0)
            rows.append({"part": "A25.2", **base, "who": "egemaps vs SSL encoder mean",
                         "contrast": f"{m} (eGeMAPS) - {m} (SSL)", **ci(do, db)})

    # A24's statistic with REC-L in place of REC, fold-wise
    keys = [(enc, m) for m in ["T", "INT"] for enc in X.ENCODERS]

    def stat(idx_per_fold):
        out, u_ = {}, 0
        for (enc, model) in keys:
            per = []
            for idx in idx_per_fold:
                v, ui = A.partial_mean(y[idx], P[idx, ix[(enc, model)]],
                                       P[idx, ix[(enc, "REC-L")]], e[idx], K, X.FOLD_MIN_N)
                per.append(v)
                u_ += ui
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[(enc, model)] = np.nanmean(np.array(per), axis=0)
        return out, u_

    obs, u0 = stat([np.flatnonzero(fold == f) for f in np.unique(fold)])
    bootp = {k: np.empty((reps, 2)) for k in keys}
    for b, idx_per_fold in enumerate(A.fold_resamples(actor, fold, reps,
                                                      np.random.RandomState(SEED))):
        o, u_ = stat(idx_per_fold)
        u0 += u_
        for k in keys:
            bootp[k][b] = o[k]
    prow = partial_rows(corpus, "fold-wise", obs, bootp)
    und += u0

    # A25.3: A22's fold-wise intervals with the original eligibility held fixed
    fe = []
    sub = [ix[(enc, m)] for enc in X.ENCODERS for m in ["U+E", "T", "INT"]]
    Ps = P[:, sub]
    sx = {(enc, m): i for i, (enc, m) in enumerate((enc, m) for enc in X.ENCODERS
                                                   for m in ["U+E", "T", "INT"])}
    RBf, EBf = fold_boot_fixed(y, Ps, e, K, actor, fold, reps, np.random.RandomState(SEED), E0)
    RBr, EBr = RB[..., sub], EB
    R0s = R0[..., sub]
    for label, Rb, Eb in [("registered (eligibility per replicate)", RBr, EBr),
                          ("fixed eligibility (post-hoc sensitivity)", RBf, EBf)]:
        for a, b in [("INT", "U+E"), ("T", "U+E")]:
            do, db = [], []
            for enc in X.ENCODERS:
                o = float(X.fold_paired(R0s, E0, sx[(enc, a)], sx[(enc, b)]))
                dd = X.fold_paired(Rb, Eb, sx[(enc, a)], sx[(enc, b)])
                do.append(o)
                db.append(dd)
                fe.append({"part": "A25.3 fixed eligibility", "corpus": corpus, "view": label,
                           "who": enc, "contrast": f"{a} - {b}", **ci(o, dd)})
            fe.append({"part": "A25.3 fixed eligibility", "corpus": corpus, "view": label,
                       "who": "encoder mean", "contrast": f"{a} - {b}",
                       **ci(np.mean(do), np.mean(db, 0))})
    fe_und = int(sum(np.isnan(RBf[EBf][:, j]).sum() for j in range(Ps.shape[1])))
    # the registered intervals come back exactly (A22's at B = 4000; A22's dry run at B = 200)
    if not w.dry or reps == DRY_WORLD_REPS:
        con = pd.read_csv(w.a23.ext_results / "contrasts.csv")
        for r in fe:
            if not r["view"].startswith("registered"):
                continue
            ref = con[(con.corpus == corpus) & (con.view == "R_target") & (con.who == r["who"])
                      & (con.contrast == r["contrast"].replace("(U+E)", "U+E"))]
            if len(ref) != 1 or abs(ref.lo95.iloc[0] - r["lo95"]) > 1e-12 or \
                    abs(ref.hi95.iloc[0] - r["hi95"]) > 1e-12:
                raise SystemExit(f"{corpus}: A22's registered interval does not come back for "
                                 f"{r['who']} {r['contrast']}")
        print(f"  {corpus}: A22's registered INT - (U+E) and T - (U+E) intervals reproduced "
              f"exactly (B = {reps})", flush=True)

    # A25.3: leave one actor out, registered INT and U+E, no refit
    lo = loao(y, P, e, fold, actor, K, [ix[(enc, "INT")] for enc in X.ENCODERS],
              [ix[(enc, "U+E")] for enc in X.ENCODERS])
    full = float(np.mean([X.fold_paired(R0, E0, ix[(enc, "INT")], ix[(enc, "U+E")])
                          for enc in X.ENCODERS]))
    lrows = [{"corpus": corpus, "actor": r["actor"], "fold": r["fold"],
              **{f"{enc}: INT - U+E": v for enc, v in zip(X.ENCODERS, r["values"])},
              "encoder mean: INT - U+E": float(np.mean(r["values"])),
              "dropped_cells": r["dropped_cells"], "undefined": r["undefined"]} for r in lo]
    em = np.array([r["encoder mean: INT - U+E"] for r in lrows])
    lsum = {"corpus": corpus, "actors": len(lrows), "full_data": full, "min": float(em.min()),
            "median": float(np.median(em)), "max": float(em.max()),
            "sign_reversals": int((np.sign(em) != np.sign(full)).sum()),
            "undefined": int(sum(r["undefined"] for r in lrows)),
            "dropped_cells_total": int(sum(r["dropped_cells"] for r in lrows)),
            "deletions_dropping_a_cell": int(sum(r["dropped_cells"] > 0 for r in lrows))}
    return rows, prow, fe, fe_und, lrows, lsum, und


def score_guard(w, reps, marker):
    if w.dry:
        return
    if reps != REPS:
        raise SystemExit(f"A25 scores once, at B = {REPS}; not at {reps}")
    if marker.exists():
        raise SystemExit(f"{marker.name} exists: A25 has been scored once already")
    h = (w.root / "HASHES_A25.md").read_text("utf-8").strip()
    if h.replace("\r\n", "\n") not in LOG.read_text("utf-8").replace("\r\n", "\n"):
        raise SystemExit("HASHES_A25.md does not stand in the amendment log")
    pairs = re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", h)
    changed = [p for p, d in pairs if sha(ROOT / p) != d]
    if changed:
        raise SystemExit(f"changed since they were hashed: {changed}")
    print(f"score guard: {len(pairs)} hashed files unchanged; the hashes stand in the log",
          flush=True)


def pick(rows, **want):
    return A.pick(rows, **want)


def verdicts(rows, prows, lsum):
    def band(r):
        return "T ahead" if r["lo95"] > 0 else ("REC-L ahead" if r["hi95"] < 0 else "tie")

    def sign(r):
        return "supported" if r["lo95"] > 0 else ("reversed" if r["hi95"] < 0 else "null")

    views = {VM: "R_target, all systems", "ravdess": "fold-wise", "cremad": "fold-wise"}
    v = {"T vs REC-L": {}, "T ranks beyond REC-L": {}, "eGeMAPS INT - (U+E)": {}, "LOAO": {}}
    for corpus, view in views.items():
        v["T vs REC-L"][corpus] = band(pick(rows, part="A25.1", corpus=corpus, view=view,
                                            who="encoder mean", contrast="T - REC-L"))
        v["T ranks beyond REC-L"][corpus] = bool(pick(
            prows, corpus=corpus, view=view, model="T", who="encoder mean",
            statistic="rho(y, T | REC-L)")["lo95"] > 0)
        v["eGeMAPS INT - (U+E)"][corpus] = sign(pick(rows, part="A25.2", corpus=corpus,
                                                     view=view, who="egemaps",
                                                     contrast="INT - U+E"))
    for s in lsum:
        v["LOAO"][s["corpus"]] = {"min": s["min"], "sign_reversals": s["sign_reversals"]}
    return v


def run_score(w, reps):
    import tds_phase1 as p1
    marker = w.results / "A25_RESULTS.md"
    score_guard(w, reps, marker)
    w.results.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, prows, und = score_voicemos(w, reps)
    fe_rows, lrows, lsum, fe_und = [], [], [], 0
    for corpus in X.CORPORA:
        r, p, fe, fu, lr, ls, u = score_external(w, corpus, reps)
        rows += r
        prows += p
        fe_rows += fe
        fe_und += fu
        lrows += lr
        lsum.append(ls)
        und += u
        print(f"  {corpus} scored  [{time.time() - t0:.0f}s]", flush=True)

    # the cue panel: VoiceMOS training rows (choice 1), the acted corpora's included clips
    idx = [names for _, names in CUES]
    allnames = json.loads((w.feats / "egemaps_meta.json").read_text("utf-8"))["names"]
    cj = [allnames.index(c) for c in idx]
    tr, _, ytr, etr, _, _ = vm_train()
    if w.dry:
        ytr = 1 + 4 * np.random.RandomState(12345).rand(len(tr))
    cue = cue_panel(VM, ytr, etr, tr["system"].to_numpy(),
                    egemaps(w, "voicemos_train", tr["wav_id"])[:, cj], VM_CATS)
    for corpus in X.CORPORA:
        lab, y, e, _, actor, names = A.ext_rows(w.a23, corpus)
        cue += cue_panel(corpus, y, e, actor, egemaps(w, corpus, lab["clip"])[:, cj], names)

    pre = "a25_"
    write_csv(rows, w.results / f"{pre}scores.csv")
    write_csv(prows, w.results / f"{pre}partials.csv")
    write_csv(fe_rows, w.results / f"{pre}fixed_eligibility.csv")
    write_csv(lrows, w.results / f"{pre}loao.csv")
    write_csv(lsum, w.results / f"{pre}loao_summary.csv")
    write_csv(cue, w.results / f"{pre}cue_panel.csv")
    v = verdicts(rows, prows, lsum)
    verdict = {"valid_run": reps == REPS, "reps": reps, "undefined": int(und),
               "undefined_fixed_eligibility_cells": int(fe_und), **v}
    (w.results / "verdict_a25.json").write_text(json.dumps(verdict, indent=2), "utf-8")
    L = ["# A25 -- follow-up analyses for the SPL letter\n",
         "Generated by `src/tds_a25.py score`. Post-hoc, specified before any of its scores "
         "existed; nothing here moves an A20-A24 endpoint or the A22 branch.\n",
         ("**DRY RUN ON SYNTHETIC LABELS -- these numbers mean nothing.**\n" if w.dry else ""),
         f"B = {reps}; undefined correlations and partials: {und}; undefined cells under fixed "
         f"eligibility: {fe_und}.\n", "## Reading rules\n", "```json",
         json.dumps(v, indent=2), "```\n",
         "Full tables: `a25_scores.csv`, `a25_partials.csv`, `a25_fixed_eligibility.csv`, "
         "`a25_loao.csv`, `a25_loao_summary.csv`, `a25_cue_panel.csv`.\n"]
    marker.write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(verdict, indent=2))
    print(f"wrote {marker}  [{time.time() - t0:.0f}s]")


def hashed_inputs(w):
    new = sorted(p for d in (w.preds, w.sel) for p in d.glob("*") if p.is_file())
    new += sorted(p for p in w.feats.glob("*") if p.is_file())
    new += sorted(w.root.glob("*.log"))
    if not w.dry:
        new += sorted(p for p in w.audit.glob("*") if p.is_file())
    reg = [P2DIR / "preds" / f"{enc}_preds.csv" for enc in X.ENCODERS]
    reg += [P2DIR / "linear_selected.csv", P2DIR / "pipeline.json", P2DIR / "scores.csv",
            PROBE_ROWS / "eval_rows.csv", PROBE_ROWS / "train_rows.csv"]
    reg += sorted(w.ext.labels.glob("labels_*.csv")) + sorted(w.ext.preds.glob("*_linear.csv"))
    reg += sorted(w.ext.sel.glob("*_linear_chosen.csv"))
    reg += [w.a23.ext_results / "scores.csv", w.a23.ext_results / "contrasts.csv"]
    reg += sorted(w.a23.preds.glob("rec_*.csv"))
    reg += [TDS / "phase3" / "folds_ravdess.csv", TDS / "phase3" / "folds_cremad.csv"]
    reg += sorted((TDS / "phase4" / "feats").glob("*_meta.json"))
    reg += sorted((TDS / "frozen_feats").glob("*_meta.json"))
    if not w.dry:
        reg += [X.RAV_S5, X.CRE / "finishedResponses.csv", X.CRE / "finishedEmoResponses.csv",
                X.CRE / "SentenceFilenames.csv", ROOT / "vmc2026-track2" / "sets" / "train.csv",
                WORKDIR / "utt_table.csv"]
    code = [ROOT / "src" / f for f in ["tds_a25.py", "tds_a23.py", "tds_external.py",
                                      "tds_phase1.py", "tds_phase2.py", "spl_probe.py",
                                      "spl_nlprobe.py", "spl_audit.py", "train.py",
                                      "prepare_data.py"]]
    return new, reg, code


def run_hash(w):
    new, reg, code = hashed_inputs(w)
    if not any(p.name.startswith(("recl_", "egemaps_")) for p in new):
        raise SystemExit("no A25 predictions to hash")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    lines = [f"## A25 hashes, written {stamp} before `score`", "", "| file | sha256 |",
             "|---|---|"]
    for group in (new, reg, code):
        lines += [f"| `{p.relative_to(ROOT).as_posix()}` | `{sha(p)}` |" for p in group]
    text = "\n".join(lines) + "\n"
    w.root.mkdir(parents=True, exist_ok=True)
    out = w.root / "HASHES_A25.md"
    out.write_bytes(text.encode("utf-8"))
    if not w.dry:
        if "## A25 hashes," in LOG.read_text("utf-8"):
            raise SystemExit("A25's hashes stand in the log already")
        A.append_log(text)
    print(f"{len(new)} new, {len(reg)} registered and {len(code)} code files hashed -> {out}"
          + ("" if w.dry else "; appended to the amendment log"))


def run_freeze():
    """The approved draft, verbatim, into the log (CRLF) and outputs/final/A25_protocol.md."""
    if PROTOCOL.exists():
        raise SystemExit(f"{PROTOCOL} exists already")
    text = DRAFT.read_text("utf-8").replace("\r\n", "\n")
    if "DRAFT" in text.split("\n## ")[0]:
        raise SystemExit("the draft still carries its DRAFT header; write the approval first")
    if re.search(r"(?m)^# A25 ", LOG.read_text("utf-8")):
        raise SystemExit("the log already holds an A25 entry")
    frozen_text = "\n" + text.strip("\n") + "\n"
    PROTOCOL.write_bytes(frozen_text.encode("utf-8"))
    A.append_log(frozen_text)
    if frozen_text.strip() not in LOG.read_text("utf-8").replace("\r\n", "\n"):
        raise SystemExit("the protocol does not stand in the log verbatim")
    print(f"A25 frozen: {PROTOCOL.relative_to(ROOT)} sha256 {sha(PROTOCOL)}")


def run_selftest():
    import tds_phase1 as p1
    import tds_phase2 as p2
    from scipy.stats import spearmanr
    from sklearn.metrics import log_loss
    from sklearn.model_selection import GroupKFold
    rng = np.random.RandomState(25)
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f" -- {extra}" if extra else ""))

    # 1. the grid family reproduces the registered grids
    check("grids(5) is tds_phase2's grids",
          grids(5) == (p2.ALPHAS2, p2.LAMBDA_W2, p2.LAMBDA_D2))
    check("grids(8) and grids(6) are tds_external's grids",
          all(grids(k) == (p2.ALPHAS2, X.lambda_w_grid(k), p2.LAMBDA_D2) for k in (8, 6)))
    a, lw, ld = grids(5, ["alpha-low", "lw-high"])
    check("a widened grid keeps T and U+E inside INT",
          all(5 * x in lw and x in ld for x in a) and 0.01 in a and 5e8 in lw)

    # 2. candidates() is the registered generator, point for point
    n = 400
    e5 = np.repeat(np.arange(5), n // 5)
    X5, y5 = rng.randn(n, 6), rng.rand(n)
    fit = p1.Fitted(X5, y5, e5)
    Xb = rng.randn(60, 6)
    eb = np.repeat(np.arange(5), 12)
    mine = list(candidates(fit, Xb, eb, 5, grids(5)))
    ref = list(p2.candidates(fit, Xb, eb))
    check("candidates() equals tds_phase2.candidates", len(mine) == len(ref) and all(
        m[:2] == r[:2] and (m[2] == r[2] or (np.isnan(m[2]) and np.isnan(r[2])))
        and np.array_equal(m[3], r[3]) for m, r in zip(mine, ref)))
    with X.emotion_set(list("abcdefgh")) as k:
        e8 = np.repeat(np.arange(8), 40)
        fit8 = p1.Fitted(rng.randn(320, 6), rng.rand(320), e8)
        Xb8, eb8 = rng.randn(80, 6), np.repeat(np.arange(8), 10)
        mine = list(candidates(fit8, Xb8, eb8, k, grids(k)))
        ref = list(X.candidates(fit8, Xb8, eb8, k))
    check("candidates() equals tds_external.candidates at K = 8", len(mine) == len(ref) and all(
        m[:2] == r[:2] and np.array_equal(m[3], r[3]) for m, r in zip(mine, ref)))

    # 3. the generic acted-corpus procedure is tds_a23.fit_linear (A22's) with the PCA kept
    old = p2.N_PC
    p2.N_PC = 6
    try:
        fold = np.repeat(np.arange(6), 120)
        actor = np.array([f"f{f}a{i % 4}" for i, f in enumerate(fold)])
        e3 = np.tile(np.repeat(np.arange(3), 40), 6)
        F3 = rng.randn(len(fold), 12)
        y3 = np.round(np.clip(0.5 + 0.2 * F3[:, 0] * (e3 - 1) + 0.2 * rng.randn(len(fold)), 0, 1), 1)
        names3 = ["a", "b", "c"]
        ref_pred, ref_chosen = A.fit_linear(F3, True, y3, e3, fold, names3)
        mk = lambda F_: p2.Pipeline(F_, True)
        with X.emotion_set(names3) as k:
            _, chosen = ext_linear(F3, y3, e3, fold, mk, grids(k), k)
            pred = ext_linear_predict(F3, y3, e3, fold, chosen, mk)
        same_pen = all(
            any(r["outer_fold"] == f and r["model"] == m and r["lambda_w"] == c.lambda_w
                and (r["lambda_delta"] == c.lambda_delta
                     or (np.isnan(r["lambda_delta"]) and np.isnan(c.lambda_delta)))
                for r in ref_chosen) for f, per in chosen.items() for m, c in per.items())
        check("ext_linear + ext_linear_predict reproduce tds_a23.fit_linear exactly",
              same_pen and all(np.array_equal(pred[m], ref_pred[m]) for m in LINEAR))
    finally:
        p2.N_PC = old

    # 4. the generic VoiceMOS procedure is tds_phase2's linear loop
    sys_ = rng.randint(0, 10, 900)
    e9 = rng.randint(0, 5, 900)
    F9 = rng.randn(900, 8)
    y9 = 2 + F9[:, 0] * (e9 - 2) * 0.3 + rng.randn(900)
    folds9 = list(GroupKFold(n_splits=5).split(y9, y9, sys_))
    cv, chosen = vm_linear(F9, y9, e9, folds9, Standardise, grids(5))
    rows = []
    for fo, (a_, b_) in enumerate(folds9):
        pipe = Standardise(F9[a_])
        f_ = p1.Fitted(pipe(F9[a_]), y9[a_], e9[a_])
        for cand, (m, l1, l2, pp) in enumerate(p2.candidates(f_, pipe(F9[b_]), e9[b_])):
            rows.append({"fold": fo, "cand": cand, "model": m, "lambda_w": l1,
                         "lambda_delta": l2, "r_target": p1.r_target_1(y9[b_], pp, e9[b_])})
    ref = pd.DataFrame(rows)
    check("vm_linear chooses as tds_phase2's loop does", all(
        p1.choose(ref, m, "r_target").lambda_w == chosen["all"][m].lambda_w
        and np.allclose(p1.choose(ref, m, "r_target").score, chosen["all"][m].score, rtol=0,
                        atol=0) for m in LINEAR))

    # 5. the edge rule
    g = grids(5)
    rows = [{"model": "U", "edges": "alpha-low"}, {"model": "U+E", "edges": "lw-high"},
            {"model": "T", "edges": ""}, {"model": "INT", "edges": "ld-low"}]
    check("one fit on an edge widens that side (VoiceMOS has one fit per read-out)",
          widen_sides(rows) == ["alpha-low", "ld-low", "lw-high"])
    rows = [{"model": "T", "edges": "alpha-high" if i < 3 else ""} for i in range(6)] + \
           [{"model": m, "edges": ""} for m in ["U", "U+E", "INT"] for _ in range(6)]
    check("three of six fits on an edge do not widen; four do",
          widen_sides(rows) == [] and widen_sides(
              [dict(r, edges="alpha-high") if r["model"] == "T" and i == 3 else r
               for i, r in enumerate(rows)]) == ["alpha-high"])
    check("lambda_delta = inf and the largest finite lambda_delta are not edges",
          edge_sides("INT", 10.0, np.inf, g) == [] and edge_sides("INT", 10.0, 1e8, g) == []
          and edge_sides("INT", 5.0, 1.0, g) == ["ld-low"] and edge_sides("T", 5e6, 1e6, g)
          == ["alpha-high"])

    # 6. soft targets: the weighted-row fits are the per-rating fits of the same objective
    from sklearn.linear_model import LogisticRegression
    Xs = rng.randn(200, 4)
    logits = Xs @ rng.randn(4, 4)
    pr = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    counts = np.array([rng.multinomial(10, p) for p in pr])
    Qs = counts / 10
    mod = soft_multinomial(1.0, Xs, Qs, tol=1e-12)
    Pa = multinomial_proba(mod, Xs, 4)
    Xr = np.repeat(Xs, 10, axis=0)
    yr = np.concatenate([np.repeat(np.arange(4), c) for c in counts])
    mb = LogisticRegression(C=1.0, tol=1e-12, max_iter=100000).fit(Xr, yr,
                                                                    sample_weight=np.full(len(yr), 0.1))
    gap = float(np.abs(Pa - mb.predict_proba(Xs)).max())
    check("soft multinomial (weighted rows) equals the per-rating fit", gap < 1e-6, f"{gap:.1e}")
    qb = rng.binomial(8, 1 / (1 + np.exp(-Xs[:, 0]))) / 8
    pa = binary_proba(soft_binary(1.0, Xs, qb, tol=1e-12), Xs)
    yb = np.concatenate([np.r_[np.ones(int(round(8 * q))), np.zeros(8 - int(round(8 * q)))]
                         for q in qb])
    mb = LogisticRegression(C=1.0, tol=1e-12, max_iter=100000).fit(
        np.repeat(Xs, 8, axis=0), yb, sample_weight=np.full(len(yb), 1 / 8))
    gap = float(np.abs(pa - mb.predict_proba(Xs)[:, 1]).max())
    check("soft binary (weighted rows) equals the per-rating fit", gap < 1e-6, f"{gap:.1e}")
    onehot = np.eye(4)[counts.argmax(1)]
    Pm = mb_p = LogisticRegression(C=1.0).fit(Xs, counts.argmax(1)).predict_proba(Xs)
    check("soft cross-entropy equals sklearn's log_loss on one-hot targets",
          abs(soft_ce(onehot, Pm) - log_loss(counts.argmax(1), mb_p, labels=range(4))) < 1e-12)
    kind, val = soft_binary(1.0, Xs, np.zeros(200))
    check("a constant category falls back to its constant probability",
          kind == "constant" and val == 0.0 and np.isfinite(soft_bce(qb, binary_proba((kind, val), Xs))))
    Qz = Qs.copy()
    Qz[:, 2] = 0
    Qz[Qz.sum(1) == 0, 0] = 1.0                        # a clip that only had category 2
    Qz /= Qz.sum(1, keepdims=True)
    Pz = multinomial_proba(soft_multinomial(1.0, Xs, Qz), Xs, 4)
    check("a category without weight scores probability 0", (Pz[:, 2] == 0).all()
          and np.allclose(Pz.sum(1), 1) and np.isfinite(soft_ce(Qs, Pz)))

    # 7. the registered resamplers, re-checked (six folds of four actors; every resampled cell holds 24 clips)
    fold6 = np.repeat(np.arange(6), 72)
    pos6 = np.tile(np.arange(72), 6)
    actor6 = np.array([f"f{f}a{i % 4}" for f, i in zip(fold6, pos6)])
    e6 = (pos6 // 4) % 3
    y6 = np.round(rng.rand(len(fold6)), 1)
    P6 = rng.randn(len(fold6), 2) + y6[:, None]
    refR, refE = X.fold_boot(y6, P6, {"emotion": (e6, 3, 10)}, actor6, fold6, 8,
                             np.random.RandomState(0))["emotion"]
    mine = np.array([[X.per_group(y6[i], P6[i], e6[i], 3, 10)[0] for i in idxs]
                     for idxs in A.fold_resamples(actor6, fold6, 8, np.random.RandomState(0))])
    check("tds_a23.fold_resamples reproduces A22's fold_boot", np.allclose(mine, refR,
                                                                           equal_nan=True))
    sid = rng.randint(0, 9, 2000)
    emo = rng.randint(0, 5, 2000)
    cid = sid * 5 + emo
    yv = np.round(1 + 4 * rng.rand(2000), 1)
    Pv = rng.randn(2000, 2) + yv[:, None] * [0.5, 0.1]
    refb, _ = p1.boot(yv, Pv, cid, sid, emo, 6, np.random.RandomState(0))
    rts = [p1.grouped(yv[i], Pv[i], emo[i], p1.MIN_SYS_N)[0]
           for i, _ in A.vm_resamples(sid, cid, 6, np.random.RandomState(0))]
    check("tds_a23.vm_resamples reproduces tds_phase1.boot", np.allclose(rts, refb["R_target"]))

    # 8. fixed eligibility: equal to the registered computation where nothing drops
    yc = rng.rand(len(fold6))                          # continuous: no cell ever drops
    E0 = X.by_fold(yc, P6, {"emotion": (e6, 3, 10)}, fold6)["emotion"][1]
    Rr, Er = X.fold_boot(yc, P6, {"emotion": (e6, 3, 10)}, actor6, fold6, 8,
                         np.random.RandomState(0))["emotion"]
    Rf, Ef = fold_boot_fixed(yc, P6, e6, 3, actor6, fold6, 8, np.random.RandomState(0), E0)
    check("fixed eligibility equals the registered bootstrap when no cell drops",
          np.allclose(Rr, Rf, equal_nan=True) and np.array_equal(X.fold_paired(Rr, Er, 0, 1),
                                                                 X.fold_paired(Rf, Ef, 0, 1)))
    ylow = np.round(rng.rand(len(fold6)) * 0.6, 1)     # few distinct values: cells drop
    E0l = X.by_fold(ylow, P6, {"emotion": (e6, 3, 10)}, fold6)["emotion"][1]
    Rr, Er = X.fold_boot(ylow, P6, {"emotion": (e6, 3, 10)}, actor6, fold6, 30,
                         np.random.RandomState(0))["emotion"]
    Rf, Ef = fold_boot_fixed(ylow, P6, e6, 3, actor6, fold6, 30, np.random.RandomState(0), E0l)
    same = Er == np.broadcast_to(E0l, Er.shape)
    check("fixed eligibility differs from the registered one only in the cells that drop",
          (~same).any() and np.allclose(np.where(same[..., None], Rr, 0),
                                        np.where(same[..., None], Rf, 0), equal_nan=True)
          and np.isfinite(X.fold_paired(Rf, Ef, 0, 1)).all())

    # 9. leave one actor out equals scoring the reduced data directly
    lo = loao(yc, P6, e6, fold6, actor6, 3, [0], [1])
    act = sorted(np.unique(actor6))[5]
    keep = actor6 != act
    R, E = X.by_fold(yc[keep], P6[keep], {"emotion": (e6[keep], 3, 10)}, fold6[keep])["emotion"]
    check("loao equals the reduced data's fold-wise contrast",
          abs(lo[5]["values"][0] - float(X.fold_paired(R, E, 0, 1))) < 1e-15)

    # 10. the cue panel
    grp = np.repeat(np.arange(5), 6)
    ee = np.zeros(30, int)
    x = rng.randn(30)
    yy = x + rng.randn(30)
    rows = cue_panel("t", yy, ee, grp, np.column_stack([x] * len(CUES)), ["only"])
    xr = x - A.group_mean(x, grp)
    yr = yy - A.group_mean(yy, grp)
    check("cue panel: Spearman of the group-centred residuals",
          abs(rows[0]["rho"] - spearmanr(xr, yr).statistic) < 1e-12)
    rows = cue_panel("t", yy[:12], ee[:12], grp[:12], np.column_stack([x[:12]] * len(CUES)),
                     ["only"])
    check("cue panel: NA with fewer than three groups", np.isnan(rows[0]["rho"]))
    grp1 = grp.copy()
    grp1[0] = 99
    rows = cue_panel("t", yy, ee, grp1, np.column_stack([x] * len(CUES)), ["only"])
    check("cue panel: a one-clip group is left out of the panel only",
          rows[0]["clips_left_out"] == 1 and rows[0]["clips"] == 29)

    # 11. response shares: the RAVDESS neutral/calm rule
    names = X.CORPORA["ravdess"]["emotions"]
    lab = pd.DataFrame({"emotion": ["neutral", "calm", "angry"], "n_valid": [10, 10, 10],
                        "hits": [7, 6, 9]})
    c = synthetic_counts("ravdess", lab, names, 9, np.random.RandomState(1))
    hits = [c[i, correct_cats("ravdess", names, x)].sum() for i, x in enumerate(lab["emotion"])]
    check("correct categories follow A22 correction 1 (neutral and calm count for each other)",
          hits == [7, 6, 9] and (c.sum(1) == 10).all()
          and correct_cats("ravdess", names, "calm") == [0, 1])

    # 12. the pinned eGeMAPS feature list
    try:
        _, nm = egemaps_extractor()
        check("openSMILE 2.6.0's eGeMAPSv02 functionals are the pinned 88, cues among them",
              all(col in nm for _, col in CUES))
    except SystemExit as ex:
        check("openSMILE 2.6.0's eGeMAPSv02 functionals are the pinned 88", False, str(ex))
    print("\nSELFTEST PASSED" if ok else "\nSELFTEST FAILED")
    return ok


def run_dryrun(reps):
    w = Where(dry=True)
    for p in [w.sel / "egemaps_grids.json"]:
        if p.exists():
            raise SystemExit(f"{p} exists: clear outputs/final_dryrun/a25 first")
    t0 = time.time()
    run_select(w)
    print(f"[dry] eGeMAPS selection  [{time.time() - t0:.0f}s]", flush=True)
    run_predict(w)
    print(f"[dry] REC-L and eGeMAPS read-outs  [{time.time() - t0:.0f}s]", flush=True)
    run_hash(w)
    run_score(w, reps)
    print(f"[dry] scored at B = {reps}  [{time.time() - t0:.0f}s]")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit")
    sub.add_parser("selftest")
    sub.add_parser("feats")
    s = sub.add_parser("select")
    s.add_argument("--egemaps", action="store_true", required=True)
    s = sub.add_parser("dryrun")
    s.add_argument("--reps", type=int, default=DRY_WORLD_REPS)
    sub.add_parser("freeze")
    sub.add_parser("predict")
    sub.add_parser("hash")
    s = sub.add_parser("score")
    s.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    w = Where()
    if args.cmd == "selftest":
        sys.exit(0 if run_selftest() else 1)
    if args.cmd == "audit":
        sys.exit(0 if run_audit(w) else 1)
    if args.cmd == "feats":
        run_feats(w)
    elif args.cmd == "select":
        run_select(w)
    elif args.cmd == "dryrun":
        run_dryrun(args.reps)
    elif args.cmd == "freeze":
        run_freeze()
    elif args.cmd == "predict":
        frozen(w)
        run_predict(w)
    elif args.cmd == "hash":
        frozen(w)
        run_hash(w)
    elif args.cmd == "score":
        frozen(w)
        run_score(w, args.reps)


if __name__ == "__main__":
    main()
