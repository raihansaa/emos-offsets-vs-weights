"""A27: post hoc diagnostics on saved predictions (outputs/final/a27/A27_protocol.md).

    1. unseen systems: INT - (U+E) on the systems absent from training, in both VoiceMOS partitions
    2. system x emotion coverage and the macro-cell contrast, with and without the dominant system
    3. text controls: a transcript x emotion prior on VoiceMOS (3A), sentence cells in the acted corpora (3B)

Reuses A21's, A26's and A22's predictions and the existing bootstraps (B = 4,000, seed 0); nothing is refitted.

    python src/tds_a27.py audit     # label-free coverage counts
    python src/tds_a27.py dryrun    # every block on synthetic labels
    python src/tds_a27.py hash      # HASHES_A27.md for the amendment log
    python src/tds_a27.py score     # once: reads the labels, writes A27_RESULTS.md, counts plurality ties
"""

import argparse
import hashlib
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from spl_audit import MIN_CELL_N, MIN_CELL_U, MIN_SYS_N, interval
from tds_external import CORPORA, FOLD_MIN_N, MIN_DISTINCT, by_fold, fold_boot, fold_paired
from tds_phase1 import REPS, boot, emo_codes, load_rows, metrics, rank_corr
from train import EMOTIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "final" / "a27"
PROTOCOL = OUT / "A27_protocol.md"
RESULTS = OUT / "A27_RESULTS.md"
LOCK = OUT / "score.lock"
HASHES_MD, HASHES_JSON = OUT / "HASHES_A27.md", OUT / "hashes_a27.json"
A26 = ROOT / "outputs" / "final" / "a26"
FEAT_ROWS = ROOT / "outputs" / "spl" / "probe_feats"
A21_PRED = ROOT / "outputs" / "tds" / "phase2" / "preds"
A21_CON = ROOT / "outputs" / "tds" / "phase2" / "contrasts.csv"
A22_CON = ROOT / "outputs" / "tds" / "phase5" / "contrasts.csv"
TRACK = ROOT / "vmc2026-track2"
EVAL_KIT = ROOT / "vmc2026_track2_eval_phase_distro"
NATURAL_MAPS = [TRACK / "ESD_utts_train_dev.csv", TRACK / "DT_utts_train_dev.csv",
                EVAL_KIT / "ESD_utts_eval.csv", EVAL_KIT / "DT_utts_eval.csv"]
DEV_LABELS = EVAL_KIT / "sets" / "dev_with_labels.csv"
DEV_LABELS_SHA = "b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e"
EVAL_GT = ROOT / "eval_GT_labels.csv"
ACTED_LABELS = ROOT / "outputs" / "tds" / "phase3" / "labels"
ACTED_PREDS = ROOT / "outputs" / "tds" / "phase4" / "preds"

ENCODERS = ["wavlm", "hubert"]
MODELS = ["U+E", "T", "INT"]
PRIMARY = ("INT", "U+E")
PARTITIONS = ["evaluation", "development"]
DOMINANT = {"evaluation": "sys010", "development": "sys012"}
BOOT_SEED, DRYRUN_SEED = 0, 27
CAT_KEY = {"Neutral": "neutral", "Angry": "angry", "Happy": "happy", "Sad": "sad", "Surprise": "surprised"}

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="invalid value encountered")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_frozen():
    if "Status: FROZEN" not in PROTOCOL.read_text(encoding="utf-8"):
        sys.exit("refused: A27_protocol.md is not frozen")


def norm_text(t):
    """The drafting audit's rule: lowercase, punctuation other than apostrophes removed."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", str(t).lower())).strip()


def transcripts():
    out = {}
    for path in (TRACK / "metadata.csv", EVAL_KIT / "metadata.csv"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                wav, _, text = line.split("|", 2)
                out[wav] = norm_text(text)
    return out


def natural_systems():
    return set().union(*(re.findall(r"sys\d+", p.read_text(encoding="utf-8")) for p in NATURAL_MAPS))


def safe_interval(d):
    d = np.asarray(d, float)
    return interval(d) if np.isfinite(d).any() else (np.nan, np.nan, np.nan, np.nan, 0)


def weights(labels, a, b):
    """Contrast weights on the prediction columns: each encoder, then the encoder mean."""
    names, W = [], []
    for enc in ENCODERS:
        w = np.zeros(len(labels))
        w[labels.index(f"{enc}->{a}")], w[labels.index(f"{enc}->{b}")] = 1.0, -1.0
        names.append(enc)
        W.append(w)
    names.append("encoder mean")
    W.append(np.mean(W, 0))
    return names, np.array(W).T


def contrast_rows(base, names, obs, boot_D):
    rows = []
    for j, who in enumerate(names):
        mean, lo, hi, frac, n = safe_interval(boot_D[:, j]) if boot_D is not None else (np.nan,) * 4 + (0,)
        rows.append({**base, "who": who, "contrast": f"{PRIMARY[0]} - {PRIMARY[1]}",
                     "observed": float(obs[j]) if obs is not None else np.nan,
                     "lo95": lo, "hi95": hi, "frac_positive": frac, "valid_reps": n})
    return rows


def voicemos(part):
    """Rows (label-free) and the saved predictions of one VoiceMOS partition."""
    if part == "evaluation":
        _, rows = load_rows()
        files = {enc: A21_PRED / f"{enc}_preds.csv" for enc in ENCODERS}
    else:
        rows = pd.read_csv(A26 / "dev_rows.csv")
        files = {enc: A26 / "preds" / f"{enc}_dev_preds.csv" for enc in ENCODERS}
    cols, labels = [], []
    for enc, f in files.items():
        t = pd.read_csv(f)
        if not (t["wav_id"].to_numpy() == rows["wav_id"].to_numpy()).all():
            sys.exit(f"{part} {enc}: prediction rows do not match the partition rows")
        for m in MODELS:
            cols.append(t[m].to_numpy(np.float64))
            labels.append(f"{enc}->{m}")
    return rows.reset_index(drop=True), np.column_stack(cols), labels


def voicemos_labels(part, rows):
    """Held-out EMOS."""
    if part == "evaluation":
        _, ev = load_rows(eval_labels=True)
        if not (ev["wav_id"].to_numpy() == rows["wav_id"].to_numpy()).all():
            sys.exit("evaluation labels do not match the rows")
        return ev["eMOS_mean"].to_numpy(np.float64)
    if sha256(DEV_LABELS) != DEV_LABELS_SHA:
        sys.exit("refused: the development label file differs from the one A26 hashed")
    lab = pd.read_csv(DEV_LABELS, sep="|", usecols=["wavID", "eMOS"]).set_index("wavID")["eMOS"]
    y = rows["wav_id"].map(lab)
    if y.isna().any() or len(lab) != len(rows):
        sys.exit("the development label file does not cover the rows exactly")
    return y.to_numpy(np.float64)


def acted(corpus):
    lab = pd.read_csv(ACTED_LABELS / f"labels_{corpus}.csv", dtype={"actor": str})
    lab = lab[lab["included"]].reset_index(drop=True)
    cols, labels = [], []
    for enc in ENCODERS:
        t = pd.read_csv(ACTED_PREDS / f"{corpus}_{enc}_linear.csv")
        if not (t["clip"].to_numpy() == lab["clip"].to_numpy()).all():
            sys.exit(f"{corpus} {enc}: prediction rows do not match the labels")
        for m in MODELS:
            cols.append(t[m].to_numpy(np.float64))
            labels.append(f"{enc}->{m}")
    lab["sentence"] = [c.split("-")[4] if corpus == "ravdess" else c.split("_")[1] for c in lab["clip"]]
    return lab, np.column_stack(cols), labels


def codes(rows):
    emo = emo_codes(rows)
    cid = (rows["system"] + "|" + rows["target_emotion"]).astype("category").cat.codes.to_numpy()
    sid = rows["system"].astype("category").cat.codes.to_numpy()
    return emo, cid, sid


def eligible_emotions(rows, y, mask, min_n):
    out = []
    for e in EMOTIONS:
        g = mask & (rows["target_emotion"] == e).to_numpy()
        if g.sum() >= min_n and (y is None or len(np.unique(y[g])) > MIN_CELL_U):
            out.append(e)
    return out


def block1(part, rows, y, P, labels, train_sys, reps):
    dom = DOMINANT[part]
    unseen = sorted(set(rows["system"]) - train_sys)
    if dom not in unseen:
        sys.exit(f"{dom} occurs in training")
    others = [s for s in unseen if s != dom]
    subsets = {"all unseen systems": unseen, f"{dom} alone": [dom], "other unseen systems": others}
    emo, cid, sid = codes(rows)
    names, W = weights(labels, *PRIMARY)
    cov, scores, cons = [], [], []
    for sname, members in subsets.items():
        m = rows["system"].isin(members).to_numpy()
        counts = rows.loc[m, "target_emotion"].value_counts().reindex(EMOTIONS, fill_value=0)
        elig = eligible_emotions(rows, y, m, MIN_SYS_N)
        base = {"partition": part, "subset": sname}
        cov.append({**base, "systems": ", ".join(members), "utterances": int(m.sum()),
                    **{f"n_{e}": int(counts[e]) for e in EMOTIONS},
                    "eligible emotions": ", ".join(elig) if elig else "none"})
        if not elig:
            cons += contrast_rows({**base, "note": "unavailable: no emotion meets the eligibility rule"},
                                  names, None, None)
            continue
        obs, u, _ = metrics(y[m], P[m], cid[m], emo[m])
        bt, u2 = boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(BOOT_SEED))
        scores += [{**base, "encoder": lab.split("->")[0], "model": lab.split("->")[1], "R_target": v}
                   for lab, v in zip(labels, obs["R_target"])]
        note = "one system: the system draw is fixed, utterances are resampled" if len(members) == 1 else \
            f"{len(members)} systems resampled"
        cons += contrast_rows({**base, "note": f"{note}; undefined correlations {u + u2}"},
                              names, obs["R_target"] @ W, bt["R_target"] @ W)
    return cov, scores, cons


def block2(part, rows, y, P, labels, train_sys, natural, reps):
    dom = DOMINANT[part]
    emo, cid, sid = codes(rows)
    names, W = weights(labels, *PRIMARY)
    cells, systems, cons = [], [], []
    for s in sorted(rows["system"].unique()):
        m = (rows["system"] == s).to_numpy()
        kept, n_cells = 0, 0
        for e in EMOTIONS:
            g = m & (rows["target_emotion"] == e).to_numpy()
            n = int(g.sum())
            if not n:
                continue
            n_cells += 1
            distinct = None if y is None else len(np.unique(y[g]))
            ok = n >= MIN_CELL_N and (distinct is None or distinct > MIN_CELL_U)
            reason = "" if ok else ("fewer than 20 utterances" if n < MIN_CELL_N else "five or fewer distinct labels")
            kept += n if ok else 0
            cells.append({"partition": part, "system": s, "emotion": e, "utterances": n,
                          "distinct labels": distinct, "eligible": ok, "exclusion": reason})
        n_ok = sum(c["eligible"] for c in cells if c["system"] == s and c["partition"] == part)
        row = {"partition": part, "system": s, "in training": s in train_sys,
               "speech": "natural" if s in natural else "synthetic", "dominant": s == dom,
               "utterances": int(m.sum()), "observed cells": n_cells, "eligible cells": n_ok,
               "utterances retained": kept}
        if y is not None and n_ok:
            obs, u, _ = metrics(y[m], P[m], cid[m], emo[m])
            row["undefined correlations"] = int(u)
            row.update({f"macro {lab}": v for lab, v in zip(labels, obs["macro-cell SRCC"])})
            bt, u2 = boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(BOOT_SEED))
            row["undefined correlations"] += int(u2)
            cons += contrast_rows({"partition": part, "view": f"system {s}"}, names,
                                  obs["macro-cell SRCC"] @ W, bt["macro-cell SRCC"] @ W)
        systems.append(row)
    views = {}
    if y is not None:
        for vname, m in {"all systems": np.ones(len(rows), bool),
                         f"no {dom}": (rows["system"] != dom).to_numpy()}.items():
            obs, u, (n_cells, _) = metrics(y[m], P[m], cid[m], emo[m])
            bt, u2 = boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(BOOT_SEED))
            views[vname] = (obs["macro-cell SRCC"] @ W, bt["macro-cell SRCC"] @ W)
            cons += contrast_rows({"partition": part, "view": f"{vname} (macro-cell, {n_cells} cells)"},
                                  names, *views[vname])
    return cells, systems, cons, views


def check_against_a21(views):
    """The evaluation-set macro-cell views must reproduce A21's record."""
    ref = pd.read_csv(A21_CON)
    worst = 0.0
    for vname, subset in (("all systems", "all systems"), ("no sys010", "no sys010")):
        o, D = views[vname]
        for j, who in enumerate([*ENCODERS, "encoder mean"]):
            r = ref[(ref.analysis == "macro-cell SRCC") & (ref.subset == subset)
                    & (ref.contrast == f"{who}: INT - U+E")].iloc[0]
            _, lo, hi, _, _ = interval(D[:, j])
            worst = max(worst, abs(o[j] - r.observed), abs(lo - r.lo95), abs(hi - r.hi95))
    if worst > 1e-12:
        sys.exit(f"evaluation macro-cell views differ from A21's record by {worst:.2e}")
    return worst


def partial_spearman(y, P, p):
    """Rank-based partial correlation of y with each column of P, controlling for p."""
    r_yP = rank_corr(y, P)
    r_yp = float(rank_corr(y, p[:, None])[0])
    r_pP = rank_corr(p, P)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (r_yP - r_yp * r_pP) / np.sqrt((1 - r_yp ** 2) * (1 - r_pP ** 2))


def by_emotion(y, P, p, emo):
    """Per eligible emotion (A21's rule): Spearman and partial Spearman of every column."""
    raw, part = [], []
    for e in np.unique(emo):
        g = np.flatnonzero(emo == e)
        if len(g) >= MIN_SYS_N and len(np.unique(y[g])) > MIN_CELL_U:
            raw.append(rank_corr(y[g], P[g]))
            part.append(partial_spearman(y[g], P[g], p[g]))
    if not raw:
        return np.full(P.shape[1], np.nan), np.full(P.shape[1], np.nan), 0, 0
    R, Q = np.array(raw), np.array(part)
    return np.nanmean(R, 0), np.nanmean(Q, 0), int(np.isnan(R).sum() + np.isnan(Q).sum()), len(raw)


def hier_draws(sid, reps, rng):
    """The resamples of `tds_phase1.boot`: systems, then utterances inside each drawn system."""
    sys_rows = [np.flatnonzero(sid == s) for s in np.unique(sid)]
    for _ in range(reps):
        pick = rng.randint(0, len(sys_rows), len(sys_rows))
        yield np.concatenate([sys_rows[g][rng.randint(0, len(sys_rows[g]), len(sys_rows[g]))] for g in pick])


def prior(train, text):
    key = [(text[w], e) for w, e in zip(train["wav_id"], train["target_emotion"])]
    return pd.Series(train["eMOS_mean"].to_numpy(float), index=pd.MultiIndex.from_tuples(key)).groupby(level=[0, 1]).mean()


def block3a(part, rows, y, P, labels, pri, text, reps):
    keys = list(zip(rows["wav_id"].map(text), rows["target_emotion"]))
    covered = np.array([k in pri.index for k in keys])
    counts = rows.loc[covered, "target_emotion"].value_counts().reindex(EMOTIONS, fill_value=0)
    cov = {"partition": part, "utterances": len(rows), "covered utterances": int(covered.sum()),
           "held-out pairs": len(set(keys)), "covered pairs": len({k for k, c in zip(keys, covered) if c}),
           **{f"covered n_{e}": int(counts[e]) for e in EMOTIONS}}
    if y is None:
        return cov, []
    m = covered
    p = np.array([pri[k] if c else np.nan for k, c in zip(keys, covered)])[m]
    emo, _, sid = codes(rows)
    yy, PP, ee, ss = y[m], P[m], emo[m], sid[m]
    names, W = weights(labels, *PRIMARY)
    r0, q0, u0, n_emo = by_emotion(yy, PP, p, ee)
    cov["eligible emotions"] = n_emo
    RB, QB, undefined = np.empty((reps, P.shape[1])), np.empty((reps, P.shape[1])), u0
    for b, idx in enumerate(hier_draws(ss, reps, np.random.RandomState(BOOT_SEED))):
        RB[b], QB[b], u, _ = by_emotion(yy[idx], PP[idx], p[idx], ee[idx])
        undefined += u
    cov["undefined correlations"] = undefined
    cons = contrast_rows({"partition": part, "statistic": "R_target on the covered subset (unadjusted)"},
                         names, r0 @ W, RB @ W)
    cons += contrast_rows({"partition": part, "statistic": "difference in partial Spearman, prior held fixed"},
                          names, q0 @ W, QB @ W)
    return cov, cons


def nested_paired(R, E, a, b, cell_emo, K):
    """Per fold, the mean of (a - b) over eligible sentence cells of each emotion, then over emotions; then over folds.

    R is (..., F, G, M), E is (..., F, G).
    """
    Va, Vb = R[..., a], R[..., b]
    ok = E & ~np.isnan(Va) & ~np.isnan(Vb)
    D = np.where(ok, Va - Vb, 0.0)
    per_emo = np.stack([D[..., cell_emo == e].sum(-1) / ok[..., cell_emo == e].sum(-1) for e in range(K)], -1)
    return np.nanmean(np.nanmean(per_emo, -1), -1)


def block3b(corpus, lab, P, labels, y, reps):
    names = CORPORA[corpus]["emotions"]
    K = len(names)
    emo = np.array([names.index(x) for x in lab["emotion"]])
    sentences = sorted(lab["sentence"].unique())
    es_list = [(e, s) for e in range(K) for s in sentences]
    es = np.array([es_list.index((e, s)) for e, s in zip(emo, lab["sentence"])])
    cell_emo = np.array([e for e, _ in es_list])
    fold, actor = lab["fold"].to_numpy(), lab["actor"].to_numpy()
    cells, keep = [], np.zeros(len(lab), bool)
    for f in np.unique(fold):
        for g, (e, s) in enumerate(es_list):
            rows = np.flatnonzero((fold == f) & (es == g))
            if not len(rows):
                continue
            distinct = None if y is None else len(np.unique(y[rows]))
            ok = len(rows) >= FOLD_MIN_N and (distinct is None or distinct > MIN_DISTINCT)
            reason = "" if ok else ("fewer than 10 clips" if len(rows) < FOLD_MIN_N else "five or fewer distinct rates")
            keep[rows] = ok
            cells.append({"corpus": corpus, "fold": int(f), "emotion": names[e], "sentence": s,
                          "clips": len(rows), "distinct rates": distinct, "eligible": ok, "exclusion": reason})
    summary = {"corpus": corpus, "cells observed": len(cells), "cells eligible": int(sum(c["eligible"] for c in cells)),
               "clips": len(lab), "clips retained": int(keep.sum()), "actors": int(lab["actor"].nunique()),
               "actors retained": int(lab.loc[keep, "actor"].nunique()),
               "emotions with an eligible cell": ", ".join(sorted({c["emotion"] for c in cells if c["eligible"]},
                                                                key=names.index))}
    if y is None:
        return cells, summary, []
    k = keep
    groupings = {"cell": (es[k], len(es_list), FOLD_MIN_N), "emotion": (emo[k], K, FOLD_MIN_N)}
    obs = by_fold(y[k], P[k], groupings, fold[k])
    bt = fold_boot(y[k], P[k], groupings, actor[k], fold[k], reps, np.random.RandomState(BOOT_SEED))
    col = {lab_: i for i, lab_ in enumerate(labels)}
    cons = []
    for statistic, fn in (("sentence cells inside folds", lambda R, E, a, b: nested_paired(R, E, a, b, cell_emo, K)),
                          ("within emotion inside folds, same retained clips", fold_paired)):
        gname = "cell" if statistic.startswith("sentence") else "emotion"
        (R0, E0), (RB, EB) = obs[gname], bt[gname]
        d_obs, d_boot = [], []
        for enc in ENCODERS:
            ia, ib = col[f"{enc}->{PRIMARY[0]}"], col[f"{enc}->{PRIMARY[1]}"]
            d_obs.append(float(fn(R0, E0, ia, ib)))
            d_boot.append(np.asarray(fn(RB, EB, ia, ib), float))
        d_obs.append(float(np.mean(d_obs)))
        d_boot.append(np.mean(d_boot, 0))
        cons += contrast_rows({"corpus": corpus, "statistic": statistic}, [*ENCODERS, "encoder mean"],
                              np.array(d_obs), np.column_stack(d_boot))
    return cells, summary, cons


def plurality_ties():
    gt = pd.read_csv(EVAL_GT, usecols=["wav", "CAT"])
    _, rows = load_rows()
    gt = rows.merge(gt.rename(columns={"wav": "wav_id"}), on="wav_id", how="left")
    F = np.array([[float(dict(p.split(":") for p in str(s).split("|"))[CAT_KEY[e]]) for e in EMOTIONS]
                  for s in gt["CAT"]])
    target = np.array([EMOTIONS.index(e) for e in gt["target_emotion"]])
    top = F.max(1, keepdims=True)
    tied = (np.isclose(F, top)).sum(1) > 1
    first = F.argmax(1) == target
    among = np.isclose(F[np.arange(len(F)), target], top[:, 0])
    return {"utterances": len(F), "first-in-order agreement": float(first.mean()),
            "ties at the top": int(tied.sum()), "ties involving the target": int((tied & among).sum()),
            "agreement counting every tied target as a hit": float(among.mean()),
            "agreement counting every tie as a miss": float((first & ~tied).mean()),
            "tie rule": "numpy argmax over Neutral, Angry, Happy, Sad, Surprise: the first maximum wins"}


def train_info():
    train = pd.read_csv(FEAT_ROWS / "train_rows.csv")
    return train, set(train["system"])


def run_blocks(labels_for, reps, check_a21=False):
    """Every block; `labels_for(name, rows)` returns held-out labels, or None in the audit."""
    train, train_sys = train_info()
    natural, text = natural_systems(), transcripts()
    pri = prior(train, text)
    res = {k: [] for k in ("b1_cov", "b1_scores", "b1_con", "b2_cells", "b2_systems", "b2_con",
                           "b3a_cov", "b3a_con", "b3b_cells", "b3b_summary", "b3b_con")}
    for part in PARTITIONS:
        rows, P, labels = voicemos(part)
        y = labels_for(part, rows)
        cov, sc, con = block1(part, rows, y, P, labels, train_sys, reps) if y is not None else \
            (block1_counts(part, rows, train_sys), [], [])
        res["b1_cov"] += cov
        res["b1_scores"] += sc
        res["b1_con"] += con
        cells, systems, con, views = block2(part, rows, y, P, labels, train_sys, natural, reps)
        res["b2_cells"] += cells
        res["b2_systems"] += systems
        res["b2_con"] += con
        if part == "evaluation" and views and check_a21:
            res["a21_check"] = check_against_a21(views)
        cov, con = block3a(part, rows, y, P, labels, pri, text, reps)
        res["b3a_cov"].append(cov)
        res["b3a_con"] += con
    for corpus in CORPORA:
        lab, P, labels = acted(corpus)
        y = labels_for(corpus, lab)
        cells, summary, con = block3b(corpus, lab, P, labels, y, reps)
        res["b3b_cells"] += cells
        res["b3b_summary"].append(summary)
        res["b3b_con"] += con
    return res


def block1_counts(part, rows, train_sys):
    dom = DOMINANT[part]
    unseen = sorted(set(rows["system"]) - train_sys)
    out = []
    for sname, members in {"all unseen systems": unseen, f"{dom} alone": [dom],
                           "other unseen systems": [s for s in unseen if s != dom]}.items():
        m = rows["system"].isin(members).to_numpy()
        counts = rows.loc[m, "target_emotion"].value_counts().reindex(EMOTIONS, fill_value=0)
        elig = eligible_emotions(rows, None, m, MIN_SYS_N)
        out.append({"partition": part, "subset": sname, "systems": ", ".join(members),
                    "utterances": int(m.sum()), **{f"n_{e}": int(counts[e]) for e in EMOTIONS},
                    "emotions with at least 30 utterances": ", ".join(elig) if elig else "none"})
    return out


def write_tables(res, folder, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    for key, frame in res.items():
        if isinstance(frame, list) and frame:
            pd.DataFrame(frame).to_csv(folder / f"{prefix}{key}.csv", index=False)


def md_table(frame, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(out)


def fmt(v):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        return str(int(v)) if float(v).is_integer() else f"{v:+.4f}" if abs(v) < 1.5 else f"{v:.4f}"
    return str(v)


def ci(r):
    return "unavailable" if np.isnan(r["observed"]) else \
        f"{r['observed']:+.4f} [{r['lo95']:+.4f}, {r['hi95']:+.4f}]"


def run_audit():
    res = run_blocks(lambda name, rows: None, REPS)
    write_tables(res, OUT / "prefreeze")
    L = ["# A27 pre-freeze audit (label-free)\n",
         "Generated by `src/tds_a27.py audit` from IDs, metadata and transcripts only; no held-out label, "
         "prediction score or rate is read. Eligibility here is the count part of each rule; the "
         "distinct-label part needs the labels and is applied in `score`.\n",
         "## Block 1: unseen systems\n", md_table(pd.DataFrame(res["b1_cov"]), list(res["b1_cov"][0])),
         "\n## Block 2: systems (counts only)\n",
         md_table(pd.DataFrame(res["b2_systems"]), ["partition", "system", "in training", "speech", "dominant",
                                                    "utterances", "observed cells", "eligible cells",
                                                    "utterances retained"]),
         "\n## Block 3A: transcript x emotion pairs in training\n",
         md_table(pd.DataFrame(res["b3a_cov"]), list(res["b3a_cov"][0])),
         "\n## Block 3B: sentence cells inside folds (count rule only)\n",
         md_table(pd.DataFrame(res["b3b_summary"]), list(res["b3b_summary"][0]))]
    (OUT / "prefreeze_audit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", (OUT / "prefreeze_audit.md").relative_to(ROOT))


def synthetic_labels(name, rows):
    rng = np.random.RandomState(DRYRUN_SEED + len(name))
    if name in PARTITIONS:
        return rng.randint(4, 21, len(rows)) / 4.0      # EMOS-like means on a quarter grid
    return rng.randint(0, 11, len(rows)) / 10.0         # rates on a tenth grid


def run_dryrun():
    require_frozen()
    res = run_blocks(synthetic_labels, REPS)
    folder = OUT / "dryrun"
    write_tables(res, folder)
    con = pd.concat([pd.DataFrame(res[k]) for k in ("b1_con", "b2_con", "b3a_con", "b3b_con")])
    mean = con[con.who == "encoder mean"]
    lines = ["# A27 dry run on synthetic labels\n",
             "Labels drawn without the audio (seed 27); every block runs end to end. Under null labels every "
             "encoder-mean contrast should sit near zero.\n",
             f"- encoder-mean contrasts: {len(mean)}; defined: {int(mean.observed.notna().sum())}; "
             f"intervals excluding zero: {int(((mean.lo95 > 0) | (mean.hi95 < 0)).sum())}",
             f"- largest |observed|: {mean.observed.abs().max():.4f}",
             f"- evaluation macro-cell views reproduce A21's record: not checked on synthetic labels"]
    (folder / "DRYRUN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def inputs():
    files = [PROTOCOL, Path(__file__).resolve(), ROOT / "src" / "tds_phase1.py", ROOT / "src" / "spl_audit.py",
             ROOT / "src" / "tds_external.py", ROOT / "src" / "train.py", FEAT_ROWS / "train_rows.csv",
             FEAT_ROWS / "eval_rows.csv", A21_CON, A22_CON, A26 / "dev_rows.csv", TRACK / "metadata.csv",
             EVAL_KIT / "metadata.csv", *NATURAL_MAPS, DEV_LABELS, EVAL_GT, OUT / "prefreeze_audit.md",
             OUT / "dryrun" / "DRYRUN.md"]
    files += [A21_PRED / f"{e}_preds.csv" for e in ENCODERS] + [A26 / "preds" / f"{e}_dev_preds.csv" for e in ENCODERS]
    for corpus in CORPORA:
        files += [ACTED_LABELS / f"labels_{corpus}.csv"] + [ACTED_PREDS / f"{corpus}_{e}_linear.csv" for e in ENCODERS]
    return files


def run_hash():
    require_frozen()
    if RESULTS.exists() or LOCK.exists():
        sys.exit("refused: A27 has been scored")
    digests = {f.relative_to(ROOT).as_posix(): sha256(f) for f in inputs()}
    HASHES_JSON.write_text(json.dumps(digests, indent=2), encoding="utf-8")
    L = [f"## A27 hashes, written {time.strftime('%Y-%m-%d %H:%M')} before `score`\n",
         "SHA-256 of every file `score` reads or depends on; `score` recomputes each and refuses to run if any "
         "differs.\n", "| file | sha256 |", "|---|---|"] + [f"| `{k}` | `{v}` |" for k, v in digests.items()]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {HASHES_MD.relative_to(ROOT)} ({len(digests)} files)")


def run_score(reps):
    require_frozen()
    if RESULTS.exists() or LOCK.exists():
        sys.exit("refused: A27 is scored once, and it has been scored")
    if reps != REPS:
        sys.exit(f"refused: the protocol fixes B = {REPS}")
    if not HASHES_JSON.exists():
        sys.exit("refused: run `hash` first and append HASHES_A27.md to the amendment log")
    changed = [k for k, v in json.loads(HASHES_JSON.read_text("utf-8")).items() if sha256(ROOT / k) != v]
    if changed:
        sys.exit(f"refused: changed since hashing: {changed}")
    LOCK.write_text(f"scored {time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8")

    def real(name, rows):
        return voicemos_labels(name, rows) if name in PARTITIONS else rows["y"].to_numpy(np.float64)

    res = run_blocks(real, reps, check_a21=True)
    res["plurality"] = plurality_ties()
    write_tables(res, OUT / "results")
    (OUT / "results" / "plurality_ties.json").write_text(json.dumps(res["plurality"], indent=2), encoding="utf-8")
    write_results(res)
    print(f"wrote {RESULTS.relative_to(ROOT)}")


def write_results(res):
    con1, con2 = pd.DataFrame(res["b1_con"]), pd.DataFrame(res["b2_con"])
    con3a, con3b = pd.DataFrame(res["b3a_con"]), pd.DataFrame(res["b3b_con"])
    ref = pd.read_csv(A22_CON)
    L = ["# A27 -- post-hoc diagnostics on saved predictions\n",
         "Generated once by `src/tds_a27.py score`. Do not edit; do not rerun. Post hoc throughout: every "
         "label read here had been scored before (the evaluation set by A21, the development partition by "
         "A26, the acted corpora by A22). Nothing was refitted, retuned or reselected.\n",
         "## Block 1: unseen systems, INT - (U+E) in R_target\n",
         md_table(pd.DataFrame(res["b1_cov"]), list(res["b1_cov"][0])), "",
         "| partition | subset | WavLM | HuBERT | encoder mean | note |", "|---|---|---|---|---|---|"]
    for (part, sub), g in con1.groupby(["partition", "subset"], sort=False):
        c = {r.who: ci(r) for _, r in g.iterrows()}
        L.append(f"| {part} | {sub} | {c['wavlm']} | {c['hubert']} | {c['encoder mean']} | {g.iloc[0].note} |")
    if res["b1_scores"]:
        sc = pd.DataFrame(res["b1_scores"]).pivot_table(index=["partition", "subset", "encoder"], columns="model",
                                                         values="R_target", sort=False).reset_index()
        L += ["", "R_target of each read-out:", "", md_table(sc, list(sc.columns))]
    L += ["\n## Block 2: system x emotion cells and per-system macro-cell scores\n",
          md_table(pd.DataFrame(res["b2_systems"]), list(pd.DataFrame(res["b2_systems"]).columns)), "",
          "INT - (U+E), macro system x emotion SRCC:", "",
          "| partition | view | WavLM | HuBERT | encoder mean |", "|---|---|---|---|---|"]
    for (part, view), g in con2.groupby(["partition", "view"], sort=False):
        c = {r.who: ci(r) for _, r in g.iterrows()}
        L.append(f"| {part} | {view} | {c['wavlm']} | {c['hubert']} | {c['encoder mean']} |")
    L += [f"\nThe evaluation-set views reproduce A21's macro-cell contrasts (largest difference "
          f"{res.get('a21_check', float('nan')):.1e}).",
          "\n## Block 3A: transcript x emotion prior from training (VoiceMOS)\n",
          md_table(pd.DataFrame(res["b3a_cov"]), list(res["b3a_cov"][0])), "",
          "| partition | statistic | WavLM | HuBERT | encoder mean |", "|---|---|---|---|---|"]
    for (part, st), g in con3a.groupby(["partition", "statistic"], sort=False):
        c = {r.who: ci(r) for _, r in g.iterrows()}
        L.append(f"| {part} | {st} | {c['wavlm']} | {c['hubert']} | {c['encoder mean']} |")
    L += ["\n## Block 3B: sentence cells inside the acted-corpus folds\n",
          md_table(pd.DataFrame(res["b3b_summary"]), list(res["b3b_summary"][0])), "",
          "| corpus | statistic | WavLM | HuBERT | encoder mean |", "|---|---|---|---|---|"]
    for (corpus, st), g in con3b.groupby(["corpus", "statistic"], sort=False):
        c = {r.who: ci(r) for _, r in g.iterrows()}
        L.append(f"| {corpus} | {st} | {c['wavlm']} | {c['hubert']} | {c['encoder mean']} |")
    for corpus in CORPORA:
        g = ref[(ref.corpus == corpus) & (ref.view == "R_target") & (ref.contrast == "INT - U+E")].set_index("who")
        L.append(f"| {corpus} | A22 primary, all clips (record) | {ci(g.loc['wavlm'])} | {ci(g.loc['hubert'])} | "
                 f"{ci(g.loc['encoder mean'])} |")
    p = res["plurality"]
    L += ["\n## Plurality ties behind the 37.3% figure (evaluation set)\n"] + [f"- {k}: {v}" for k, v in p.items()]
    RESULTS.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["audit", "dryrun", "hash", "score"])
    ap.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args()
    {"audit": run_audit, "dryrun": run_dryrun, "hash": run_hash,
     "score": lambda: run_score(a.reps)}[a.step]()


if __name__ == "__main__":
    main()
