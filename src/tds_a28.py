"""A28: bootstrap SDs and conventional metrics for the revised letter (outputs/revision/a28/A28_protocol.md).

Part 2 replays each archived bootstrap exactly (original function, rows, columns, RandomState(0), B = 4000) and reports
an SD only if every replayed row returns its archived interval; addition 1 adds A27's unseen-system rows. Part 3 adds
utterance-level SRCC, MAE and RMSE. Nothing is selected or refitted on held-out data.

    python -X utf8 src/tds_a28.py freeze     # append the frozen protocol and addition 1 to the log
    python -X utf8 src/tds_a28.py predict    # Part 1: U on the development partition; no label
    python -X utf8 src/tds_a28.py smoke      # B = 50 on synthetic labels; not hashed
    python -X utf8 src/tds_a28.py dryrun     # B = 4000 on synthetic labels
    python -X utf8 src/tds_a28.py hash       # SHA-256 of every input, code file and dry-run output
    python -X utf8 src/tds_a28.py score      # once: replay gate, Part 2, Part 3

`score` refuses to run twice, if a hashed file has changed, or while the audit form says NOT STARTED (unless
`--before-audit`).
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import tds_a23 as A  # noqa: E402
import tds_a26 as a26  # noqa: E402
import tds_external as X  # noqa: E402
import tds_phase1 as p1  # noqa: E402
from spl_audit import MIN_CELL_U, MIN_SYS_N, interval  # noqa: E402
from tds_phase2 import PAIRS as A21_PAIRS  # noqa: E402

OUT = ROOT / "outputs" / "revision" / "a28"
PROTOCOL = OUT / "A28_protocol.md"
ADDITION1 = OUT / "A28_addition1.md"  # A27 block 1's unseen-system rows
PREDS, RESULTS, DRY, SMOKE = OUT / "preds", OUT / "results", OUT / "dryrun", OUT / "smoke"
HASHES_MD, HASHES_JSON, LOCK = OUT / "HASHES_A28.md", OUT / "hashes_a28.json", OUT / "score.lock"
REV = ROOT / "outputs" / "revision"
AUDIT_FORM = REV / "audit" / "independent_human_audit.md"
LETTER = REV / "results" / "letter_values.csv"
LOG = ROOT / "voicemos_spl_plan_amendments.md"
TDS, FIN = ROOT / "outputs" / "tds", ROOT / "outputs" / "final"
P2, A25D, A26D, A27D = TDS / "phase2", FIN / "a25", FIN / "a26", FIN / "a27"
PROBE = ROOT / "outputs" / "spl" / "probe_feats"
DEV_LABELS, DEV_LABELS_SHA = a26.DEV_LABELS, a26.DEV_LABELS_SHA

# Frozen by amendment A28.
ENCODERS = ["wavlm", "hubert"]
LINEAR = ["U", "U+E", "T", "INT"]
REPS, SEED = 4000, 0
DRYRUN_SEEDS = {"evaluation": 28, "development": 29, "ravdess": 30, "cremad": 31}
DOMINANT = {"evaluation": "sys010", "development": "sys012"}
CORPORA = ["ravdess", "cremad"]
GATE_TOL, PART1_TOL = 1e-12, 1e-9

lines, fails = [], []


def check(name, ok, detail=""):
    lines.append(f"- [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        fails.append(name)
    print(lines[-1], flush=True)


def note(text):
    lines.append(f"- [INFO] {text}")
    print(lines[-1], flush=True)


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def require_frozen():
    if not PROTOCOL.exists() or "Status: FROZEN" not in PROTOCOL.read_text(encoding="utf-8"):
        sys.exit(f"refused: {rel(PROTOCOL)} is not frozen")


def append_log(text):
    """Append to the CRLF amendment log; the existing bytes must come back unchanged."""
    raw = LOG.read_bytes()
    if raw.count(b"\n") != raw.count(b"\r\n") or not raw.endswith(b"\r\n"):
        sys.exit("refused: the amendment log is not uniformly CRLF")
    body = ("\n" + text.replace("\r\n", "\n").strip("\n") + "\n").replace("\n", "\r\n")
    LOG.write_bytes(raw + body.encode("utf-8"))
    new = LOG.read_bytes()
    if new[:len(raw)] != raw or new.count(b"\n") != new.count(b"\r\n"):
        sys.exit("appending to the amendment log went wrong")


def same_ids(got, want, what):
    if not (np.asarray(got).astype(str) == np.asarray(want).astype(str)).all():
        sys.exit(f"{what}: rows do not match the scored rows")


def vm_rows(part):
    """Identifiers, systems and intended emotions of one VoiceMOS partition, label-free."""
    rows = (p1.load_rows()[1] if part == "evaluation" else a26.dev_rows()).reset_index(drop=True)
    emo = p1.emo_codes(rows)
    cid = (rows["system"] + "|" + rows["target_emotion"]).astype("category").cat.codes.to_numpy()
    sid = rows["system"].astype("category").cat.codes.to_numpy()
    return rows, emo, cid, sid


def acted_rows(corpus):
    """The included clips in the label file's order, without its outcome columns."""
    cols = ["clip", "actor", "sex", "emotion", "intensity", "fold", "included"]
    lab = pd.read_csv(X.P3 / "labels" / f"labels_{corpus}.csv", usecols=cols, dtype={"actor": str})
    lab = lab[lab["included"]].reset_index(drop=True)
    names = X.CORPORA[corpus]["emotions"]
    e = np.array([names.index(v) for v in lab["emotion"]])
    return lab, e, lab["fold"].to_numpy(), lab["actor"].to_numpy(), names


def synthetic_labels(name, n):
    rng = np.random.RandomState(DRYRUN_SEEDS[name])
    if name in DOMINANT:
        return rng.choice(p1.load_rows()[0]["eMOS_mean"].to_numpy(np.float64), n)
    return rng.binomial(10, 0.6, n) / 10.0


def real_labels(name, rows):
    if name == "evaluation":
        ev = p1.load_rows(eval_labels=True)[1]
        same_ids(ev["wav_id"], rows["wav_id"], "evaluation labels")
        return ev["eMOS_mean"].to_numpy(np.float64)
    if name == "development":
        if sha256(DEV_LABELS) != DEV_LABELS_SHA:
            sys.exit("refused: the development label file differs from the one A26 hashed")
        lab = pd.read_csv(DEV_LABELS, sep="|", usecols=["wavID", "eMOS"]).set_index("wavID")["eMOS"]
        y = rows["wav_id"].map(lab)
        if y.isna().any() or len(lab) != len(rows):
            sys.exit("the development label file does not cover the rows exactly")
        return y.to_numpy(np.float64)
    lab = X.corpus_rows(X.Paths(), name)
    same_ids(lab["clip"], rows["clip"], f"{name} labels")
    return lab["y"].to_numpy(np.float64)


def cols_a21(rows):
    cols = {}
    for enc in ENCODERS:
        t = pd.read_csv(P2 / "preds" / f"{enc}_preds.csv")
        same_ids(t["wav_id"], rows["wav_id"], f"A21 {enc}")
        cols.update({f"{enc}->{c}": t[c].to_numpy(np.float64) for c in t.columns.drop("wav_id")})
    labels = list(cols)
    return np.column_stack([cols[k] for k in labels]), labels


def cols_a26(rows):
    cols = {}
    for enc in ENCODERS:
        t = pd.read_csv(A26D / "preds" / f"{enc}_dev_preds.csv")
        same_ids(t["wav_id"], rows["wav_id"], f"A26 {enc}")
        cols.update({f"{enc}->{m}": t[m].to_numpy(np.float64) for m in a26.MODELS})
    labels = list(cols)
    return np.column_stack([cols[k] for k in labels]), labels


def cols_a27(part, rows):
    """A27's `voicemos(part)`: U+E, T and INT per encoder (A21's files, or A26's on development)."""
    if part == "development":
        return cols_a26(rows)
    cols, labels = [], []
    for enc in ENCODERS:
        t = pd.read_csv(P2 / "preds" / f"{enc}_preds.csv")
        same_ids(t["wav_id"], rows["wav_id"], f"A27 {enc}")
        for m in a26.MODELS:
            cols.append(t[m].to_numpy(np.float64))
            labels.append(f"{enc}->{m}")
    return np.column_stack(cols), labels


def cols_a25(name, rows):
    """A25's column layout: per encoder the four read-outs, per encoder REC-I and REC-L, eGeMAPS."""
    key = "wav_id" if name == "voicemos" else "clip"
    cols, ix = [], {}

    def add(k, v):
        ix[k] = len(cols)
        cols.append(np.asarray(v, np.float64))

    for enc in ENCODERS:
        t = pd.read_csv(P2 / "preds" / f"{enc}_preds.csv") if name == "voicemos" else \
            pd.read_csv(X.P4 / "preds" / f"{name}_{enc}_linear.csv")
        same_ids(t[key], rows[key], f"A25 {name} {enc}")
        for m in LINEAR:
            add((enc, m), t[m])
    for enc in ENCODERS:
        for tag, path, col in [("REC-I", FIN / "preds" / f"rec_{name}_{enc}.csv", "REC"),
                               ("REC-L", A25D / "preds" / f"recl_{name}_{enc}.csv", "REC_L")]:
            t = pd.read_csv(path)
            same_ids(t[key], rows[key], f"A25 {name} {enc} {tag}")
            add((enc, tag), t[col])
    eg = pd.read_csv(A25D / "preds" / f"egemaps_{name}_linear.csv")
    same_ids(eg[key], rows[key], f"A25 {name} eGeMAPS")
    for m in LINEAR:
        add(("egemaps", m), eg[m])
    return np.column_stack(cols), ix


def cols_a22(corpus, lab):
    cols, labels = [], []
    for enc in ENCODERS:
        for family in ["linear", "nl"]:
            t = pd.read_csv(X.P4 / "preds" / f"{corpus}_{enc}_{family}.csv")
            same_ids(t["clip"], lab["clip"], f"A22 {corpus} {enc} {family}")
            for m in t.columns.drop(["clip", "actor", "fold", "emotion", "intensity"]):
                cols.append(t[m].to_numpy(np.float64))
                labels.append(f"{enc}->{m}")
    e2v_path = X.P4 / "e2v" / f"probs_{corpus}.csv"
    if e2v_path.exists():
        z = pd.read_csv(e2v_path).set_index("clip").loc[lab["clip"]]
        cols.append(np.array([z.iloc[i][X.E2V[x]] if x in X.E2V else 0.0
                              for i, x in enumerate(lab["emotion"])]))
        labels.append("emotion2vec+->zero-shot target posterior")
    return np.column_stack(cols), labels


def cols_linear(corpus, lab):
    cols, ix = [], {}
    for enc in ENCODERS:
        t = pd.read_csv(X.P4 / "preds" / f"{corpus}_{enc}_linear.csv")
        same_ids(t["clip"], lab["clip"], f"A23 {corpus} {enc}")
        for m in LINEAR:
            ix[(enc, m)] = len(cols)
            cols.append(t[m].to_numpy(np.float64))
    return np.column_stack(cols), ix


def cols_part3(part, rows):
    """U, U+E, T and INT per encoder; on the development partition U comes from Part 1."""
    cols, labels = [], []
    for enc in ENCODERS:
        if part == "evaluation":
            t = pd.read_csv(P2 / "preds" / f"{enc}_preds.csv")
        else:
            t = pd.read_csv(A26D / "preds" / f"{enc}_dev_preds.csv")
            u = pd.read_csv(PREDS / f"{enc}_dev_U.csv")
            same_ids(u["wav_id"], t["wav_id"], f"Part 1 {enc}")
            t["U"] = u["U"].to_numpy(np.float64)
        same_ids(t["wav_id"], rows["wav_id"], f"Part 3 {part} {enc}")
        for m in LINEAR:
            cols.append(t[m].to_numpy(np.float64))
            labels.append(f"{enc}->{m}")
    return np.column_stack(cols), labels


_csv = {}


def archived(path, **sel):
    """The one archived row matching `sel`, with its file line; '(macro-cell' values match by prefix."""
    if path not in _csv:
        _csv[path] = pd.read_csv(path)
    t = _csv[path]
    m = np.ones(len(t), bool)
    for k, v in sel.items():
        col = t[k].astype(str)
        m &= (col.str.startswith(v) if v.endswith("(macro-cell") else col == v).to_numpy()
    hit = np.flatnonzero(m)
    if len(hit) != 1:
        sys.exit(f"{rel(path)}: {len(hit)} archived rows match {sel}")
    return f"{rel(path)}:{int(hit[0]) + 2}", t.iloc[hit[0]]


def record(_analysis, _place, _view, _who, _contrast, _observed, _boot, _path, **sel):
    """One replayed row; `sel` names the archived row by its own columns."""
    src, row = archived(_path, **sel)
    return {"analysis": _analysis, "place": _place, "view": _view, "who": _who, "contrast": _contrast,
            "observed": float(_observed), "boot": np.asarray(_boot, np.float64), "source": src, "archived": row}


def weights(labels, pairs):
    """A21's and A26's contrast weights: each encoder, then the encoder mean."""
    specs = {f"{enc}: {a} - {b}": {f"{enc}->{a}": 1.0, f"{enc}->{b}": -1.0}
             for enc in ENCODERS for a, b in pairs}
    for a, b in pairs:
        specs[f"encoder mean: {a} - {b}"] = {f"{enc}->{m}": s / len(ENCODERS)
                                             for enc in ENCODERS for m, s in ((a, 1.0), (b, -1.0))}
    return list(specs), np.array([[s.get(k, 0.0) for k in labels] for s in specs.values()]).T


# Part 2: replays


def replay_a21(rows, emo, cid, sid, y, reps):
    P, labels = cols_a21(rows)
    names, W = weights(labels, A21_PAIRS)
    out, keep = [], {}
    for sname, m in {"all systems": np.ones(len(rows), bool),
                     "no sys010": (rows["system"] != "sys010").to_numpy()}.items():
        obs, _, _ = p1.metrics(y[m], P[m], cid[m], emo[m])
        bt, und = p1.boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(SEED))
        if sname == "all systems":
            keep["R_target"] = (bt["R_target"], labels)
        for metric, pairs in [("R_target", [("INT", "U+E"), ("T", "U+E"), ("INT", "T")]),
                              ("macro-cell SRCC", [("INT", "U+E")])]:
            if metric == "macro-cell SRCC" and sname != "all systems":
                continue
            D, o = bt[metric] @ W, obs[metric] @ W
            for a, b in pairs:
                for who in ENCODERS + ["encoder mean"]:
                    name = f"{who}: {a} - {b}"
                    j = names.index(name)
                    out.append(record("A21", "evaluation", f"{metric}, {sname}", who, f"{a} - {b}", o[j],
                                      D[:, j], P2 / "contrasts.csv", analysis=metric, subset=sname,
                                      contrast=name))
        out[-1]["undefined"] = und
    return out, keep


def replay_a26_a27(rows, emo, cid, sid, y, reps):
    P, labels = cols_a26(rows)
    pairs = [a26.PRIMARY] + a26.SECONDARY
    names, W = weights(labels, pairs)
    out, keep = [], {}
    for sname, m in {"all systems": np.ones(len(rows), bool),
                     "no sys012": (rows["system"] != "sys012").to_numpy()}.items():
        obs, _, _ = p1.metrics(y[m], P[m], cid[m], emo[m])
        bt, und = p1.boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(SEED))
        D, o = bt["R_target"] @ W, obs["R_target"] @ W
        for a, b in pairs:
            for who in ENCODERS + ["encoder mean"]:
                name = f"{who}: {a} - {b}"
                j = names.index(name)
                out.append(record("A26", "development", f"R_target, {sname}", who, f"{a} - {b}", o[j], D[:, j],
                                  A26D / "contrasts.csv", analysis="R_target", subset=sname, contrast=name))
        if sname == "all systems":
            keep["R_target"] = (bt["R_target"], labels)
            # A27 block 2: the macro-cell view, from this very stream (same rows, columns and seed)
            W27 = a27_weights(labels)
            D27, o27 = bt["macro-cell SRCC"] @ W27, obs["macro-cell SRCC"] @ W27
            for j, who in enumerate(ENCODERS + ["encoder mean"]):
                out.append(record("A27", "development", "macro-cell SRCC, all systems", who, "INT - U+E", o27[j],
                                  D27[:, j], A27D / "results" / "b2_con.csv", partition="development",
                                  view="all systems (macro-cell", who=who, contrast="INT - U+E"))
        out[-1]["undefined"] = und
    return out, keep


def a27_weights(labels):
    """A27's `weights`: INT - (U+E) for each encoder, then the mean of the two weight vectors."""
    w27 = []
    for enc in ENCODERS:
        w = np.zeros(len(labels))
        w[labels.index(f"{enc}->INT")], w[labels.index(f"{enc}->U+E")] = 1.0, -1.0
        w27.append(w)
    w27.append(np.mean(w27, 0))
    return np.array(w27).T


def replay_a27_block1(part, rows, emo, cid, sid, y, reps):
    """A28 addition 1: A27's block 1, the unseen-system subsets, as `tds_a27.block1` ran them."""
    P, labels = cols_a27(part, rows)
    W27 = a27_weights(labels)
    dom = DOMINANT[part]
    unseen = sorted(set(rows["system"]) - set(p1.load_rows()[0]["system"]))
    out = []
    for sname, members in {"all unseen systems": unseen, f"{dom} alone": [dom],
                           "other unseen systems": [s for s in unseen if s != dom]}.items():
        m = rows["system"].isin(members).to_numpy()
        obs, _, _ = p1.metrics(y[m], P[m], cid[m], emo[m])
        bt, und = p1.boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(SEED))
        D, o = bt["R_target"] @ W27, obs["R_target"] @ W27
        for j, who in enumerate(ENCODERS + ["encoder mean"]):
            out.append(record("A27", part, f"R_target, {sname}", who, "INT - U+E", o[j], D[:, j],
                              A27D / "results" / "b1_con.csv", partition=part, subset=sname, who=who,
                              contrast="INT - U+E"))
        out[-1]["undefined"] = und
    return out


def replay_a25_vm(rows, emo, cid, sid, y, reps):
    P, ix = cols_a25("voicemos", rows)
    obs, _, _ = p1.metrics(y, P, cid, emo)
    bt, und = p1.boot(y, P, cid, sid, emo, reps, np.random.RandomState(SEED))
    O, B = obs["R_target"], bt["R_target"]
    do = [O[ix[(enc, "T")]] - O[ix[(enc, "REC-L")]] for enc in ENCODERS]
    db = [B[:, ix[(enc, "T")]] - B[:, ix[(enc, "REC-L")]] for enc in ENCODERS]
    out = []
    for who, o, d in list(zip(ENCODERS, do, db)) + [("encoder mean", np.mean(do), np.mean(db, 0))]:
        out.append(record("A25.1", "evaluation", "R_target, all systems", who, "T - REC-L", o, d,
                          FIN / "results" / "a25_scores.csv", part="A25.1", corpus="voicemos",
                          view="R_target, all systems", who=who, contrast="T - REC-L"))
    out[-1]["undefined"] = und
    return out


def replay_acted(corpus, lab, e, fold, actor, names, y, reps):
    K, out = len(names), []
    # A22: inside folds (fold_boot) and pooled (actor_boot), with A22's columns
    P, labels = cols_a22(corpus, lab)
    col = {k: i for i, k in enumerate(labels)}
    g = {"emotion": (e, K, X.FOLD_MIN_N)}
    R0, E0 = X.by_fold(y, P, g, fold)["emotion"]
    RB, EB = X.fold_boot(y, P, g, actor, fold, reps, np.random.RandomState(SEED))["emotion"]
    Rp, Ep = X.per_group(y, P, e, K, X.EMO_MIN_N)
    RpB, EpB = X.actor_boot(y, P, {"emotion": (e, K, X.EMO_MIN_N)}, actor, reps,
                            np.random.RandomState(SEED))["emotion"]
    views = [("R_target", R0, E0, RB, EB, X.fold_paired)]
    if corpus == "ravdess":
        views.append(("R_target pooled out-of-fold", Rp, Ep, RpB, EpB, X.paired))
    for view, Ro, Eo, Rb, Eb, fn in views:
        ds_obs, ds_boot = [], []
        for enc in ENCODERS:
            ia, ib = col[f"{enc}->INT"], col[f"{enc}->U+E"]
            ds_obs.append(float(fn(Ro, Eo, ia, ib, None)))
            ds_boot.append(fn(Rb, Eb, ia, ib, None))
        for who, o, d in list(zip(ENCODERS, ds_obs, ds_boot)) + [
                ("encoder mean", float(np.mean(ds_obs)), np.mean(ds_boot, 0))]:
            out.append(record("A22", corpus, view, who, "INT - U+E", o, d, X.P5 / "contrasts.csv",
                              corpus=corpus, view=view, who=who, contrast="INT - U+E"))
    # A23: within actor, with A23's columns
    P8, ix = cols_linear(corpus, lab)
    cell = np.array([f"{a}|{k}" for a, k in zip(actor, e)])
    Rw, Ew = A.within_actor(y, P8, e, cell, K)
    RwB, EwB = A.within_actor_boot(y, P8, e, actor, K, reps, np.random.RandomState(SEED))
    obs, bt = [], []
    for enc in ENCODERS:
        obs.append(float(X.paired(Rw, Ew, ix[(enc, "INT")], ix[(enc, "U+E")], None)))
        bt.append(X.paired(RwB, EwB, ix[(enc, "INT")], ix[(enc, "U+E")], None))
    for who, o, d in list(zip(ENCODERS, obs, bt)) + [("encoder mean", np.mean(obs), np.mean(bt, 0))]:
        out.append(record("A23", corpus, "within actor", who, "INT - U+E", o, d,
                          FIN / "results" / "r1_within.csv", corpus=corpus, view="within actor", who=who,
                          contrast="INT - U+E"))
    # A25.1: T - REC-L inside folds, with A25's columns
    P16, ix25 = cols_a25(corpus, lab)
    R0, E0 = X.by_fold(y, P16, g, fold)["emotion"]
    RB, EB = X.fold_boot(y, P16, g, actor, fold, reps, np.random.RandomState(SEED))["emotion"]
    obs, bt = [], []
    for enc in ENCODERS:
        obs.append(float(X.fold_paired(R0, E0, ix25[(enc, "T")], ix25[(enc, "REC-L")], None)))
        bt.append(X.fold_paired(RB, EB, ix25[(enc, "T")], ix25[(enc, "REC-L")], None))
    for who, o, d in list(zip(ENCODERS, obs, bt)) + [("encoder mean", np.mean(obs), np.mean(bt, 0))]:
        out.append(record("A25.1", corpus, "fold-wise", who, "T - REC-L", o, d,
                          FIN / "results" / "a25_scores.csv", part="A25.1", corpus=corpus, view="fold-wise",
                          who=who, contrast="T - REC-L"))
    return out


# Part 3: conventional metrics


def part3(part, rows, emo, cid, sid, y, reps, keep):
    P, labels = cols_part3(part, rows)
    obs, und, _ = p1.metrics(y, P, cid, emo)
    err = P - y[:, None]
    value = {"R_target": obs["R_target"], "SRCC": obs["pooled SRCC"],
             "MAE": np.abs(err).mean(0), "RMSE": np.sqrt((err ** 2).mean(0))}
    # an independent recomputation with scipy and plain arithmetic
    ref = {"R_target": [], "SRCC": [], "MAE": [], "RMSE": []}
    for j in range(P.shape[1]):
        p = P[:, j]
        ref["SRCC"].append(spearmanr(y, p).statistic)
        rs = [spearmanr(y[emo == k], p[emo == k]).statistic for k in np.unique(emo)
              if (emo == k).sum() >= MIN_SYS_N and len(np.unique(y[emo == k])) > MIN_CELL_U]
        ref["R_target"].append(np.mean(rs))
        ref["MAE"].append(sum(abs(a - b) for a, b in zip(y, p)) / len(y))
        ref["RMSE"].append(np.sqrt(np.dot(p - y, p - y) / len(y)))
    worst = max(float(np.max(np.abs(np.asarray(ref[k]) - value[k]))) for k in value)
    check(f"{part}: R_target, SRCC, MAE and RMSE agree with an independent scipy/numpy computation",
          worst <= GATE_TOL, f"max |difference| {worst:.1e}")
    dom = (rows["system"] == DOMINANT[part]).to_numpy()
    n_dom = int(dom.sum())
    rep = {k: np.empty((reps, P.shape[1])) for k in value}
    draws = np.empty(reps, int)
    for b, (idx, _) in enumerate(A.vm_resamples(sid, cid, reps, np.random.RandomState(SEED))):
        yy, PP = y[idx], P[idx]
        rep["R_target"][b] = p1.grouped(yy, PP, emo[idx], MIN_SYS_N)[0]
        rep["SRCC"][b] = p1.rank_corr(yy, PP)
        e2 = PP - yy[:, None]
        rep["MAE"][b], rep["RMSE"][b] = np.abs(e2).mean(0), np.sqrt((e2 ** 2).mean(0))
        draws[b] = int(dom[idx].sum()) // n_dom
    # the generator must consume the stream exactly as `boot`: same R_target in every replicate
    B0, lab0 = keep["R_target"]
    common = [lab for lab in labels if lab in lab0]
    worst = float(np.nanmax(np.abs(rep["R_target"][:, [labels.index(c) for c in common]]
                                   - B0[:, [lab0.index(c) for c in common]])))
    check(f"{part}: the resample generator reproduces boot's R_target in all {reps} replicates "
          f"({len(common)} shared columns)", worst <= GATE_TOL, f"max |difference| {worst:.1e}")
    rows_out, cons = [], []
    for k in value:
        for who in ENCODERS + ["encoder mean"]:
            for m in LINEAR:
                js = [labels.index(f"{enc}->{m}") for enc in (ENCODERS if who == "encoder mean" else [who])]
                v, r = np.mean(value[k][js]), rep[k][:, js].mean(1)
                rows_out.append({"partition": part, "encoder": who, "model": m, "metric": k, "n": len(y),
                                 "value": float(v), "boot_sd": float(np.std(r[np.isfinite(r)], ddof=1))})
            ja = [labels.index(f"{enc}->INT") for enc in (ENCODERS if who == "encoder mean" else [who])]
            jb = [labels.index(f"{enc}->U+E") for enc in (ENCODERS if who == "encoder mean" else [who])]
            o = float(np.mean(value[k][ja] - value[k][jb]))
            d = (rep[k][:, ja] - rep[k][:, jb]).mean(1)
            mean, lo, hi, frac, n = interval(d)
            cons.append({"partition": part, "who": who, "metric": k, "contrast": "INT - U+E", "observed": o,
                         "boot_mean": mean, "boot_sd": float(np.std(d[np.isfinite(d)], ddof=1)),
                         "lo95": lo, "hi95": hi, "frac_positive": frac, "valid_reps": n})
    return pd.DataFrame(rows_out), pd.DataFrame(cons), draws, value, labels


def gate(rec):
    """Every replayed row against its archived row within GATE_TOL; valid replicate counts must be equal."""
    rows = []
    for r in rec:
        a = r["archived"]
        mean, lo, hi, frac, n = interval(r["boot"]) if np.isfinite(r["boot"]).any() else (np.nan,) * 4 + (0,)
        diffs = {"observed": abs(r["observed"] - float(a["observed"])), "lo95": abs(lo - float(a["lo95"])),
                 "hi95": abs(hi - float(a["hi95"])), "frac_positive": abs(frac - float(a["frac_positive"]))}
        if "boot_mean" in a.index and pd.notna(a["boot_mean"]):
            diffs["boot_mean"] = abs(mean - float(a["boot_mean"]))
        worst = max(diffs.values())
        same_n = int(n) == int(a["valid_reps"])
        d = r["boot"][np.isfinite(r["boot"])]
        rows.append({"analysis": r["analysis"], "place": r["place"], "view": r["view"], "who": r["who"],
                     "contrast": r["contrast"], "source": r["source"], "observed": r["observed"],
                     "boot_mean": mean, "boot_sd": float(np.std(d, ddof=1)) if len(d) > 1 else np.nan,
                     "lo95": lo, "hi95": hi, "frac_positive": frac, "valid_reps": int(n),
                     "asymmetry": (hi - r["observed"]) / (r["observed"] - lo) if r["observed"] != lo else np.nan,
                     "gate_max_abs_diff": worst, "gate_valid_reps_equal": same_n,
                     "gate_pass": bool(worst <= GATE_TOL and same_n)})
    return pd.DataFrame(rows)


def letter_sources():
    lv = pd.read_csv(LETTER)
    keys = set(lv["source"])
    for path, subset in [(P2 / "contrasts.csv", "no sys010"), (A26D / "contrasts.csv", "no sys012")]:
        for enc in ENCODERS:
            keys.add(archived(path, analysis="R_target", subset=subset, contrast=f"{enc}: INT - U+E")[0])
    for part, dom in DOMINANT.items():                                         # addition 1
        for subset in ["all unseen systems", f"{dom} alone"]:
            keys.add(archived(A27D / "results" / "b1_con.csv", partition=part, subset=subset,
                              who="encoder mean", contrast="INT - U+E")[0])
    return keys


def mixture(part, draws, rec):
    view = "R_target, all systems"
    analysis = "A21" if part == "evaluation" else "A26"
    r = next(x for x in rec if x["analysis"] == analysis and x["view"] == view
             and x["who"] == "encoder mean" and x["contrast"] == "INT - U+E")
    stage0 = pd.read_csv(REV / "results" / f"draw_counts_{part}_{DOMINANT[part]}.csv")
    check(f"{part}: per-replicate {DOMINANT[part]} draw counts equal Stage 0's label-free counts",
          bool((stage0["draws_of_dominant"].to_numpy() == draws).all()), f"{len(draws)} replicates")
    out = []
    for label, m in [("0", draws == 0), ("1", draws == 1), ("2 or more", draws >= 2), ("all", draws >= 0)]:
        d = r["boot"][m]
        d = d[np.isfinite(d)]
        out.append({"partition": part, "dominant": DOMINANT[part], "draws": label, "replicates": len(d),
                    "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "min": float(d.min()),
                    "max": float(d.max()), "full_sample_estimate": r["observed"]})
    return out


def compute(labels_for, reps, folder, mode):
    folder.mkdir(parents=True, exist_ok=True)
    t0, rec, metrics, contrasts, mix = time.time(), [], [], [], []
    for part in ["evaluation", "development"]:
        rows, emo, cid, sid = vm_rows(part)
        y = labels_for(part, rows)
        if part == "evaluation":
            r21, keep = replay_a21(rows, emo, cid, sid, y, reps)
            rec += r21 + replay_a25_vm(rows, emo, cid, sid, y, reps)
        else:
            r26, keep = replay_a26_a27(rows, emo, cid, sid, y, reps)
            rec += r26
        rec += replay_a27_block1(part, rows, emo, cid, sid, y, reps)          # addition 1
        m, c, draws, value, labels = part3(part, rows, emo, cid, sid, y, reps, keep)
        metrics.append(m)
        contrasts.append(c)
        if reps == REPS:
            mix += mixture(part, draws, rec)
        if mode == "score":
            saved = (pd.read_csv(P2 / "scores.csv").query("subset == 'all systems' and metric == 'R_target'")
                     .set_index(["encoder", "model"])["value"] if part == "evaluation" else
                     pd.read_csv(A26D / "scores.csv").query("subset == 'all systems'")
                     .set_index(["encoder", "model"])["R_target"])
            worst = max(abs(value["R_target"][labels.index(f"{e}->{mm}")] - saved[(e, mm)])
                        for (e, mm) in saved.index if f"{e}->{mm}" in labels)
            check(f"{part}: every archived R_target of the four read-outs is reproduced", worst <= GATE_TOL,
                  f"max |difference| {worst:.1e}")
        print(f"  {part} done ({time.time() - t0:.0f} s)", flush=True)
    for corpus in CORPORA:
        lab, e, fold, actor, names = acted_rows(corpus)
        rec += replay_acted(corpus, lab, e, fold, actor, names, labels_for(corpus, lab), reps)
        print(f"  {corpus} done ({time.time() - t0:.0f} s)", flush=True)
    g = gate(rec)
    g["in_letter"] = g["source"].isin(letter_sources())
    und = sum(r.get("undefined", 0) for r in rec)
    return g, rec, pd.concat(metrics, ignore_index=True), pd.concat(contrasts, ignore_index=True), \
        pd.DataFrame(mix), und, time.time() - t0


def write_outputs(folder, prefix, g, rec, metrics, contrasts, mix):
    g.to_csv(folder / f"{prefix}bootstrap_sd.csv", index=False, float_format="%.17g")
    np.savez_compressed(folder / f"{prefix}bootstrap_contrasts.npz",
                        **{f"{r['analysis']}|{r['place']}|{r['view']}|{r['who']}|{r['contrast']}": r["boot"]
                           for r in rec})
    wide = metrics.pivot_table(index=["partition", "encoder", "model", "n"], columns="metric",
                               values=["value", "boot_sd"], sort=False)
    wide.columns = [m if s == "value" else f"{m}_boot_sd" for s, m in wide.columns]
    wide = wide.reset_index()[["partition", "encoder", "model", "n", "R_target", "R_target_boot_sd", "SRCC",
                               "SRCC_boot_sd", "MAE", "MAE_boot_sd", "RMSE", "RMSE_boot_sd"]]
    wide["original_scale_verified"] = True
    wide["metric_status"] = ("R_target: primary metric of A21/A26; SRCC, MAE, RMSE: computed during revision, "
                             "after the primary within-target contrast, penalties selected by training-fold R_target")
    wide.to_csv(folder / f"{prefix}metrics_revision.csv", index=False, float_format="%.17g")
    contrasts.to_csv(folder / f"{prefix}metrics_contrasts_revision.csv", index=False, float_format="%.17g")
    if len(mix):
        mix.to_csv(folder / f"{prefix}mixture.csv", index=False, float_format="%.17g")


def run_freeze():
    """Appends each frozen entry (the protocol, then addition 1) that the log does not hold yet."""
    require_frozen()
    for entry in (PROTOCOL, ADDITION1):
        text = entry.read_text(encoding="utf-8")
        if "Status: FROZEN" not in text:
            sys.exit(f"refused: {rel(entry)} is not frozen")
        if text.splitlines()[0].encode("utf-8") in LOG.read_bytes():
            print(f"already in the log: {rel(entry)}")
            continue
        append_log(text)
        print(f"appended {rel(entry)} to {rel(LOG)}")


def run_predict():
    require_frozen()
    PREDS.mkdir(parents=True, exist_ok=True)
    _, ev = p1.load_rows()
    dv = a26.dev_rows()
    rows = []
    for enc in ENCODERS:
        state = a26.fitted(enc)
        cfg, pipe, fit, sel = state
        X_ev = pipe(a26.layer_of(a26.A21_FEAT / f"{enc}_eval.npy", cfg))
        X_dv = pipe(a26.layer_of(a26.FEATS / f"{enc}_dev.npy", cfg))
        saved_ev = pd.read_csv(a26.A21_PRED / f"{enc}_preds.csv")
        saved_dv = pd.read_csv(a26.PRED / f"{enc}_dev_preds.csv")
        same_ids(saved_ev["wav_id"], ev["wav_id"], f"A21 {enc}")
        same_ids(saved_dv["wav_id"], dv["wav_id"], f"A26 {enc}")
        for part, Xn, frame, saved, models in [("evaluation", X_ev, ev, saved_ev, LINEAR),
                                               ("development", X_dv, dv, saved_dv, a26.MODELS)]:
            for m in models:
                mine = fit.predict(m, float(sel.at[m, "lambda_w"]), float(sel.at[m, "lambda_delta"]), Xn,
                                   p1.emo_codes(frame))
                diff = float(np.abs(mine - saved[m].to_numpy(np.float64)).max())
                rows.append({"encoder": enc, "partition": part, "read-out": m, "max_abs_diff": diff})
                check(f"{enc} {part} {m}: the refitted read-out reproduces the saved predictions", diff <= PART1_TOL,
                      f"max |difference| {diff:.1e}")
        u = fit.predict("U", float(sel.at["U", "lambda_w"]), np.nan, X_dv, p1.emo_codes(dv))
        pd.DataFrame({"wav_id": dv["wav_id"], "U": u}).to_csv(PREDS / f"{enc}_dev_U.csv", index=False)
        note(f"{enc}: U predicted for {len(u):,} development rows at alpha = {float(sel.at['U', 'lambda_w']):g}; "
             f"mean {u.mean():.3f}, SD {u.std(ddof=1):.3f}, range {u.min():.3f} to {u.max():.3f}")
    L = ["# A28 Part 1: U on the development partition\n",
         "Generated by `src/tds_a28.py predict`. No evaluation or development label was read.\n",
         "The refitted state must reproduce A21's saved evaluation predictions and A26's saved development "
         f"predictions within {PART1_TOL:g} before U's development predictions are written.\n",
         "| encoder | partition | read-out | max abs difference |", "|---|---|---|---|",
         *[f"| {r['encoder']} | {r['partition']} | {r['read-out']} | {r['max_abs_diff']:.1e} |" for r in rows],
         "", *lines, "", "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED") + "**"]
    (PREDS / "predict_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def run_synthetic(reps, folder):
    require_frozen()
    if not all((PREDS / f"{enc}_dev_U.csv").exists() for enc in ENCODERS):
        sys.exit("refused: run `predict` first")
    g, rec, metrics, contrasts, mix, und, secs = compute(lambda name, rows: synthetic_labels(name, len(rows)),
                                                         reps, folder, "dryrun")
    rejected = int((~g["gate_pass"]).sum())
    check(f"negative control: the replay gate rejects the synthetic replay of every row", rejected == len(g),
          f"{rejected} of {len(g)} rows rejected")
    if reps == REPS:
        check("every replayed row has 4,000 valid replicates on the synthetic labels",
              bool((g["valid_reps"] == REPS).all()), f"minimum {int(g['valid_reps'].min())}")
    excl = int(((g["lo95"] > 0) | (g["hi95"] < 0)).sum())
    note(f"under the null, {excl} of {len(g)} replayed intervals exclude zero; undefined correlations "
         f"in the VoiceMOS replays: {und}; run time {secs:.0f} s at B = {reps}")
    write_outputs(folder, "dryrun_", g, rec, metrics, contrasts, mix)
    prim = g[(g.analysis == "A21") & (g.view == "R_target, all systems") & (g.who == "encoder mean")
             & (g.contrast == "INT - U+E")].iloc[0]
    L = [f"# A28 dry run on synthetic labels (B = {reps})\n",
         "Generated by `src/tds_a28.py`. No real evaluation, development or acted-corpus label was read: VoiceMOS "
         "labels are drawn with replacement from the training EMOS means (seeds 28 and 29), acted-corpus rates "
         "are k/10 with k ~ Binomial(10, 0.6) (seeds 30 and 31).\n",
         f"Example, evaluation INT - (U+E), encoder mean: {prim.observed:+.4f}, bootstrap SD {prim.boot_sd:.4f}, "
         f"interval [{prim.lo95:+.4f}, {prim.hi95:+.4f}] (synthetic; it must not match the archive).\n",
         f"Replayed rows: {len(g)}; rows the letter uses: {int(g.in_letter.sum())}.\n", *lines, "",
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails)) + "**"]
    (folder / "DRYRUN_A28.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def hashed_files():
    files = [PROTOCOL, ADDITION1, ROOT / "src" / "tds_a28.py", A27D / "results" / "b1_con.csv",
             *[ROOT / "src" / f for f in ("tds_phase1.py", "tds_phase2.py", "tds_external.py", "tds_a23.py",
                                         "tds_a26.py", "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")],
             PROBE / "train_rows.csv", PROBE / "eval_rows.csv", A26D / "dev_rows.csv", DEV_LABELS,
             *[X.P3 / "labels" / f"labels_{c}.csv" for c in CORPORA],
             P2 / "pipeline.json", P2 / "linear_selected.csv", P2 / "contrasts.csv", P2 / "scores.csv",
             A26D / "contrasts.csv", A26D / "scores.csv", X.P5 / "contrasts.csv",
             FIN / "results" / "r1_within.csv", FIN / "results" / "a25_scores.csv", A27D / "results" / "b2_con.csv",
             LETTER, *[REV / "results" / f"draw_counts_{p}_{d}.csv" for p, d in DOMINANT.items()]]
    for enc in ENCODERS:
        files += [P2 / "preds" / f"{enc}_preds.csv", A26D / "preds" / f"{enc}_dev_preds.csv",
                  PREDS / f"{enc}_dev_U.csv", TDS / "frozen_feats" / f"{enc}_train.npy",
                  TDS / "frozen_feats" / f"{enc}_eval.npy", A26D / "frozen_feats" / f"{enc}_dev.npy"]
        for name in ["voicemos"] + CORPORA:
            files += [FIN / "preds" / f"rec_{name}_{enc}.csv", A25D / "preds" / f"recl_{name}_{enc}.csv"]
        for c in CORPORA:
            files += [X.P4 / "preds" / f"{c}_{enc}_{f}.csv" for f in ("linear", "nl")]
    files += [A25D / "preds" / f"egemaps_{n}_linear.csv" for n in ["voicemos"] + CORPORA]
    files += [X.P4 / "e2v" / f"probs_{c}.csv" for c in CORPORA]
    files += [PREDS / "predict_check.md", *sorted(DRY.glob("*"))]
    return files


def run_hash():
    require_frozen()
    if not (DRY / "DRYRUN_A28.md").exists() or "ALL CHECKS PASSED" not in (DRY / "DRYRUN_A28.md").read_text("utf-8"):
        sys.exit("refused: the B = 4000 dry run has not passed")
    table = {rel(p): sha256(p) for p in hashed_files()}
    if table[rel(DEV_LABELS)] != DEV_LABELS_SHA:
        sys.exit("refused: the development label file differs from A26's pin")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    HASHES_JSON.write_text(json.dumps(table, indent=1), encoding="utf-8")
    L = [f"## A28 hashes, written {stamp} before `score`\n",
         f"SHA-256 of the {len(table)} files A28's `score` reads or rests on: the protocol and its addition 1, the scorer and the original "
         "modules it imports, rows and label files (the development file as bytes only; it equals A26's pin), "
         "predictions, frozen features, archived results, Stage 0's draw counts and letter values, Part 1's output "
         "and the B = 4000 dry run. `score` refuses if any of them changes. A smoke run at B = 50 on the same "
         "synthetic labels checked the code before the dry run; it is not hashed.\n",
         "| file | SHA-256 |", "|---|---|", *[f"| `{k}` | `{v}` |" for k, v in table.items()]]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    append_log("\n".join(L))
    print(f"hashed {len(table)} files; wrote {rel(HASHES_MD)} and appended it to the amendment log")


def run_score(before_audit):
    require_frozen()
    if LOCK.exists():
        sys.exit(f"refused: {rel(LOCK)} exists; A28's score runs once")
    if not HASHES_JSON.exists():
        sys.exit("refused: run `hash` first")
    status = AUDIT_FORM.read_text(encoding="utf-8")
    if "Status: NOT STARTED" in status and not before_audit:
        sys.exit("refused: the human audit form says NOT STARTED; A28 scores after the audit "
                 "(or pass --before-audit, which the outcome records)")
    table = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    changed = [k for k, v in table.items() if sha256(ROOT / k) != v]
    if changed:
        sys.exit(f"refused: {len(changed)} hashed files changed: {changed[:5]}")
    LOCK.write_text(f"A28 score started {time.strftime('%Y-%m-%d %H:%M:%S')}; before audit: {before_audit}\n",
                    encoding="utf-8")
    RESULTS.mkdir(parents=True, exist_ok=True)
    g, rec, metrics, contrasts, mix, und, secs = compute(real_labels, REPS, RESULTS, "score")
    failed = g[~g["gate_pass"]]
    check("replay gate: every replayed row returns its archived interval", failed.empty,
          f"{len(g) - len(failed)} of {len(g)} rows; worst |difference| {g['gate_max_abs_diff'].max():.1e}")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    if failed.empty and not fails:
        write_outputs(RESULTS, "", g, rec, metrics, contrasts, mix)
    else:
        failed.to_csv(RESULTS / "gate_failure.csv", index=False, float_format="%.17g")
    write_results(g, metrics, contrasts, mix, und, secs, before_audit, stamp)
    return 1 if fails else 0


def write_results(g, metrics, contrasts, mix, und, secs, before_audit, stamp):
    ok = not fails
    L = [f"## A28 outcome -- {stamp}\n",
         f"`src/tds_a28.py score` ran once ({secs:.0f} s; before the human audit: {before_audit}). "
         f"{'Every' if ok else 'NOT every'} check passed.\n", *lines, ""]
    if ok:
        show = g[g.in_letter]
        L += ["Rows the letter uses: full-sample estimate (paired bootstrap SD), with the archived interval kept "
              "for the record.\n", "| analysis | place | view | who | contrast | estimate | bootstrap SD | archived 95% |",
              "|---|---|---|---|---|---|---|---|",
              *[f"| {r.analysis} | {r.place} | {r.view} | {r.who} | {r.contrast} | {r.observed:+.4f} | {r.boot_sd:.4f} "
                f"| [{r.lo95:+.4f}, {r.hi95:+.4f}] |" for r in show.itertuples()], "",
              "Conventional metrics, encoder means (bootstrap SD): `outputs/revision/a28/results/metrics_revision.csv`; "
              "mixture by dominant-system draws: `mixture.csv`.\n"]
    text = "\n".join(L)
    (RESULTS / "A28_RESULTS.md").write_text(text + "\n", encoding="utf-8")
    append_log(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "predict", "smoke", "dryrun", "hash", "score"])
    ap.add_argument("--before-audit", action="store_true")
    a = ap.parse_args()
    if a.cmd == "freeze":
        return run_freeze()
    if a.cmd == "predict":
        return run_predict()
    if a.cmd == "smoke":
        return run_synthetic(50, SMOKE)
    if a.cmd == "dryrun":
        return run_synthetic(REPS, DRY)
    if a.cmd == "hash":
        return run_hash()
    return run_score(a.before_audit)


if __name__ == "__main__":
    sys.exit(main())
