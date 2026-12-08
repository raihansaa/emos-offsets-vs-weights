"""Frozen-trunk EMOS probes on the evaluation trunks (amendment A6).

Ridge probes fitted on the labelled training utterances and applied to the 2,731 evaluation utterances:

    U          one direction, one intercept
    T          one direction and intercept per target emotion
    T-offset   U's direction and alpha plus a per-emotion intercept; must equal U within system x emotion cells

Features: `head` (256-d shared-head output, primary) and `pool` (1536-d pooled trunk output), standardised with
training-row statistics.

    python src/spl_probe.py dump --ckpt "checkpoints/spl_eval_*.pt"   # GPU, ~18 min
    python src/spl_probe.py fit                                       # CPU, ~6 min
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader

from predict_eval_raw import load_eval_inputs
from train import EMOTIONS, Model, VMC, collate

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "outputs" / "spl" / "probe_feats"
OUT = ROOT / "outputs" / "spl"
PRED = OUT / "eval_preds"
PPRED = OUT / "probe_preds"
DEFAULT_TRUNK = ROOT / "work" / "models" / "wavlm-base-plus"
N_TRAIN, N_EVAL = 12746, 2731
# not "z": that name belongs to the z-scored EMOS labels of normalized C
FEATURES = ["head", "pool"]
PROBES = ["U", "T", "T-offset"]
ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
# a system x emotion cell is about a fifth of a system (train.py uses n > 30 per system)
MIN_SYS_N, MIN_CELL_N = 30, 20
MIN_EMO_ROWS = 20


def srcc(a, b):
    return float(spearmanr(a, b).statistic)


def load_train_inputs():
    """The labelled training pool, filtered exactly as train.py filters it; the row count is asserted."""
    df = pd.read_csv(ROOT / "work" / "utt_table.csv")
    utmos = pd.read_csv(ROOT / "work" / "utmos" / "qmos.csv")
    df = df.merge(utmos, on="wav_id").query("has_labels and wav_exists")
    index = pd.read_csv(ROOT / "work" / "wav16k_index.csv")
    df = df[df["wav_id"].isin(set(index["wav_id"]))].reset_index(drop=True)
    if len(df) != N_TRAIN:
        raise SystemExit(f"training pool is {len(df)} rows, expected {N_TRAIN} -- the "
                         "probe would not be fitted on the rows the trunk saw")
    wav = np.load(ROOT / "work" / "wav16k.npy", mmap_mode="r")
    ids = (ROOT / "work" / "emotion2vec" / "emb_ids.txt").read_text("utf-8").split()
    emb = np.load(ROOT / "work" / "emotion2vec" / "emb.npy")
    return df, wav, index, emb, {w: i for i, w in enumerate(ids)}


def rows_frame(df):
    return df[["wav_id", "system", "target_emotion", "eMOS_mean"]].copy()


def forward_features(model, df, wav, index, emb, emb_idx, max_s, device, bs):
    """One forward pass, capturing the pooled trunk and shared-head outputs with hooks (train.py is unchanged)."""
    ds = VMC(df, wav, index, emb, emb_idx, max_s)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate)
    buf = {"pool": [], "head": []}
    h = [model.pool.register_forward_hook(
             lambda m, i, o: buf["pool"].append(o.detach().float().cpu())),
         model.head.register_forward_hook(
             lambda m, i, o: buf["head"].append(o.detach().float().cpu()))]
    try:
        with torch.no_grad():
            for n, b in enumerate(dl, 1):
                with torch.autocast("cuda", dtype=torch.float16,
                                    enabled=device == "cuda"):
                    model(b["x"].to(device), b["mask"].to(device),
                          b["emb"].to(device), b["utmos"].to(device))
                if n % 200 == 0:
                    print(f"    {min(n * bs, len(ds))}/{len(ds)}", flush=True)
    finally:
        for x in h:
            x.remove()
    out = {k: torch.cat(v).numpy().astype(np.float16) for k, v in buf.items()}
    for k, v in out.items():
        if len(v) != len(df):
            raise SystemExit(f"{k}: {len(v)} feature rows for {len(df)} utterances")
    return out


def dump(ckpt_path, splits, trunk, device, bs, force):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    tag = a.get("tag", Path(ckpt_path).stem)
    want = [f"{tag}_{s}_{f}.npy" for s in splits for f in FEATURES]
    if not force and all((FEAT / w).exists() for w in want):
        print(f"[skip] {tag} -- features already dumped")
        return
    emb_dim = splits["eval"][3].shape[1]
    model = Model(str(trunk), emb_dim, a.get("freeze_layers", 0),
                  lora_r=a.get("lora_r", 0), lora_alpha=a.get("lora_alpha", 32),
                  lora_from=a.get("lora_from_layer", 0),
                  cond_head=a.get("objective") == "cond_reg").to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"[{tag}] objective={a.get('objective')} seed={a.get('seed')} "
          f"epoch={ck.get('epoch')}")
    for name, (df, wav, index, emb, emb_idx) in splits.items():
        print(f"  {name}: {len(df)} utterances", flush=True)
        f = forward_features(model, df, wav, index, emb, emb_idx,
                             a.get("max_s", 6.0), device, bs)
        for k, v in f.items():
            np.save(FEAT / f"{tag}_{name}_{k}.npy", v)
        print("  " + name + ": wrote "
              + ", ".join(f"{k} {v.shape}" for k, v in f.items()))
    del model
    if device == "cuda":
        torch.cuda.empty_cache()


class RidgeFit:
    """Ridge for every alpha from one eigendecomposition of the centred Gram matrix; the intercept is unpenalised."""

    def __init__(self, X, y):
        self.mx = X.mean(0)
        self.my = float(y.mean())
        Xc = X - self.mx
        yc = y - self.my
        g = (Xc.T @ Xc).astype(np.float64)
        b = (Xc.T @ yc).astype(np.float64)
        self.w, self.V = np.linalg.eigh(g)
        self.Vtb = self.V.T @ b

    def predict(self, Xn, alpha):
        c = self.V @ (self.Vtb / (self.w + alpha))
        return (Xn - self.mx) @ c + self.my


class Probe:
    """One of the three read-out structures, fitted once and evaluated at any alpha."""

    def __init__(self, kind, X, y, e):
        self.kind = kind
        if kind == "T":
            pooled = RidgeFit(X, y)
            self.fs = {}
            for k in range(len(EMOTIONS)):
                s = e == k
                # an emotion with too few rows in a thin fold falls back to the pooled direction
                self.fs[k] = RidgeFit(X[s], y[s]) if s.sum() >= MIN_EMO_ROWS else pooled
        else:
            self.f = RidgeFit(X, y)
            if kind == "T-offset":
                self.X, self.y, self.e = X, y, e

    def predict(self, Xn, en, alpha):
        if self.kind == "U":
            return self.f.predict(Xn, alpha)
        if self.kind == "T-offset":
            r = self.y - self.f.predict(self.X, alpha)
            d = np.array([r[self.e == k].mean() if (self.e == k).sum() else 0.0
                          for k in range(len(EMOTIONS))])
            return self.f.predict(Xn, alpha) + d[en]
        out = np.empty(len(Xn), dtype=np.float64)
        for k, f in self.fs.items():
            s = en == k
            if s.any():
                out[s] = f.predict(Xn[s], alpha)
        return out


def pick_alpha(kind, X, y, e, groups):
    """System-grouped CV on the training rows only; U and T each choose their own alpha."""
    gkf = GroupKFold(n_splits=min(5, len(np.unique(groups))))
    s = {a: [] for a in ALPHAS}
    for tr, te in gkf.split(X, y, groups):
        p = Probe(kind, X[tr], y[tr], e[tr])
        for a in ALPHAS:
            s[a].append(srcc(y[te], p.predict(X[te], e[te], a)))
    return max(ALPHAS, key=lambda a: np.nanmean(s[a]))


def fit_probes(Xtr, ytr, etr, groups, Xev, eev):
    """Fit all three probes on the training rows; return {kind: (alpha, eval predictions)}.

    T-offset reuses U's alpha by definition (A6), so it differs from U only by a per-emotion constant.
    """
    out, alphas = {}, {}
    for kind in PROBES:
        alphas[kind] = (alphas["U"] if kind == "T-offset"
                        else pick_alpha(kind, Xtr, ytr, etr, groups))
        out[kind] = (alphas[kind],
                     Probe(kind, Xtr, ytr, etr).predict(Xev, eev, alphas[kind]))
    return out


def cell_srccs(d, pred, min_cell):
    """SRCC inside every system x target-emotion cell big enough to carry one."""
    t = d.assign(p=pred)
    out = {}
    for key, g in t.groupby(["system", "target_emotion"]):
        if len(g) >= min_cell and g["eMOS_mean"].nunique() > 5:
            out[key] = srcc(g["eMOS_mean"], g["p"])
    return out


def score(d, pred, min_cell=MIN_CELL_N):
    t = d.assign(p=pred)
    emo = [srcc(g["eMOS_mean"], g["p"]) for _, g in t.groupby("target_emotion")
           if len(g) >= MIN_SYS_N and g["eMOS_mean"].nunique() > 5]
    sysr = [srcc(g["eMOS_mean"], g["p"]) for _, g in t.groupby("system")
            if len(g) > MIN_SYS_N and g["eMOS_mean"].nunique() > 5]
    cells = cell_srccs(d, pred, min_cell)
    return {"pooled": srcc(t["eMOS_mean"], t["p"]),
            "macro_emotion": float(np.nanmean(emo)),
            "cell_mean": float(np.nanmean(list(cells.values()))),
            "n_cells": len(cells),
            "within_system": float(np.nanmean(sysr))}


def head_readouts(min_cell):
    """The trained read-outs, for reference beside the probes -- not probe results."""
    cfg = {"C": ("spl_eval_C", "pred_eMOS"), "A": ("spl_eval_A", "rate_target"),
           "D": ("spl_eval_D", "cond_target")}
    rows = []
    for k, (prefix, col) in cfg.items():
        for f in sorted(PRED.glob(f"{prefix}_s*_evalpreds.csv")):
            t = pd.read_csv(f)
            d = t[["system", "target_emotion", "true_eMOS"]].rename(
                columns={"true_eMOS": "eMOS_mean"})
            r = score(d, t[col].to_numpy(), min_cell)
            r.update({"config": k, "feature": "-", "probe": "trained head",
                      "seed": int(t["seed"].iloc[0]), "alpha": np.nan})
            rows.append(r)
    return rows


def fit_all(min_cell):
    for f in ["train_rows.csv", "eval_rows.csv"]:
        if not (FEAT / f).exists():
            raise SystemExit(f"{FEAT / f} missing -- run `python src/spl_probe.py dump`")
    tr_rows = pd.read_csv(FEAT / "train_rows.csv")
    ev_rows = pd.read_csv(FEAT / "eval_rows.csv")
    tags = sorted({p.name.split("_train_")[0] for p in FEAT.glob("*_train_head.npy")})
    if not tags:
        raise SystemExit(f"no dumped features in {FEAT} -- run `dump` first")
    print(f"tags: {', '.join(tags)}")
    print(f"{len(tr_rows)} training rows fitted, {len(ev_rows)} evaluation rows scored")

    etr = np.array([EMOTIONS.index(x) for x in tr_rows["target_emotion"]])
    eev = np.array([EMOTIONS.index(x) for x in ev_rows["target_emotion"]])
    ytr = tr_rows["eMOS_mean"].to_numpy(np.float64)
    groups = tr_rows["system"].to_numpy()

    rows, checks = [], []
    for tag in tags:
        cfg, seed = tag.split("_")[2], int(tag.split("_s")[-1])
        for feat in FEATURES:
            ftr, fev = FEAT / f"{tag}_train_{feat}.npy", FEAT / f"{tag}_eval_{feat}.npy"
            if not (ftr.exists() and fev.exists()):
                print(f"  [pending] {tag} {feat}")
                continue
            Xtr, Xev = np.load(ftr).astype(np.float32), np.load(fev).astype(np.float32)
            if len(Xtr) != len(tr_rows) or len(Xev) != len(ev_rows):
                raise SystemExit(f"{tag} {feat}: feature rows do not match the row index")
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            Xtr, Xev = (Xtr - mu) / sd, (Xev - mu) / sd
            fitted = fit_probes(Xtr, ytr, etr, groups, Xev, eev)
            preds = {k: v[1] for k, v in fitted.items()}
            # per-utterance predictions, so contrast intervals can be resampled on the same rows
            PPRED.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"wav_id": ev_rows["wav_id"], **preds}).to_csv(
                PPRED / f"{tag}_{feat}_probepreds.csv", index=False)
            for kind in PROBES:
                alpha, p = fitted[kind]
                r = score(ev_rows, p, min_cell)
                r.update({"config": cfg, "seed": seed, "feature": feat,
                          "probe": kind, "alpha": alpha})
                rows.append(r)
                print(f"  {tag:<18}{feat:<6}{kind:<10}alpha={alpha:<8g}"
                      f"pooled {r['pooled']:.4f}  cells {r['cell_mean']:.4f}", flush=True)
            # A6: a per-emotion intercept cannot reorder anything inside a cell
            cu = cell_srccs(ev_rows, preds["U"], min_cell)
            ct = cell_srccs(ev_rows, preds["T-offset"], min_cell)
            checks.append(max(abs(cu[k] - ct[k]) for k in cu))

    out = pd.DataFrame(rows + head_readouts(min_cell))
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "probe_results.csv", index=False)

    cols = ["pooled", "macro_emotion", "cell_mean", "within_system"]
    print()
    print("=" * 84)
    print("PROBE MATRIX ON THE RELEASED EVALUATION SET  (mean +- SD over seeds)")
    print("=" * 84)
    for feat in FEATURES + ["-"]:
        sub = out[out.feature == feat]
        if sub.empty:
            continue
        print(f"-- frozen features: {feat}" if feat != "-"
              else "-- trained read-outs, for reference (not probes)")
        g = sub.groupby(["config", "probe"])[cols]
        m, s = g.mean(), g.std()
        print(f"{'':>18}{'pooled':>17}{'macro-emo':>17}{'cell':>17}{'within-sys':>17}")
        for key in m.index:
            cells = "".join(f"{m.loc[key, c]:>11.4f}+-{s.loc[key, c]:.3f}" for c in cols)
            print(f"{key[0] + ' -> ' + key[1]:>18}{cells}")
        print()
    if checks:
        print(f"A6 sanity check: max |cell SRCC(U) - cell SRCC(T-offset)| = {max(checks):.2e}"
              f" over {len(checks)} trunk x feature pairs")
        print("  (must be 0 -- a per-emotion intercept cannot reorder a fixed cell)")
    print(f"cells: {int(out['n_cells'].max())} system x target-emotion cells, n >= {min_cell}")
    print(f"wrote {OUT / 'probe_results.csv'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump", help="frozen-trunk features (GPU)")
    d.add_argument("--ckpt", default="checkpoints/spl_eval_*.pt")
    d.add_argument("--trunk", default=str(DEFAULT_TRUNK))
    d.add_argument("--batch-size", type=int, default=8)
    d.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    d.add_argument("--force", action="store_true")
    f = sub.add_parser("fit", help="ridge probes and the evaluation table (CPU)")
    f.add_argument("--min-cell", type=int, default=MIN_CELL_N)
    args = ap.parse_args()

    if args.cmd == "fit":
        fit_all(args.min_cell)
        return

    paths = sorted(glob.glob(args.ckpt))
    if not paths:
        raise SystemExit(f"no checkpoint matches {args.ckpt}")
    FEAT.mkdir(parents=True, exist_ok=True)
    ev_df, ev_wav, ev_index, ev_emb, ev_emb_idx = load_eval_inputs()
    tr_df, tr_wav, tr_index, tr_emb, tr_emb_idx = load_train_inputs()
    if len(ev_df) != N_EVAL:
        raise SystemExit(f"evaluation set is {len(ev_df)} rows, expected {N_EVAL}")
    rows_frame(tr_df).to_csv(FEAT / "train_rows.csv", index=False)
    rows_frame(ev_df).to_csv(FEAT / "eval_rows.csv", index=False)
    splits = {"train": (tr_df, tr_wav, tr_index, tr_emb, tr_emb_idx),
              "eval": (ev_df, ev_wav, ev_index, ev_emb, ev_emb_idx)}
    print(f"{len(paths)} checkpoint(s) on {args.device}; "
          f"{len(tr_df)} training + {len(ev_df)} evaluation utterances each")
    for p in paths:
        dump(p, splits, Path(args.trunk), args.device, args.batch_size, args.force)


if __name__ == "__main__":
    main()
