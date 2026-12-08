"""Score one checkpoint on the released evaluation set and save its raw outputs (no ensembling, fusion or calibration).

Per utterance: identity, subset flags, labels, and the C, A and D read-outs (pred_eMOS, predcat_<emotion>,
pred_eMOS_cond_<emotion>).

    python src/predict_eval_raw.py --ckpt checkpoints/spl_eval_D_s0.pt
    python src/predict_eval_raw.py --ckpt "checkpoints/spl_eval_*.pt"   # glob, sequential
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train import EMOTIONS, REG, Model, VMC, collate, predict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "spl" / "eval_preds"
DEFAULT_TRUNK = ROOT / "work" / "models" / "wavlm-base-plus"


def load_eval_inputs():
    """The three cached inputs Model.forward needs, aligned on wav_id."""
    table = ROOT / "work" / "eval_table.csv"
    if not table.exists():
        raise SystemExit(f"{table} missing -- run src/spl_prepare_eval.py first")
    df = pd.read_csv(table)

    idx_path = ROOT / "work" / "wav16k_eval_index.csv"
    e2v_dir = ROOT / "work" / "emotion2vec_eval"
    utmos_path = ROOT / "work" / "utmos_eval" / "qmos.csv"
    for p, how in [(idx_path, "python src/spl_prepare_eval.py"),
                   (e2v_dir / "emb.npy", "python src/run_emotion2vec.py --source eval"),
                   (utmos_path, "python src/run_utmos.py --source eval")]:
        if not p.exists():
            raise SystemExit(f"{p} missing -- run: {how}")

    index = pd.read_csv(idx_path)
    utmos = pd.read_csv(utmos_path)
    ids = (e2v_dir / "emb_ids.txt").read_text("utf-8").split()
    emb = np.load(e2v_dir / "emb.npy")
    if len(ids) != len(emb):
        raise SystemExit("emotion2vec cache is inconsistent (ids vs emb length)")
    emb_idx = {w: i for i, w in enumerate(ids)}

    df = df.merge(utmos, on="wav_id", how="left")
    missing = [w for w in df["wav_id"] if w not in emb_idx]
    if missing or df["utmos"].isna().any():
        raise SystemExit(
            f"incomplete features: {len(missing)} without emotion2vec, "
            f"{int(df['utmos'].isna().sum())} without UTMOS. "
            "Both extractors resume -- re-run them to completion.")
    if len(df) != len(index):
        raise SystemExit(f"eval table has {len(df)} rows, audio index has {len(index)}")

    wav = np.load(ROOT / "work" / "wav16k_eval.npy", mmap_mode="r")
    return df, wav, index, emb, emb_idx


def resolve_trunk(recorded, override):
    """The trunk a checkpoint was trained on wins unless the caller names one (WavLM and HuBERT weights differ)."""
    if override is not None:
        return Path(override)
    if not recorded:
        return DEFAULT_TRUNK
    q = Path(recorded)
    if q.exists():
        return q
    # stored relative to src/ by the runner scripts
    for base in (ROOT / "src", ROOT):
        if (base / recorded).exists():
            return (base / recorded).resolve()
    raise SystemExit(f"checkpoint names trunk {recorded!r}, which does not exist")


def score(ckpt_path, df, wav, index, emb, emb_idx, trunk, device, batch_size):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    a = ck["args"]
    cond = a.get("objective") == "cond_reg"
    trunk = resolve_trunk(a.get("trunk"), trunk)
    print(f"  trunk: {Path(trunk).name}")
    model = Model(str(trunk), emb.shape[1], a.get("freeze_layers", 0),
                  lora_r=a.get("lora_r", 0), lora_alpha=a.get("lora_alpha", 32),
                  lora_from=a.get("lora_from_layer", 0), cond_head=cond).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    ds = VMC(df, wav, index, emb, emb_idx, a.get("max_s", 6.0))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    reg, cat, econd = predict(model, dl, device)

    ti = np.array([EMOTIONS.index(e) for e in df["target_emotion"]])
    o = df[["wav_id", "system", "speaker", "target_emotion",
            "seen_system", "is_natural", "source"]].copy()
    o["config"] = a.get("objective")
    o["seed"] = a.get("seed")
    o["tag"] = a.get("tag")
    o["epoch"] = ck.get("epoch")
    for i, c in enumerate(REG):
        o[f"pred_{c}"] = reg[:, i]
        o[f"true_{c}"] = df[f"{c}_mean"].to_numpy()
    for i, e in enumerate(EMOTIONS):
        # clipped exactly as at training-time read-out, so the number matches the folds
        o[f"predcat_{e}"] = np.clip(cat[:, i], 0, None)
        o[f"truecat_{e}"] = df[f"perceived_{e}"].to_numpy()
    o["rate_target"] = np.clip(cat, 0, 1)[np.arange(len(df)), ti]
    if econd is not None:
        for i, e in enumerate(EMOTIONS):
            o[f"pred_eMOS_cond_{e}"] = econd[:, i]
        o["cond_target"] = econd[np.arange(len(df)), ti]

    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / f"{a.get('tag', Path(ckpt_path).stem)}_evalpreds.csv"
    o.to_csv(dst, index=False)

    from scipy.stats import spearmanr
    y = o["true_eMOS"].to_numpy()
    sr = {"C pred_eMOS": spearmanr(y, o["pred_eMOS"]).statistic,
          "A rate_target": spearmanr(y, o["rate_target"]).statistic}
    if "cond_target" in o:
        sr["D cond_target"] = spearmanr(y, o["cond_target"]).statistic
    print(f"  {dst.name}  ({len(o)} rows, epoch {ck.get('epoch')})")
    print("   pooled EMOS SRCC: "
          + "  ".join(f"{k} {v:.4f}" for k, v in sr.items()))
    del model
    if device == "cuda":
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    help="checkpoint path, or a glob scored sequentially")
    ap.add_argument("--trunk", default=None,
                    help="override the trunk recorded in the checkpoint; a local "
                         "directory, never an HF repo id (transformers 5.x refuses .bin)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.ckpt)) or ([args.ckpt] if Path(args.ckpt).exists()
                                             else [])
    if not paths:
        raise SystemExit(f"no checkpoint matches {args.ckpt}")

    df, wav, index, emb, emb_idx = load_eval_inputs()
    print(f"evaluation set: {len(df)} utterances, {df['system'].nunique()} systems")
    print(f"{len(paths)} checkpoint(s) on {args.device}")
    for p in paths:
        print(f"\n[{Path(p).name}]")
        score(p, df, wav, index, emb, emb_idx, args.trunk,
              args.device, args.batch_size)


if __name__ == "__main__":
    main()
