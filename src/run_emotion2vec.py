"""Run emotion2vec+ large over the corpus: all 9 class probabilities and utterance embeddings, at 16 kHz.

Outputs (work/emotion2vec/): probs.csv, emb.npy, emb_ids.txt
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vmc2026-track2"
OUT = ROOT / "work" / "emotion2vec"

MODEL_ID = "iic/emotion2vec_plus_large"
TARGET_SR = 16000
# the 5 categories used by the listening test; model label strings are "中立/neutral"
KEEP = ["angry", "happy", "neutral", "sad", "surprised"]


def load_16k(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != TARGET_SR:
        g = np.gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32)
    return x


def short_label(lab):
    return lab.split("/")[-1] if "/" in lab else lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all",
                    choices=["all", "train", "val", "dev", "train+val"])
    ap.add_argument("--source", default="train", choices=["train", "eval"],
                    help="'eval' reads the released evaluation distribution and writes "
                         "to work/emotion2vec_eval/, so the frozen train/dev cache -- "
                         "the provenance of every existing number -- is never touched")
    ap.add_argument("--limit", type=int, default=0, help="smoke-test on N files")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.source == "eval":
        wav_dir = ROOT / "vmc2026_track2_eval_phase_distro" / "wav"
        out_dir = ROOT / "work" / "emotion2vec_eval"
        table = ROOT / "work" / "eval_table.csv"
        if not table.exists():
            raise SystemExit(f"{table} missing -- run src/spl_prepare_eval.py first")
        wav_ids = pd.read_csv(table)["wav_id"].tolist()
    else:
        wav_dir, out_dir = DATA / "wav", OUT
        df = pd.read_csv(ROOT / "work" / "utt_table.csv")
        df = df[df["wav_exists"]]
        if args.split != "all":
            df = df[df["split"].isin(args.split.split("+"))]
        wav_ids = df["wav_id"].tolist()
    if args.limit:
        wav_ids = wav_ids[: args.limit]

    out_dir.mkdir(parents=True, exist_ok=True)
    probs_path, emb_path, ids_path = (out_dir / "probs.csv", out_dir / "emb.npy",
                                      out_dir / "emb_ids.txt")

    # keep the stored order: rows, embeddings and ids are aligned by position
    ids, rows, embs = [], [], []
    if probs_path.exists() and ids_path.exists():
        prev = pd.read_csv(probs_path)
        prev_ids = ids_path.read_text(encoding="utf-8").split()
        if len(prev) == len(prev_ids) == len(np.load(emb_path)):
            assert list(prev["wav_id"]) == prev_ids, "probs.csv / emb_ids.txt disagree"
            ids = list(prev_ids)
            rows = prev.to_dict("records")
            embs = list(np.load(emb_path))
            print(f"resuming: {len(ids)} utterances already done")
        else:
            print("cache is inconsistent -- starting over")

    done = set(ids)
    todo = [w for w in wav_ids if w not in done]
    if not todo:
        print("nothing to do")
        return
    print(f"{len(todo)} utterances to process on {args.device}")

    from funasr import AutoModel
    model = AutoModel(model=MODEL_ID, hub="hf", device=args.device, disable_update=True)

    try:
        for i, wav_id in enumerate(tqdm(todo, unit="utt")):
            wav = load_16k(wav_dir / wav_id)
            res = model.generate(wav, granularity="utterance",
                                 extract_embedding=True, disable_pbar=True)[0]
            row = {"wav_id": wav_id}
            for lab, sc in zip(res["labels"], res["scores"]):
                row[short_label(lab)] = float(sc)
            rows.append(row)
            embs.append(np.asarray(res["feats"], dtype=np.float32))
            ids.append(wav_id)

            if (i + 1) % 500 == 0 or i + 1 == len(todo):
                pd.DataFrame(rows).to_csv(probs_path, index=False)
                np.save(emb_path, np.stack(embs))
                ids_path.write_text("\n".join(ids), encoding="utf-8")
    except KeyboardInterrupt:
        print("\ninterrupted -- flushing partial results")
        pd.DataFrame(rows).to_csv(probs_path, index=False)
        np.save(emb_path, np.stack(embs))
        ids_path.write_text("\n".join(ids), encoding="utf-8")
        raise

    out = pd.DataFrame(rows)
    print(f"\nwrote {probs_path}  ({len(out)} rows)")
    print(f"wrote {emb_path}  {np.stack(embs).shape}")
    print("\nmodel classes:", [c for c in out.columns if c != "wav_id"])
    print("\nmean score per class:")
    print(out.drop(columns=["wav_id"]).mean().round(4).to_string())


if __name__ == "__main__":
    main()
