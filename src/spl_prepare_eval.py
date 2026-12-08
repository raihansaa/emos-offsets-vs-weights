"""Build the released evaluation set into the cached inputs train.py's model expects.

Writes work/eval_table.csv (labels, target emotion, listener fractions, subset flags from outputs/spl/eval_utts.csv),
work/wav16k_eval.npy and work/wav16k_eval_index.csv. Then extract the model inputs:

    python src/run_emotion2vec.py --source eval
    python src/run_utmos.py       --source eval
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
EVAL_WAV = ROOT / "vmc2026_track2_eval_phase_distro" / "wav"
AUDIT = ROOT / "outputs" / "spl" / "eval_utts.csv"
SR = 16000
EMOTIONS = ["Neutral", "Angry", "Happy", "Sad", "Surprise"]
REG = ["qMOS", "eMOS", "val", "dom", "aro"]


def load_16k(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def build_table():
    if not AUDIT.exists():
        raise SystemExit(f"{AUDIT} missing -- run src/spl_coverage_audit.py first")
    a = pd.read_csv(AUDIT)

    t = pd.DataFrame({"wav_id": a["wav_id"], "system": a["system"],
                      "speaker": a["speaker"], "target_emotion": a["target_emotion"]})
    # column names follow work/utt_table.csv exactly, because VMC reads them by name
    for c, src in [("qMOS", "QMOS"), ("eMOS", "EMOS"), ("val", "VAL"),
                   ("dom", "DOM"), ("aro", "ARO")]:
        t[f"{c}_mean"] = a[src].astype(float)
        # released labels are means only; sd is read only by the ranking loss, never at inference
        t[f"{c}_std"] = np.nan
    for e in EMOTIONS:
        t[f"perceived_{e}"] = a[f"lis_{e}"].astype(float)

    # pre-registered subset flags (amendment A1), so every script slices them identically
    for c in ["seen_system", "source", "is_natural", "plurality", "target_hit"]:
        t[c] = a[c]
    t["split"] = "eval"
    t["has_labels"] = t["eMOS_mean"].notna()
    t["wav_exists"] = [(EVAL_WAV / w).exists() for w in t["wav_id"]]

    bad = t[~t["wav_exists"]]
    if len(bad):
        raise SystemExit(f"{len(bad)} evaluation wavs missing, e.g. {bad.wav_id.iloc[0]}")
    if not t["has_labels"].all():
        raise SystemExit(f"{(~t['has_labels']).sum()} evaluation rows have no EMOS label")

    out = ROOT / "work" / "eval_table.csv"
    t.to_csv(out, index=False)
    print(f"wrote {out}  ({len(t)} rows, {t['system'].nunique()} systems)")
    print(f"  seen-system {int(t['seen_system'].sum())} | "
          f"unseen-system {int((~t['seen_system']).sum())} | "
          f"natural {int(t['is_natural'].sum())} | "
          f"synthetic {int((~t['is_natural']).sum())}")
    print(f"  EMOS mean {t['eMOS_mean'].mean():.3f}  sd {t['eMOS_mean'].std():.3f}")
    return t


def cache_audio(t):
    npy = ROOT / "work" / "wav16k_eval.npy"
    idx_path = ROOT / "work" / "wav16k_eval_index.csv"

    lengths = []
    for w in tqdm(t["wav_id"], desc="measuring", unit="file"):
        info = sf.info(str(EVAL_WAV / w))
        lengths.append(int(np.ceil(info.duration * SR)) + 16)  # resample slack
    total = int(np.sum(lengths))
    print(f"{len(t)} files, allocating {total * 4 / 1e9:.2f} GB")

    out = np.lib.format.open_memmap(npy, mode="w+", dtype=np.float32, shape=(total,))
    rows, pos = [], 0
    for w in tqdm(t["wav_id"], desc="caching", unit="file"):
        x = load_16k(EVAL_WAV / w)
        out[pos:pos + len(x)] = x
        rows.append({"wav_id": w, "offset": pos, "length": len(x)})
        pos += len(x)
    out.flush()

    idx = pd.DataFrame(rows)
    idx.to_csv(idx_path, index=False)
    print(f"\nwrote {npy} ({pos * 4 / 1e9:.2f} GB used)")
    print(f"wrote {idx_path} ({len(idx)} rows)")
    print(f"duration: mean {idx['length'].mean() / SR:.2f}s  "
          f"p95 {idx['length'].quantile(.95) / SR:.2f}s  "
          f"max {idx['length'].max() / SR:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "table", "audio"])
    args = ap.parse_args()

    t = build_table()
    if args.stage in ("all", "audio"):
        cache_audio(t)
        print("\nnext, on the GPU:")
        print("  python src/run_emotion2vec.py --source eval    # ~15-20 min")
        print("  python src/run_utmos.py       --source eval    # ~5-10 min")


if __name__ == "__main__":
    main()
