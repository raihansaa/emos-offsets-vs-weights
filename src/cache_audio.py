"""Cache every waveform as 16 kHz float32 in one flat memmap with an offset index.

Output: work/wav16k.npy (~2.2 GB) and work/wav16k_index.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vmc2026-track2"
SR = 16000


def load(path):
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def main():
    df = pd.read_csv(ROOT / "work" / "utt_table.csv")
    wav_ids = df.loc[df["wav_exists"], "wav_id"].tolist()

    lengths = []
    for w in tqdm(wav_ids, desc="measuring", unit="file"):
        info = sf.info(str(DATA / "wav" / w))
        lengths.append(int(np.ceil(info.duration * SR)) + 16)  # resample slack
    total = int(np.sum(lengths))
    print(f"{len(wav_ids)} files, allocating {total * 4 / 1e9:.2f} GB")

    out = np.lib.format.open_memmap(ROOT / "work" / "wav16k.npy", mode="w+",
                                    dtype=np.float32, shape=(total,))
    rows, pos = [], 0
    for w in tqdm(wav_ids, desc="caching", unit="file"):
        x = load(DATA / "wav" / w)
        out[pos:pos + len(x)] = x
        rows.append({"wav_id": w, "offset": pos, "length": len(x)})
        pos += len(x)
    out.flush()

    idx = pd.DataFrame(rows)
    idx.to_csv(ROOT / "work" / "wav16k_index.csv", index=False)
    print(f"\nwrote {ROOT / 'work' / 'wav16k.npy'} ({pos * 4 / 1e9:.2f} GB used)")
    print(f"wrote {ROOT / 'work' / 'wav16k_index.csv'} ({len(idx)} rows)")
    print(f"duration: mean {idx['length'].mean() / SR:.2f}s  "
          f"p95 {idx['length'].quantile(.95) / SR:.2f}s  "
          f"max {idx['length'].max() / SR:.2f}s")


if __name__ == "__main__":
    main()
