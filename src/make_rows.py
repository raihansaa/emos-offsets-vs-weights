"""Write the two VoiceMOS row tables in `outputs/spl/probe_feats/` without the challenge models.

    python -X utf8 -I src/make_rows.py

`train_rows.csv`: the rows of `work/utt_table.csv` with listener ratings and cached audio (12,746); `eval_rows.csv`:
every row of `work/eval_table.csv` (2,731). Columns `wav_id`, `system`, `target_emotion`, `eMOS_mean`. Each table is
checked against the `rows_sha256` recorded in `outputs/tds/frozen_feats/wavlm_meta.json`.
"""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
OUT = ROOT / "outputs" / "spl" / "probe_feats"
META = ROOT / "outputs" / "tds" / "frozen_feats" / "wavlm_meta.json"
COLUMNS = ["wav_id", "system", "target_emotion", "eMOS_mean"]
N_ROWS = {"train": 12746, "eval": 2731}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def training_rows():
    """The filter of `spl_probe.load_train_inputs`, without its feature caches."""
    table = pd.read_csv(WORK / "utt_table.csv")
    cached = set(pd.read_csv(WORK / "wav16k_index.csv")["wav_id"])
    rows = table.query("has_labels and wav_exists")
    return rows[rows["wav_id"].isin(cached)][COLUMNS]


def evaluation_rows():
    return pd.read_csv(WORK / "eval_table.csv")[COLUMNS]


def main():
    for name, path in [("utt_table.csv", WORK / "utt_table.csv"), ("wav16k_index.csv", WORK / "wav16k_index.csv"),
                       ("eval_table.csv", WORK / "eval_table.csv")]:
        if not path.exists():
            sys.exit(f"missing work/{name}: run prepare_data.py, cache_audio.py and spl_prepare_eval.py first")
    recorded = json.loads(META.read_text(encoding="utf-8"))["rows_sha256"] if META.exists() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    status = 0
    for split, rows in [("train", training_rows()), ("eval", evaluation_rows())]:
        path = OUT / f"{split}_rows.csv"
        rows.to_csv(path, index=False)
        digest = sha256(path)
        same = digest == recorded.get(split)
        size_ok = len(rows) == N_ROWS[split]
        print(f"{path.relative_to(ROOT).as_posix()}: {len(rows):,} rows "
              f"({'expected' if size_ok else f'expected {N_ROWS[split]:,}'}); SHA-256 "
              f"{'matches the recorded one' if same else 'differs from the recorded ' + str(recorded.get(split))}")
        status |= int(not (same and size_ok))
    return status


if __name__ == "__main__":
    sys.exit(main())
