"""Frozen features: time-pooled hidden states of WavLM Base+ or HuBERT Base (never fine-tuned); reads audio only.

For each of the 13 hidden states and their uniform average, the mean and standard deviation over frames (14 x 1536).
Whole clips, one utterance per forward pass (no padding), each checkpoint's own input scaling, float32.

    python src/tds_frozen_feats.py --encoder wavlm
    python src/tds_frozen_feats.py --encoder hubert

Writes `outputs/tds/frozen_feats/{encoder}_{train,eval}.npy` and `{encoder}_meta.json`; a finished split is skipped.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
ROWS = ROOT / "outputs" / "spl" / "probe_feats"
OUT = ROOT / "outputs" / "tds" / "frozen_feats"
ENCODERS = {"wavlm": ROOT / "work" / "models" / "wavlm-base-plus",
            "hubert": ROOT / "work" / "models" / "hubert-base-ls960"}
AUDIO = {"train": ("wav16k.npy", "wav16k_index.csv"),
         "eval": ("wav16k_eval.npy", "wav16k_eval_index.csv")}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def pooled(model, x, standardise, device):
    """(14, 2 * hidden) for one waveform: per-layer and layer-averaged mean and std."""
    x = np.array(x, dtype=np.float32)  # a copy: the cache is a read-only memmap
    if standardise:                    # Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    hs = model(torch.from_numpy(x)[None].to(device), output_hidden_states=True).hidden_states
    hs = torch.stack(hs, 0)[:, 0]                              # layers x frames x hidden
    hs = torch.cat([hs, hs.mean(0, keepdim=True)], 0)          # + the uniform layer average
    return torch.cat([hs.mean(1), hs.std(1, unbiased=False)], -1).cpu().numpy()


def extract(name, split, model, standardise, device):
    path = OUT / f"{name}_{split}.npy"
    rows = pd.read_csv(ROWS / f"{split}_rows.csv", usecols=["wav_id"])
    if path.exists():
        print(f"[skip] {path.name} exists")
        return rows
    npy, index = AUDIO[split]
    wav = np.load(ROOT / "work" / npy, mmap_mode="r")
    idx = pd.read_csv(ROOT / "work" / index).set_index("wav_id")
    missing = set(rows["wav_id"]) - set(idx.index)
    if missing:
        raise SystemExit(f"{split}: {len(missing)} utterances have no cached audio")
    width = 2 * model.config.hidden_size
    tmp = path.with_suffix(".partial.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32,
                                    shape=(len(rows), model.config.num_hidden_layers + 2, width))
    t0 = time.time()
    for i, w in enumerate(rows["wav_id"]):
        o, n = int(idx.at[w, "offset"]), int(idx.at[w, "length"])
        out[i] = pooled(model, wav[o:o + n], standardise, device)
        if (i + 1) % 2000 == 0:
            print(f"    {split} {i + 1}/{len(rows)}  [{time.time() - t0:.0f}s]", flush=True)
    if not np.isfinite(out).all():
        raise SystemExit(f"{split}: non-finite features")
    # the dump must be reproducible from the audio: redo a few rows and compare
    worst = 0.0
    for i in np.random.RandomState(0).choice(len(rows), 5, replace=False):
        w = rows["wav_id"].iloc[i]
        o, n = int(idx.at[w, "offset"]), int(idx.at[w, "length"])
        worst = max(worst, float(np.abs(pooled(model, wav[o:o + n], standardise, device)
                                        - out[i]).max()))
    out.flush()
    del out
    tmp.rename(path)
    print(f"  {split}: {len(rows)} x {model.config.num_hidden_layers + 2} x {width} written in "
          f"{time.time() - t0:.0f}s; 5 rows recomputed, max |diff| {worst:.1e}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=sorted(ENCODERS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    src = ENCODERS[args.encoder]
    pre = json.loads((src / "preprocessor_config.json").read_text("utf-8"))
    model = AutoModel.from_pretrained(str(src)).to(args.device).eval()
    for p in model.parameters():
        p.requires_grad = False
    print(f"{args.encoder}: {src.name}, {model.config.num_hidden_layers} layers x "
          f"{model.config.hidden_size}, feat_extract_norm={model.config.feat_extract_norm}, "
          f"standardise input={pre['do_normalize']}, device {args.device}")
    with torch.no_grad():
        counts = {s: len(extract(args.encoder, s, model, pre["do_normalize"], args.device))
                  for s in AUDIO}
    meta = {"encoder": args.encoder, "checkpoint": src.name,
            "model_sha256": sha(src / "model.safetensors"),
            "config_sha256": sha(src / "config.json"),
            "preprocessor": pre, "feat_extract_norm": model.config.feat_extract_norm,
            "layers_stored": "hidden_states[0..12], then their uniform average",
            "per_layer": "mean over frames, then population std over frames",
            "input": "cached 16 kHz float32 waveform, whole clip, one utterance per pass",
            "rows": counts,
            "rows_sha256": {s: sha(ROWS / f"{s}_rows.csv") for s in AUDIO},
            "features_sha256": {s: sha(OUT / f"{args.encoder}_{s}.npy") for s in AUDIO},
            "torch": torch.__version__, "transformers": transformers.__version__}
    (OUT / f"{args.encoder}_meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
    print(f"wrote {OUT / (args.encoder + '_meta.json')}")


if __name__ == "__main__":
    main()
