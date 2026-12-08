"""Convert a WavLM checkpoint to safetensors so transformers 5.x will load it.

transformers 5.x refuses torch.load on torch < 2.6 (CVE-2025-32434); loading with weights_only=True is not affected,
so this avoids upgrading torch.

Output: work/models/<name>/  (loadable with AutoModel.from_pretrained)
"""

import argparse
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="microsoft/wavlm-base-plus")
    args = ap.parse_args()

    src = Path(snapshot_download(args.repo))
    dst = ROOT / "work" / "models" / args.repo.split("/")[-1]
    dst.mkdir(parents=True, exist_ok=True)
    print(f"source: {src}\ntarget: {dst}")

    sd = torch.load(src / "pytorch_model.bin", map_location="cpu",
                    weights_only=True)
    sd = {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}
    # safetensors rejects shared storage, so break any aliasing
    sd = {k: v.detach().clone().contiguous() for k, v in sd.items()}
    save_file(sd, dst / "model.safetensors", metadata={"format": "pt"})
    print(f"wrote model.safetensors  ({len(sd)} tensors, "
          f"{sum(v.numel() for v in sd.values()) / 1e6:.1f}M params)")

    for f in src.glob("*.json"):
        shutil.copy(f, dst / f.name)
    print("copied:", sorted(p.name for p in dst.iterdir()))


if __name__ == "__main__":
    main()
