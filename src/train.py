"""Multi-task fine-tuning of a WavLM trunk for all six VoiceMOS 2026 Track 2 outputs.

Layer-weighted WavLM with frozen emotion2vec and UTMOS inputs, single-system batches for a within-system ranking loss
weighted by rating gap and rating uncertainty, and an L1 loss on the CAT outputs. Selection metric: macro
within-system SRCC on val.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
EMOTIONS = ["Neutral", "Angry", "Happy", "Sad", "Surprise"]
REG = ["qMOS", "eMOS", "val", "dom", "aro"]


class VMC(Dataset):
    def __init__(self, df, wav, index, emb, emb_idx, max_s=6.0):
        self.df = df.reset_index(drop=True)
        self.wav, self.max = wav, int(max_s * SR)
        off = index.set_index("wav_id")
        self.off = off.loc[self.df["wav_id"], "offset"].to_numpy()
        self.len = off.loc[self.df["wav_id"], "length"].to_numpy()
        self.emb = emb[[emb_idx[w] for w in self.df["wav_id"]]]
        self.y = self.df[[f"{c}_mean" for c in REG]].to_numpy(np.float32)
        sd = self.df[[f"{c}_std" for c in REG]].fillna(1.0).to_numpy(np.float32)
        # label uncertainty is sd / sqrt(n) for a mean over n raters; n_ratings may be absent at inference
        nr = (self.df["n_ratings"].fillna(1.0).to_numpy(np.float32)[:, None]
              if "n_ratings" in self.df.columns
              else np.ones((len(self.df), 1), dtype=np.float32))
        self.sd = sd / np.sqrt(np.clip(nr, 1.0, None))
        self.cat = self.df[[f"perceived_{e}" for e in EMOTIONS]].to_numpy(np.float32)
        # target-emotion index, for the target-conditioned regression baseline (objective=cond_reg)
        self.tidx = np.array([EMOTIONS.index(e) for e in self.df["target_emotion"]],
                             dtype=np.int64)
        self.utmos = self.df["utmos"].to_numpy(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        n = min(int(self.len[i]), self.max)
        x = np.asarray(self.wav[self.off[i]:self.off[i] + n], dtype=np.float32)
        return {"x": torch.from_numpy(x), "n": n,
                "emb": torch.from_numpy(self.emb[i]),
                "utmos": torch.tensor(self.utmos[i]),
                "y": torch.from_numpy(self.y[i]),
                "sd": torch.from_numpy(self.sd[i]),
                "cat": torch.from_numpy(self.cat[i]),
                "tidx": torch.tensor(self.tidx[i])}


def collate(batch):
    n = max(b["n"] for b in batch)
    x = torch.zeros(len(batch), n)
    mask = torch.zeros(len(batch), n, dtype=torch.bool)
    for i, b in enumerate(batch):
        x[i, :b["n"]] = b["x"]
        mask[i, :b["n"]] = True
    out = {"x": x, "mask": mask}
    for k in ["emb", "utmos", "y", "sd", "cat", "tidx"]:
        out[k] = torch.stack([b[k] for b in batch])
    return out


class SystemBatchSampler(torch.utils.data.Sampler):
    """Single-system batches for within-system ranking pairs; `mixed_frac` of batches mix systems."""

    def __init__(self, systems, batch_size, seed=0, shuffle=True, mixed_frac=0.0):
        self.groups = [np.where(systems == s)[0] for s in np.unique(systems)]
        self.n = len(systems)
        self.bs, self.shuffle, self.mixed_frac = batch_size, shuffle, mixed_frac
        self.rng = np.random.RandomState(seed)

    def __iter__(self):
        batches = []
        for g in self.groups:
            g = g.copy()
            if self.shuffle:
                self.rng.shuffle(g)
            batches += [g[i:i + self.bs] for i in range(0, len(g), self.bs)
                        if len(g[i:i + self.bs]) >= 2]
        if self.mixed_frac > 0:
            k = int(len(batches) * self.mixed_frac)
            idx = self.rng.permutation(self.n)
            batches += [idx[i:i + self.bs] for i in
                        range(0, min(k * self.bs, self.n - self.bs), self.bs)]
        if self.shuffle:
            self.rng.shuffle(batches)
        return iter([list(b) for b in batches])

    def __len__(self):
        base = sum(math.ceil(len(g) / self.bs) for g in self.groups)
        return base + int(base * self.mixed_frac)


class LoRALinear(nn.Module):
    """Low-rank adapter around a frozen Linear."""

    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)  # B stays zero: no-op at init
        self.drop = nn.Dropout(dropout)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.drop(x), self.A), self.B) * self.scale


def apply_lora(trunk, r=16, alpha=32, from_layer=0,
               targets=("intermediate_dense", "output_dense")):
    """Freeze the trunk and wrap the named Linears in every encoder layer.

    Not the attention projections: WavLM's fused attention reads their weights directly and bypasses a wrapper.
    """
    for p in trunk.parameters():
        p.requires_grad = False
    n = 0
    for li, layer in enumerate(trunk.encoder.layers):
        if li < from_layer:
            continue  # no adapter here, so no gradient flows below this point
        for parent_name in ["feed_forward", ""]:
            parent = getattr(layer, parent_name, layer) if parent_name else layer
            for name in targets:
                mod = getattr(parent, name, None)
                if isinstance(mod, nn.Linear):
                    setattr(parent, name, LoRALinear(mod, r, alpha))
                    n += 1
    return n


class AttentiveStatsPool(nn.Module):
    def __init__(self, d, hidden=128):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, h, mask):
        a = self.att(h).squeeze(-1)
        a = a.masked_fill(~mask, torch.finfo(a.dtype).min).softmax(-1).unsqueeze(-1)
        mean = (h * a).sum(1)
        var = ((h - mean.unsqueeze(1)) ** 2 * a).sum(1).clamp(min=1e-6)
        return torch.cat([mean, var.sqrt()], -1)


class Model(nn.Module):
    def __init__(self, trunk_name, emb_dim=1024, freeze_layers=0, dropout=0.2,
                 lora_r=0, lora_alpha=32, lora_from=0, cond_head=False):
        super().__init__()
        from transformers import AutoModel
        self.trunk = AutoModel.from_pretrained(trunk_name)
        self.trunk.feature_extractor._freeze_parameters()
        nl = self.trunk.config.num_hidden_layers
        if lora_r > 0:
            n = apply_lora(self.trunk, lora_r, lora_alpha, lora_from)
            print(f"LoRA r={lora_r} on {n} projections, layers {lora_from}-{nl-1} "
                  f"of {nl} (base weights frozen)")
        else:
            for i, layer in enumerate(self.trunk.encoder.layers):
                if i < freeze_layers:
                    for p in layer.parameters():
                        p.requires_grad = False
        self.layer_w = nn.Parameter(torch.zeros(nl + 1))
        d = self.trunk.config.hidden_size
        self.pool = AttentiveStatsPool(d)
        fused = 2 * d + emb_dim + 1
        self.head = nn.Sequential(
            nn.Linear(fused, 512), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(dropout))
        self.reg = nn.Linear(256, len(REG))
        self.cat = nn.Linear(256, len(EMOTIONS))
        # Config D head, built only when requested so other objectives keep the same init RNG sequence
        self.emos_cond = nn.Linear(256, len(EMOTIONS)) if cond_head else None

    def forward(self, x, mask, emb, utmos):
        out = self.trunk(x, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, 0)
        h = (hs * self.layer_w.softmax(0).view(-1, 1, 1, 1)).sum(0)

        # the trunk downsamples ~320x; rebuild the frame mask from input lengths
        lens = mask.sum(-1)
        flens = self.trunk._get_feat_extract_output_lengths(lens).clamp(max=h.shape[1])
        fmask = torch.arange(h.shape[1], device=h.device)[None] < flens[:, None]

        z = self.pool(h, fmask)
        z = self.head(torch.cat([z, emb, utmos.unsqueeze(-1)], -1))
        return (self.reg(z), self.cat(z),
                self.emos_cond(z) if self.emos_cond is not None else None)


def ranking_loss(pred, y, sd, min_gap=0.15):
    """Pairwise logistic ranking over the batch's pairs, weighted by rating gap and shrunk by rating uncertainty."""
    d_pred = pred.unsqueeze(0) - pred.unsqueeze(1)
    d_y = y.unsqueeze(0) - y.unsqueeze(1)
    noise = (sd.unsqueeze(0) ** 2 + sd.unsqueeze(1) ** 2).sqrt().clamp(min=1e-3)
    w = (d_y.abs() / noise).clamp(max=3.0)
    keep = (d_y.abs() > min_gap).float() * torch.triu(
        torch.ones_like(w), diagonal=1)
    if keep.sum() < 1:
        return pred.sum() * 0.0
    loss = F.softplus(-torch.sign(d_y) * d_pred) * w * keep
    return loss.sum() / keep.sum().clamp(min=1.0)


EMOS_I = REG.index("eMOS")


def compute_loss(reg, cat, batch, w_rank, w_cat, mos_only=False,
                 objective="legacy", w_emos=0.0, econd=None, emos_loss="mse"):
    """Fair-supervision modes: `legacy` reproduces the challenge system; the others give eMOS its own loss term and
    drop the ranking loss.

      cat_only   L = w_cat * L1(cat, listener_fractions)
      emos_only  L = MSE(e_hat, e)
      joint      L = w_cat * L1(cat, .) + w_emos * MSE(e_hat, e)
    """
    if objective != "legacy":
        y = batch["y"]
        efn = F.l1_loss if emos_loss == "l1" else F.mse_loss
        l_cat = F.l1_loss(cat, batch["cat"])
        l_emos = efn(reg[:, EMOS_I], y[:, EMOS_I])
        if objective == "cat_only":
            loss = w_cat * l_cat
        elif objective == "emos_only":
            loss = l_emos
        elif objective == "joint":
            loss = w_cat * l_cat + w_emos * l_emos
        elif objective == "cond_reg":
            # Config D: EMOS regression conditioned on the target emotion; only the target index is supervised
            ti = batch["tidx"].long()
            l_emos = efn(econd[torch.arange(len(ti), device=econd.device), ti],
                         y[:, EMOS_I])
            loss = l_emos
        else:
            raise ValueError(objective)
        return loss, {"reg": l_emos.item(), "cat": l_cat.item(), "rank": 0.0}
    """The leaderboard ranks on qMOS alone. With all six objectives, qMOS receives
    roughly a fifth of the regression and ranking supervision while CAT carries
    w_cat=2.0, so most of the capacity goes to metrics that do not affect rank."""
    y, sd = batch["y"], batch["sd"]
    if mos_only:
        q = REG.index("qMOS")
        l_reg = F.mse_loss(reg[:, q], y[:, q])
        l_rank = ranking_loss(reg[:, q], y[:, q], sd[:, q])
        return l_reg + w_rank * l_rank, {
            "reg": l_reg.item(), "cat": 0.0, "rank": l_rank.item()}
    l_reg = F.mse_loss(reg, y)
    l_cat = F.l1_loss(cat, batch["cat"])          # CAT is scored by MAE
    l_rank = sum(ranking_loss(reg[:, i], y[:, i], sd[:, i]) for i in range(len(REG)))
    return l_reg + w_cat * l_cat + w_rank * l_rank / len(REG), {
        "reg": l_reg.item(), "cat": l_cat.item(), "rank": l_rank.item() / len(REG)}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    R, C, D = [], [], []
    for b in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            r, c, ec = model(b["x"].to(device), b["mask"].to(device),
                             b["emb"].to(device), b["utmos"].to(device))
        R.append(r.float().cpu()), C.append(c.float().cpu())
        if ec is not None:
            D.append(ec.float().cpu())
    return (torch.cat(R).numpy(), torch.cat(C).numpy(),
            torch.cat(D).numpy() if D else None)


def macro_within(df, pred, target_col):
    """Macro-average within-system SRCC -- the selection metric."""
    d = pd.DataFrame({"y": df[target_col].to_numpy(), "p": pred,
                      "s": df["system"].to_numpy()})
    rs = [spearmanr(g["y"], g["p"]).statistic for _, g in d.groupby("s")
          if len(g) > 30 and g["y"].nunique() > 5]
    return float(np.nanmean(rs)) if rs else float("nan")


def evaluate(model, loader, df, device):
    reg, cat, econd = predict(model, loader, device)
    out = {}
    for i, c in enumerate(REG):
        out[c] = macro_within(df, reg[:, i], f"{c}_mean")
    # the leaderboard scores pooled utterance-level Spearman
    out["qMOS_pooled"] = float(spearmanr(df["qMOS_mean"], reg[:, REG.index("qMOS")]).statistic)
    L = df[[f"perceived_{e}" for e in EMOTIONS]].to_numpy()
    out["cat_mae"] = float(np.abs(np.clip(cat, 0, None) - L).mean())
    # the CAT-derived read-out under study: p(target emotion), clipped like inference
    ti = np.array([EMOTIONS.index(e) for e in df["target_emotion"]])
    pt = np.clip(cat, 0, 1)[np.arange(len(df)), ti]
    e_true = df["eMOS_mean"].to_numpy()
    out["emos_post"] = macro_within(df, pt, "eMOS_mean")
    out["emos_post_pooled"] = float(spearmanr(e_true, pt).statistic)
    out["emos_reg"] = out["eMOS"]
    out["emos_reg_pooled"] = float(spearmanr(e_true, reg[:, REG.index("eMOS")]).statistic)
    if econd is not None:      # Config D read-out: EMOS taken at the target-emotion index
        ec = econd[np.arange(len(df)), ti]
        out["emos_cond"] = macro_within(df, ec, "eMOS_mean")
        out["emos_cond_pooled"] = float(spearmanr(e_true, ec).statistic)
    out["mean_srcc"] = float(np.mean([out[c] for c in REG]))
    return out, reg, cat, econd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk", default="microsoft/wavlm-base-plus")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr-trunk", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--freeze-layers", type=int, default=6)
    ap.add_argument("--w-rank", type=float, default=1.0)
    ap.add_argument("--w-cat", type=float, default=2.0)
    ap.add_argument("--max-s", type=float, default=6.0)
    ap.add_argument("--tag", default="wavlm_mt")
    ap.add_argument("--mixed-frac", type=float, default=0.0,
                    help="fraction of extra batches drawn across systems, giving "
                         "the ranking loss cross-system pairs")
    ap.add_argument("--train-on", default="train", choices=["train", "train+val"],
                    help="train+val uses all labelled data; val metrics then "
                         "report on seen data and are for monitoring only")
    ap.add_argument("--lora-r", type=int, default=0,
                    help="LoRA rank; >0 freezes the trunk and adapts every layer "
                         "via low-rank adapters instead of unfreezing top layers")
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-from-layer", type=int, default=0,
                    help="only adapt layers >= this index; layers below need no "
                         "backward pass, which is where the activation memory goes")
    ap.add_argument("--holdout-system", default=None,
                    help="leave-one-system-out fold: train on every labelled system "
                         "except this one, evaluate on it. Overrides --train-on.")
    ap.add_argument("--no-holdout", action="store_true",
                    help="train on EVERY labelled utterance, hold out nothing -- the "
                         "released-evaluation-set protocol. Not the same as "
                         "--train-on: the split column puts sys011 entirely in 'val', "
                         "so 'train' alone silently drops a whole system. No metrics "
                         "and no selection are possible; epoch --epochs is kept.")
    ap.add_argument("--fixed-epoch", action="store_true",
                    help="keep the final epoch instead of the best --select-on epoch, "
                         "so no held-out label is ever used to choose a checkpoint. "
                         "Per-read-out best-epoch dumps are still written, which makes "
                         "the selection-sensitivity comparison a free by-product.")
    ap.add_argument("--mos-only", action="store_true",
                    help="train qMOS alone: the only metric the leaderboard ranks on")
    ap.add_argument("--label-znorm", action="store_true",
                    help="normalized C (revised completion plan sec. 4.2 / amendment "
                         "A11): replace the EMOS training label with its "
                         "per-target-emotion z-score, using TRAINING-ONLY statistics. "
                         "The network still sees audio alone at inference -- this is "
                         "target-aware training WITHOUT target-conditioned inference, "
                         "and must never be described as target-agnostic. Requires "
                         "--no-holdout so the statistics come from exactly the pool "
                         "being trained on, and --objective emos_only, which is the "
                         "configuration it controls.")
    ap.add_argument("--select-on", default="macro",
                    choices=["macro", "pooled", "emos_post", "emos_reg",
                             "emos_post_pooled", "emos_reg_pooled",
                             "emos_cond", "emos_cond_pooled"],
                    help="checkpoint criterion. 'pooled' matches the scored metric; "
                         "the emos_* options select for EMOS instead of qMOS")
    ap.add_argument("--objective", default="legacy",
                    choices=["legacy", "cat_only", "emos_only", "joint", "cond_reg"],
                    help="fair-supervision experiment modes; see compute_loss")
    ap.add_argument("--emos-loss", default="mse", choices=["mse", "l1"],
                    help="loss on the scalar EMOS term; l1 matches the CAT head's loss "
                         "family, controlling for loss type rather than supervision type")
    ap.add_argument("--w-emos", type=float, default=0.0,
                    help="lambda on the dedicated EMOS MSE term (objective=joint)")
    ap.add_argument("--seed", type=int, default=0,
                    help="varies init, batch order and dropout, for rank-averaged "
                         "ensembles across runs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    df = pd.read_csv(ROOT / "work" / "utt_table.csv")
    utmos = pd.read_csv(ROOT / "work" / "utmos" / "qmos.csv")
    df = df.merge(utmos, on="wav_id").query("has_labels and wav_exists")
    index = pd.read_csv(ROOT / "work" / "wav16k_index.csv")
    df = df[df["wav_id"].isin(set(index["wav_id"]))].reset_index(drop=True)

    wav = np.load(ROOT / "work" / "wav16k.npy", mmap_mode="r")
    ids = (ROOT / "work" / "emotion2vec" / "emb_ids.txt").read_text("utf-8").split()
    emb = np.load(ROOT / "work" / "emotion2vec" / "emb.npy")
    emb_idx = {w: i for i, w in enumerate(ids)}

    if args.no_holdout and args.holdout_system:
        raise SystemExit("--no-holdout and --holdout-system are mutually exclusive")

    if args.no_holdout:
        # train on every labelled utterance: nothing is held out, so the checkpoint is epoch --epochs
        tr_df = df.reset_index(drop=True)
        va_df = tr_df
        print(f"no holdout: train {len(tr_df)} utterances "
              f"({tr_df['system'].nunique()} labelled systems), nothing held out")
        print(f"  ! no metrics and no selection -- epoch {args.epochs} is kept")
    elif args.holdout_system:
        # leave-one-system-out fold
        tr_df = df[df.system != args.holdout_system].reset_index(drop=True)
        va_df = df[df.system == args.holdout_system].reset_index(drop=True)
        if not len(va_df):
            raise SystemExit(f"no labelled utterances for {args.holdout_system}")
        print(f"LOSO fold: holding out {args.holdout_system}")
        print(f"train {len(tr_df)} ({tr_df['system'].nunique()} systems)  "
              f"val {len(va_df)} (1 unseen system)")
    else:
        splits = ["train", "val"] if args.train_on == "train+val" else ["train"]
        tr_df = df[df.split.isin(splits)].reset_index(drop=True)
        va_df = df[df.split == "val"].reset_index(drop=True)
        print(f"train {len(tr_df)} ({args.train_on})  val {len(va_df)}  "
              f"val systems {va_df['system'].nunique()}")
        if args.train_on == "train+val":
            print("  ! val is inside training data -- its metrics only track fitting")

    if args.label_znorm:
        # Normalized C: only the label transform differs from config C
        if not args.no_holdout:
            raise SystemExit("--label-znorm requires --no-holdout: amendment A11 defines "
                             "it on the train-all protocol, and the statistics must come "
                             "from exactly the pool being trained on")
        if args.objective != "emos_only":
            raise SystemExit("--label-znorm is the normalized-C control and is defined "
                             f"for --objective emos_only, not {args.objective}")
        st = tr_df.groupby("target_emotion")["eMOS_mean"].agg(["mean", "std", "size"])
        if (st["size"] < 30).any() or (st["std"] < 1e-2).any():
            raise SystemExit("degenerate per-emotion label statistics -- refusing to "
                             "z-score: " + st.to_string())
        # stored in every checkpoint via vars(args)
        args.label_znorm_stats = {e: {"mean": float(r["mean"]), "std": float(r["std"]),
                                      "n": int(r["size"])} for e, r in st.iterrows()}
        tr_df = tr_df.copy()
        tr_df["eMOS_mean"] = ((tr_df["eMOS_mean"] - tr_df["target_emotion"].map(st["mean"]))
                              / tr_df["target_emotion"].map(st["std"]))
        va_df = tr_df
        print("label z-norm, training-only statistics per target emotion:")
        for e, r in st.iterrows():
            print(f"    {e:<10} n={int(r['size']):>5}  mean={r['mean']:.4f}  "
                  f"sd={r['std']:.4f}")
        chk = tr_df.groupby("target_emotion")["eMOS_mean"].agg(["mean", "std"])
        print(f"  after transform: |mean| <= {chk['mean'].abs().max():.2e}, "
              f"sd in [{chk['std'].min():.4f}, {chk['std'].max():.4f}]")
        print("  eMOS_std left in raw units -- it feeds only the ranking loss, which "
              "emos_only does not use")

    tr = VMC(tr_df, wav, index, emb, emb_idx, args.max_s)
    va = VMC(va_df, wav, index, emb, emb_idx, args.max_s)
    tl = DataLoader(tr, batch_sampler=SystemBatchSampler(
        tr_df["system"].to_numpy(), args.batch_size, seed=args.seed,
        mixed_frac=args.mixed_frac), collate_fn=collate)
    vl = DataLoader(va, batch_size=args.batch_size, shuffle=False,
                    collate_fn=collate)

    model = Model(args.trunk, emb.shape[1], args.freeze_layers,
                  lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                  lora_from=args.lora_from_layer,
                  cond_head=args.objective == "cond_reg").to(device)
    model.trunk.gradient_checkpointing_enable()
    trunk_p = [p for p in model.trunk.parameters() if p.requires_grad]
    head_p = [p for n, p in model.named_parameters()
              if not n.startswith("trunk.") and p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": trunk_p, "lr": args.lr_trunk},
        {"params": head_p, "lr": args.lr_head}], weight_decay=0.01)
    steps = args.epochs * len(tl) // args.accum
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[args.lr_trunk, args.lr_head], total_steps=max(steps, 1),
        pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    print(f"trainable trunk params: {sum(p.numel() for p in trunk_p) / 1e6:.1f}M | "
          f"head {sum(p.numel() for p in head_p) / 1e6:.1f}M")

    def crit(m):
        if args.select_on == "macro":
            return m["qMOS"]
        if args.select_on == "pooled":
            return m["qMOS_pooled"]
        return m[args.select_on]

    # snapshot the val predictions at each read-out's own best epoch
    snap_keys = (["emos_post", "emos_reg"]
                 + (["emos_cond"] if args.objective == "cond_reg" else []))
    snaps = ({} if args.objective == "legacy" else
             {k: {"best": -1.0, "epoch": -1, "reg": None, "cat": None, "econd": None}
              for k in snap_keys})

    best, hist = -1, []
    ckpt = ROOT / "checkpoints" / f"{args.tag}.pt"
    ckpt.parent.mkdir(exist_ok=True, parents=True)

    for ep in range(1, args.epochs + 1):
        model.train()
        agg, nb = {}, 0
        opt.zero_grad(set_to_none=True)
        for i, b in enumerate(tl):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                reg, cat, econd = model(b["x"].to(device), b["mask"].to(device),
                                        b["emb"].to(device), b["utmos"].to(device))
                loss, parts = compute_loss(
                    reg.float(), cat.float(),
                    {k: v.to(device) for k, v in b.items() if k not in ("x", "mask")},
                    args.w_rank, args.w_cat, args.mos_only,
                    args.objective, args.w_emos,
                    econd=None if econd is None else econd.float(),
                    emos_loss=args.emos_loss)
            scaler.scale(loss / args.accum).backward()
            if (i + 1) % args.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]], 5.0)
                scaler.step(opt), scaler.update()
                opt.zero_grad(set_to_none=True)
                if sched.last_epoch < sched.total_steps - 1:
                    sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0) + v
            nb += 1

        if args.no_holdout:
            # nothing is held out, so there is no validation pass
            hist.append({"epoch": ep,
                         **{f"train_{k}": v / nb for k, v in agg.items()}})
            print(f"ep{ep:>3}  loss reg={agg['reg']/nb:.4f} rank={agg['rank']/nb:.4f} "
                  f"cat={agg['cat']/nb:.4f}  ||  no held-out data")
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "metrics": {}, "epoch": ep}, ckpt)
            continue

        m, reg_v, cat_v, econd_v = evaluate(model, vl, va_df, device)
        hist.append({"epoch": ep, **{f"train_{k}": v / nb for k, v in agg.items()},
                     **m})
        print(f"ep{ep:>3}  loss reg={agg['reg']/nb:.4f} rank={agg['rank']/nb:.4f} "
              f"cat={agg['cat']/nb:.4f}  ||  val qMOS={m['qMOS']:.4f} "
              f"eMOS={m['eMOS']:.4f} aro={m['aro']:.4f} val={m['val']:.4f} "
              f"dom={m['dom']:.4f} catMAE={m['cat_mae']:.4f} "
              f"POOLED-qMOS={m['qMOS_pooled']:.4f}")

        # each read-out is checkpointed on its own validation criterion (predictions only)
        for key in snaps:
            if m[key] > snaps[key]["best"]:
                snaps[key].update(best=m[key], epoch=ep,
                                  reg=reg_v.copy(), cat=cat_v.copy(),
                                  econd=None if econd_v is None else econd_v.copy())

        # keep the last epoch: no held-out data (train+val), or held-out labels must not choose it (--fixed-epoch)
        if args.train_on == "train+val" or args.fixed_epoch:
            best = crit(m)
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "metrics": m, "epoch": ep}, ckpt)
            why = ("fixed-epoch protocol" if args.fixed_epoch
                   else "no held-out data")
            print(f"        saved epoch {ep} ({why}; last epoch kept)")
        elif crit(m) > best:
            best = crit(m)
            torch.save({"model": model.state_dict(), "args": vars(args),
                        "metrics": m, "epoch": ep}, ckpt)
            print(f"        saved (best val {args.select_on} = {best:.4f})")

    pd.DataFrame(hist).to_csv(ROOT / "outputs" / f"train_{args.tag}.csv", index=False)

    if args.no_holdout:
        # evaluation happens separately, via src/predict_eval_raw.py
        print(f"\nfixed-epoch checkpoint (epoch {args.epochs}): {ckpt}")
        print(f"score it with:  python predict_eval_raw.py --ckpt {ckpt}")
        return

    # reload the best checkpoint and dump its held-out predictions, for out-of-fold pooling
    best_ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ck["model"])
    reg, cat, econd = predict(model, vl, device)
    out = pd.DataFrame({"wav_id": va_df["wav_id"], "system": va_df["system"],
                        "target_emotion": va_df["target_emotion"]})
    for i, c in enumerate(REG):
        out[f"pred_{c}"] = reg[:, i]
        out[f"true_{c}"] = va_df[f"{c}_mean"].to_numpy()
    for i, e in enumerate(EMOTIONS):
        out[f"predcat_{e}"] = np.clip(cat[:, i], 0, None)
        out[f"truecat_{e}"] = va_df[f"perceived_{e}"].to_numpy()
    if econd is not None:
        ti_all = np.array([EMOTIONS.index(e) for e in va_df["target_emotion"]])
        out["pred_eMOS_cond"] = econd[np.arange(len(va_df)), ti_all]
        # all five heads: the probe study needs scores under non-target emotions too
        for i, e in enumerate(EMOTIONS):
            out[f"pred_eMOS_cond_{e}"] = econd[:, i]
    fd = ROOT / "outputs" / "folds"; fd.mkdir(parents=True, exist_ok=True)
    out.to_csv(fd / f"{args.tag}_preds.csv", index=False)
    print(f"out-of-fold predictions: {fd / (args.tag + '_preds.csv')} "
          f"({len(out)} rows, epoch {best_ck['epoch']})")

    def dump(reg, cat, name, epoch, econd=None):
        o = pd.DataFrame({"wav_id": va_df["wav_id"], "system": va_df["system"],
                          "target_emotion": va_df["target_emotion"]})
        for i, c in enumerate(REG):
            o[f"pred_{c}"] = reg[:, i]
            o[f"true_{c}"] = va_df[f"{c}_mean"].to_numpy()
        for i, e in enumerate(EMOTIONS):
            o[f"predcat_{e}"] = np.clip(cat[:, i], 0, None)
            o[f"truecat_{e}"] = va_df[f"perceived_{e}"].to_numpy()
        if econd is not None:
            ti_all = np.array([EMOTIONS.index(e) for e in va_df["target_emotion"]])
            o["pred_eMOS_cond"] = econd[np.arange(len(va_df)), ti_all]
            for i, e in enumerate(EMOTIONS):
                o[f"pred_eMOS_cond_{e}"] = econd[:, i]
        o.to_csv(fd / f"{name}_preds.csv", index=False)
        print(f"  {name}_preds.csv  (selected on {name.split('__')[-1]}, epoch {epoch})")

    for key, sn in snaps.items():
        if sn["reg"] is not None:
            dump(sn["reg"], sn["cat"], f"{args.tag}__{key}", sn["epoch"], sn.get("econd"))
    print(f"\nbest val qMOS macro within-system SRCC = {best:.4f}")
    print(f"baselines: UTMOS+isotonic 0.3802 | ridge(e2v+UTMOS) 0.3864")
    print(f"checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
