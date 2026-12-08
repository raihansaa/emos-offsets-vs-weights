"""NL-U: a nonlinear audio-only read-out (one hidden layer of 32 GELU units) on the frozen `head` features.

Settings are locked; only the bootstrap count and the device can be set. Weight decay and step count are chosen by
GroupKFold(5) by system on the training rows, as `spl_probe.pick_alpha` chooses alpha for U and T. Refuses to run
unless its cell scoring reproduces the published U and T numbers.

    python src/spl_nlprobe.py                # fit, score, contrast
    python src/spl_nlprobe.py --reps 500     # quick bootstrap pass

Writes `outputs/spl/nlprobe_*.csv` and per-utterance predictions in `outputs/spl/probe_preds/`.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

from spl_audit import MIN_CELL_N, MIN_CELL_U, contrast_rows, hier_boot, macro_cell

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "outputs" / "spl" / "probe_feats"
OUT = ROOT / "outputs" / "spl"
PPRED = OUT / "probe_preds"

# Frozen by the exploratory amendment.
SEEDS = [0, 1, 2]
CONFIGS = ["C", "D"]
FEATURE = "head"
HIDDEN = 32
LR = 1e-3
WEIGHT_DECAYS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
STEP_GRID = [250, 500, 1000, 2000]
N_FOLDS = 5


def srcc(a, b):
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else np.nan


class NLHead(torch.nn.Module):
    """One hidden layer, GELU, scalar output.  No target, no metadata, no evaluation label."""

    def __init__(self, d):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(d, HIDDEN), torch.nn.GELU(),
                                       torch.nn.Linear(HIDDEN, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def n_params(d):
    return HIDDEN * d + HIDDEN + HIDDEN + 1


def fit(Xtr, ytr, wd, seed, Xout, steps_at):
    """Full-batch Adam.  Returns {step: predictions on Xout} and the final training loss."""
    torch.manual_seed(seed)
    model = NLHead(Xtr.shape[1]).to(Xtr.device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=wd)
    want, preds, loss = set(steps_at), {}, float("nan")
    for step in range(1, max(steps_at) + 1):
        opt.zero_grad(set_to_none=True)
        out = model(Xtr)
        l = torch.nn.functional.mse_loss(out, ytr)
        l.backward()
        opt.step()
        if step in want:
            loss = float(l.detach())
            with torch.no_grad():
                preds[step] = model(Xout).detach().cpu().numpy()
    return preds, loss


def select(Xtr, ytr, groups, seed, device):
    """GroupKFold(5) by system over training rows only -- mirrors pick_alpha exactly."""
    gkf = GroupKFold(n_splits=min(N_FOLDS, len(np.unique(groups))))
    scores = {(wd, s): [] for wd in WEIGHT_DECAYS for s in STEP_GRID}
    rows = []
    for fold, (tr, te) in enumerate(gkf.split(Xtr, ytr, groups)):
        Xa = torch.as_tensor(Xtr[tr], device=device)
        ya = torch.as_tensor(ytr[tr], device=device)
        Xb = torch.as_tensor(Xtr[te], device=device)
        for wd in WEIGHT_DECAYS:
            preds, _ = fit(Xa, ya, wd, seed, Xb, STEP_GRID)
            for s in STEP_GRID:
                v = srcc(ytr[te], preds[s])
                scores[(wd, s)].append(v)
                rows.append({"fold": fold, "weight_decay": wd, "steps": s, "held_out_srcc": v})
    mean = {k: float(np.nanmean(v)) for k, v in scores.items()}
    best = max(mean, key=lambda k: mean[k])
    return best, mean[best], rows


def consistency_gate():
    """Refuse to run unless our cell scoring reproduces the published U and T numbers."""
    ev = pd.read_csv(FEAT / "eval_rows.csv")
    pub = pd.read_csv(OUT / "probe_results.csv")
    cid = (ev["system"] + "|" + ev["target_emotion"]).astype("category").cat.codes.to_numpy()
    sid = ev["system"].astype("category").cat.codes.to_numpy()
    y = ev["eMOS_mean"].to_numpy()
    worst = 0.0
    for cfg in CONFIGS:
        for seed in SEEDS:
            f = PPRED / f"spl_eval_{cfg}_s{seed}_{FEATURE}_probepreds.csv"
            t = pd.read_csv(f)
            if not (t["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
                raise SystemExit(f"{f.name}: row order does not match eval_rows.csv")
            for probe in ["U", "T"]:
                mine = macro_cell(y, [t[probe].to_numpy()], cid, sid)[0]
                row = pub[(pub.config == cfg) & (pub.seed == seed)
                          & (pub.feature == FEATURE) & (pub.probe == probe)]
                worst = max(worst, abs(mine - float(row.cell_mean.iloc[0])))
    if worst > 1e-9:
        raise SystemExit(f"cell scoring disagrees with probe_results.csv by {worst:.2e} "
                         "-- refusing to add a fourth read-out on a different metric")
    print(f"  [ok] cell scoring reproduces published U/T macro-cell values "
          f"(max |diff| {worst:.1e})")
    return ev, cid, sid, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    print("Check A -- nonlinear audio-only read-out (NL-U)")
    print("protocol frozen in voicemos_spl_exploratory_amendment.md\n")
    ev, cid, sid, y = consistency_gate()

    tr = pd.read_csv(FEAT / "train_rows.csv")
    ytr = tr["eMOS_mean"].to_numpy(np.float32)
    groups = tr["system"].to_numpy()
    device = torch.device(args.device)
    print(f"  device {device}, {len(tr)} training rows, {len(ev)} evaluation rows\n")

    results, sel_rows, t0 = [], [], time.time()
    for cfg in CONFIGS:
        for seed in SEEDS:
            tag = f"spl_eval_{cfg}_s{seed}"
            Xtr = np.load(FEAT / f"{tag}_train_{FEATURE}.npy").astype(np.float32)
            Xev = np.load(FEAT / f"{tag}_eval_{FEATURE}.npy").astype(np.float32)
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6          # training rows only
            Xtr, Xev = (Xtr - mu) / sd, (Xev - mu) / sd
            d = Xtr.shape[1]

            (wd, steps), cv, rows = select(Xtr, ytr, groups, seed, device)
            for r in rows:
                r.update({"config": cfg, "seed": seed})
            sel_rows += rows

            Xa = torch.as_tensor(Xtr, device=device)
            ya = torch.as_tensor(ytr, device=device)
            Xb = torch.as_tensor(Xev, device=device)
            preds, loss = fit(Xa, ya, wd, seed, Xb, [steps])
            p = preds[steps]

            PPRED.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"wav_id": ev["wav_id"], "NL-U": p}).to_csv(
                PPRED / f"{tag}_{FEATURE}_nlprobepreds.csv", index=False)

            cell = macro_cell(y, [p], cid, sid)[0]
            results.append({"config": cfg, "seed": seed, "feature": FEATURE, "probe": "NL-U",
                            "cell_mean": cell, "pooled": srcc(y, p), "dim": d,
                            "n_params": n_params(d), "weight_decay": wd, "steps": steps,
                            "cv_srcc": cv, "final_train_mse": loss})
            print(f"  {tag:<16} wd={wd:<7g} steps={steps:<5} cv={cv:.4f}  "
                  f"train mse={loss:.4f}  macro-cell {cell:.4f}  pooled {srcc(y, p):.4f}",
                  flush=True)

    res = pd.DataFrame(results)
    res.to_csv(OUT / "nlprobe_results.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "nlprobe_selection.csv", index=False)

    # contrasts on the identical resamples, as in the probe study
    crows = []
    for seed in SEEDS:
        cols, labels = [], []
        for cfg in CONFIGS:
            tag = f"spl_eval_{cfg}_s{seed}"
            t = pd.read_csv(PPRED / f"{tag}_{FEATURE}_probepreds.csv")
            n = pd.read_csv(PPRED / f"{tag}_{FEATURE}_nlprobepreds.csv")
            for probe in ["U", "T"]:
                cols.append(t[probe].to_numpy())
                labels.append(f"{cfg}->{probe}")
            cols.append(n["NL-U"].to_numpy())
            labels.append(f"{cfg}->NL-U")
        i = {lab: k for k, lab in enumerate(labels)}
        obs = macro_cell(y, cols, cid, sid)
        rng = np.random.RandomState(seed)
        boot = hier_boot(y, cols, cid, sid, macro_cell, args.reps, rng)
        pairs = []
        for cfg in CONFIGS:
            pairs += [((f"{cfg}->NL-U", i[f"{cfg}->NL-U"]), (f"{cfg}->U", i[f"{cfg}->U"])),
                      ((f"{cfg}->T", i[f"{cfg}->T"]), (f"{cfg}->NL-U", i[f"{cfg}->NL-U"]))]
        crows += contrast_rows("macro-cell SRCC", "all systems", seed, pairs, boot, obs)
    con = pd.DataFrame(crows)
    con.to_csv(OUT / "nlprobe_contrasts.csv", index=False)

    print(f"\n{'contrast':<22}{'seed':>5}{'observed':>11}{'lo95':>10}{'hi95':>10}{'frac>0':>9}")
    for _, r in con.iterrows():
        print(f"{r.contrast:<22}{r.seed:>5}{r.observed:>+11.4f}{r.lo95:>+10.4f}"
              f"{r.hi95:>+10.4f}{r.frac_positive:>9.3f}")

    n_sel = len(sel_rows) // len(STEP_GRID)
    print(f"\nfit accounting: {n_sel} selection fits + {len(results)} final fits, "
          f"no encoder training.  elapsed {time.time() - t0:.0f}s")
    print(f"wrote {OUT / 'nlprobe_results.csv'}, nlprobe_contrasts.csv, nlprobe_selection.csv")


if __name__ == "__main__":
    main()
