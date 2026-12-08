"""Recompute every reported bootstrap SD from its saved replicate array (no labels needed).

    python -X utf8 -I outputs/revision/checks/sd_from_replicates.py

Covers A28, its additions 2 and 4 to 9, and the letter's values (`letter/letter_values_sd.csv`): SD with ddof = 1 over
the finite replicates. A consistency check, not an independent reimplementation. A28 Part 3 (Table II) saved no
replicate arrays, so its SDs are not rechecked here.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REV = ROOT / "outputs" / "revision"
ADD4 = REV / "a28" / "addition4" / "results"
ADD5 = REV / "a28" / "addition5" / "results"
ADD7 = REV / "a28" / "addition7" / "results"
ADD8 = REV / "a28" / "addition8" / "results"
ADD9 = REV / "a28" / "addition9" / "results"
ADD6 = REV / "a28" / "addition6" / "results"
worst, n, keys = 0.0, 0, {}


def take(sd_reported, d, source):
    global worst, n
    d = d[np.isfinite(d)]
    sd = float(np.std(d, ddof=1))
    worst, n = max(worst, abs(sd - sd_reported)), n + 1
    keys[source] = sd


for folder, table in [(REV / "a28" / "results", "bootstrap_sd.csv"), (REV / "a28" / "addition2" / "results",
                                                                      "bootstrap_sd.csv"), (ADD4, "replay_sd.csv"),
                      (ADD5, "replay_sd.csv")]:
    z, g = np.load(folder / "bootstrap_contrasts.npz"), pd.read_csv(folder / table)
    for r in g.itertuples():
        take(r.boot_sd, z[f"{r.analysis}|{r.place}|{r.view}|{r.who}|{r.contrast}"], r.source)
z = np.load(ADD4 / "bootstrap_contrasts.npz")
for i, r in enumerate(pd.read_csv(ADD4 / "development.csv").itertuples()):     # addition 4, Part 2
    key = f"A28.4|{r.place}|{r.view}|{r.who}|{r.quantity}"
    if key in z.files:
        take(r.boot_sd, z[key], f"outputs/revision/a28/addition4/results/development.csv:{i + 2}")
z5 = np.load(ADD5 / "bootstrap_contrasts.npz")                                  # addition 5, Part 2 and the
for name, kfmt in [("development.csv", "A28.5|{place}|{view}|{who}|{quantity}"),  # encoder-mean REC-L R_target
                   ("recl_encoder_mean.csv", "A25|{place}|{view}|{who}|{quantity}")]:
    for i, r in enumerate(pd.read_csv(ADD5 / name).itertuples()):
        take(r.boot_sd, z5[kfmt.format(place=r.place, view=r.view, who=r.who, quantity=r.quantity)],
             f"outputs/revision/a28/addition5/results/{name}:{i + 2}")
if (ADD7 / "bootstrap_contrasts.npz").exists():                                # addition 7, all four parts
    z7 = np.load(ADD7 / "bootstrap_contrasts.npz")
    for i, r in enumerate(pd.read_csv(ADD7 / "replay_sd.csv").itertuples()):
        take(r.boot_sd, z7[f"{r.analysis}|{r.place}|{r.view}|{r.who}|{r.contrast}"], r.source)
    for name in ["swap_parts.csv", "recl_rtarget.csv"]:
        for i, r in enumerate(pd.read_csv(ADD7 / name).itertuples()):
            take(r.boot_sd, z7[f"A28.7|{r.place}|{r.view}|{r.who}|{r.quantity}"],
                 f"outputs/revision/a28/addition7/results/{name}:{i + 2}")
if (ADD8 / "bootstrap_contrasts.npz").exists():                                # addition 8, Parts A and B
    z8 = np.load(ADD8 / "bootstrap_contrasts.npz")
    for r in pd.read_csv(ADD8 / "replay_sd.csv").itertuples():
        take(r.boot_sd, z8[f"{r.analysis}|{r.place}|{r.view}|{r.who}|{r.contrast}"], r.source)
    for i, r in enumerate(pd.read_csv(ADD8 / "development.csv").itertuples()):
        take(r.boot_sd, z8[f"A28.8|{r.place}|{r.view}|{r.who}|{r.quantity}"],
             f"outputs/revision/a28/addition8/results/development.csv:{i + 2}")
if (ADD9 / "bootstrap_cells.npz").exists():                                    # addition 9, Fig. 2's cells
    z9 = np.load(ADD9 / "bootstrap_cells.npz")
    for i, r in enumerate(pd.read_csv(ADD9 / "swap_cells.csv").itertuples()):
        take(r.boot_sd, z9[f"A28.9|evaluation|cell|{r.who}|{r.read_out} read-out on {r.utterances}"],
             f"outputs/revision/a28/addition9/results/swap_cells.csv:{i + 2}")
if (ADD6 / "bootstrap.npz").exists():                                          # addition 6, nested CV in training
    z6 = np.load(ADD6 / "bootstrap.npz")
    for i, r in enumerate(pd.read_csv(ADD6 / "summary.csv").itertuples()):
        take(r.boot_sd, z6[f"A28.6|training, held-out systems x transcripts|{r.who}|{r.quantity}"],
             f"outputs/revision/a28/addition6/results/summary.csv:{i + 2}")
c = np.load(ADD4 / "cue_panel_boot.npz")
for i, r in enumerate(pd.read_csv(ADD4 / "cue_panel_sd.csv").itertuples()):     # addition 4, Part 3
    if r.prespecified:
        take(r.boot_sd, c[f"{r.emotion}|{r.feature}"], f"outputs/revision/a28/addition4/results/cue_panel_sd.csv:{i + 2}")
lv = pd.read_csv(REV / "letter" / "letter_values_sd.csv")
for s in lv.source:                     # a paired difference of two saved cue arrays: "...npz:A|feature - B|feature"
    if "cue_panel_boot.npz:" in s:
        a, b = s.split("cue_panel_boot.npz:")[1].split(" - ")
        d = c[a] - c[b]
        d = d[np.isfinite(d)]
        keys[s] = float(np.std(d, ddof=1))
missing = [s for s in lv.source if s not in keys]
if missing:
    sys.exit(f"letter values without a saved replicate array: {missing}")
lw = max(abs(keys[s] - v) for s, v in zip(lv.source, lv.bootstrap_sd))
print(f"{n} reported rows: max |SD from saved replicates - reported SD| = {worst:.1e}")
print(f"{len(lv)} letter values: max |SD from saved replicates - letter SD| = {lw:.1e}")
ok = worst <= 1e-12 and lw <= 1e-12
print("ALL SDS MATCH THEIR REPLICATE ARRAYS" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
