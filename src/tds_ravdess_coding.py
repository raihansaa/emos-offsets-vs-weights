"""Why A22's RAVDESS label check stopped the first `tds_external.py labels` run: compares the strict hit coding with
the authors' accuracy coding (S5 `Speech_RawAccuracy`, S1 `PropCorr`) and with the paper's neutral/calm rule.

    python -I src/tds_ravdess_coding.py

Writes `outputs/tds/phase3/audit/ravdess_coding.log`; reads listener responses and the authors' coding only.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S5 = ROOT / "external" / "ravdess_plos_s5" / "pone.0196391.s008.xlsx"
S1 = ROOT / "external" / "ravdess" / "pone.0196391.s004.xlsx"
OUT = ROOT / "outputs" / "tds" / "phase3" / "audit" / "ravdess_coding.log"
R = [f"R{i}" for i in range(1, 11)]
NAMES = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry", 6: "fearful", 7: "disgust",
         8: "surprised", 9: "none of these"}
LOW = [1, 2]                    # neutral and calm, accepted for each other by the authors


def sheet(path, name, header):
    d = pd.read_excel(path, sheet_name=name, header=header)
    d = d[d["Filename"].astype(str).str.startswith("03-01-")]
    return d.assign(clip=d["Filename"].str.rsplit(".", n=1).str[0]).set_index("clip")


def main():
    lines = []
    say = lambda s="": (lines.append(s), print(s))
    cat = sheet(S5, "Speech_EmoCategory", 2)
    acc = sheet(S5, "Speech_RawAccuracy", 2).loc[cat.index]
    s1 = sheet(S1, "Speech", 1).loc[cat.index]
    named = np.array([int(c.split("-")[2]) for c in cat.index])
    codes, auth = cat[R].to_numpy(float), acc[R].to_numpy(float)
    strict = (codes == named[:, None]).astype(int)
    low = np.isin(named, LOW)[:, None] & np.isin(codes, LOW)
    lenient = ((codes == named[:, None]) | low).astype(int)

    say(f"RAVDESS audio-only speech: {len(named):,} clips, {codes.size:,} ratings")
    say(f"authors' coding values: {sorted(np.unique(auth).tolist())}")
    say(f"S1 PropCorr equals the mean of the authors' coding, clip by clip: "
        f"{np.abs(auth.mean(1) - s1['PropCorr'].to_numpy(float)).max() == 0}")
    say()
    say("strict coding (response == intended) against the authors' coding")
    d = pd.DataFrame({"intended": np.repeat(named, 10), "response": codes.ravel(),
                      "strict": strict.ravel(), "authors": auth.ravel()})
    off = d[d["strict"] != d["authors"]]
    say(f"  ratings that disagree: {len(off):,} of {len(d):,}")
    for (i, r, s, a), n in off.groupby(["intended", "response", "strict", "authors"]).size().items():
        say(f"    intended {NAMES[i]:<9} response {NAMES[int(r)]:<9} strict {s} authors {a:.0f}: {n:,}")
    rate_s, rate_a = strict.mean(1), auth.mean(1)
    say(f"  clips whose strict rate differs from S1 PropCorr: "
        f"{int((np.abs(rate_s - s1['PropCorr'].to_numpy(float)) > 1e-9).sum()):,} of {len(named):,}")
    for e in LOW:
        m = named == e
        say(f"    {NAMES[e]}: {int((rate_s[m] != rate_a[m]).sum())} of {int(m.sum())} clips")
    say()
    say("neutral/calm rule (the paper: 'responses of neutral or calm were accepted as correct "
        "for both neutral and calm expressions')")
    say(f"  equals the authors' coding, rating by rating: {np.array_equal(lenient, auth)}")
    say(f"  rate equals S1 PropCorr, clip by clip: "
        f"{np.abs(lenient.mean(1) - s1['PropCorr'].to_numpy(float)).max() < 1e-9}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
