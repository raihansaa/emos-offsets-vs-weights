"""Coverage audit: do we hold every evaluation utterance, which evaluation systems were seen in training, and which are
natural speech (from the organizers' ESD_utts_eval.csv and DT_utts_eval.csv)?

Writes outputs/spl/eval_{coverage,systems,utts}.csv and prints the report.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "vmc2026_track2_eval_phase_distro"
OUT = ROOT / "outputs" / "spl"
EMOTIONS = ["Neutral", "Angry", "Happy", "Sad", "Surprise"]
# eval_GT_labels.csv spells the categories differently from metadata.csv
CAT_KEY = {"Neutral": "neutral", "Angry": "angry", "Happy": "happy",
           "Sad": "sad", "Surprise": "surprised"}


def parse_cat(s):
    """'angry:0.25|happy:0.0|...' -> fraction of listeners per emotion."""
    d = dict(p.split(":") for p in str(s).split("|"))
    return [float(d[CAT_KEY[e]]) for e in EMOTIONS]


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    official = [l.strip() for l in (EVAL / "sets" / "eval.csv").read_text().splitlines() if l.strip()]
    official = [l.split(",")[0] for l in official]
    meta = pd.read_csv(EVAL / "metadata.csv", sep="|", header=None,
                       names=["wav_id", "target_emotion", "text"])
    local = sorted(p.name for p in (EVAL / "wav").glob("*.wav"))
    gt = pd.read_csv(ROOT / "eval_GT_labels.csv").rename(columns={"wav": "wav_id"})

    tr = pd.read_csv(ROOT / "work" / "utt_table.csv")
    tr = tr[tr["has_labels"] & tr["wav_exists"]]
    seen_sys, seen_spk = set(tr["system"]), set(tr["speaker"])

    # natural-speech systems, straight from the organizers' external-data manifests
    natural = {}
    for f, src in [("ESD_utts_eval.csv", "ESD"), ("DT_utts_eval.csv", "DailyTalk")]:
        for s in set(re.findall(r"sys\d+", (EVAL / f).read_text())):
            natural[s] = src

    d = meta.merge(gt, on="wav_id", how="left")
    d["system"] = d["wav_id"].str.extract(r"(sys\d+)")
    d["speaker"] = d["wav_id"].str.extract(r"(spk\d+)")
    d["seen_system"] = d["system"].isin(seen_sys)
    d["seen_speaker"] = d["speaker"].isin(seen_spk)
    d["source"] = d["system"].map(natural).fillna("synthetic")
    d["is_natural"] = d["source"] != "synthetic"
    d[[f"lis_{e}" for e in EMOTIONS]] = pd.DataFrame(
        [parse_cat(c) for c in d["CAT"]], index=d.index)
    d["plurality"] = [EMOTIONS[i] for i in
                      d[[f"lis_{e}" for e in EMOTIONS]].to_numpy().argmax(1)]
    d["target_hit"] = d["plurality"] == d["target_emotion"]

    cov = {
        "official_eval_count": len(official),
        "metadata_count": len(meta),
        "local_wav_count": len(local),
        "intersection_count": len(set(official) & set(local)),
        "missing_count": len(set(official) - set(local)),
        "duplicate_local": len(local) - len(set(local)),
        "gt_label_count": len(gt),
        "gt_matched": int(d["EMOS"].notna().sum()),
        "coverage_percent": 100.0 * len(set(official) & set(local)) / max(len(official), 1),
        "overlap_with_train_utts": len(set(d["wav_id"]) & set(tr["wav_id"])),
        "labelled_train_systems": len(seen_sys),
        "eval_systems": d["system"].nunique(),
        "eval_systems_seen": int(d.groupby("system")["seen_system"].first().sum()),
        "eval_systems_unseen": int((~d.groupby("system")["seen_system"].first()).sum()),
        "eval_utts_seen_system": int(d["seen_system"].sum()),
        "eval_utts_unseen_system": int((~d["seen_system"]).sum()),
        "eval_utts_natural": int(d["is_natural"].sum()),
        "eval_utts_synthetic": int((~d["is_natural"]).sum()),
        "eval_speakers": d["speaker"].nunique(),
        "eval_speakers_unseen": int((~d.groupby("speaker")["seen_speaker"].first()).sum()),
        "target_plurality_agreement": float(d["target_hit"].mean()),
    }
    pd.DataFrame([cov]).T.rename(columns={0: "value"}).to_csv(OUT / "eval_coverage.csv")

    sysrow = (d.groupby("system")
              .agg(n_utts=("wav_id", "size"), seen_system=("seen_system", "first"),
                   source=("source", "first"), n_speakers=("speaker", "nunique"),
                   n_unseen_speakers=("seen_speaker", lambda s: int((~s).sum() > 0)),
                   emos_mean=("EMOS", "mean"),
                   target_agreement=("target_hit", "mean"))
              .reset_index())
    sysrow["train_utts"] = sysrow["system"].map(tr["system"].value_counts()).fillna(0).astype(int)
    sysrow["share_of_eval"] = sysrow["n_utts"] / len(d)
    sysrow.to_csv(OUT / "eval_systems.csv", index=False)
    d.drop(columns=["text"]).to_csv(OUT / "eval_utts.csv", index=False)

    w = 46
    print("=" * 72); print("1. COVERAGE"); print("=" * 72)
    for k, v in cov.items():
        print(f"  {k:<{w}} {v:.4f}" if isinstance(v, float) else f"  {k:<{w}} {v}")
    print()
    print("=" * 72); print("2. EVAL SYSTEMS  (seen = present in labelled training data)")
    print("=" * 72)
    print(sysrow.to_string(index=False,
          formatters={"emos_mean": "{:.2f}".format, "target_agreement": "{:.3f}".format,
                      "share_of_eval": "{:.3f}".format}))
    print()
    print("=" * 72); print("3. PRE-REGISTERED EVALUATION SUBSETS"); print("=" * 72)
    for name, m in [("all systems (official)", pd.Series(True, index=d.index)),
                    ("seen systems", d["seen_system"]),
                    ("unseen systems", ~d["seen_system"]),
                    ("unseen minus sys010", (~d["seen_system"]) & (d["system"] != "sys010")),
                    ("synthetic only", ~d["is_natural"]),
                    ("natural only", d["is_natural"])]:
        sub = d[m]
        print(f"  {name:<24} n={len(sub):>5}  ({len(sub)/len(d):>5.1%})  "
              f"systems={sub['system'].nunique():>2}  "
              f"largest system={sub['system'].value_counts(normalize=True).max():.1%}"
              if len(sub) else f"  {name:<24} n=0")
    print(f"\nWrote {OUT/'eval_coverage.csv'}, {OUT/'eval_systems.csv'}, {OUT/'eval_utts.csv'}")


if __name__ == "__main__":
    main()
