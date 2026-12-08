"""Build the utterance-level table for VoiceMOS 2026 Track 2: listener ratings aggregated per utterance, joined with
metadata and audio properties, plus a train/val split that mirrors the official dev set.

Output: work/utt_table.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "vmc2026-track2"

EMOTIONS = ["Neutral", "Angry", "Happy", "Sad", "Surprise"]
# metadata.csv says "Surprise", the listener annotations say "Surprised"
EMOCAT_MAP = {"Surprised": "Surprise"}

RATING_COLS = ["qMOS", "eMOS", "val", "dom", "aro"]


def parse_wavid(wav_id):
    """vmc2026-track2-sysNNN-spkNNN-uttNNN.wav -> (sysNNN, spkNNN, uttNNN)"""
    parts = wav_id.replace(".wav", "").split("-")
    return parts[2], parts[3], parts[4]


def load_metadata():
    rows = []
    with open(DATA / "metadata.csv", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            wav_id, emotion, text = line.split("|", 2)
            rows.append((wav_id, emotion, text))
    df = pd.DataFrame(rows, columns=["wav_id", "target_emotion", "text"])
    df[["system", "speaker", "utt"]] = df["wav_id"].apply(
        lambda w: pd.Series(parse_wavid(w))
    )
    return df


def aggregate_ratings():
    """Per-listener ratings -> one row per utterance."""
    raw = pd.read_csv(DATA / "sets" / "train.csv", sep="|")
    raw["emoCat"] = raw["emoCat"].fillna("")

    agg = raw.groupby("wavID")[RATING_COLS].agg(["mean", "std", "count"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg = agg.rename(columns={"qMOS_count": "n_ratings"})
    agg = agg.drop(columns=[f"{c}_count" for c in RATING_COLS[1:]])

    # fraction of listeners choosing each label (multi-label, so the fractions need not sum to 1)
    perceived = {e: [] for e in EMOTIONS}
    matched, wav_ids = [], []
    for wav_id, grp in raw.groupby("wavID"):
        sets_ = [
            {EMOCAT_MAP.get(c.strip(), c.strip()) for c in s.split(",") if c.strip()}
            for s in grp["emoCat"]
        ]
        n = len(sets_)
        wav_ids.append(wav_id)
        for e in EMOTIONS:
            perceived[e].append(sum(e in s for s in sets_) / n)
        matched.append(sets_)

    perc = pd.DataFrame({f"perceived_{e}": v for e, v in perceived.items()},
                        index=pd.Index(wav_ids, name="wavID"))
    out = agg.join(perc)
    out.index.name = "wav_id"
    return out.reset_index(), raw, dict(zip(wav_ids, matched))


def audio_props(wav_ids, cache=ROOT / "work" / "audio_props.csv"):
    """Header-only read of sample rate and duration; NaN when the file is absent. Cached."""
    known = {}
    if Path(cache).exists():
        prev = pd.read_csv(cache)
        known = {
            r.wav_id: (r.sample_rate, r.duration)
            for r in prev.itertuples()
            if bool(r.wav_exists)
        }

    sr, dur, exists = [], [], []
    todo = [w for w in wav_ids if w not in known]
    bar = tqdm(total=len(todo), desc="audio headers", unit="file", disable=not todo)
    for wav_id in wav_ids:
        if wav_id in known:
            s, d = known[wav_id]
            sr.append(s), dur.append(d), exists.append(True)
            continue
        bar.update(1)
        p = DATA / "wav" / wav_id
        if p.exists():
            info = sf.info(str(p))
            sr.append(info.samplerate)
            dur.append(info.duration)
            exists.append(True)
        else:
            sr.append(np.nan)
            dur.append(np.nan)
            exists.append(False)
    bar.close()

    out = pd.DataFrame({"sample_rate": sr, "duration": dur, "wav_exists": exists})
    Path(cache).parent.mkdir(parents=True, exist_ok=True)
    out.assign(wav_id=wav_ids).to_csv(cache, index=False)
    return out


def assign_split(df, seed=1234):
    """Mirror the dev set: hold out sys011 and a slice of the seen systems taken by (speaker, utterance) content."""
    dev_ids = {
        l.strip()
        for l in open(DATA / "sets" / "dev.scp", encoding="utf-8")
        if l.strip()
    }
    df["split"] = "train"
    df.loc[df["wav_id"].isin(dev_ids), "split"] = "dev"

    n_dev_unseen = (df["split"].eq("dev") & df["system"].eq("sys012")).sum()
    n_dev_seen = df["split"].eq("dev").sum() - n_dev_unseen
    ratio = n_dev_seen / n_dev_unseen

    trn = df["split"].eq("train")
    df.loc[trn & df["system"].eq("sys011"), "split"] = "val"

    n_slice = int(round(df["split"].eq("val").sum() * ratio))
    pool = df[df["split"].eq("train")]
    content = pool["speaker"] + "/" + pool["utt"]
    rng = np.random.RandomState(seed)

    keys = rng.permutation(content.unique())
    sizes = content.value_counts()
    held, total = set(), 0
    for k in keys:
        if total >= n_slice:
            break
        held.add(k)
        total += sizes[k]

    df.loc[pool.index[content.isin(held)], "split"] = "val"
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "work" / "utt_table.csv"))
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    meta = load_metadata()
    agg, raw, _ = aggregate_ratings()

    df = meta.merge(agg, on="wav_id", how="left")
    df = pd.concat([df, audio_props(df["wav_id"].tolist())], axis=1)
    df = assign_split(df, seed=args.seed)
    df["has_labels"] = df["n_ratings"].notna()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"\nwrote {out}  ({len(df)} utterances)")
    print("\nsplit x labels x audio:")
    print(
        df.groupby("split")
        .agg(
            n=("wav_id", "size"),
            labeled=("has_labels", "sum"),
            wav_present=("wav_exists", "sum"),
            systems=("system", "nunique"),
        )
        .to_string()
    )
    print("\nmissing audio by split/system:")
    miss = df[~df["wav_exists"]]
    print(miss.groupby(["split", "system"]).size().to_string())


if __name__ == "__main__":
    main()
