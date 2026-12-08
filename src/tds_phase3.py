"""Phase 3 groundwork on RAVDESS and CREMA-D, settled before any listener target-recognition rate exists.

    audio    one row per audio file: sample rate, channels, format, frames, duration and file-name factors
    counts   valid audio-only (RAVDESS) / voice-only (CREMA-D) category responses per clip; no response is compared
             with the intended emotion
    folds    outer folds by actor number and sex alone: RAVDESS fold = ((actor - 1) // 2) mod 6; CREMA-D males and
             females round-robin over 7 folds in ActorID order (females starting at fold 6); no seed

Validity rules: RAVDESS S5 Table audio-only rows, with "None of these are correct" a valid response that is never a
hit; CREMA-D finishedResponses.csv (queryType 1), dropping responses whose first emotion click came after 10 s.

    python -I src/tds_phase3.py audio
    python -I src/tds_phase3.py counts
    python -I src/tds_phase3.py folds

Writes into `outputs/tds/phase3/audit/` (audio, counts) and `outputs/tds/phase3/` (folds).
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
RAV = EXT / "ravdess"
RAV_S5 = EXT / "ravdess_plos_s5" / "pone.0196391.s008.xlsx"
CRE = EXT / "CREMA-D"
OUT = ROOT / "outputs" / "tds" / "phase3" / "audit"

# RAVDESS file-name fields (Livingstone & Russo 2018, Table 2)
RAV_EMO = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry", 6: "fearful",
           7: "disgust", 8: "surprised"}
RAV_INT = {1: "normal", 2: "strong"}
# CREMA-D file-name fields (README)
CRE_EMO = {"ANG": "angry", "DIS": "disgust", "FEA": "fearful", "HAP": "happy",
           "NEU": "neutral", "SAD": "sad"}
CRE_RESP = {"A", "D", "F", "H", "N", "S"}
# README, "Audio Files": clips whose presented MP3 is not the audio the WAV holds
CRE_PRESENTED_WRONG = {
    "1076_MTI_NEU_XX": "presented MP3 very short, no audio (WAV is fine)",
    "1076_MTI_SAD_XX": "no audio in MP3 or WAV, very short",
    "1064_TIE_SAD_XX": "presented MP3 has no duration",
    "1064_IEO_DIS_MD": "presented MP3 is 1 min long and holds every emotional display of IEO",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def hist(series):
    return {int(k): int(v) for k, v in series.value_counts().sort_index().items()}


def ravdess_files():
    rows = []
    for p in sorted(RAV.glob("Actor_*/*.wav")):
        f = [int(x) for x in p.stem.split("-")]
        if len(f) != 7:
            raise SystemExit(f"unexpected RAVDESS name {p.name}")
        rows.append({"corpus": "ravdess", "clip": p.stem, "path": str(p.relative_to(ROOT)),
                     "actor": f"A{f[6]:02d}", "sex": "M" if f[6] % 2 else "F",
                     "emotion": RAV_EMO[f[2]], "intensity": RAV_INT[f[3]],
                     "statement": f[4], "repetition": f[5], "modality": f[0], "channel": f[1]})
    return pd.DataFrame(rows)


def cremad_files():
    demo = pd.read_csv(CRE / "VideoDemographics.csv")
    sex = dict(zip(demo["ActorID"].astype(str), demo["Sex"].map({"Male": "M", "Female": "F"})))
    rows = []
    for p in sorted((CRE / "AudioWAV").glob("*.wav")):
        actor, sentence, emo, level = p.stem.split("_")
        rows.append({"corpus": "cremad", "clip": p.stem, "path": str(p.relative_to(ROOT)),
                     "actor": actor, "sex": sex[actor], "emotion": CRE_EMO[emo],
                     "intensity": level, "statement": sentence})
    return pd.DataFrame(rows)


def run_audio():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = {}
    frames = []
    for name, df in [("ravdess", ravdess_files()), ("cremad", cremad_files())]:
        info = [sf.info(str(ROOT / p)) for p in df["path"]]
        df["sr"] = [i.samplerate for i in info]
        df["channels"] = [i.channels for i in info]
        df["subtype"] = [i.subtype for i in info]
        df["frames"] = [i.frames for i in info]
        df["duration_s"] = df["frames"] / df["sr"]
        frames.append(df)
        print(f"{name}: {len(df)} files, {df['actor'].nunique()} actors "
              f"({dict(df.drop_duplicates('actor')['sex'].value_counts())}), "
              f"sample rates {hist(df['sr'])}, channels {hist(df['channels'])}, "
              f"formats {dict(df['subtype'].value_counts())}")
        d = df["duration_s"]
        print(f"    duration s: min {d.min():.3f}  median {d.median():.3f}  "
              f"max {d.max():.3f}  total {d.sum() / 3600:.2f} h")
        short = df[d < 0.5]
        print(f"    shorter than 0.5 s: {len(short)} {short['clip'].tolist()}")
        print(f"    clips per emotion: {dict(df['emotion'].value_counts().sort_index())}")
    rav, cre = frames

    # RAVDESS: the complete audio-only speech set is 24 actors x 60
    per_actor = rav.groupby("actor").size()
    checks["RAVDESS: 24 actors x 60 clips, audio-only speech only"] = (
        len(per_actor) == 24 and (per_actor == 60).all()
        and (rav["modality"] == 3).all() and (rav["channel"] == 1).all())
    lab = pd.read_csv(RAV / "RAVDESS_speech_emotion_labels.csv")
    lab_ok = (set(lab["filename"].str.replace(".wav", "", regex=False)) == set(rav["clip"]))
    m = rav.merge(lab.assign(clip=lab["filename"].str.replace(".wav", "", regex=False)),
                  on="clip", suffixes=("", "_lab"))
    lab_ok = lab_ok and len(m) == len(rav) and (
        m["emotion"].str[:3].str.lower() == m["emotion_lab"].str[:3].str.lower()).all()
    checks["RAVDESS: the label CSV supplied with the audio decodes the same names to the same "
           "emotions"] = bool(lab_ok)
    # CREMA-D: 7,442 clips, 91 actors, 48 male and 43 female (README)
    checks["CREMA-D: 7,442 clips from 91 actors"] = len(cre) == 7442 and cre["actor"].nunique() == 91
    sexes = cre.drop_duplicates("actor")["sex"].value_counts()
    checks["CREMA-D: 48 male and 43 female actors"] = (sexes.get("M") == 48 and sexes.get("F") == 43)
    names = pd.read_csv(CRE / "SentenceFilenames.csv")
    checks["CREMA-D: SentenceFilenames.csv lists exactly the WAVs on disk"] = (
        set(names["Filename"]) == set(cre["clip"]) and len(names) == len(cre))
    checks["CREMA-D: the README's mis-presented clips are on disk"] = (
        set(CRE_PRESENTED_WRONG) <= set(cre["clip"]))
    # SV56 assumes one channel; reducing to one is lossless only if both channels hold the same samples
    stereo = rav[rav["channels"] > 1]
    same = []
    for p in stereo["path"]:
        x, _ = sf.read(str(ROOT / p), dtype="int16")
        same.append(bool(np.array_equal(x[:, 0], x[:, 1])))
    print(f"    RAVDESS two-channel files: {stereo['clip'].tolist()}; channels sample-identical: "
          f"{same}")
    checks["RAVDESS: every two-channel file carries the same samples on both channels"] = all(same)
    signal = {}
    for clip in CRE_PRESENTED_WRONG:
        x, _ = sf.read(str(ROOT / cre.loc[cre["clip"] == clip, "path"].iloc[0]), dtype="int16")
        signal[clip] = {"peak_int16": int(np.abs(x.astype(np.int32)).max()),
                        "nonzero_samples": int((x != 0).sum()), "samples": int(len(x))}
        print(f"    CREMA-D {clip}: {signal[clip]}")
    for k, v in checks.items():
        print(f"  [{'ok' if v else 'FAIL'}] {k}")

    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT / "audio_inventory.csv", index=False)
    (OUT / "audio_checks.json").write_text(json.dumps(
        {"checks": {k: bool(v) for k, v in checks.items()},
         "ravdess_two_channel": stereo["clip"].tolist(),
         "cremad_presented_wrong": CRE_PRESENTED_WRONG,
         "cremad_presented_wrong_wav_signal": signal}, indent=2), "utf-8")
    print(f"wrote {OUT / 'audio_inventory.csv'} ({len(out)} rows)")
    if not all(checks.values()):
        raise SystemExit("an inventory check failed -- stop and look")


def ravdess_counts():
    """Valid audio-only category responses per RAVDESS speech clip, from the raw S5 Table."""
    raw = pd.read_excel(RAV_S5, sheet_name="Speech_EmoCategory", header=2)
    resp = [f"R{i}" for i in range(1, 11)]
    print(f"  S5 Speech_EmoCategory: {len(raw)} rows; Modality values "
          f"{sorted(raw['Modality'].dropna().unique())}, Channel values "
          f"{sorted(raw['Channel'].dropna().unique())}")
    ao = raw[raw["Filename"].astype(str).str.startswith("03-01-")].copy()
    print(f"  audio-only speech rows (file name 03-01-*): {len(ao)}; their Modality values "
          f"{sorted(ao['Modality'].unique())}; extensions "
          f"{sorted(ao['Filename'].str.rsplit('.', n=1).str[-1].unique())}")
    ao["clip"] = ao["Filename"].str.rsplit(".", n=1).str[0]
    if ao["clip"].duplicated().any():
        raise SystemExit("RAVDESS: a clip appears twice among the audio-only rows")
    cells = ao[resp]
    vocab = sorted({v for v in pd.unique(cells.values.ravel()) if pd.notna(v)})
    print(f"  response vocabulary (the set of codes, no frequencies): {vocab}")
    as_int = all(float(v).is_integer() for v in vocab)
    if not as_int:
        raise SystemExit(f"RAVDESS: non-integer response codes {vocab}")
    filled = cells.notna()
    return pd.DataFrame({"clip": ao["clip"].values, "n_valid": filled.sum(1).values,
                         "n_slots": len(resp)}), vocab


def cremad_counts():
    """Valid voice-only category responses per CREMA-D clip; no response value compared."""
    cols = ["localid", "queryType", "clipNum", "questNum", "subType", "clipName",
            "sessionNums", "respEmo"]
    fr = pd.read_csv(CRE / "finishedResponses.csv", usecols=cols, dtype={"respEmo": str})
    emo = pd.read_csv(CRE / "finishedEmoResponses.csv",
                      usecols=["sessionNums", "queryType", "questNum", "ttr"])
    names = pd.read_csv(CRE / "SentenceFilenames.csv")
    print(f"  finishedResponses.csv: {len(fr)} responses; queryType values "
          f"{hist(fr['queryType'])}; subType values {hist(fr['subType'])}")
    vo = fr[fr["queryType"] == 1].copy()
    print(f"  voice-only responses: {len(vo)}")
    vocab = sorted(vo["respEmo"].dropna().unique())
    print(f"  response vocabulary (the set, no frequencies): {vocab}")
    clip_of = dict(zip(names["Stimulus_Number"], names["Filename"]))
    vo["clip"] = vo["clipNum"].map(clip_of)
    unmapped = vo["clip"].isna().sum()
    agree = (vo["clip"] == vo["clipName"]).mean()
    print(f"  clipNum -> SentenceFilenames: {unmapped} unmapped; clipName agrees on "
          f"{agree:.4%} of mapped rows")
    vo["in_vocab"] = vo["respEmo"].isin(CRE_RESP)
    # the authors' distracted-response filter: first emotion click later than 10 s
    key = lambda d: d["sessionNums"] * 1000 + d["queryType"] * 100 + d["questNum"]
    slow = set(key(emo[pd.to_numeric(emo["ttr"], errors="coerce") > 10000]))
    vo["distracted"] = key(vo).isin(slow)
    dup = vo.duplicated(["localid", "clip"], keep=False).sum()
    print(f"  responses outside the vocabulary: {(~vo['in_vocab']).sum()}; "
          f"dropped as distracted (> 10 s): {vo['distracted'].sum()}; "
          f"rows sharing a rater and a clip: {dup}")
    vo["valid"] = vo["in_vocab"] & ~vo["distracted"]
    g = vo.groupby("clip")
    out = pd.DataFrame({"n_valid": g["valid"].sum(), "n_valid_no_time_filter": g["in_vocab"].sum(),
                        "n_raters": g["localid"].nunique()}).reset_index()
    return out, vocab


def describe(df, by, col="n_valid"):
    lines = [f"    all clips: {hist(df[col])}"]
    for k, sub in df.groupby(by):
        lines.append(f"    {k}: {hist(sub[col])}")
    return "\n".join(lines)


def run_counts():
    OUT.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(OUT / "audio_inventory.csv")

    print("RAVDESS")
    rc, rvocab = ravdess_counts()
    rav = inv[inv["corpus"] == "ravdess"][["clip", "actor", "sex", "emotion", "intensity"]]
    missing = set(rav["clip"]) - set(rc["clip"])
    extra = set(rc["clip"]) - set(rav["clip"])
    print(f"  clips on disk without a ratings row: {len(missing)}; rated clips not on disk: "
          f"{len(extra)}")
    rav = rav.merge(rc, on="clip", how="left")
    rav["n_valid"] = rav["n_valid"].fillna(0).astype(int)
    print("  valid audio-only category responses per clip:")
    print(describe(rav, "emotion"))
    print("  by emotion x intensity:")
    print(describe(rav.assign(cell=rav["emotion"] + "/" + rav["intensity"]), "cell"))

    print("CREMA-D")
    cc, cvocab = cremad_counts()
    cre = inv[inv["corpus"] == "cremad"][["clip", "actor", "sex", "emotion", "intensity"]]
    missing_c = set(cre["clip"]) - set(cc["clip"])
    extra_c = set(cc["clip"]) - set(cre["clip"])
    print(f"  clips on disk without a voice-only response: {len(missing_c)} "
          f"{sorted(missing_c)[:10]}; responded clips not on disk: {len(extra_c)}")
    cre = cre.merge(cc, on="clip", how="left")
    for c in ["n_valid", "n_valid_no_time_filter", "n_raters"]:
        cre[c] = cre[c].fillna(0).astype(int)
    cre["presented_wrong"] = cre["clip"].isin(CRE_PRESENTED_WRONG)
    print("  valid voice-only category responses per clip (authors' tabulation):")
    print(describe(cre, "emotion"))
    print("  the same without the 10 s filter:")
    print(describe(cre, "emotion", "n_valid_no_time_filter"))
    print("  by emotion x level (authors' tabulation):")
    print(describe(cre.assign(cell=cre["emotion"] + "/" + cre["intensity"]), "cell"))
    for t in range(1, 13):
        print(f"    clips with fewer than {t:2d} valid responses: "
              f"RAVDESS {(rav['n_valid'] < t).sum():4d}   CREMA-D {(cre['n_valid'] < t).sum():4d}")
    # what each candidate minimum would remove, once the README's four clips are gone
    usable = cre[~cre["presented_wrong"]]
    print(f"  CREMA-D candidate minimum counts, over the {len(usable)} clips left after the "
          f"README's {int(cre['presented_wrong'].sum())}:")
    for t in range(5, 10):
        drop = usable[usable["n_valid"] < t]
        by = drop.groupby("emotion").size().reindex(sorted(usable["emotion"].unique()))
        print(f"    at least {t}: removes {len(drop):4d} ({len(drop) / len(usable):6.2%}) from "
              f"{drop['actor'].nunique():2d} actors; by emotion "
              f"{dict(by.fillna(0).astype(int))}")

    rav.to_csv(OUT / "counts_ravdess.csv", index=False)
    cre.to_csv(OUT / "counts_cremad.csv", index=False)
    meta = {"ravdess_source": {"file": str(RAV_S5.relative_to(ROOT)), "sha256": sha(RAV_S5),
                               "sheet": "Speech_EmoCategory", "rows": "file name 03-01-*",
                               "vocabulary": [int(v) for v in rvocab]},
            "cremad_source": {f: sha(CRE / f) for f in
                              ["finishedResponses.csv", "finishedEmoResponses.csv",
                               "SentenceFilenames.csv", "VideoDemographics.csv"]},
            "cremad_vocabulary": cvocab,
            "rule": "counts only; no response is compared with the intended emotion"}
    (OUT / "counts_meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
    print(f"wrote counts_ravdess.csv, counts_cremad.csv, counts_meta.json in {OUT}")


def run_folds():
    inv = pd.read_csv(OUT / "audio_inventory.csv", dtype={"actor": str})
    out_dir = OUT.parent
    for corpus, n_folds in [("ravdess", 6), ("cremad", 7)]:
        actors = (inv[inv["corpus"] == corpus].drop_duplicates("actor")[["actor", "sex"]]
                  .sort_values("actor").reset_index(drop=True))
        if corpus == "ravdess":
            num = actors["actor"].str[1:].astype(int)
            if not ((num % 2 == 1) == (actors["sex"] == "M")).all():
                raise SystemExit("RAVDESS: actor sex does not follow the odd = male rule")
            actors["fold"] = ((num - 1) // 2) % n_folds
        else:
            actors["fold"] = -1
            for sex, start in [("M", 0), ("F", n_folds - 1)]:
                s = actors.index[actors["sex"] == sex]          # already in ActorID order
                actors.loc[s, "fold"] = (start + np.arange(len(s))) % n_folds
        clips = inv[inv["corpus"] == corpus].groupby("actor").size()
        actors["clips"] = actors["actor"].map(clips)
        summary = actors.groupby("fold").agg(actors=("actor", "size"),
                                             male=("sex", lambda s: int((s == "M").sum())),
                                             female=("sex", lambda s: int((s == "F").sum())),
                                             clips=("clips", "sum"),
                                             members=("actor", lambda s: " ".join(s)))
        print(f"{corpus}: {n_folds} outer folds")
        print(summary.to_string())
        sizes = summary["actors"].unique()
        if len(summary) != n_folds or (corpus == "ravdess" and not (
                (summary["male"] == 2).all() and (summary["female"] == 2).all())) or (
                corpus == "cremad" and set(sizes) != {13}):
            raise SystemExit(f"{corpus}: the fold rule did not give the planned folds")
        actors[["actor", "sex", "fold", "clips"]].to_csv(out_dir / f"folds_{corpus}.csv",
                                                        index=False)
        print(f"wrote {out_dir / f'folds_{corpus}.csv'}  sha256 "
              f"{sha(out_dir / f'folds_{corpus}.csv')[:16]}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["audio", "counts", "folds"])
    {"audio": run_audio, "counts": run_counts, "folds": run_folds}[ap.parse_args().step]()


if __name__ == "__main__":
    main()
