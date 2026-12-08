"""Phases 3-5 on RAVDESS and CREMA-D: does INT beat U+E inside each intended emotion
when the outcome is the listener target-recognition rate?

A21's pipeline is reused unchanged; the read-outs run at K = 8 (RAVDESS) and K = 6 (CREMA-D), with each penalty chosen
by actor-grouped inner CV on R_target inside every outer-training set.

    cache     SV56-normalised audio -> 16 kHz float32 cache
    levels    speech level of that cache
    feats     frozen pooled hidden states; audio only
    e2v       zero-shot emotion2vec+ posteriors (context only)
    selftest  solver, nesting, scorer and bootstrap checks
    labels    the listener target-recognition rate under A22's rules
    fit       nested actor-disjoint CV; every outer-test row predicted, none scored
    hash      SHA-256 of every label, prediction and selection file
    score     the locked scorer, once -> outputs/tds/phase5/EXTERNAL_RESULTS.md
    dryrun    `fit` and `score` on synthetic labels, in a scratch directory

Runs under `python -I`.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I drops the script directory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external"
RAV_S1 = EXT / "ravdess" / "pone.0196391.s004.xlsx"
RAV_S5 = EXT / "ravdess_plos_s5" / "pone.0196391.s008.xlsx"
CRE = EXT / "CREMA-D"
TDS = ROOT / "outputs" / "tds"
P3, P4, P5 = TDS / "phase3", TDS / "phase4", TDS / "phase5"
AUDIT = P3 / "audit"
PROTOCOL = TDS / "protocols" / "A22_protocol.md"
CORRECTION = TDS / "protocols" / "A22_correction_1.md"
LOG = ROOT / "voicemos_spl_plan_amendments.md"
WORK = ROOT / "work" / "tds_ext"
FEATS = P4 / "feats"
SR = 16000

# Frozen by amendment A22.
CORPORA = {
    "ravdess": {"emotions": ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust",
                             "surprised"], "folds": 6, "min_valid": 10},
    "cremad": {"emotions": ["neutral", "happy", "sad", "angry", "fearful", "disgust"],
               "folds": 7, "min_valid": 6},          # chosen from the count audit alone (A22)
}
RAV_LOW = (1, 2)    # neutral and calm codes, each a hit for the other's clips (A22 correction 1)
COMMON_FOUR = ["neutral", "angry", "happy", "sad"]
ENCODERS = ["wavlm", "hubert"]
EMO_MIN_N, CELL_MIN_N, FOLD_MIN_N, MIN_DISTINCT = 30, 20, 10, 5
REPS, BOOT_SEED = 4000, 0
SPLITS, SPLIT_SEED = 1000, 0
# emotion2vec+ class of each intended emotion; RAVDESS "calm" has none and is left out
E2V = {"neutral": "neutral", "happy": "happy", "sad": "sad", "angry": "angry",
       "fearful": "fearful", "disgust": "disgusted", "surprised": "surprised"}
CRE_LETTER = {"angry": "A", "disgust": "D", "fearful": "F", "happy": "H", "neutral": "N",
              "sad": "S"}
PAIRS = [("INT", "U+E"), ("T", "U+E"), ("INT", "T"), ("U+E", "U"), ("NL-INT", "NL-(U+E)"),
         ("NL-(U+E)", "NL-U"), ("NL-T", "NL-(U+E)"), ("NL-INT", "NL-T")]
PRIMARY = ("INT", "U+E")
NL_PRIMARY = ("NL-INT", "NL-(U+E)")


def sha(path, n=64):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:n]


class Paths:
    """Where labels, predictions and results go; a dry run writes somewhere else entirely."""

    def __init__(self, dry=False):
        base = TDS / "phase4_dryrun" if dry else None
        self.dry = dry
        self.labels = base / "labels" if dry else P3 / "labels"
        self.preds = base / "preds" if dry else P4 / "preds"
        self.sel = base / "selection" if dry else P4 / "selection"
        self.results = base / "results" if dry else P5


@contextmanager
def emotion_set(names):
    """Run Phase 1's classes at another K by rebinding the module globals they read; restored on exit."""
    import spl_probe as sp
    import tds_phase1 as p1
    old = (p1.EMOTIONS, p1.K, sp.EMOTIONS)
    p1.EMOTIONS, p1.K, sp.EMOTIONS = list(names), len(names), list(names)
    try:
        yield len(names)
    finally:
        p1.EMOTIONS, p1.K, sp.EMOTIONS = old


def lambda_w_grid(k):
    from tds_phase2 import ALPHAS2
    return sorted(set(ALPHAS2) | {k * a for a in ALPHAS2})


def candidates(fit, Xn, en, k):
    """`tds_phase2.candidates` with the lambda_w grid widened by this corpus's K."""
    from tds_phase2 import ALPHAS2, LAMBDA_D2
    lws = lambda_w_grid(k)
    for a in ALPHAS2:
        yield "U", a, np.nan, fit.u.predict(Xn, en, a)
    for a in ALPHAS2:
        yield "T", k * a, a, fit.t.predict(Xn, en, a)
    for lw in lws:
        yield "U+E", lw, np.inf, fit.w.predict(Xn, en, [fit.w.ue_coef(lw)] * k)
    for ld in LAMBDA_D2:
        for lw, coefs in fit.w.int_coefs(ld, lws).items():
            yield "INT", lw, ld, fit.w.predict(Xn, en, coefs)


def cache_frame(corpus):
    idx = pd.read_csv(WORK / f"wav16k_{corpus}_index.csv")
    return np.load(WORK / f"wav16k_{corpus}.npy", mmap_mode="r"), idx


def inventory():
    return pd.read_csv(AUDIT / "audio_inventory.csv", dtype={"actor": str})


def run_cache():
    import soundfile as sf
    from cache_audio import load            # the VoiceMOS cache's own reader
    manifest = json.loads((AUDIT / "sv56_manifest.json").read_text("utf-8"))
    inv = inventory()
    WORK.mkdir(parents=True, exist_ok=True)
    for corpus in CORPORA:
        npy, index = WORK / f"wav16k_{corpus}.npy", WORK / f"wav16k_{corpus}_index.csv"
        if npy.exists() and index.exists():
            print(f"[skip] {npy.name} exists")
            continue
        src = WORK / "sv56" / corpus
        clips = sorted(p.stem for p in src.glob("*.wav"))
        left_out = set(manifest["corpora"][corpus]["left_out"])
        expected = sorted(set(inv.loc[inv["corpus"] == corpus, "clip"]) - left_out)
        if clips != expected:
            raise SystemExit(f"{corpus}: the normalised files are not the audited set minus "
                             f"the {len(left_out)} left out")
        lengths = [int(np.ceil(sf.info(str(src / f"{c}.wav")).duration * SR)) + 16 for c in clips]
        out = np.lib.format.open_memmap(WORK / f"wav16k_{corpus}.partial.npy", mode="w+",
                                        dtype=np.float32, shape=(int(np.sum(lengths)),))
        rows, pos = [], 0
        for c in clips:
            path = src / f"{c}.wav"
            raw, _ = sf.read(str(path), dtype="int16")
            x = load(path)
            out[pos:pos + len(x)] = x
            rows.append({"clip": c, "offset": pos, "length": len(x),
                         "clipped_samples": int((np.abs(raw.astype(np.int32)) >= 32767).sum())})
            pos += len(x)
        out.flush()
        del out
        (WORK / f"wav16k_{corpus}.partial.npy").rename(npy)
        t = pd.DataFrame(rows)
        t.to_csv(index, index=False)
        print(f"{corpus}: {len(t)} clips cached, {pos / SR / 3600:.2f} h; clips with a sample at "
              f"full scale after SV56: {(t['clipped_samples'] > 0).sum()}")


def run_levels():
    """`tds_audits.run_levels` measured on every external clip instead of a sample."""
    inv = inventory().set_index("clip")
    vm = pd.read_csv(TDS / "audits" / "level_audit.csv")
    rows = []
    for corpus in CORPORA:
        wav, idx = cache_frame(corpus)
        for r in idx.itertuples():
            x = np.asarray(wav[r.offset:r.offset + r.length], dtype=np.float64)
            frames = x[:len(x) // 320 * 320].reshape(-1, 320)
            p = 10 * np.log10((frames ** 2).mean(1) + 1e-12)
            rows.append({"corpus": corpus, "clip": r.clip, "emotion": inv.at[r.clip, "emotion"],
                         "rms_dBFS": 10 * np.log10(np.mean(x ** 2) + 1e-12),
                         "active_dBFS": 10 * np.log10(np.mean(10 ** (p[p > p.max() - 30] / 10))),
                         "peak_dBFS": 20 * np.log10(np.abs(x).max() + 1e-12),
                         "clipped_samples": r.clipped_samples})
    t = pd.DataFrame(rows)
    t.to_csv(AUDIT / "level_audit_external.csv", index=False, float_format="%.3f")
    s = t.groupby(["corpus", "emotion"]).agg(
        clips=("clip", "size"), rms_mean=("rms_dBFS", "mean"), rms_sd=("rms_dBFS", "std"),
        active_mean=("active_dBFS", "mean"), active_sd=("active_dBFS", "std"),
        peak_max=("peak_dBFS", "max"), clips_at_full_scale=("clipped_samples",
                                                            lambda v: int((v > 0).sum())))
    print(s.to_string(float_format="%.2f"))
    print(f"\nVoiceMOS systems (level_audit.csv): overall RMS {vm.rms_dBFS_mean.min():.2f} to "
          f"{vm.rms_dBFS_mean.max():.2f} dBFS, crude active level {vm.active_dBFS_mean.min():.2f} "
          f"to {vm.active_dBFS_mean.max():.2f} dBFS")
    for corpus, g in t.groupby("corpus"):
        print(f"{corpus}: overall RMS {g.rms_dBFS.mean():.2f} dBFS (SD {g.rms_dBFS.std():.2f}), "
              f"crude active level {g.active_dBFS.mean():.2f} dBFS (SD {g.active_dBFS.std():.2f})")
    s.to_csv(AUDIT / "level_summary_external.csv", float_format="%.3f")
    print(f"wrote {AUDIT / 'level_audit_external.csv'}")


def run_feats(encoder, device):
    import torch
    import transformers
    from transformers import AutoModel
    from tds_frozen_feats import ENCODERS as SOURCES, pooled
    FEATS.mkdir(parents=True, exist_ok=True)
    src = SOURCES[encoder]
    pre = json.loads((src / "preprocessor_config.json").read_text("utf-8"))
    model = AutoModel.from_pretrained(str(src)).to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    width = 2 * model.config.hidden_size
    meta = {"encoder": encoder, "checkpoint": src.name,
            "model_sha256": sha(src / "model.safetensors"),
            "config_sha256": sha(src / "config.json"), "preprocessor": pre,
            "layers_stored": "hidden_states[0..12], then their uniform average",
            "per_layer": "mean over frames, then population std over frames",
            "input": "SV56-normalised, 16 kHz float32, whole clip, one utterance per pass",
            "torch": torch.__version__, "transformers": transformers.__version__, "corpora": {}}
    with torch.no_grad():
        for corpus in CORPORA:
            path = FEATS / f"{encoder}_{corpus}.npy"
            wav, idx = cache_frame(corpus)
            rows_path = FEATS / f"{corpus}_rows.csv"
            idx[["clip"]].to_csv(rows_path, index=False)
            if not path.exists():
                tmp = path.with_suffix(".partial.npy")
                out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(
                    len(idx), model.config.num_hidden_layers + 2, width))
                t0 = time.time()
                for i, r in enumerate(idx.itertuples()):
                    out[i] = pooled(model, wav[r.offset:r.offset + r.length],
                                    pre["do_normalize"], device)
                if not np.isfinite(out).all():
                    raise SystemExit(f"{encoder} {corpus}: non-finite features")
                worst = 0.0
                for i in np.random.RandomState(0).choice(len(idx), 5, replace=False):
                    r = idx.iloc[i]
                    worst = max(worst, float(np.abs(pooled(
                        model, wav[r.offset:r.offset + r.length], pre["do_normalize"], device)
                        - out[i]).max()))
                out.flush()
                del out
                tmp.rename(path)
                print(f"  {encoder} {corpus}: {len(idx)} clips in {time.time() - t0:.0f}s; "
                      f"5 rows recomputed, max |diff| {worst:.1e}", flush=True)
            meta["corpora"][corpus] = {
                "rows": len(idx), "rows_sha256": sha(rows_path),
                "cache_sha256": sha(WORK / f"wav16k_{corpus}.npy"),
                "cache_index_sha256": sha(WORK / f"wav16k_{corpus}_index.csv"),
                "features_sha256": sha(path)}
    (FEATS / f"{encoder}_meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
    print(f"wrote {FEATS / (encoder + '_meta.json')}")


def run_e2v(device):
    """emotion2vec+ large, zero-shot, as run_emotion2vec.py ran it on the VoiceMOS audio."""
    from funasr import AutoModel
    from run_emotion2vec import MODEL_ID, short_label
    out_dir = P4 / "e2v"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModel(model=MODEL_ID, hub="hf", device=device, disable_update=True)
    for corpus in CORPORA:
        path = out_dir / f"probs_{corpus}.csv"
        if path.exists():
            print(f"[skip] {path.name} exists")
            continue
        wav, idx = cache_frame(corpus)
        rows = []
        for r in idx.itertuples():
            x = np.array(wav[r.offset:r.offset + r.length], dtype=np.float32)
            res = model.generate(x, granularity="utterance", extract_embedding=False,
                                 disable_pbar=True)[0]
            row = {"clip": r.clip}
            row.update({short_label(lab): float(sc) for lab, sc in zip(res["labels"], res["scores"])})
            rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  {corpus}: {len(rows)} clips -> {path}")


def run_selftest():
    import tds_phase1 as p1
    from scipy.stats import spearmanr
    from tds_phase2 import ALPHAS2
    for corpus, spec in CORPORA.items():
        with emotion_set(spec["emotions"]) as k:
            rng = np.random.RandomState(0)
            n, d = 1200, 7
            X = rng.randn(n, d)
            e = rng.randint(0, k, n)
            y = X @ rng.randn(d) + (X * rng.randn(k, d)[e]).sum(1) + rng.randn(k)[e] + rng.randn(n)
            Xn, en = rng.randn(300, d), rng.randint(0, k, 300)
            w = p1.Within(X, y, e)
            gap = max(float(np.abs(w.predict(Xn, en, w.int_coefs(ld, [lw])[lw])
                                   - p1.dense_int(X, y, e, lw, ld, Xn, en)).max())
                      for lw, ld in [(1, 1), (50, 10), (k, 1000), (5e4, 1), (1, 1e6), (500, 100)])
            print(f"  {corpus} K={k}: INT solver vs dense constrained solve   max |diff| {gap:.1e}")
            assert gap < 1e-8
            Z, Zn = np.hstack([np.eye(k)[e], X]), np.hstack([np.eye(k)[en], Xn])
            ue = w.predict(Xn, en, [w.ue_coef(30.0)] * k)
            gap = float(np.abs(ue - Zn @ np.linalg.solve(
                Z.T @ Z + np.diag([0.0] * k + [30.0] * d), Z.T @ y)).max())
            print(f"  {corpus} K={k}: U+E vs dummy ridge, dummies free      max |diff| {gap:.1e}")
            assert gap < 1e-8
            gap = float(np.abs(w.predict(Xn, en, w.int_coefs(1e13, [30.0])[30.0]) - ue).max())
            print(f"  {corpus} K={k}: INT at lambda_delta=1e13 vs U+E      max |diff| {gap:.1e}")
            assert gap < 1e-6
            fit = p1.Fitted(X, y, e)
            gap = max(float(np.abs(fit.predict("INT", k * a, a, Xn, en)
                                   - fit.predict("T", k * a, a, Xn, en)).max()) for a in ALPHAS2)
            print(f"  {corpus} K={k}: INT on lambda_w = K lambda_delta vs T  max |diff| {gap:.1e}")
            assert gap < 1e-9
            got = {(m, lw, ld) for m, lw, ld, _ in candidates(fit, Xn, en, k)}
            assert all(("INT", k * a, a) in got for a in ALPHAS2), "T's diagonal is off the grid"
            assert all(("INT", lw, np.inf) in got for lw in lambda_w_grid(k))
            print(f"  {corpus} K={k}: grid holds T's diagonal and U+E's edge; "
                  f"{sum(m == 'INT' for m, *_ in got)} INT points")
    # the scorer against scipy, ties included
    rng = np.random.RandomState(1)
    yv = rng.randint(0, 11, 500) / 10
    codes = rng.randint(0, 4, 500)
    P = np.column_stack([yv + rng.randn(500), rng.randint(0, 3, 500).astype(float)])
    R, elig = per_group(yv, P, codes, 4, 10)
    ref = np.array([[spearmanr(yv[codes == g], P[codes == g, j]).statistic for j in range(2)]
                    for g in range(4)])
    assert np.allclose(R, ref, atol=1e-12) and elig.all()
    print(f"  per_group vs scipy.stats.spearmanr, with ties   max |diff| "
          f"{np.abs(R - ref).max():.1e}")
    # the actor bootstrap against a plain loop
    actor = rng.randint(0, 12, 500)
    a = actor_boot(yv, P, {"g": (codes, 4, 10)}, actor, 20, np.random.RandomState(5))["g"][0]
    acts, r2 = np.unique(actor), np.random.RandomState(5)
    for b in range(20):
        idx = np.concatenate([np.flatnonzero(actor == acts[i])
                              for i in r2.randint(0, len(acts), len(acts))])
        ref = [[spearmanr(yv[idx][codes[idx] == g], P[idx][codes[idx] == g, j]).statistic
                for j in range(2)] for g in range(4)]
        assert np.allclose(a[b], ref, atol=1e-12, equal_nan=True)
    print("  actor bootstrap vs a plain loop with scipy, 20 resamples: identical")
    # the fold-stratified bootstrap and the per-fold scorer, against plain loops
    fold = actor % 3
    fb = fold_boot(yv, P, {"g": (codes, 4, 10)}, actor, fold, 10, np.random.RandomState(6))["g"][0]
    r3 = np.random.RandomState(6)
    for b in range(10):
        for f in range(3):
            acts_f = np.unique(actor[fold == f])
            idx = np.concatenate([np.flatnonzero((fold == f) & (actor == acts_f[i]))
                                  for i in r3.randint(0, len(acts_f), len(acts_f))])
            ref = [[spearmanr(yv[idx][codes[idx] == g], P[idx][codes[idx] == g, j]).statistic
                    if (codes[idx] == g).sum() >= 10 else np.nan for j in range(2)]
                   for g in range(4)]
            assert np.allclose(fb[b, f], ref, atol=1e-12, equal_nan=True)
    R, E = by_fold(yv, P, {"g": (codes, 4, 10)}, fold)["g"]
    ref = np.mean([np.mean([spearmanr(yv[(fold == f) & (codes == g)],
                                      P[(fold == f) & (codes == g), 0]).statistic
                            for g in range(4)]) for f in range(3)])
    assert abs(float(fold_mean(R, E, [0])[0]) - ref) < 1e-12
    print("  fold-stratified bootstrap and per-fold R_target vs plain loops: identical")
    print("SELFTEST PASSED")


def frozen():
    for p in [PROTOCOL, CORRECTION]:
        if not p.exists():
            raise SystemExit(f"{p.relative_to(ROOT)} does not exist: amendment A22 and its "
                             "correction must be frozen before a listener target-recognition "
                             "rate is computed")
    if CORPORA["cremad"]["min_valid"] is None:
        raise SystemExit("the CREMA-D minimum count is not set")


def ravdess_labels():
    R = [f"R{i}" for i in range(1, 11)]
    rows = lambda d: d[d["Filename"].astype(str).str.startswith("03-01-")].assign(
        clip=lambda t: t["Filename"].str.rsplit(".", n=1).str[0]).set_index("clip")
    cat = rows(pd.read_excel(RAV_S5, sheet_name="Speech_EmoCategory", header=2))
    acc = rows(pd.read_excel(RAV_S5, sheet_name="Speech_RawAccuracy", header=2)).loc[cat.index]
    s1 = rows(pd.read_excel(RAV_S1, sheet_name="Speech", header=1)).loc[cat.index]
    named = np.array([int(c.split("-")[2]) for c in cat.index])
    if not (cat["EmotionID"].to_numpy(int) == named).all():
        raise SystemExit("RAVDESS: EmotionID disagrees with the emotion the file name encodes")
    codes = cat[R].to_numpy(float)
    low = np.isin(named, RAV_LOW)[:, None] & np.isin(codes, RAV_LOW)
    hits = ((codes == named[:, None]) | low).astype(int)
    checks = {
        "hits equal the authors' own accuracy coding (S5 Speech_RawAccuracy), rating by rating":
            bool(np.array_equal(hits, acc[R].to_numpy(float))),
        "hit rate equals the published proportion correct (S1 PropCorr), clip by clip":
            bool(np.abs(hits.mean(1) - s1["PropCorr"].to_numpy(float)).max() < 1e-9),
        "every clip has 10 filled category responses": bool(np.isfinite(codes).all())}
    return pd.DataFrame({"clip": cat.index, "n_valid": 10, "hits": hits.sum(1)}), hits, checks


def cremad_labels(counts):
    cols = ["localid", "queryType", "clipNum", "questNum", "sessionNums", "respEmo", "dispEmo"]
    fr = pd.read_csv(CRE / "finishedResponses.csv", usecols=cols, dtype={"respEmo": str,
                                                                          "dispEmo": str})
    emo = pd.read_csv(CRE / "finishedEmoResponses.csv",
                      usecols=["sessionNums", "queryType", "questNum", "ttr"])
    names = pd.read_csv(CRE / "SentenceFilenames.csv")
    vo = fr[fr["queryType"] == 1].copy()
    vo["clip"] = vo["clipNum"].map(dict(zip(names["Stimulus_Number"], names["Filename"])))
    key = lambda d: d["sessionNums"] * 1000 + d["queryType"] * 100 + d["questNum"]
    slow = set(key(emo[pd.to_numeric(emo["ttr"], errors="coerce") > 10000]))
    vo = vo[vo["respEmo"].isin(set(CRE_LETTER.values())) & ~key(vo).isin(slow)]
    inv = inventory().set_index("clip")
    vo["target"] = vo["clip"].map(lambda c: CRE_LETTER[inv.at[c, "emotion"]])
    vo["hit"] = (vo["respEmo"] == vo["target"]).astype(int)
    g = vo.groupby("clip")
    t = pd.DataFrame({"n_valid": g.size(), "hits": g["hit"].sum()}).reset_index()
    disp = set(vo["dispEmo"].dropna().unique())
    checks = {"valid counts equal the count audit's, clip by clip": bool(
        t.set_index("clip")["n_valid"].reindex(counts["clip"]).fillna(0).astype(int).to_numpy()
        .tolist() == counts["n_valid"].tolist())}
    if disp <= set(CRE_LETTER.values()):
        checks["the displayed emotion of every response is the one the file name encodes"] = bool(
            (vo["dispEmo"] == vo["target"]).all())
    ratings = vo[["clip", "hit"]].reset_index(drop=True)
    return t, ratings, checks


def run_labels():
    frozen()
    paths = Paths()
    paths.labels.mkdir(parents=True, exist_ok=True)
    inv = inventory()
    out = {}
    for corpus, spec in CORPORA.items():
        folds = pd.read_csv(P3 / f"folds_{corpus}.csv", dtype={"actor": str})
        cached = set(pd.read_csv(WORK / f"wav16k_{corpus}_index.csv")["clip"])
        base = inv[inv["corpus"] == corpus][["clip", "actor", "sex", "emotion", "intensity"]]
        base = base.merge(folds[["actor", "fold"]], on="actor")
        if corpus == "ravdess":
            t, hits, checks = ravdess_labels()
        else:
            counts = pd.read_csv(AUDIT / "counts_cremad.csv")
            t, ratings, checks = cremad_labels(counts)
        lab = base.merge(t, on="clip", how="left")
        lab[["n_valid", "hits"]] = lab[["n_valid", "hits"]].fillna(0).astype(int)
        lab["y"] = lab["hits"] / lab["n_valid"].where(lab["n_valid"] > 0)
        lab["audio"] = lab["clip"].isin(cached)
        lab["included"] = lab["audio"] & (lab["n_valid"] >= spec["min_valid"])
        for k, v in checks.items():
            print(f"  [{'ok' if v else 'FAIL'}] {corpus}: {k}")
        if not all(checks.values()):
            raise SystemExit(f"{corpus}: a label check failed -- stop and look")
        if corpus == "ravdess":                 # nothing is written before the checks pass
            np.save(paths.labels / "ratings_ravdess.npy", hits)
            pd.Series(t["clip"]).to_csv(paths.labels / "ratings_ravdess_rows.csv", index=False)
        else:
            ratings.to_csv(paths.labels / "ratings_cremad.csv", index=False)
        lab.to_csv(paths.labels / f"labels_{corpus}.csv", index=False)
        out[corpus] = {"clips": len(lab), "no_audio": int((~lab["audio"]).sum()),
                       "below_min_valid": int((lab["audio"] & ~lab["included"]).sum()),
                       "included": int(lab["included"].sum()),
                       "min_valid": spec["min_valid"]}
        print(f"  {corpus}: {out[corpus]}")
    (paths.labels / "labels_summary.json").write_text(json.dumps(out, indent=2), "utf-8")


def corpus_rows(paths, corpus):
    lab = pd.read_csv(paths.labels / f"labels_{corpus}.csv", dtype={"actor": str})
    return lab[lab["included"]].reset_index(drop=True)


def features(encoder, corpus, clips):
    """The A21 hidden state of `encoder` for `clips`, in that order; (rows, 1536)."""
    from tds_phase2 import LAYERS
    cfg = json.loads((TDS / "phase2" / "pipeline.json").read_text("utf-8"))[encoder]
    order = pd.read_csv(FEATS / f"{corpus}_rows.csv")["clip"]
    pos = pd.Series(np.arange(len(order)), index=order).loc[clips].to_numpy()
    F = np.load(FEATS / f"{encoder}_{corpus}.npy", mmap_mode="r")
    return np.array(F[:, LAYERS.index(cfg["layer"])])[pos], cfg["prescale"], cfg["layer"]


def run_fit(paths, family, device, quick=False, only=None):
    import tds_phase1 as p1
    from spl_nlprobe import STEP_GRID, WEIGHT_DECAYS, srcc
    from tds_phase2 import NL, Pipeline, first_max, nl_predict
    wds, steps_grid = (WEIGHT_DECAYS[-1:], STEP_GRID[:1]) if quick else (WEIGHT_DECAYS, STEP_GRID)
    paths.preds.mkdir(parents=True, exist_ok=True)
    paths.sel.mkdir(parents=True, exist_ok=True)
    for corpus, spec in CORPORA.items():
        if only and corpus not in only:
            continue
        lab = corpus_rows(paths, corpus)
        y = lab["y"].to_numpy(np.float64)
        e = np.array([spec["emotions"].index(x) for x in lab["emotion"]])
        fold = lab["fold"].to_numpy()
        for encoder in ENCODERS:
            out_path = paths.preds / f"{corpus}_{encoder}_{family}.csv"
            if out_path.exists():
                print(f"[skip] {out_path.name} exists")
                continue
            F, prescale, layer = features(encoder, corpus, lab["clip"])
            models = p1.LINEAR if family == "linear" else list(NL)
            pred = {m: np.full(len(lab), np.nan) for m in models}
            cv_rows, chosen, t0 = [], [], time.time()
            with emotion_set(spec["emotions"]) as k:
                q = p1.onehot(e)
                for f in range(spec["folds"]):
                    tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                    inner = []
                    for g in sorted(set(fold[tr])):
                        a, b = tr[fold[tr] != g], tr[fold[tr] == g]
                        pipe = Pipeline(F[a], prescale)
                        inner.append((g, a, b, pipe(F[a]), pipe(F[b])))
                    pipe = Pipeline(F[tr], prescale)
                    Xtr, Xte = pipe(F[tr]), pipe(F[te])
                    pca_id = hashlib.sha256(np.ascontiguousarray(pipe.V).tobytes()).hexdigest()[:16]
                    if family == "linear":
                        rows = []
                        for g, a, b, Xa, Xb in inner:
                            fit = p1.Fitted(Xa, y[a], e[a])
                            for cand, (m, lw, ld, p) in enumerate(candidates(fit, Xb, e[b], k)):
                                rows.append({"outer_fold": f, "inner_fold": g, "cand": cand,
                                             "model": m, "lambda_w": lw, "lambda_delta": ld,
                                             "pooled": srcc(y[b], p),
                                             "r_target": p1.r_target_1(y[b], p, e[b])})
                        cv = pd.DataFrame(rows)
                        cv_rows += rows
                        final = p1.Fitted(Xtr, y[tr], e[tr])
                        for m in models:
                            c = p1.choose(cv, m, "r_target")
                            pred[m][te] = final.predict(m, c.lambda_w, c.lambda_delta, Xte, e[te])
                            chosen.append({"outer_fold": f, "model": m, "lambda_w": c.lambda_w,
                                           "lambda_delta": c.lambda_delta,
                                           "inner_r_target": c.score, "pca": pca_id})
                    else:
                        for m, (target_in, _) in NL.items():
                            aug = (lambda X, Q: np.hstack([X, Q])) if target_in else (lambda X, Q: X)
                            held = {(wd, s): [] for wd in wds for s in steps_grid}
                            for g, a, b, Xa, Xb in inner:
                                for wd in wds:
                                    p = nl_predict(m, aug(Xa, q[a]), y[a], q[a], wd, aug(Xb, q[b]),
                                                   q[b], steps_grid, device)
                                    for s in steps_grid:
                                        v = p1.r_target_1(y[b], p[s], e[b])
                                        held[(wd, s)].append(v)
                                        cv_rows.append({"outer_fold": f, "inner_fold": g,
                                                        "model": m, "weight_decay": wd,
                                                        "steps": s, "r_target": v})
                            mean = {kk: float(np.nanmean(v)) for kk, v in held.items()}
                            wd, s = first_max(mean)
                            pred[m][te] = nl_predict(m, aug(Xtr, q[tr]), y[tr], q[tr], wd,
                                                     aug(Xte, q[te]), q[te], [s], device)[s]
                            chosen.append({"outer_fold": f, "model": m, "weight_decay": wd,
                                           "steps": s, "inner_r_target": mean[(wd, s)],
                                           "pca": pca_id})
                    print(f"  {corpus} {encoder} {family} outer fold {f}: {len(tr)} training rows, "
                          f"{len(te)} predicted  [{time.time() - t0:.0f}s]", flush=True)
            if any(np.isnan(v).any() for v in pred.values()):
                raise SystemExit(f"{corpus} {encoder} {family}: a row was left unpredicted")
            frame = lab[["clip", "actor", "fold", "emotion", "intensity"]].copy()
            for m in models:
                frame[m] = pred[m]
            frame.to_csv(out_path, index=False)
            pd.DataFrame(cv_rows).to_csv(paths.sel / f"{corpus}_{encoder}_{family}_inner.csv",
                                         index=False)
            pd.DataFrame(chosen).assign(layer=layer, prescale=prescale).to_csv(
                paths.sel / f"{corpus}_{encoder}_{family}_chosen.csv", index=False)
            print(f"  wrote {out_path.name}; outer-test rows predicted, not scored", flush=True)


def run_hash(paths):
    files = (sorted(paths.labels.glob("*")) + sorted(paths.preds.glob("*.csv"))
             + sorted(paths.sel.glob("*.csv")) + sorted(FEATS.glob("*_meta.json"))
             + sorted((P4 / "e2v").glob("*.csv"))
             + sorted(P3.glob("folds_*.csv")) + [AUDIT / "sv56_manifest.json"]
             + [ROOT / "src" / f for f in ["tds_external.py", "tds_phase1.py", "tds_phase2.py",
                                          "spl_probe.py", "spl_nlprobe.py", "spl_audit.py",
                                          "tds_phase3.py", "tds_ext_sv56.py", "cache_audio.py",
                                          "tds_frozen_feats.py", "tds_ravdess_coding.py"]])
    lines = ["| file | sha256 |", "|---|---|"]
    lines += [f"| `{f.relative_to(ROOT).as_posix()}` | `{sha(f)}` |" for f in files]
    stamp = time.strftime("%Y-%m-%d %H:%M")
    text = (f"## A22 hashes of the external predictions, written {stamp} before `score`\n\n"
            + "\n".join(lines) + "\n")
    out = (TDS / "phase4_dryrun" if paths.dry else P4) / "HASHES.md"
    out.write_text(text, "utf-8")
    print(text)


def score_guard(paths, reps):
    """`score` runs once, at B = 4000, on the files hashed in the amendment log (A22 item 20); dry runs are exempt."""
    if paths.dry:
        return
    if reps != REPS:
        raise SystemExit(f"score runs once, at B = {REPS}; not at {reps}")
    if (paths.results / "EXTERNAL_RESULTS.md").exists():
        raise SystemExit("score has already run once (A22 item 20); its results stand")
    hashes = P4 / "HASHES.md"
    if not hashes.exists():
        raise SystemExit("run `hash` first, then append HASHES.md to the amendment log")
    text = hashes.read_text("utf-8").replace("\r\n", "\n").strip()
    if text not in LOG.read_text("utf-8").replace("\r\n", "\n"):
        raise SystemExit("HASHES.md does not stand in the amendment log; append it before scoring")
    pairs = re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", text)
    if not pairs:
        raise SystemExit("HASHES.md lists no files")
    changed = [f for f, h in pairs if sha(ROOT / f) != h]
    if changed:
        raise SystemExit(f"changed since they were hashed: {changed}")
    print(f"score guard: {len(pairs)} hashed files unchanged; HASHES.md stands in the log")


def group_index(codes, n_groups):
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(n_groups + 1))
    return [order[bounds[g]:bounds[g + 1]] for g in range(n_groups)]


def per_group(y, P, codes, n_groups, min_n):
    """Spearman of y against every column of P inside each group (average ranks); eligibility from labels only."""
    from tds_phase1 import rank_corr
    R = np.full((n_groups, P.shape[1]), np.nan)
    elig = np.zeros(n_groups, bool)
    for g, rows in enumerate(group_index(codes, n_groups)):
        if len(rows) >= min_n and len(np.unique(y[rows])) > MIN_DISTINCT:
            elig[g] = True
            R[g] = rank_corr(y[rows], P[rows])
    return R, elig


def actor_boot(y, P, groupings, actor, reps, rng):
    """Paired actor bootstrap: actors with replacement, all their rows; every column scored on the same resample."""
    acts = np.unique(actor)
    rows_of = [np.flatnonzero(actor == a) for a in acts]
    out = {name: (np.empty((reps, n, P.shape[1])), np.empty((reps, n), bool))
           for name, (_, n, _) in groupings.items()}
    for b in range(reps):
        idx = np.concatenate([rows_of[i] for i in rng.randint(0, len(acts), len(acts))])
        for name, (codes, n, min_n) in groupings.items():
            out[name][0][b], out[name][1][b] = per_group(y[idx], P[idx], codes[idx], n, min_n)
    return out


def mean_over(R, elig, cols, groups=None):
    """Mean over eligible, defined groups of each column; R is (..., G, M)."""
    V = R[..., cols] if groups is None else R[..., groups, :][..., cols]
    E = elig if groups is None else elig[..., groups]
    ok = E[..., None] & ~np.isnan(V)
    with np.errstate(invalid="ignore"):
        return np.where(ok, V, 0).sum(-2) / ok.sum(-2)


def paired(R, elig, a, b, groups=None):
    """Mean over the groups where BOTH columns are defined of (a - b)."""
    Va, Vb = R[..., a], R[..., b]
    E = elig
    if groups is not None:
        Va, Vb, E = Va[..., groups], Vb[..., groups], elig[..., groups]
    ok = E & ~np.isnan(Va) & ~np.isnan(Vb)
    with np.errstate(invalid="ignore"):
        return np.where(ok, Va - Vb, 0).sum(-1) / ok.sum(-1)


def split_half(hit_rows, groups, n_groups, rng, splits):
    """Split-half reliability of the hit rate inside each group, Spearman-Brown corrected, mean over random splits."""
    H = np.asarray(hit_rows, float)
    valid = np.isfinite(H)
    n = valid.sum(1)
    out = np.full((splits, n_groups), np.nan)
    idx = group_index(groups, n_groups)
    for s in range(splits):
        key = np.where(valid, rng.rand(*H.shape), np.inf)
        rank = key.argsort(1).argsort(1)
        first = valid & (rank < (n // 2)[:, None])
        second = valid & ~first
        h1 = np.where(first, H, 0).sum(1) / first.sum(1)
        h2 = np.where(second, H, 0).sum(1) / second.sum(1)
        for g, rows in enumerate(idx):
            if len(rows) > 2 and h1[rows].std() > 0 and h2[rows].std() > 0:
                r = np.corrcoef(h1[rows], h2[rows])[0, 1]
                out[s, g] = 2 * r / (1 + r)
    return out


def fold_boot(y, P, groupings, actor, fold, reps, rng):
    """Paired actor bootstrap inside each outer fold: each fold's own actors redrawn, all their clips kept."""
    fs = np.unique(fold)
    rows_of = [[np.flatnonzero((fold == f) & (actor == a)) for a in np.unique(actor[fold == f])]
               for f in fs]
    out = {name: (np.empty((reps, len(fs), n, P.shape[1])), np.empty((reps, len(fs), n), bool))
           for name, (_, n, _) in groupings.items()}
    for b in range(reps):
        for i, rows in enumerate(rows_of):
            idx = np.concatenate([rows[j] for j in rng.randint(0, len(rows), len(rows))])
            for name, (codes, n, min_n) in groupings.items():
                out[name][0][b, i], out[name][1][b, i] = per_group(y[idx], P[idx], codes[idx],
                                                                   n, min_n)
    return out


def by_fold(y, P, groupings, fold):
    """`per_group` inside every outer fold: {name: ((F, G, M), (F, G))}."""
    fs = np.unique(fold)
    out = {}
    for name, (codes, n, min_n) in groupings.items():
        parts = [per_group(y[fold == f], P[fold == f], codes[fold == f], n, min_n) for f in fs]
        out[name] = (np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts]))
    return out


def fold_mean(R, E, cols, groups=None):
    """Per fold the mean over eligible, defined groups; then the mean over folds."""
    with np.errstate(invalid="ignore"):
        return np.nanmean(mean_over(R, E, cols, groups), axis=-2)


def fold_paired(R, E, a, b, groups=None):
    """Per fold the paired mean of (a - b) over groups defined for both; then over folds."""
    with np.errstate(invalid="ignore"):
        return np.nanmean(paired(R, E, a, b, groups), axis=-1)


def run_score(paths, reps):
    import warnings
    from spl_audit import interval
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    paths.results.mkdir(parents=True, exist_ok=True)
    score_rows, con_rows, rel_rows, fold_rows = [], [], [], []
    undefined = {"primary": 0, "pooled": 0}
    for corpus, spec in CORPORA.items():
        lab = corpus_rows(paths, corpus)
        names = spec["emotions"]
        K = len(names)
        y = lab["y"].to_numpy(np.float64)
        emo = np.array([names.index(x) for x in lab["emotion"]])
        cells = sorted({(a, b) for a, b in zip(lab["emotion"], lab["intensity"])})
        cell = np.array([cells.index((a, b)) for a, b in zip(lab["emotion"], lab["intensity"])])
        fold, actor = lab["fold"].to_numpy(), lab["actor"].to_numpy()
        cols, labels = [], []
        for encoder in ENCODERS:
            for family in ["linear", "nl"]:
                t = pd.read_csv(paths.preds / f"{corpus}_{encoder}_{family}.csv")
                if not (t["clip"].to_numpy() == lab["clip"].to_numpy()).all():
                    raise SystemExit(f"{corpus} {encoder} {family}: rows do not match the labels")
                for m in t.columns.drop(["clip", "actor", "fold", "emotion", "intensity"]):
                    cols.append(t[m].to_numpy(np.float64))
                    labels.append(f"{encoder}->{m}")
        e2v_path = P4 / "e2v" / f"probs_{corpus}.csv"
        if e2v_path.exists():
            z = pd.read_csv(e2v_path).set_index("clip").loc[lab["clip"]]
            cols.append(np.array([z.iloc[i][E2V[x]] if x in E2V else 0.0
                                  for i, x in enumerate(lab["emotion"])]))
            labels.append("emotion2vec+->zero-shot target posterior")
        P = np.column_stack(cols)
        col = {k: i for i, k in enumerate(labels)}
        model_cols = [i for i, k in enumerate(labels) if not k.startswith("emotion2vec")]
        e2v_groups = [g for g, x in enumerate(names) if x in E2V]
        four = [names.index(x) for x in COMMON_FOUR]

        # primary: inside every outer fold, then averaged over folds
        groupings = {"emotion": (emo, K, FOLD_MIN_N), "cell": (cell, len(cells), FOLD_MIN_N)}
        obs = by_fold(y, P, groupings, fold)
        bt = fold_boot(y, P, groupings, actor, fold, reps, np.random.RandomState(BOOT_SEED))
        # beside it: the pooled out-of-fold version, unstratified actors
        pooled_g = {"emotion": (emo, K, EMO_MIN_N)}
        pobs = {k: per_group(y, P, c, n, mn) for k, (c, n, mn) in pooled_g.items()}
        pbt = actor_boot(y, P, pooled_g, actor, reps, np.random.RandomState(BOOT_SEED))
        nan_in = lambda R, E: int(np.isnan(R[E][:, model_cols]).sum())
        undefined["primary"] += nan_in(*obs["emotion"]) + nan_in(*bt["emotion"])
        undefined["pooled"] += nan_in(*pobs["emotion"]) + nan_in(*pbt["emotion"])

        views = {"R_target": ("emotion", None, obs, bt, fold_mean, fold_paired),
                 "R_target common four": ("emotion", four, obs, bt, fold_mean, fold_paired),
                 "emotion x level": ("cell", None, obs, bt, fold_mean, fold_paired),
                 "R_target pooled out-of-fold": ("emotion", None, pobs, pbt,
                                                 lambda R, E, c, g=None: mean_over(R, E, c, g),
                                                 paired)}
        for view, (gname, groups, O, B, mean_fn, pair_fn) in views.items():
            R0, E0 = O[gname]
            RB, EB = B[gname]
            for lab_name, j in col.items():
                if lab_name.startswith("emotion2vec"):
                    if gname != "emotion":
                        continue
                    grp = e2v_groups if groups is None else groups
                else:
                    grp = groups
                o = float(np.asarray(mean_fn(R0, E0, [j], grp)).ravel()[0])
                _, lo, hi, _, _ = interval(np.asarray(mean_fn(RB, EB, [j], grp))[:, 0])
                score_rows.append({"corpus": corpus, "view": view,
                                   "encoder": lab_name.split("->")[0],
                                   "model": lab_name.split("->")[1], "value": o, "lo95": lo,
                                   "hi95": hi})
            for a, b in PAIRS:
                ds_obs, ds_boot = [], []
                for encoder in ENCODERS:
                    ia, ib = col[f"{encoder}->{a}"], col[f"{encoder}->{b}"]
                    d0, dB = float(pair_fn(R0, E0, ia, ib, groups)), pair_fn(RB, EB, ia, ib, groups)
                    ds_obs.append(d0)
                    ds_boot.append(dB)
                    _, lo, hi, frac, n = interval(dB)
                    con_rows.append({"corpus": corpus, "view": view, "who": encoder,
                                     "contrast": f"{a} - {b}", "observed": d0, "lo95": lo,
                                     "hi95": hi, "frac_positive": frac, "valid_reps": n})
                d0, dB = float(np.mean(ds_obs)), np.mean(ds_boot, 0)
                _, lo, hi, frac, n = interval(dB)
                con_rows.append({"corpus": corpus, "view": view, "who": "encoder mean",
                                 "contrast": f"{a} - {b}", "observed": d0, "lo95": lo,
                                 "hi95": hi, "frac_positive": frac, "valid_reps": n})

        # per-emotion INT - (U+E) and NL-INT - NL-(U+E), inside folds
        R0, E0 = obs["emotion"]
        RB, EB = bt["emotion"]
        for g, x in enumerate(names):
            for a, b in [PRIMARY, NL_PRIMARY]:
                ds_obs, ds_boot = [], []
                for enc in ENCODERS:
                    ia, ib = col[f"{enc}->{a}"], col[f"{enc}->{b}"]
                    ds_obs.append(float(fold_paired(R0, E0, ia, ib, [g])))
                    ds_boot.append(fold_paired(RB, EB, ia, ib, [g]))
                for who, d0, dB in list(zip(ENCODERS, ds_obs, ds_boot)) + [
                        ("encoder mean", float(np.mean(ds_obs)), np.mean(ds_boot, 0))]:
                    _, lo, hi, frac, n = interval(dB) if np.isfinite(dB).any() else \
                        (np.nan,) * 4 + (0,)
                    con_rows.append({"corpus": corpus, "view": f"emotion: {x}", "who": who,
                                     "contrast": f"{a} - {b}", "observed": d0, "lo95": lo,
                                     "hi95": hi, "frac_positive": frac, "valid_reps": n})

        # every fold's own value of the primary contrasts, for the supplement
        for fi, f in enumerate(np.unique(fold)):
            for a, b in [PRIMARY, ("T", "U+E"), ("INT", "T"), NL_PRIMARY]:
                row = {"corpus": corpus, "fold": int(f), "contrast": f"{a} - {b}",
                       "clips": int((fold == f).sum())}
                for enc in ENCODERS:
                    row[enc] = float(paired(R0[fi], E0[fi], col[f"{enc}->{a}"],
                                            col[f"{enc}->{b}"]))
                fold_rows.append(row)

        # split-half reliability of the outcome, never used to rescale anything
        rng = np.random.RandomState(SPLIT_SEED)
        if corpus == "ravdess":
            H = np.load(paths.labels / "ratings_ravdess.npy").astype(float)
            order = pd.read_csv(paths.labels / "ratings_ravdess_rows.csv")["clip"]
            H = H[pd.Series(np.arange(len(order)), index=order).loc[lab["clip"]].to_numpy()]
        else:
            r = pd.read_csv(paths.labels / "ratings_cremad.csv")
            r = r[r["clip"].isin(set(lab["clip"]))].copy()
            r["k"] = r.groupby("clip").cumcount()
            H = r.pivot(index="clip", columns="k", values="hit").loc[lab["clip"]].to_numpy(float)
        for gname, codes, n, labels_g in [("emotion", emo, K, names),
                                          ("emotion x level", cell, len(cells),
                                           [f"{a}/{b}" for a, b in cells])]:
            S = split_half(H, codes, n, rng, SPLITS if not paths.dry else 20)
            for g in range(n):
                v = S[:, g]
                ok = np.isfinite(v).any()
                rel_rows.append({"corpus": corpus, "grouping": gname, "group": labels_g[g],
                                 "clips": int((codes == g).sum()),
                                 "spearman_brown_mean": float(np.nanmean(v)) if ok else np.nan,
                                 "p2.5": float(np.nanpercentile(v, 2.5)) if ok else np.nan,
                                 "p97.5": float(np.nanpercentile(v, 97.5)) if ok else np.nan})
        print(f"{corpus}: {len(lab)} clips scored; undefined correlations so far {undefined}",
              flush=True)

    sc, con = pd.DataFrame(score_rows), pd.DataFrame(con_rows)
    rel, fr = pd.DataFrame(rel_rows), pd.DataFrame(fold_rows)
    sc.to_csv(paths.results / "scores.csv", index=False)
    con.to_csv(paths.results / "contrasts.csv", index=False)
    rel.to_csv(paths.results / "reliability.csv", index=False)
    fr.to_csv(paths.results / "per_fold.csv", index=False)
    verdict = replication(con, undefined, reps)
    (paths.results / "verdict.json").write_text(json.dumps(verdict, indent=2), "utf-8")
    path = write_results(paths, sc, con, rel, fr, verdict, reps)
    print(json.dumps(verdict, indent=2))
    print(f"wrote {path}")


def replication(con, undefined, reps):
    """Plan sec. 40, 45 and 46, applied mechanically; no other reading is offered."""
    def get(corpus, who, pair):
        r = con[(con.corpus == corpus) & (con.view == "R_target") & (con.who == who)
                & (con.contrast == f"{pair[0]} - {pair[1]}")].iloc[0]
        return float(r.observed), float(r.lo95), float(r.hi95)
    lin = {c: {w: get(c, w, PRIMARY) for w in ENCODERS + ["encoder mean"]} for c in CORPORA}
    nl = {c: {w: get(c, w, NL_PRIMARY) for w in ENCODERS + ["encoder mean"]} for c in CORPORA}
    all_four = all(lin[c][w][0] > 0 for c in CORPORA for w in ENCODERS)
    corpus_ci = {c: lin[c]["encoder mean"][1] > 0 for c in CORPORA}
    nl_corpus_ci = {c: nl[c]["encoder mean"][1] > 0 for c in CORPORA}
    strong = all_four and all(corpus_ci.values())
    if strong:
        branch = "C"
    elif any(corpus_ci.values()):
        branch = "D"
    elif any(nl_corpus_ci.values()):
        branch = "F"
    else:
        branch = "E"
    # an undefined correlation is recorded, never replaced
    valid = reps == REPS
    return {"valid_run": valid, "undefined_correlations": undefined, "reps": reps,
            "all_four_point_estimates_positive": all_four,
            "corpus_encoder_mean_ci_above_zero": corpus_ci,
            "strong_replication": strong,
            "nonlinear_corpus_encoder_mean_ci_above_zero": nl_corpus_ci,
            "branch": branch if valid else f"{branch} (NOT A VALID RUN)",
            "linear": lin, "nonlinear": nl}


def write_results(paths, sc, con, rel, fr, verdict, reps):
    def tab(head, rows):
        return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                         + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"

    def c(corpus, who, pair, view="R_target"):
        r = con[(con.corpus == corpus) & (con.view == view) & (con.who == who)
                & (con.contrast == f"{pair[0]} - {pair[1]}")].iloc[0]
        return f"{r.observed:+.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}]"

    def v(corpus, enc, model, view="R_target"):
        r = sc[(sc.corpus == corpus) & (sc.view == view) & (sc.encoder == enc) & (sc.model == model)]
        return f"{r.value.iloc[0]:.4f}" if len(r) else "--"

    branches = {"C": "VoiceMOS gate passed and strong external replication",
                "D": "VoiceMOS positive, external mixed: transfer is heterogeneous",
                "E": "VoiceMOS positive, external mostly null: the mechanism does not broadly "
                     "transfer to acted-speech target-recognition judgements",
                "F": "linear null, nonlinear positive: possible nonlinear interaction, but the "
                     "primary linear replication failed"}
    b = verdict["branch"][0]
    L = ["# External replication -- RAVDESS and CREMA-D\n",
         "Generated by `src/tds_external.py score`. Do not edit by hand; regenerate.\n",
         ("**DRY RUN ON SYNTHETIC LABELS -- these numbers mean nothing.**\n" if paths.dry else ""),
         f"## Verdict (plan sec. 40 and 46)\n\n**Branch {verdict['branch']}: {branches[b]}.**\n",
         f"- all four `INT - (U+E)` point estimates above zero: "
         f"{verdict['all_four_point_estimates_positive']}",
         f"- encoder-mean paired 95% interval above zero: "
         + ", ".join(f"{k} {x}" for k, x in verdict["corpus_encoder_mean_ci_above_zero"].items()),
         f"- nonlinear `NL-INT - NL-(U+E)` encoder-mean interval above zero: "
         + ", ".join(f"{k} {x}" for k, x in
                     verdict["nonlinear_corpus_encoder_mean_ci_above_zero"].items()),
         f"- undefined correlations (recorded, never replaced): "
         f"{verdict['undefined_correlations']}; B = {reps}\n",
         "## Main table (plan sec. 51): `R_target` inside each outer fold, averaged over folds\n"]
    rows = []
    p2s = pd.read_csv(TDS / "phase2" / "scores.csv")
    p2c = pd.read_csv(TDS / "phase2" / "contrasts.csv")
    for enc in ENCODERS:
        g = lambda m: p2s[(p2s.subset == "all systems") & (p2s.metric == "R_target")
                          & (p2s.encoder == enc) & (p2s.model == m)].value.iloc[0]
        h = lambda name: p2c[(p2c.analysis == "R_target") & (p2c.subset == "all systems")
                             & (p2c.contrast == name)].iloc[0]
        d, dt = h(f"{enc}: INT - U+E"), h(f"{enc}: INT - T")
        rows.append(["VoiceMOS", enc] + [f"{g(m):.4f}" for m in ["U", "U+E", "T", "INT"]]
                    + [f"{d.observed:+.4f}", f"{dt.observed:+.4f}",
                       f"[{d.lo95:+.4f}, {d.hi95:+.4f}]"])
    for corpus in CORPORA:
        for enc in ENCODERS:
            r = con[(con.corpus == corpus) & (con.view == "R_target") & (con.who == enc)]
            d = r[r.contrast == "INT - U+E"].iloc[0]
            dt = r[r.contrast == "INT - T"].iloc[0]
            rows.append([corpus, enc] + [v(corpus, enc, m) for m in ["U", "U+E", "T", "INT"]]
                        + [f"{d.observed:+.4f}", f"{dt.observed:+.4f}",
                           f"[{d.lo95:+.4f}, {d.hi95:+.4f}]"])
    L.append(tab(["corpus", "encoder", "U", "U+E", "T", "INT", "INT-(U+E)", "INT-T",
                  "95% CI of INT-(U+E)"], rows))
    L.append("VoiceMOS rows: Phase 2 (A21), one split, 2,731 evaluation utterances, hierarchical "
             "bootstrap. External rows: actor-disjoint nested CV, `R_target` inside each outer "
             "fold and averaged over folds, paired actor bootstrap stratified by fold, B = "
             f"{reps}.\n")
    titles = {"R_target": "R_target (primary)",
              "R_target common four": "R_target, common four emotions (sec. 44)",
              "emotion x level": "emotion x intensity / level cells (sec. 33)",
              "R_target pooled out-of-fold": "R_target on pooled out-of-fold predictions (sec. 41; "
                                             "secondary under A22, biased by fold intercepts)"}
    for view, title in titles.items():
        L.append(f"## Contrasts -- {title}\n")
        L.append(tab(["corpus", "contrast", "WavLM", "HuBERT", "encoder mean"],
                     [[corpus, f"{a} - {b}"] + [c(corpus, w, (a, b), view)
                                                 for w in ENCODERS + ["encoder mean"]]
                      for corpus in CORPORA for a, b in PAIRS]))
    L.append("## Per-emotion `INT - (U+E)` and `NL-INT - NL-(U+E)` (plan sec. 43, secondary)\n")
    pe = con[con.view.str.startswith("emotion: ")]
    L.append(tab(["corpus", "emotion", "contrast", "WavLM", "HuBERT", "encoder mean"],
                 [[corpus, x, ct] + [
                     (lambda r: f"{r.observed:+.4f} [{r.lo95:+.4f}, {r.hi95:+.4f}]")(
                         pe[(pe.corpus == corpus) & (pe.view == f"emotion: {x}") & (pe.who == w)
                            & (pe.contrast == ct)].iloc[0]) for w in ENCODERS + ["encoder mean"]]
                  for corpus, spec in CORPORA.items() for x in spec["emotions"]
                  for ct in ["INT - U+E", "NL-INT - NL-(U+E)"]]))
    L.append("## Every outer fold's own contrast (point estimates, for the supplement)\n")
    L.append(tab(["corpus", "fold", "clips", "contrast"] + ENCODERS,
                 [[r["corpus"], r["fold"], r["clips"], r["contrast"]]
                  + [f"{r[w]:+.4f}" for w in ENCODERS] for _, r in fr.iterrows()]))
    models = ["U", "U+E", "T", "INT", "NL-U", "NL-(U+E)", "NL-T", "NL-INT"]
    for view in ["R_target", "R_target pooled out-of-fold"]:
        L.append(f"## Read-outs -- {titles[view]}\n")
        L.append(tab(["corpus", "encoder"] + models,
                     [[corpus, enc] + [v(corpus, enc, m, view) for m in models]
                      for corpus in CORPORA for enc in ENCODERS]))
    z = sc[sc.encoder == "emotion2vec+"]
    if len(z):
        L.append("Context only (plan sec. 47), nothing fitted: the emotion2vec+ posterior of the "
                 "intended emotion reaches `R_target` "
                 + "; ".join(f"{r.corpus} {r.value:.4f} [{r.lo95:.4f}, {r.hi95:.4f}]"
                             for r in z[z.view == "R_target"].itertuples())
                 + " (RAVDESS over the seven emotions it has a class for; calm has none).\n")
    L.append("## Split-half reliability of the outcome (plan sec. 42; never used to rescale)\n")
    L.append(tab(["corpus", "grouping", "group", "clips", "Spearman-Brown, mean over splits",
                  "2.5-97.5%"],
                 [[r["corpus"], r["grouping"], r["group"], r["clips"],
                   f"{r['spearman_brown_mean']:.3f}", f"{r['p2.5']:.3f} to {r['p97.5']:.3f}"]
                  for _, r in rel.iterrows()]))
    L.append("## Files\n")
    files = (sorted(paths.results.glob("*.csv")) + sorted(paths.preds.glob("*.csv"))
             + sorted(paths.sel.glob("*.csv")) + sorted(paths.labels.glob("labels_*.csv"))
             + [Path(__file__).resolve()])
    L.append(tab(["file", "sha256"], [[f"`{f.relative_to(ROOT).as_posix()}`", f"`{sha(f, 16)}`"]
                                      for f in files]))
    path = paths.results / "EXTERNAL_RESULTS.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def run_dryrun(device, reps):
    """Synthetic labels, independent of the audio: exercises `fit` and `score`, times them."""
    paths = Paths(dry=True)
    paths.labels.mkdir(parents=True, exist_ok=True)
    inv = inventory()
    rng = np.random.RandomState(12345)
    for corpus, spec in CORPORA.items():
        folds = pd.read_csv(P3 / f"folds_{corpus}.csv", dtype={"actor": str})
        cached = set(pd.read_csv(WORK / f"wav16k_{corpus}_index.csv")["clip"])
        lab = inv[inv["corpus"] == corpus][["clip", "actor", "sex", "emotion", "intensity"]]
        lab = lab.merge(folds[["actor", "fold"]], on="actor")
        n_r = 10 if corpus == "ravdess" else 9
        H = (rng.rand(len(lab), n_r) < rng.rand(len(lab), 1)).astype(int)
        lab["n_valid"], lab["hits"] = n_r, H.sum(1)
        lab["y"] = lab["hits"] / n_r
        lab["audio"] = lab["clip"].isin(cached)
        lab["included"] = lab["audio"]
        lab.to_csv(paths.labels / f"labels_{corpus}.csv", index=False)
        if corpus == "ravdess":
            np.save(paths.labels / "ratings_ravdess.npy", H)
            lab[["clip"]].to_csv(paths.labels / "ratings_ravdess_rows.csv", index=False)
        else:
            pd.DataFrame({"clip": np.repeat(lab["clip"].to_numpy(), n_r),
                          "hit": H.ravel()}).to_csv(paths.labels / "ratings_cremad.csv",
                                                    index=False)
    run_fit(paths, "linear", device)
    run_fit(paths, "nl", device, quick=True)
    run_score(paths, reps)
    # labels unrelated to the audio: count how often each R_target variant excludes zero
    c = pd.read_csv(paths.results / "contrasts.csv")
    c = c[(c.who == "encoder mean") & c.view.isin(["R_target", "R_target pooled out-of-fold"])]
    c = c.assign(ci_excludes_zero=(c.lo95 > 0) | (c.hi95 < 0))
    c[["corpus", "view", "contrast", "observed", "lo95", "hi95", "ci_excludes_zero"]].to_csv(
        paths.results / "null_check_pooled_vs_per_fold.csv", index=False)
    print("synthetic labels: encoder-mean contrasts whose 95% interval excludes zero")
    for view, g in c.groupby("view"):
        print(f"  {view:<28} {int(g.ci_excludes_zero.sum())} of {len(g)}; mean |observed| "
              f"{g.observed.abs().mean():.4f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["cache", "levels", "selftest", "labels", "hash"]:
        sub.add_parser(name)
    for name in ["feats", "e2v", "fit", "dryrun"]:
        s = sub.add_parser(name)
        s.add_argument("--device", default="cuda")
        if name == "feats":
            s.add_argument("--encoder", required=True, choices=ENCODERS)
        if name == "fit":
            s.add_argument("--family", required=True, choices=["linear", "nl"])
            s.add_argument("--corpus", choices=list(CORPORA))
        if name == "dryrun":
            s.add_argument("--reps", type=int, default=50)
    s = sub.add_parser("score")
    s.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    if args.cmd == "cache":
        run_cache()
    elif args.cmd == "levels":
        run_levels()
    elif args.cmd == "feats":
        run_feats(args.encoder, args.device)
    elif args.cmd == "e2v":
        run_e2v(args.device)
    elif args.cmd == "selftest":
        run_selftest()
    elif args.cmd == "labels":
        run_labels()
    elif args.cmd == "fit":
        frozen()
        run_fit(Paths(), args.family, args.device, only=[args.corpus] if args.corpus else None)
    elif args.cmd == "hash":
        run_hash(Paths())
    elif args.cmd == "score":
        frozen()
        score_guard(Paths(), args.reps)
        run_score(Paths(), args.reps)
    else:
        run_dryrun(args.device, args.reps)


if __name__ == "__main__":
    main()
