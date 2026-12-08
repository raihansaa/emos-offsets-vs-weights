"""A26: A21's frozen-feature test repeated once on the development partition (outputs/final/a26/A26_protocol.md).

Does INT rank the development utterances within each intended emotion better than U+E? Everything is A21's: features,
pipeline, penalties, eligibility rule and bootstrap (systems, then utterances; B = 4000; seed 0).

    python src/tds_a26.py rows       # development rows; no label
    python src/tds_a26.py verify     # the refitted read-outs must reproduce A21's predictions and contrasts
    python src/tds_a26.py features   # GPU, ~2 min: the frozen dump for the development rows
    python src/tds_a26.py predict    # development predictions, unscored
    python src/tds_a26.py dryrun     # the scorer on synthetic labels
    python src/tds_a26.py hash       # SHA-256 of every input and output
    python src/tds_a26.py score      # once: checks the hashes, then reads the development labels
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spl_audit import interval
from tds_phase1 import REPS, Fitted, boot, emo_codes, load_rows, metrics
from tds_phase2 import FEAT as A21_FEAT, LAYERS, OUT as A21_OUT, PRED as A21_PRED, Pipeline
from train import EMOTIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "final" / "a26"
PROTOCOL = OUT / "A26_protocol.md"
FEATS = OUT / "frozen_feats"
PRED = OUT / "preds"
HASHES_MD, HASHES_JSON = OUT / "HASHES_A26.md", OUT / "hashes_a26.json"
RESULTS, LOCK = OUT / "A26_RESULTS.md", OUT / "score.lock"
TRAIN_KIT = ROOT / "vmc2026-track2"
DEV_LABELS = ROOT / "vmc2026_track2_eval_phase_distro" / "sets" / "dev_with_labels.csv"
# the development label file's recorded SHA-256
DEV_LABELS_SHA = "b184126e393147752074f65cfb39b18157e92499c3b459488980b69bf1308f0e"

# Frozen by amendment A26.
ENCODERS = ["wavlm", "hubert"]
MODELS = ["U+E", "T", "INT"]
PRIMARY = ("INT", "U+E")
SECONDARY = [("T", "U+E"), ("INT", "T")]
DOMINANT = {"development": "sys012", "evaluation": "sys010"}
BOOT_SEED = 0
DRYRUN_SEED = 26


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def require_frozen():
    if not PROTOCOL.exists() or "Status: FROZEN" not in PROTOCOL.read_text(encoding="utf-8"):
        sys.exit(f"refused: {PROTOCOL.relative_to(ROOT)} is not frozen yet")


def dev_rows():
    return pd.read_csv(OUT / "dev_rows.csv")


def fitted(enc):
    """A21's pipeline and its three linear read-outs, refitted on all training rows."""
    tr, _ = load_rows()
    y, e = tr["eMOS_mean"].to_numpy(np.float64), emo_codes(tr)
    cfg = json.loads((A21_OUT / "pipeline.json").read_text("utf-8"))[enc]
    sel = pd.read_csv(A21_OUT / "linear_selected.csv")
    sel = sel[sel.encoder == enc].set_index("model")
    Ftr = np.array(np.load(A21_FEAT / f"{enc}_train.npy", mmap_mode="r")[:, LAYERS.index(cfg["layer"])])
    pipe = Pipeline(Ftr, cfg["prescale"])
    return cfg, pipe, Fitted(pipe(Ftr), y, e), sel


def predict(state, F, emo):
    cfg, pipe, fit, sel = state
    X = pipe(F)
    return {m: fit.predict(m, float(sel.at[m, "lambda_w"]), float(sel.at[m, "lambda_delta"]), X, emo)
            for m in MODELS}


def layer_of(path, cfg):
    return np.array(np.load(path, mmap_mode="r")[:, LAYERS.index(cfg["layer"])])


def reproduce_evaluation_predictions():
    """Max |difference| from A21's saved evaluation predictions, per encoder and read-out."""
    _, ev = load_rows()
    out = {}
    for enc in ENCODERS:
        state = fitted(enc)
        mine = predict(state, layer_of(A21_FEAT / f"{enc}_eval.npy", state[0]), emo_codes(ev))
        saved = pd.read_csv(A21_PRED / f"{enc}_preds.csv")
        if not (saved["wav_id"].to_numpy() == ev["wav_id"].to_numpy()).all():
            sys.exit(f"{enc}: A21's prediction rows do not match eval_rows.csv")
        for m in MODELS:
            out[(enc, m)] = float(np.abs(mine[m] - saved[m].to_numpy(np.float64)).max())
    return out


def score_frame(rows, y, preds, dominant, reps):
    """R_target and paired contrasts of every read-out, all systems and without `dominant`, on A21's bootstrap."""
    emo = emo_codes(rows)
    cid = (rows["system"] + "|" + rows["target_emotion"]).astype("category").cat.codes.to_numpy()
    sid = rows["system"].astype("category").cat.codes.to_numpy()
    cols = {}
    for enc in ENCODERS:
        t = preds[enc]
        if not (t["wav_id"].to_numpy() == rows["wav_id"].to_numpy()).all():
            raise SystemExit(f"{enc}: prediction rows do not match the scored rows")
        cols.update({f"{enc}->{m}": t[m].to_numpy(np.float64) for m in MODELS})
    labels = list(cols)
    P = np.column_stack([cols[k] for k in labels])
    pairs = [PRIMARY] + SECONDARY
    specs = {f"{enc}: {a} - {b}": {f"{enc}->{a}": 1.0, f"{enc}->{b}": -1.0}
             for enc in ENCODERS for a, b in pairs}
    for a, b in pairs:
        specs[f"encoder mean: {a} - {b}"] = {f"{enc}->{m}": s / len(ENCODERS)
                                             for enc in ENCODERS for m, s in ((a, 1.0), (b, -1.0))}
    W = np.array([[s.get(k, 0.0) for k in labels] for s in specs.values()]).T
    subsets = {"all systems": np.ones(len(rows), bool),
               f"no {dominant}": (rows["system"] != dominant).to_numpy()}
    scores, crows, undefined, counts = [], [], 0, {}
    for sname, m in subsets.items():
        obs, u, (n_cells, n_emo) = metrics(y[m], P[m], cid[m], emo[m])
        bt, u2 = boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(BOOT_SEED))
        undefined += u + u2
        counts[sname] = {"utterances": int(m.sum()), "systems": int(rows.loc[m, "system"].nunique()),
                         "eligible emotions": int(n_emo)}
        scores += [{"subset": sname, "encoder": lab.split("->")[0], "model": lab.split("->")[1],
                    "R_target": val} for lab, val in zip(labels, obs["R_target"])]
        D, o = bt["R_target"] @ W, obs["R_target"] @ W
        for j, name in enumerate(specs):
            mean, lo, hi, frac, n = interval(D[:, j])
            crows.append({"analysis": "R_target", "subset": sname, "contrast": name, "observed": o[j],
                          "boot_mean": mean, "lo95": lo, "hi95": hi, "frac_positive": frac, "valid_reps": n})
    return pd.DataFrame(scores), pd.DataFrame(crows), undefined, counts


PRIMARY_NAME = f"encoder mean: {PRIMARY[0]} - {PRIMARY[1]}"


def verdict(con, undefined, reps):
    g = con[(con.subset == "all systems") & (con.contrast == PRIMARY_NAME)].iloc[0]
    if undefined or reps != REPS:
        return g, (f"NOT A RESULT UNDER THE RULE: {undefined} undefined correlations, B = {reps}; "
                   f"the rule requires none and B = {REPS}")
    if g.lo95 > 0:
        return g, "SUPPORTED: the lower end of the paired 95% interval of the encoder-mean INT - (U+E) is above zero"
    if g.hi95 < 0:
        return g, "REVERSED: the paired 95% interval of the encoder-mean INT - (U+E) lies below zero"
    if g.observed > 0:
        return g, "INCONCLUSIVE: the estimate is positive but the paired 95% interval includes zero"
    return g, "NOT SUPPORTED: the estimate is not positive and the paired 95% interval includes zero"


def run_rows():
    ids = [l.strip() for l in open(TRAIN_KIT / "sets" / "dev.scp", encoding="utf-8") if l.strip()]
    emotion = {}
    for line in open(TRAIN_KIT / "metadata.csv", encoding="utf-8"):
        wav, emo, _ = line.rstrip("\n").split("|", 2)
        emotion[wav] = emo
    rows = pd.DataFrame({"wav_id": ids, "system": [w.split("-")[2] for w in ids],
                         "target_emotion": [emotion[w] for w in ids]})
    tr, ev = load_rows()
    checks = {"2,731 unique identifiers": len(rows) == 2731 and rows["wav_id"].is_unique,
              "13 systems": rows["system"].nunique() == 13,
              "the five intended emotions": set(rows["target_emotion"]) == set(EMOTIONS),
              "no identifier shared with training or evaluation":
                  not (set(rows["wav_id"]) & (set(tr["wav_id"]) | set(ev["wav_id"])))}
    if not all(checks.values()):
        sys.exit(f"development rows fail: {[k for k, v in checks.items() if not v]}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT / "dev_rows.csv", index=False)
    print(f"wrote {(OUT / 'dev_rows.csv').relative_to(ROOT)}: {len(rows)} rows, "
          f"{rows['system'].nunique()} systems; {rows['system'].eq(DOMINANT['development']).sum()} "
          f"from {DOMINANT['development']}")


def run_verify():
    """Pre-freeze checks that read no development data and no development label."""
    worst = reproduce_evaluation_predictions()
    _, ev = load_rows(eval_labels=True)
    preds = {enc: pd.read_csv(A21_PRED / f"{enc}_preds.csv") for enc in ENCODERS}
    _, con, undefined, counts = score_frame(ev, ev["eMOS_mean"].to_numpy(np.float64), preds,
                                            DOMINANT["evaluation"], REPS)
    a21 = pd.read_csv(A21_OUT / "contrasts.csv")
    a21 = a21[a21.analysis == "R_target"].set_index(["subset", "contrast"])
    diffs = []
    for r in con.itertuples():
        ref = a21.loc[(r.subset, r.contrast)]
        diffs.append(max(abs(r.observed - ref.observed), abs(r.lo95 - ref.lo95), abs(r.hi95 - ref.hi95)))
    lines = ["# A26 pre-freeze verification", "",
             f"Generated by `src/tds_a26.py verify` on {time.strftime('%Y-%m-%d %H:%M')}. It reads no "
             "development label; the evaluation labels were inspected long before A26.", "",
             "## 1. A21's read-outs, refitted on the training rows, re-predict the evaluation rows", "",
             "| encoder | read-out | max abs difference from A21's saved predictions |", "|---|---|---:|"]
    lines += [f"| {e} | {m} | {v:.2e} |" for (e, m), v in worst.items()]
    lines += ["", "## 2. This scorer on A21's evaluation predictions reproduces A21's contrasts", "",
              f"{len(diffs)} contrasts (R_target; all systems and without sys010; per encoder and encoder "
              f"mean; INT - (U+E), T - (U+E), INT - T): largest difference in estimate or interval end "
              f"{max(diffs):.2e}. Undefined correlations: {undefined}.", ""]
    ok = max(worst.values()) < 1e-9 and max(diffs) < 1e-12 and undefined == 0
    lines.append("**VERIFIED**" if ok else "**FAILED**")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "verify_a26.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[6:]))
    if not ok:
        sys.exit(1)


def run_features(device):
    require_frozen()
    import torch
    import transformers
    from transformers import AutoModel
    from tds_frozen_feats import ENCODERS as CHECKPOINTS, pooled
    rows = dev_rows()
    wav = np.load(ROOT / "work" / "wav16k.npy", mmap_mode="r")
    idx = pd.read_csv(ROOT / "work" / "wav16k_index.csv").set_index("wav_id")
    _, ev = load_rows()
    evwav = np.load(ROOT / "work" / "wav16k_eval.npy", mmap_mode="r")
    evidx = pd.read_csv(ROOT / "work" / "wav16k_eval_index.csv").set_index("wav_id")
    FEATS.mkdir(parents=True, exist_ok=True)
    for enc in ENCODERS:
        path = FEATS / f"{enc}_dev.npy"
        if path.exists():
            print(f"[skip] {path.name} exists")
            continue
        src = CHECKPOINTS[enc]
        a21 = json.loads((A21_FEAT / f"{enc}_meta.json").read_text("utf-8"))
        if sha256(src / "model.safetensors") != a21["model_sha256"]:
            sys.exit(f"{enc}: the checkpoint differs from the one A21 used")
        pre = json.loads((src / "preprocessor_config.json").read_text("utf-8"))
        model = AutoModel.from_pretrained(str(src)).to(device).eval()
        t0 = time.time()
        with torch.no_grad():
            # the extraction must reproduce A21's evaluation dump before it is trusted on new rows
            dump = np.load(A21_FEAT / f"{enc}_eval.npy", mmap_mode="r")
            worst = 0.0
            for i in np.random.RandomState(0).choice(len(ev), 5, replace=False):
                o, n = int(evidx.at[ev["wav_id"].iloc[i], "offset"]), int(evidx.at[ev["wav_id"].iloc[i], "length"])
                worst = max(worst, float(np.abs(pooled(model, evwav[o:o + n], pre["do_normalize"], device)
                                                - dump[i]).max()))
            if worst > 1e-4:
                sys.exit(f"{enc}: evaluation rows re-extracted differ from A21's dump by {worst:.1e}")
            out = np.empty((len(rows), model.config.num_hidden_layers + 2, 2 * model.config.hidden_size),
                           np.float32)
            for i, w in enumerate(rows["wav_id"]):
                o, n = int(idx.at[w, "offset"]), int(idx.at[w, "length"])
                out[i] = pooled(model, wav[o:o + n], pre["do_normalize"], device)
        if not np.isfinite(out).all():
            sys.exit(f"{enc}: non-finite features")
        np.save(path, out)
        meta = {"encoder": enc, "checkpoint": src.name, "model_sha256": a21["model_sha256"],
                "rows": len(rows), "rows_sha256": sha256(OUT / "dev_rows.csv"),
                "features_sha256": sha256(path), "evaluation_rows_reextracted_max_abs_diff": worst,
                "torch": torch.__version__, "transformers": transformers.__version__, "device": device}
        (FEATS / f"{enc}_meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
        print(f"  {enc}: {len(rows)} development rows in {time.time() - t0:.0f}s; five evaluation rows "
              f"re-extracted, max abs difference from A21's dump {worst:.1e}")


def run_predict():
    require_frozen()
    worst = reproduce_evaluation_predictions()
    if max(worst.values()) >= 1e-9:
        sys.exit(f"refused: the refitted read-outs no longer reproduce A21 ({max(worst.values()):.1e})")
    rows = dev_rows()
    emo = emo_codes(rows)
    PRED.mkdir(parents=True, exist_ok=True)
    for enc in ENCODERS:
        state = fitted(enc)
        p = predict(state, layer_of(FEATS / f"{enc}_dev.npy", state[0]), emo)
        pd.DataFrame({"wav_id": rows["wav_id"], **p}).to_csv(PRED / f"{enc}_dev_preds.csv", index=False)
        print(f"wrote {(PRED / f'{enc}_dev_preds.csv').relative_to(ROOT)}: {len(rows)} rows, not scored")


def run_dryrun():
    """The scoring path on development rows with labels drawn independently of the audio."""
    require_frozen()
    rows = dev_rows()
    tr, _ = load_rows()
    y = np.random.RandomState(DRYRUN_SEED).choice(tr["eMOS_mean"].to_numpy(np.float64), len(rows))
    preds = {enc: pd.read_csv(PRED / f"{enc}_dev_preds.csv") for enc in ENCODERS}
    _, con, undefined, counts = score_frame(rows, y, preds, DOMINANT["development"], REPS)
    g, v = verdict(con, undefined, REPS)
    out = OUT / "dryrun_synthetic_labels.md"
    out.write_text("\n".join([
        "# A26 dry run on synthetic labels", "",
        f"Generated by `src/tds_a26.py dryrun`: labels drawn with replacement from the training EMOS means "
        f"(seed {DRYRUN_SEED}), independent of the audio. Under the null the primary contrast should sit "
        "near zero. No development label was read.", "",
        f"Primary, encoder mean INT - (U+E): {g.observed:+.4f} [{g.lo95:+.4f}, {g.hi95:+.4f}]; "
        f"rule applied to these synthetic labels: {v}.", "",
        f"Counts: {json.dumps(counts)}; undefined correlations: {undefined}."]) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


def inputs():
    files = [PROTOCOL, Path(__file__).resolve(),
             *(ROOT / "src" / n for n in ("tds_phase1.py", "tds_phase2.py", "tds_frozen_feats.py",
                                          "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")),
             A21_OUT / "pipeline.json", A21_OUT / "linear_selected.csv",
             *(A21_FEAT / f"{e}_train.npy" for e in ENCODERS), *(A21_FEAT / f"{e}_meta.json" for e in ENCODERS),
             ROOT / "outputs" / "spl" / "probe_feats" / "train_rows.csv",
             TRAIN_KIT / "sets" / "dev.scp", TRAIN_KIT / "metadata.csv",
             ROOT / "work" / "wav16k.npy", ROOT / "work" / "wav16k_index.csv",
             OUT / "dev_rows.csv", OUT / "verify_a26.md", OUT / "dryrun_synthetic_labels.md",
             *(FEATS / f"{e}_dev.npy" for e in ENCODERS), *(FEATS / f"{e}_meta.json" for e in ENCODERS),
             *(PRED / f"{e}_dev_preds.csv" for e in ENCODERS), DEV_LABELS]
    return files


def run_hash():
    require_frozen()
    if RESULTS.exists() or LOCK.exists():
        sys.exit("refused: A26 has been scored; the hashes are fixed")
    table = {}
    for f in inputs():
        table[f.relative_to(ROOT).as_posix()] = sha256(f)
    if table[DEV_LABELS.relative_to(ROOT).as_posix()] != DEV_LABELS_SHA:
        sys.exit("refused: the development label file differs from the one the record hashed on 15 Oct 2026")
    HASHES_JSON.write_text(json.dumps(table, indent=2), "utf-8")
    lines = [f"## A26 hashes, written {time.strftime('%Y-%m-%d %H:%M')} before `score`", "",
             "SHA-256 of every file `score` reads or depends on. `score` recomputes each one and "
             "refuses to run if any differs. The development label file's hash equals the one the "
             "record wrote on 15 October 2026 (`outputs/tds/MANIFEST.md`).", "",
             "| file | sha256 |", "|---|---|"]
    lines += [f"| `{k}` | `{v}` |" for k, v in table.items()]
    HASHES_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(HASHES_MD.read_text(encoding="utf-8"))


def run_score(reps):
    require_frozen()
    if RESULTS.exists() or LOCK.exists():
        sys.exit("refused: A26 is scored once, and it has been scored")
    if reps != REPS:
        sys.exit(f"refused: the protocol fixes B = {REPS}")
    if not HASHES_JSON.exists():
        sys.exit("refused: run `hash` first and append HASHES_A26.md to the amendment log")
    changed = [k for k, v in json.loads(HASHES_JSON.read_text("utf-8")).items() if sha256(ROOT / k) != v]
    if changed:
        sys.exit(f"refused: changed since hashing: {changed}")
    header = DEV_LABELS.open(encoding="utf-8").readline().strip().split("|")
    if not {"wavID", "eMOS"} <= set(header):
        sys.exit(f"refused: unexpected header {header}")
    LOCK.write_text(f"scored {time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8")
    # the only place A26 reads a development label
    lab = pd.read_csv(DEV_LABELS, sep="|", usecols=["wavID", "eMOS"]).set_index("wavID")["eMOS"]
    rows = dev_rows()
    y = rows["wav_id"].map(lab)
    if y.isna().any() or len(lab) != len(rows):
        sys.exit("the label file does not cover the development rows exactly")
    preds = {enc: pd.read_csv(PRED / f"{enc}_dev_preds.csv") for enc in ENCODERS}
    sc, con, undefined, counts = score_frame(rows, y.to_numpy(np.float64), preds, DOMINANT["development"], reps)
    sc.to_csv(OUT / "scores.csv", index=False)
    con.to_csv(OUT / "contrasts.csv", index=False)
    g, v = verdict(con, undefined, reps)
    write_results(sc, con, counts, undefined, g, v)
    print(f"encoder-mean INT - (U+E) = {g.observed:+.4f} [{g.lo95:+.4f}, {g.hi95:+.4f}]\n{v}\n"
          f"wrote {RESULTS.relative_to(ROOT)}")


def write_results(sc, con, counts, undefined, g, v):
    dom = DOMINANT["development"]

    def row(subset, name):
        r = con[(con.subset == subset) & (con.contrast == name)].iloc[0]
        return f"| {name} | {r.observed:+.4f} | [{r.lo95:+.4f}, {r.hi95:+.4f}] | {r.frac_positive:.3f} |"

    head = ["| contrast | observed | 95% interval | fraction of replicates > 0 |", "|---|---:|---:|---:|"]
    names = [f"{w}: {a} - {b}" for w in ["encoder mean"] + ENCODERS for a, b in [PRIMARY] + SECONDARY]
    L = ["# A26 -- the A21 test on the VoiceMOS development partition", "",
         "Generated once by `src/tds_a26.py score`. Do not edit; do not rerun.", "",
         f"## Result under the frozen rule\n\n**{v}.**\n",
         f"Encoder-mean INT - (U+E) in R_target on all development utterances: "
         f"{g.observed:+.4f} [{g.lo95:+.4f}, {g.hi95:+.4f}] (fraction of replicates above zero "
         f"{g.frac_positive:.3f}); paired hierarchical bootstrap (systems, then utterances; B = {REPS}; "
         f"seed {BOOT_SEED}). Undefined correlations: {undefined}.", "",
         f"Counts: {json.dumps(counts)}.", "",
         "## Contrasts, all development systems (primary)", ""] + head + [row("all systems", n) for n in names]
    L += ["", f"## Contrasts without {dom} (secondary; cannot change the result)", ""] + head + \
         [row(f"no {dom}", n) for n in names]
    L += ["", "## R_target of each read-out", "", "| subset | encoder | U+E | T | INT |", "|---|---|---:|---:|---:|"]
    for subset in sc.subset.unique():
        for enc in ENCODERS:
            vals = [sc[(sc.subset == subset) & (sc.encoder == enc) & (sc.model == m)].R_target.iloc[0]
                    for m in MODELS]
            L.append(f"| {subset} | {enc} | " + " | ".join(f"{x:.4f}" for x in vals) + " |")
    L += ["", "Hashes: `outputs/final/a26/HASHES_A26.md`, appended to the amendment log before this run."]
    RESULTS.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rows", "verify", "predict", "dryrun", "hash"):
        sub.add_parser(name)
    f = sub.add_parser("features")
    f.add_argument("--device", default="cuda")
    s = sub.add_parser("score")
    s.add_argument("--reps", type=int, default=REPS)
    a = ap.parse_args()
    {"rows": run_rows, "verify": run_verify, "predict": run_predict, "dryrun": run_dryrun,
     "hash": run_hash}.get(a.cmd, lambda: None)()
    if a.cmd == "features":
        run_features(a.device)
    elif a.cmd == "score":
        run_score(a.reps)


if __name__ == "__main__":
    main()
