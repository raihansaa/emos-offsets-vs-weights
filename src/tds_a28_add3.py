"""A28 addition 3 (post hoc): the primary contrast by intended emotion, for the letter's per-emotion figure.

Protocol: outputs/revision/a28/A28_addition3.md. Per emotion and partition, with and without the dominant system: the
Spearman correlation of U+E and INT with EMOS, and INT - U+E with a paired bootstrap SD on A28 Part 3's replicates.
Gates: the values agree with scipy, their mean over emotions returns the archived contrast, and the replicates
return A28's saved arrays.

    python -X utf8 -I src/tds_a28_add3.py freeze   # append the frozen addition 3 to the log
    python -X utf8 -I src/tds_a28_add3.py dryrun   # B = 4000 on synthetic labels; draws the figure
    python -X utf8 -I src/tds_a28_add3.py hash     # SHA-256 of every input, code file and dry-run output
    python -X utf8 -I src/tds_a28_add3.py score    # once: real labels, gates, per-emotion results, figure data

`score` refuses to run twice, if a hashed file has changed, or while the audit form says NOT STARTED (unless
`--before-audit`).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import tds_a23 as A  # noqa: E402
import tds_a28 as A28  # noqa: E402
import tds_phase1 as p1  # noqa: E402
from spl_audit import MIN_CELL_U, MIN_SYS_N, interval  # noqa: E402

ADDITION3 = A28.OUT / "A28_addition3.md"
OUT = A28.OUT / "addition3"
DRY, RESULTS = OUT / "dryrun", OUT / "results"
HASHES_MD, HASHES_JSON, LOCK = OUT / "HASHES_A28_ADD3.md", OUT / "hashes_a28_add3.json", OUT / "score.lock"
FIG2 = A28.REV / "letter" / "make_fig2.py"
STREAM = A28.RESULTS / "bootstrap_contrasts.npz"                 # A28's replicate arrays, real labels

# Frozen by A28 addition 3.
MODELS = ["U+E", "INT"]
ORDER = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]          # display order, fixed before any value
SUBSETS = {"evaluation": ["all systems", "no sys010"], "development": ["all systems", "no sys012"]}
ANALYSIS = {"evaluation": ("A21", A28.P2 / "contrasts.csv"), "development": ("A26", A28.A26D / "contrasts.csv")}
DRYRUN_SEEDS = {"evaluation": 32, "development": 33}
REPS, SEED, GATE_TOL = A28.REPS, A28.SEED, A28.GATE_TOL
CONTRAST = "INT - U+E"

check, note, lines, fails, rel, sha256 = A28.check, A28.note, A28.lines, A28.fails, A28.rel, A28.sha256
WHO = A28.ENCODERS + ["encoder mean"]


def require_frozen():
    text = ADDITION3.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION3)} is not frozen")
    if text.splitlines()[0].encode("utf-8") not in A28.LOG.read_bytes():
        sys.exit(f"refused: {rel(ADDITION3)} is not in the amendment log; run `freeze` first")


def synthetic_labels(part, n):
    """A28's synthetic VoiceMOS scheme (draws from the training EMOS) with this addition's own seeds."""
    rng = np.random.RandomState(DRYRUN_SEEDS[part])
    return rng.choice(p1.load_rows()[0]["eMOS_mean"].to_numpy(np.float64), n)


def columns(part, rows):
    P, labels = A28.cols_part3(part, rows)
    keep = [f"{enc}->{m}" for enc in A28.ENCODERS for m in MODELS]
    return P[:, [labels.index(k) for k in keep]], keep


def per_emotion(y, P, emo):
    """{emotion code: Spearman of every column}, over the groups `tds_phase1.grouped` scores."""
    return {int(emo[g[0]]): p1.rank_corr(y[g], P[g]) for g in p1.group_slices(emo)
            if len(g) >= MIN_SYS_N and len(np.unique(y[g])) > MIN_CELL_U}


def combine(R, labels):
    """Columns -> {(who, model): values} and {who: INT - U+E}; the encoder mean of correlations, not predictions."""
    j = {(enc, m): labels.index(f"{enc}->{m}") for enc in A28.ENCODERS for m in MODELS}
    val = {(enc, m): R[..., j[(enc, m)]] for enc in A28.ENCODERS for m in MODELS}
    for m in MODELS:
        val[("encoder mean", m)] = np.mean([val[(enc, m)] for enc in A28.ENCODERS], 0)
    return val, {who: val[(who, "INT")] - val[(who, "U+E")] for who in WHO}


def breakdown(part, rows, emo, cid, sid, y, P, labels, reps, mode):
    K = len(p1.EMOTIONS)
    out = []
    for sname in SUBSETS[part]:
        m = np.ones(len(rows), bool) if sname == "all systems" else (rows["system"] != sname.split()[-1]).to_numpy()
        ym, Pm, em, cm, sm = y[m], P[m], emo[m], cid[m], sid[m]
        full = per_emotion(ym, Pm, em)
        F = np.full((K, P.shape[1]), np.nan)
        for k, v in full.items():
            F[k] = v
        # gate 1: an independent computation of every full-sample correlation
        worst = 0.0
        for k in full:
            g = em == k
            for c in range(P.shape[1]):
                worst = max(worst, abs(spearmanr(ym[g], Pm[g, c]).statistic - F[k, c]))
        check(f"{part}, {sname}: every per-emotion correlation agrees with scipy.stats.spearmanr", worst <= GATE_TOL,
              f"{len(full)} eligible emotions, max |difference| {worst:.1e}")
        # the replicates: A28 Part 3's generator, so every replicate is one of A28's
        R = np.full((reps, K, P.shape[1]), np.nan)
        elig = np.zeros((reps, K), bool)
        for b, (idx, _) in enumerate(A.vm_resamples(sm, cm, reps, np.random.RandomState(SEED))):
            for k, v in per_emotion(ym[idx], Pm[idx], em[idx]).items():
                R[b, k], elig[b, k] = v, True
        val, delta = combine(F, labels)
        vb, db = combine(R, labels)
        # gate 2: the mean over emotions returns the aggregate contrast
        agg = float(np.mean(delta["encoder mean"]))
        analysis, path = ANALYSIS[part]
        if mode == "score":
            src, row = A28.archived(path, analysis="R_target", subset=sname, contrast=f"encoder mean: {CONTRAST}")
            ref_obs = float(row["observed"])
            z = np.load(STREAM)
            key = f"{analysis}|{part}|R_target, {sname}|encoder mean|{CONTRAST}"
            if key not in z.files:
                sys.exit(f"A28's replicate array {key} is missing")
            ref_boot, what = z[key], f"A28's saved array `{key}`"
        else:
            obs, _, _ = p1.metrics(ym, Pm, cm, em)
            _, d0 = combine(obs["R_target"], labels)
            ref_obs, src = float(d0["encoder mean"]), "tds_phase1.metrics on the synthetic labels"
            bt, _ = p1.boot(ym, Pm, cm, sm, em, reps, np.random.RandomState(SEED))
            _, d1 = combine(bt["R_target"], labels)
            ref_boot, what = d1["encoder mean"], "tds_phase1.boot on the synthetic labels"
            if sname == "all systems":
                _, row = A28.archived(path, analysis="R_target", subset=sname,
                                      contrast=f"encoder mean: {CONTRAST}")
                check(f"negative control, {part}: the synthetic breakdown does not return the archived contrast",
                      abs(agg - float(row["observed"])) > 1e-6, f"{agg:+.4f} against {float(row['observed']):+.4f}")
        check(f"{part}, {sname}: the mean over the five emotions of the encoder-mean INT - U+E returns the "
              f"aggregate contrast ({src})", len(full) == K and abs(agg - ref_obs) <= GATE_TOL,
              f"{agg:.17g} against {ref_obs:.17g}")
        # gate 3: replicate by replicate, where all five emotions are eligible and defined
        allk = elig.all(1) & np.isfinite(R).all((1, 2))
        mean_b = db["encoder mean"].mean(1)
        w3 = float(np.max(np.abs(mean_b[allk] - ref_boot[allk]))) if allk.any() else np.inf
        check(f"{part}, {sname}: in every replicate with all five emotions eligible and defined, their mean "
              f"returns {what}", allk.any() and w3 <= GATE_TOL,
              f"{int(allk.sum())} of {reps} replicates, max |difference| {w3:.1e}")
        # and in the others: the mean over the emotions eligible there, as R_target takes it
        with np.errstate(invalid="ignore"):
            Rt = np.nanmean(np.where(elig[:, :, None], R, np.nan), 1)
        _, dt = combine(Rt, labels)
        same_nan = bool((np.isnan(dt["encoder mean"]) == np.isnan(ref_boot)).all())
        fin = np.isfinite(ref_boot)
        w4 = float(np.max(np.abs(dt["encoder mean"][fin] - ref_boot[fin]))) if fin.any() else np.inf
        check(f"{part}, {sname}: in all {reps:,} replicates, the per-emotion values averaged as R_target "
              f"averages them return {what}", same_nan and w4 <= GATE_TOL, f"max |difference| {w4:.1e}")
        und = int((elig[:, :, None] & ~np.isfinite(R)).sum())
        note(f"{part}, {sname}: {int((~elig).sum())} emotion x replicate cells ineligible, {und} undefined "
             f"correlations among the eligible ones")
        systems = rows["system"].to_numpy()[m]
        for k in range(K):
            g = em == k
            base = {"partition": part, "subset": sname, "emotion": p1.EMOTIONS[k], "n_utterances": int(g.sum()),
                    "n_systems": int(len(np.unique(systems[g]))), "eligible": k in full}
            for who in WHO:
                for mm in MODELS:
                    v = vb[(who, mm)][:, k]
                    f = v[np.isfinite(v)]
                    out.append({**base, "kind": "value", "who": who, "model": mm,
                                "observed": float(val[(who, mm)][k]),
                                "boot_sd": float(np.std(f, ddof=1)) if len(f) > 1 else np.nan,
                                "valid_reps": int(len(f))})
                d = db[who][:, k]
                mean, lo, hi, frac, n = interval(d) if np.isfinite(d).any() else (np.nan,) * 4 + (0,)
                f = d[np.isfinite(d)]
                out.append({**base, "kind": "contrast", "who": who, "model": CONTRAST,
                            "observed": float(delta[who][k]), "boot_mean": mean,
                            "boot_sd": float(np.std(f, ddof=1)) if len(f) > 1 else np.nan,
                            "lo95": lo, "hi95": hi, "frac_positive": frac, "valid_reps": int(n),
                            "boot": d})
    return out


def compute(labels_for, reps, mode):
    t0, out = time.time(), []
    for part in SUBSETS:
        rows, emo, cid, sid = A28.vm_rows(part)
        P, labels = columns(part, rows)
        out += breakdown(part, rows, emo, cid, sid, labels_for(part, rows), P, labels, reps, mode)
        print(f"  {part} done ({time.time() - t0:.0f} s)", flush=True)
    return out, time.time() - t0


def write_outputs(folder, prefix, out):
    folder.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame([{k: v for k, v in r.items() if k != "boot"} for r in out])
    t.to_csv(folder / f"{prefix}per_emotion.csv", index=False, float_format="%.17g")
    np.savez_compressed(folder / f"{prefix}per_emotion_contrasts.npz",
                        **{f"{r['partition']}|{r['subset']}|{r['emotion']}|{r['who']}|{CONTRAST}": r["boot"]
                           for r in out if r["kind"] == "contrast"})
    fig = t[(t.subset == "all systems") & (t.who == "encoder mean") & (t.kind == "value")]
    fig = fig.pivot_table(index=["partition", "emotion"], columns="model", values="observed", sort=False)
    fig = fig.reindex(pd.MultiIndex.from_product([list(SUBSETS), ORDER], names=["partition", "emotion"]))
    fig = fig.rename(columns={"U+E": "uplus_e", "INT": "int"}).reset_index()[["partition", "emotion", "uplus_e", "int"]]
    fig.to_csv(folder / f"{prefix}fig2_data.csv", index=False, float_format="%.17g")
    return t, folder / f"{prefix}fig2_data.csv"


def draw(data, stem):
    r = subprocess.run([sys.executable, "-X", "utf8", "-I", str(FIG2), str(data), str(stem)], capture_output=True,
                       text=True)
    check("Fig. 2 is drawn from the figure data with its fixed layout, every text inside and none overlapping",
          r.returncode == 0, (r.stdout or r.stderr).strip().splitlines()[-1][:160] if (r.stdout or r.stderr) else "")


def table(t, sname):
    """Encoder-mean values per partition and emotion, in the fixed order."""
    L = ["| partition | emotion | utterances | systems | U+E | INT | INT − U+E (SD) | 95% percentile | valid |",
         "|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for part in SUBSETS:
        sub = sname if sname == "all systems" else SUBSETS[part][1]
        for emo in ORDER:
            s = t[(t.partition == part) & (t.subset == sub) & (t.emotion == emo) & (t.who == "encoder mean")]
            u = s[(s.kind == "value") & (s.model == "U+E")].iloc[0]
            i = s[(s.kind == "value") & (s.model == "INT")].iloc[0]
            c = s[s.kind == "contrast"].iloc[0]
            L.append(f"| {part}{'' if sub == 'all systems' else ', ' + sub} | {emo} | {c.n_utterances} | "
                     f"{c.n_systems} | {u.observed:+.4f} | {i.observed:+.4f} | {c.observed:+.4f} ({c.boot_sd:.4f}) | "
                     f"[{c.lo95:+.4f}, {c.hi95:+.4f}] | {c.valid_reps} |")
    return L


def run_freeze():
    text = ADDITION3.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION3)} is not frozen")
    if text.splitlines()[0].encode("utf-8") in A28.LOG.read_bytes():
        print(f"already in the log: {rel(ADDITION3)}")
        return 0
    A28.append_log(text)
    print(f"appended {rel(ADDITION3)} to {rel(A28.LOG)}")
    return 0


def run_dryrun():
    require_frozen()
    DRY.mkdir(parents=True, exist_ok=True)
    out, secs = compute(lambda part, rows: synthetic_labels(part, len(rows)), REPS, "dryrun")
    t, data = write_outputs(DRY, "dryrun_", out)
    draw(data, DRY / "dryrun_fig2_per_emotion")
    note(f"run time {secs:.0f} s at B = {REPS}")
    L = [f"# A28 addition 3: dry run on synthetic labels (B = {REPS})\n",
         "Generated by `src/tds_a28_add3.py dryrun`. No evaluation or development label was read: the labels are "
         "draws from the training EMOS (seeds 32 and 33), so the values below mean nothing and must not match the "
         "archive.\n", *lines, "", *table(t, "all systems"), "",
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails)) + "**"]
    (DRY / "DRYRUN_A28_ADD3.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def hashed_files():
    src = ROOT / "src"
    files = [ADDITION3, src / "tds_a28_add3.py", src / "tds_a28.py", FIG2,
             *[src / f for f in ("tds_a23.py", "tds_external.py", "tds_phase1.py", "tds_phase2.py", "tds_a26.py",
                                 "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")],
             A28.PROBE / "train_rows.csv", A28.PROBE / "eval_rows.csv", A28.A26D / "dev_rows.csv", A28.DEV_LABELS,
             A28.P2 / "contrasts.csv", A28.A26D / "contrasts.csv", STREAM, A28.RESULTS / "bootstrap_sd.csv"]
    for enc in A28.ENCODERS:
        files += [A28.P2 / "preds" / f"{enc}_preds.csv", A28.A26D / "preds" / f"{enc}_dev_preds.csv",
                  A28.PREDS / f"{enc}_dev_U.csv"]
    return files + sorted(DRY.glob("*"))


def run_hash():
    require_frozen()
    report = DRY / "DRYRUN_A28_ADD3.md"
    if not report.exists() or "ALL CHECKS PASSED" not in report.read_text("utf-8"):
        sys.exit("refused: the B = 4000 dry run has not passed")
    table_ = {rel(p): sha256(p) for p in hashed_files()}
    a28 = json.loads(A28.HASHES_JSON.read_text(encoding="utf-8"))
    moved = [k for k, v in table_.items() if k in a28 and a28[k] != v]
    if moved:
        sys.exit(f"refused: files A28 hashed have changed since: {moved}")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    HASHES_JSON.write_text(json.dumps(table_, indent=1), encoding="utf-8")
    L = [f"## A28 addition 3 hashes, written {stamp} before `score`\n",
         f"SHA-256 of the {len(table_)} files addition 3's `score` reads or rests on: the addition, its scorer, the "
         "hashed A28 scorer and the original modules they import, the figure script, the row and label files, the "
         "archived contrasts, the prediction files, A28's replicate arrays and the B = 4000 dry run. The "
         f"{sum(k in a28 for k in table_)} files A28 also hashed still have A28's hashes. `score` refuses if any "
         "file changes.\n",
         "| file | SHA-256 |", "|---|---|", *[f"| `{k}` | `{v}` |" for k, v in table_.items()]]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    A28.append_log("\n".join(L))
    print(f"hashed {len(table_)} files; wrote {rel(HASHES_MD)} and appended it to the amendment log")
    return 0


def run_score(before_audit):
    require_frozen()
    if LOCK.exists():
        sys.exit(f"refused: {rel(LOCK)} exists; addition 3's score runs once")
    if not HASHES_JSON.exists():
        sys.exit("refused: run `hash` first")
    if "Status: NOT STARTED" in A28.AUDIT_FORM.read_text(encoding="utf-8") and not before_audit:
        sys.exit("refused: the human audit form says NOT STARTED; as in A28, score after the audit "
                 "(or pass --before-audit, which the outcome records)")
    table_ = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    changed = [k for k, v in table_.items() if sha256(ROOT / k) != v]
    if changed:
        sys.exit(f"refused: {len(changed)} hashed files changed: {changed[:5]}")
    if HASHES_MD.read_text(encoding="utf-8").strip() not in A28.LOG.read_text(encoding="utf-8").replace("\r\n", "\n"):
        sys.exit("refused: the hash table does not stand in the amendment log")
    LOCK.write_text(f"A28 addition 3 score started {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                    f"before audit: {before_audit}\n", encoding="utf-8")
    out, secs = compute(A28.real_labels, REPS, "score")
    stamp, ok = time.strftime("%Y-%m-%d %H:%M"), not fails
    RESULTS.mkdir(parents=True, exist_ok=True)
    L = [f"## A28 addition 3 outcome -- {stamp}\n",
         f"`src/tds_a28_add3.py score` ran once ({secs:.0f} s; before the human audit: {before_audit}). It read the "
         "evaluation labels and, for the seventh time, the development labels. "
         f"{'Every' if ok else 'NOT every'} check passed.\n", *lines, ""]
    if ok:
        t, data = write_outputs(RESULTS, "", out)
        draw(data, RESULTS / "fig2_per_emotion")
        L += ["Post hoc and descriptive. Encoder-mean within-emotion Spearman correlations and INT − U+E, full-sample "
              "estimate (paired bootstrap SD) and 95% percentile interval, in the order fixed before the run.\n",
              *table(t, "all systems"), "", "Without the dominant system (sys010, sys012):\n",
              *table(t, "no dominant"), ""]
    text = "\n".join(L)
    (RESULTS / "A28_ADD3_RESULTS.md").write_text(text + "\n", encoding="utf-8")
    A28.append_log(text)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "dryrun", "hash", "score"])
    ap.add_argument("--before-audit", action="store_true")
    a = ap.parse_args()
    if a.cmd == "freeze":
        return run_freeze()
    if a.cmd == "dryrun":
        return run_dryrun()
    if a.cmd == "hash":
        return run_hash()
    return run_score(a.before_audit)


if __name__ == "__main__":
    sys.exit(main())
