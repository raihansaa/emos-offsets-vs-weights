"""A28 addition 10 (post hoc): how often the acted-corpus bootstrap dropped a fold.

Protocol: outputs/revision/a28/A28_addition10.md. `tds_external.fold_mean` and `fold_paired` average folds with
`nanmean`, so a fold with no eligible emotion drops out of a replicate. Part 1 counts such folds; Part 2, only where one
was dropped, compares each saved fold-wise SD with the SD over the replicates that kept every fold.

    python -X utf8 -I src/tds_a28_add10.py freeze    # append the frozen addition 10 to the log
    python -X utf8 -I src/tds_a28_add10.py dryrun    # constructed cases, then B = 4000 on synthetic labels
    python -X utf8 -I src/tds_a28_add10.py hash      # SHA-256 of every input, code file and dry-run output
    python -X utf8 -I src/tds_a28_add10.py score     # once: acted-corpus labels, gates, results

`score` refuses to run twice, if a hashed file has changed, or while the audit form says NOT STARTED (unless
`--before-audit`).
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import tds_a28 as A28  # noqa: E402
import tds_external as X  # noqa: E402

ADDITION10 = A28.OUT / "A28_addition10.md"
OUT = A28.OUT / "addition10"
DRY, RESULTS = OUT / "dryrun", OUT / "results"
HASHES_MD, HASHES_JSON, LOCK = OUT / "HASHES_A28_ADD10.md", OUT / "hashes_a28_add10.json", OUT / "score.lock"
A22_CONTRASTS = X.P5 / "contrasts.csv"
SAVED = {"A28": A28.OUT / "results" / "bootstrap_contrasts.npz",
         **{f"addition {k}": A28.OUT / f"addition{k}" / "results" / "bootstrap_contrasts.npz" for k in (4, 5, 7, 8)}}

# Frozen by A28 addition 10.
DRYRUN_SEEDS = {"ravdess": 54, "cremad": 55}
REPS, SEED, GATE_TOL = A28.REPS, A28.SEED, A28.GATE_TOL
FOLD_WISE = ("fold-wise",)                      # the saved views that average R_target over folds, besides A22's

check, note, lines, fails, rel, sha256 = A28.check, A28.note, A28.lines, A28.fails, A28.rel, A28.sha256
ENCODERS, CORPORA = A28.ENCODERS, A28.CORPORA
WHO = ENCODERS + ["encoder mean"]


def require_frozen():
    text = ADDITION10.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION10)} is not frozen")
    if text.splitlines()[0].encode("utf-8") not in A28.LOG.read_bytes():
        sys.exit(f"refused: {rel(ADDITION10)} is not in the amendment log; run `freeze` first")


def synthetic_labels(corpus, n):
    """A28's synthetic scheme for the acted corpora, k/10 with k ~ Binomial(10, 0.6), under this addition's seeds."""
    return np.random.RandomState(DRYRUN_SEEDS[corpus]).binomial(10, 0.6, n) / 10.0


def fold_counts(E):
    """E is (replicates, folds, emotions): eligible emotions per fold x replicate, and the folds with none."""
    n_elig = np.asarray(E, bool).sum(-1)
    return n_elig, n_elig == 0


def conditional_sd(d, keep):
    """SD over the finite replicates, and over those among them that `keep` marks; counts beside each."""
    d = np.asarray(d, np.float64)
    fin = np.isfinite(d)
    sub = fin & keep
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
    return int(fin.sum()), sd(d[fin]), int(sub.sum()), sd(d[sub])


def max_diff(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or not (np.isnan(a) == np.isnan(b)).all():
        return np.inf
    fin = np.isfinite(a)
    return float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else np.inf


def part2_arrays(corpus):
    """(file label, key parts, replicates) of every saved fold-wise replicate array of one corpus."""
    out = []
    for name, path in SAVED.items():
        z = np.load(path)
        for key in z.files:
            part = key.split("|")
            if len(part) == 5 and part[1] == corpus and (
                    (part[0] == "A22" and part[2] == "R_target") or part[2] in FOLD_WISE):
                out.append((name, part, np.asarray(z[key], np.float64)))
    return out


def check_saved():
    """Label-free: every array Part 2 may touch is one vector of REPS replicates."""
    for corpus in CORPORA:
        arrs = part2_arrays(corpus)
        bad = ["|".join(p) for _, p, d in arrs if d.shape != (REPS,)]
        check(f"{corpus}: the {len(arrs)} saved fold-wise arrays each hold {REPS} replicates", bool(arrs) and not bad,
              "; ".join(bad[:3]))


def constructed_cases():
    """Label-free checks of the premise and of this file's own arithmetic, on arrays written out by hand."""
    # two folds, two emotions, two columns; fold 1 has no eligible emotion
    R = np.array([[[0.5, 0.1], [0.7, 0.3]], [[np.nan, np.nan], [np.nan, np.nan]]])
    E = np.array([[True, True], [False, False]])
    got = float(X.fold_paired(R, E, 0, 1, None))
    check("premise: `fold_paired` leaves out a fold with no eligible emotion (constructed case)",
          abs(got - 0.4) <= 1e-15, f"returned {got:.3f}, the first fold's own mean, not nan")
    got = np.asarray(X.fold_mean(R, E, [0, 1], None), np.float64)
    check("premise: `fold_mean` does the same", max_diff(got, [0.6, 0.2]) <= 1e-15, f"returned {got.round(3).tolist()}")
    Eb = np.ones((5, 2, 3), bool)
    Eb[1, 0] = False
    Eb[3, 1] = False
    Eb[4, 1, :2] = False
    n_elig, dropped = fold_counts(Eb)
    check("constructed case: the count finds the two dropped folds and the two replicates",
          int(dropped.sum()) == 2 and int(dropped.any(1).sum()) == 2 and dropped[1, 0] and dropped[3, 1]
          and n_elig[4].tolist() == [3, 1] and n_elig.min(0).tolist() == [0, 0])
    n_all, sd_all, n_kept, sd_kept = conditional_sd([1.0, 2.0, 3.0, np.nan, 5.0, 7.0],
                                                    np.array([True, False, True, True, True, False]))
    check("constructed case: the SDs are those of the finite and of the kept replicates",
          (n_all, n_kept) == (5, 3) and abs(sd_all - np.std([1, 2, 3, 5, 7], ddof=1)) <= 1e-15
          and abs(sd_kept - 2.0) <= 1e-15)


def compute(labels_for, reps, mode):
    """Part 1 per corpus, Part 2 where a fold was dropped; the gates in `score`, their negatives in `dryrun`."""
    z28 = np.load(SAVED["A28"])
    counts, sds, masks = [], [], {}
    for corpus in CORPORA:
        t0 = time.time()
        lab, e, fold, actor, names = A28.acted_rows(corpus)
        y = labels_for(corpus, lab)
        K = len(names)
        P, labels = A28.cols_a22(corpus, lab)
        col = {k: i for i, k in enumerate(labels)}
        g = {"emotion": (e, K, X.FOLD_MIN_N)}
        R0, E0 = X.by_fold(y, P, g, fold)["emotion"]
        RB, EB = X.fold_boot(y, P, g, actor, fold, reps, np.random.RandomState(SEED))["emotion"]
        # gates: the labels and the draws are the registered ones
        obs = [float(X.fold_paired(R0, E0, col[f"{enc}->INT"], col[f"{enc}->U+E"], None)) for enc in ENCODERS]
        bt = [X.fold_paired(RB, EB, col[f"{enc}->INT"], col[f"{enc}->U+E"], None) for enc in ENCODERS]
        w_obs, w_boot = 0.0, 0.0
        for who, o, d in list(zip(ENCODERS, obs, bt)) + [("encoder mean", float(np.mean(obs)), np.mean(bt, 0))]:
            _, row = A28.archived(A22_CONTRASTS, corpus=corpus, view="R_target", who=who, contrast="INT - U+E")
            w_obs = max(w_obs, abs(o - float(row["observed"])))
            w_boot = max(w_boot, max_diff(d, z28[f"A22|{corpus}|R_target|{who}|INT - U+E"]))
        if mode == "score":
            check(f"{corpus}: the full-sample INT - (U+E) contrasts equal A22's ({rel(A22_CONTRASTS)})",
                  w_obs <= GATE_TOL, f"max |difference| {w_obs:.1e}")
            check(f"{corpus}: every regenerated replicate equals A28's saved array, per encoder and encoder mean",
                  w_boot <= GATE_TOL, f"max |difference| {w_boot:.1e}")
        else:
            check(f"{corpus}, negative control: the synthetic full-sample contrasts are not A22's", w_obs > 1e-6,
                  f"max |difference| {w_obs:.2e}")
            check(f"{corpus}, negative control: the synthetic replicates are not A28's", w_boot > 1e-6,
                  f"max |difference| {w_boot:.2e}")
        # Part 1: the count
        n_elig, dropped = fold_counts(EB)
        fs = np.unique(fold)
        for i, f in enumerate(fs):
            counts.append({"corpus": corpus, "fold": int(f), "actors": int(len(np.unique(actor[fold == f]))),
                           "clips": int((fold == f).sum()), "eligible_full_sample": int(E0[i].sum()),
                           "eligible_min": int(n_elig[:, i].min()), "eligible_median": float(np.median(n_elig[:, i])),
                           "replicates_dropped": int(dropped[:, i].sum())})
        any_dropped = dropped.any(1)
        masks[f"dropped|{corpus}"] = dropped
        note(f"{corpus}: {int(dropped.sum()):,} of {dropped.size:,} fold x replicate cells had no eligible emotion; "
             f"{int(any_dropped.sum()):,} of {reps:,} replicates dropped at least one fold ({time.time() - t0:.0f} s)")
        # Part 2: only where a fold was dropped
        if not any_dropped.any():
            note(f"{corpus}: no fold was dropped, so Part 2 does not run for it")
            continue
        for name, part, d in part2_arrays(corpus):
            n_all, sd_all, n_kept, sd_kept = conditional_sd(d, ~any_dropped)
            sds.append({"corpus": corpus, "file": name, "analysis": part[0], "who": part[3], "contrast": part[4],
                        "replicates": n_all, "sd_all": sd_all, "replicates_kept": n_kept, "sd_kept": sd_kept,
                        "difference": sd_kept - sd_all})
    cols = ["corpus", "file", "analysis", "who", "contrast", "replicates", "sd_all", "replicates_kept", "sd_kept",
            "difference"]
    return pd.DataFrame(counts), pd.DataFrame(sds, columns=cols), masks


def report(counts, sds):
    L = ["Part 1. Eligible emotions (at least 10 clips, more than five distinct rates) per fold, in the full sample "
         "and over the 4,000 replicates, and the replicates in which the fold had none.\n",
         "| corpus | fold | actors | clips | eligible, full sample | minimum over replicates | median | replicates "
         "with none |", "|---|---|---|---|---|---|---|---|"]
    for r in counts.itertuples():
        L.append(f"| {r.corpus} | {r.fold} | {r.actors} | {r.clips} | {r.eligible_full_sample} | {r.eligible_min} | "
                 f"{r.eligible_median:g} | {r.replicates_dropped} |")
    L.append("")
    if not len(sds):
        return L + ["Part 2 did not run: no fold was dropped in either corpus.", ""]
    m = sds[sds.who == "encoder mean"]
    L += ["Part 2. Encoder mean: the bootstrap SD over all replicates and over those in which no fold was dropped "
          f"(per encoder in `sd_conditional.csv`). Largest |difference| over all {len(sds)} arrays: "
          f"{float(sds.difference.abs().max()):.4f}.\n",
          "| corpus | source | analysis | contrast | SD, all replicates (n) | SD, no fold dropped (n) | difference |",
          "|---|---|---|---|---|---|---|"]
    for r in m.itertuples():
        L.append(f"| {r.corpus} | {r.file} | {r.analysis} | {r.contrast} | {r.sd_all:.4f} ({r.replicates}) | "
                 f"{r.sd_kept:.4f} ({r.replicates_kept}) | {r.difference:+.4f} |")
    return L + [""]


def run_freeze():
    text = ADDITION10.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION10)} is not frozen")
    if text.splitlines()[0].encode("utf-8") in A28.LOG.read_bytes():
        print(f"already in the log: {rel(ADDITION10)}")
        return 0
    A28.append_log(text)
    print(f"appended {rel(ADDITION10)} to {rel(A28.LOG)}")
    return 0


def run_dryrun():
    require_frozen()
    DRY.mkdir(parents=True, exist_ok=True)
    constructed_cases()
    check_saved()
    t0 = time.time()
    counts, sds, _ = compute(lambda corpus, lab: synthetic_labels(corpus, len(lab)), REPS, "dryrun")
    counts.to_csv(DRY / "dryrun_fold_counts.csv", index=False, float_format="%.17g")
    sds.to_csv(DRY / "dryrun_sd_conditional.csv", index=False, float_format="%.17g")
    note(f"run time {time.time() - t0:.0f} s at B = {REPS}")
    L = [f"# A28 addition 10: dry run on synthetic labels (B = {REPS})\n",
         "Generated by `src/tds_a28_add10.py dryrun`. No acted-corpus label was read (seeds 54 and 55), so the counts "
         "mean nothing and the replicates must not match the archive. Part 2, where it ran, applies the synthetic "
         "mask to the saved arrays and means nothing either.\n", *lines, "", *report(counts, sds),
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED") + "**"]
    (DRY / "DRYRUN_A28_ADD10.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def hashed_files():
    src = ROOT / "src"
    files = [ADDITION10, src / "tds_a28_add10.py", src / "tds_a28.py",
             *[src / f for f in ("tds_a23.py", "tds_a26.py", "tds_external.py", "tds_phase1.py", "tds_phase2.py",
                                 "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")],
             *[X.P3 / "labels" / f"labels_{c}.csv" for c in CORPORA], A22_CONTRASTS, *SAVED.values()]
    for c in CORPORA:
        files += [X.P4 / "preds" / f"{c}_{enc}_{f}.csv" for enc in ENCODERS for f in ("linear", "nl")]
        files += [p for p in [X.P4 / "e2v" / f"probs_{c}.csv"] if p.exists()]
    return files + sorted(DRY.glob("*"))


def run_hash():
    require_frozen()
    report_ = DRY / "DRYRUN_A28_ADD10.md"
    if not report_.exists() or "ALL CHECKS PASSED" not in report_.read_text("utf-8"):
        sys.exit("refused: the dry run has not passed")
    missing = [rel(p) for p in hashed_files() if not Path(p).exists()]
    if missing:
        sys.exit(f"refused: files to hash are missing: {missing}")
    table_ = {rel(p): sha256(p) for p in hashed_files()}
    stamp = time.strftime("%Y-%m-%d %H:%M")
    HASHES_JSON.write_text(json.dumps(table_, indent=1), encoding="utf-8")
    L = [f"## A28 addition 10 hashes, written {stamp} before `score`\n",
         f"SHA-256 of the {len(table_)} files addition 10's `score` reads or rests on: the addition, its scorer, the "
         "hashed modules they import, the acted-corpus label files, A22's predictions and contrasts, the saved "
         "replicate arrays of A28 and of additions 4, 5, 7 and 8, and the dry run. `score` refuses if any file "
         "changes.\n", "| file | SHA-256 |", "|---|---|", *[f"| `{k}` | `{v}` |" for k, v in table_.items()]]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    A28.append_log("\n".join(L))
    print(f"hashed {len(table_)} files; wrote {rel(HASHES_MD)} and appended it to the amendment log")
    return 0


def run_score(before_audit):
    require_frozen()
    if LOCK.exists():
        sys.exit(f"refused: {rel(LOCK)} exists; addition 10's score runs once")
    if not HASHES_JSON.exists():
        sys.exit("refused: run `hash` first")
    if "Status: NOT STARTED" in A28.AUDIT_FORM.read_text(encoding="utf-8") and not before_audit:
        sys.exit("refused: the human audit form says NOT STARTED; pass --before-audit, which the outcome records")
    table_ = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    changed = [k for k, v in table_.items() if sha256(ROOT / k) != v]
    if changed:
        sys.exit(f"refused: {len(changed)} hashed files changed: {changed[:5]}")
    if HASHES_MD.read_text(encoding="utf-8").strip() not in A28.LOG.read_text(encoding="utf-8").replace("\r\n", "\n"):
        sys.exit("refused: the hash table does not stand in the amendment log")
    check_saved()
    if fails:
        sys.exit("refused: a saved replicate array is not as expected; no label was read")
    LOCK.write_text(f"A28 addition 10 score started {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                    f"before audit: {before_audit}\n", encoding="utf-8")
    t0 = time.time()
    counts, sds, masks = compute(A28.real_labels, REPS, "score")
    stamp, ok = time.strftime("%Y-%m-%d %H:%M"), not fails
    RESULTS.mkdir(parents=True, exist_ok=True)
    L = [f"## A28 addition 10 outcome -- {stamp}\n",
         f"`src/tds_a28_add10.py score` ran once ({time.time() - t0:.0f} s; before the human audit: {before_audit}). "
         f"It read the RAVDESS and CREMA-D labels only. {'Every' if ok else 'NOT every'} check passed.\n", *lines, ""]
    if ok:
        counts.to_csv(RESULTS / "fold_counts.csv", index=False, float_format="%.17g")
        sds.to_csv(RESULTS / "sd_conditional.csv", index=False, float_format="%.17g")
        np.savez_compressed(RESULTS / "dropped_folds.npz", **masks)
        L += ["Post hoc diagnostic; no estimate and no reported SD changes. B = 4,000.\n", *report(counts, sds)]
    text = "\n".join(L)
    (RESULTS / "A28_ADD10_RESULTS.md").write_text(text + "\n", encoding="utf-8")
    A28.append_log(text)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "dryrun", "hash", "score"])
    ap.add_argument("--before-audit", action="store_true")
    a = ap.parse_args()
    return {"freeze": run_freeze, "dryrun": run_dryrun, "hash": run_hash}.get(a.cmd, lambda: run_score(a.before_audit))()


if __name__ == "__main__":
    sys.exit(main())
