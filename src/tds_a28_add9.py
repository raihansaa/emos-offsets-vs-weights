"""A28 addition 9 (post hoc): per-cell bootstrap SDs for the cross-application matrix.

Protocol: outputs/revision/a28/A28_addition9.md. Bootstraps each of the 25 cells of A23.1's VoiceMOS evaluation matrix
(read-out for emotion j, scored on the utterances of emotion i) on A21's draws, per encoder and as the encoder mean.

    python -X utf8 -I src/tds_a28_add9.py freeze    # append the frozen addition 9 to the log
    python -X utf8 -I src/tds_a28_add9.py dryrun    # B = 4000 on synthetic labels
    python -X utf8 -I src/tds_a28_add9.py hash      # SHA-256 of every input, code file and dry-run output
    python -X utf8 -I src/tds_a28_add9.py score     # once: evaluation labels, gates, results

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

import tds_a23 as A  # noqa: E402
import tds_a25 as T  # noqa: E402
import tds_a28 as A28  # noqa: E402
import tds_a28_add7 as A7  # noqa: E402
import tds_external as X  # noqa: E402
import tds_phase1 as p1  # noqa: E402
from spl_audit import interval  # noqa: E402

ADDITION9 = A28.OUT / "A28_addition9.md"
OUT = A28.OUT / "addition9"
DRY, RESULTS = OUT / "dryrun", OUT / "results"
HASHES_MD, HASHES_JSON, LOCK = OUT / "HASHES_A28_ADD9.md", OUT / "hashes_a28_add9.json", OUT / "score.lock"
MATRIX = A28.FIN / "results" / "r1_swap_matrix.csv"
STREAM7 = A28.OUT / "addition7" / "results" / "bootstrap_contrasts.npz"
A23P = A28.FIN / "preds"

# Frozen by A28 addition 9.
DRYRUN_SEED = 53
REPS, SEED, GATE_TOL, VM_MIN_N = A28.REPS, A28.SEED, A28.GATE_TOL, 30

check, note, lines, fails, rel, sha256 = A28.check, A28.note, A28.lines, A28.fails, A28.rel, A28.sha256
ENCODERS = A28.ENCODERS
WHO = ENCODERS + ["encoder mean"]
NAMES = T.VM_CATS                               # = tds_phase1's emotion codes, the per_group rows


def require_frozen():
    text = ADDITION9.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION9)} is not frozen")
    if text.splitlines()[0].encode("utf-8") not in A28.LOG.read_bytes():
        sys.exit(f"refused: {rel(ADDITION9)} is not in the amendment log; run `freeze` first")


def summary(d):
    d = np.asarray(d, np.float64)
    f = d[np.isfinite(d)]
    if len(f) < 2:
        return {"boot_mean": np.nan, "boot_sd": np.nan, "lo95": np.nan, "hi95": np.nan, "frac_positive": np.nan,
                "valid_reps": int(len(f))}
    mean, lo, hi, frac, n = interval(d)
    return {"boot_mean": mean, "boot_sd": float(np.std(f, ddof=1)), "lo95": lo, "hi95": hi, "frac_positive": frac,
            "valid_reps": int(n)}


def cells(y, emo, Psw):
    """(encoders, K, K) matrices, row = utterances' emotion, column = read-out; the per_group eligibility."""
    K = len(NAMES)
    R, E = X.per_group(y, Psw, emo, K, VM_MIN_N)
    return np.stack([R[:, i * K:(i + 1) * K] for i in range(len(ENCODERS))]), E


def compute(y, reps, mode):
    rows, emo, cid, sid = A28.vm_rows("evaluation")
    K = len(NAMES)
    Psw = np.column_stack([c for enc in ENCODERS for c in A7.read_cols(
        A23P / f"tswap_voicemos_{enc}.csv", rows["wav_id"], "wav_id", [f"T_{nm}" for nm in NAMES])])
    M0, E0 = cells(y, emo, Psw)
    MB = np.empty((reps, len(ENCODERS), K, K))
    EB = np.empty((reps, K), bool)
    for b, (idx, _) in enumerate(A.vm_resamples(sid, cid, reps, np.random.RandomState(SEED))):
        MB[b], EB[b] = cells(y[idx], emo[idx], Psw[idx])
    # gate 1: the full-sample cells are A23.1's matrix
    sw = pd.read_csv(MATRIX)
    ref = np.stack([sw[(sw.corpus == "voicemos") & (sw.encoder == enc)].set_index("target")
                    .loc[NAMES, [f"readout {nm}" for nm in NAMES]].to_numpy(np.float64) for enc in ENCODERS])
    worst = float(np.nanmax(np.abs(M0 - ref)))
    if mode == "score":
        check("the full-sample cells equal A23.1's matrix (r1_swap_matrix.csv), per encoder", worst <= GATE_TOL,
              f"max |difference| {worst:.1e}")
    else:
        check("negative control: the synthetic cells are not A23.1's matrix", worst > 1e-6, f"max |difference| {worst:.2e}")
    # gate 2: the own and other parts of every replicate are addition 7's (the same draws)
    z7 = np.load(STREAM7)
    for i, who in enumerate(WHO):
        for k, q in enumerate(["own", "other"]):
            if who == "encoder mean":
                d = np.mean([[A7.swap_parts(MB[b, e], EB[b])[k] for e in range(len(ENCODERS))]
                             for b in range(reps)], 1)
            else:
                d = np.array([A7.swap_parts(MB[b, i], EB[b])[k] for b in range(reps)])
            ref7 = z7[f"A28.7|evaluation|swap|{who}|{q}"]
            fin = np.isfinite(ref7) & np.isfinite(d)
            w = float(np.max(np.abs(ref7[fin] - d[fin]))) if fin.any() else np.inf
            same_nan = bool((np.isnan(ref7) == np.isnan(d)).all())
            if mode == "score":
                check(f"the {q} part of every replicate is addition 7's ({who})", same_nan and w <= GATE_TOL,
                      f"max |difference| {w:.1e}")
            else:
                check(f"negative control: the synthetic {q} part is not addition 7's ({who})", w > 1e-6,
                      f"max |difference| {w:.2e}")
    n = pd.Series(emo).map(dict(enumerate(NAMES))).value_counts()
    out, arrays = [], {}
    for i, row in enumerate(NAMES):
        for j, col in enumerate(NAMES):
            for e, who in enumerate(WHO):
                o = float(np.mean(M0[:, i, j])) if who == "encoder mean" else float(M0[e, i, j])
                d = MB[:, :, i, j].mean(1) if who == "encoder mean" else MB[:, e, i, j]
                out.append({"utterances": row, "read_out": col, "who": who, "matching": row == col,
                            "n_utterances": int(n[row]), "observed": o, **summary(d)})
                arrays[f"A28.9|evaluation|cell|{who}|{col} read-out on {row}"] = np.asarray(d, np.float64)
    return pd.DataFrame(out), arrays


def report(t):
    f = lambda v: f"{v:+.3f}"
    m = t[t.who == "encoder mean"]
    L = ["Encoder mean, estimate (bootstrap SD) [95% percentile]; rows: the utterances' intended emotion, columns: the "
         "emotion the T read-out was fitted for.\n",
         "| utterances (n) | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES)]
    for row in NAMES:
        r = m[m.utterances == row].set_index("read_out")
        L.append(f"| {row} ({int(r.n_utterances.iloc[0])}) | " + " | ".join(
            f"{f(r.at[c, 'observed'])} ({r.at[c, 'boot_sd']:.3f}) [{f(r.at[c, 'lo95'])}, {f(r.at[c, 'hi95'])}]"
            for c in NAMES) + " |")
    return L


def run_freeze():
    text = ADDITION9.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION9)} is not frozen")
    if text.splitlines()[0].encode("utf-8") in A28.LOG.read_bytes():
        print(f"already in the log: {rel(ADDITION9)}")
        return 0
    A28.append_log(text)
    print(f"appended {rel(ADDITION9)} to {rel(A28.LOG)}")
    return 0


def run_dryrun():
    require_frozen()
    DRY.mkdir(parents=True, exist_ok=True)
    rows = A28.vm_rows("evaluation")[0]
    y = np.random.RandomState(DRYRUN_SEED).choice(p1.load_rows()[0]["eMOS_mean"].to_numpy(np.float64), len(rows))
    t0 = time.time()
    t, arrays = compute(y, REPS, "dryrun")
    t.to_csv(DRY / "dryrun_swap_cells.csv", index=False, float_format="%.17g")
    note(f"run time {time.time() - t0:.0f} s at B = {REPS}")
    L = [f"# A28 addition 9: dry run on synthetic labels (B = {REPS})\n",
         "Generated by `src/tds_a28_add9.py dryrun`. No evaluation label was read (seed 53), so the values mean "
         "nothing and must not match the archive.\n", *lines, "", *report(t), "",
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED") + "**"]
    (DRY / "DRYRUN_A28_ADD9.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def hashed_files():
    src = ROOT / "src"
    files = [ADDITION9, src / "tds_a28_add9.py", src / "tds_a28_add7.py", src / "tds_a28.py", src / "tds_a25.py",
             *[src / f for f in ("tds_a23.py", "tds_a27.py", "tds_external.py", "tds_phase1.py", "tds_phase2.py",
                                 "tds_a26.py", "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")],
             A28.PROBE / "train_rows.csv", A28.PROBE / "eval_rows.csv", MATRIX, STREAM7,
             *[A23P / f"tswap_voicemos_{enc}.csv" for enc in ENCODERS]]
    return files + sorted(DRY.glob("*"))


def run_hash():
    require_frozen()
    report_ = DRY / "DRYRUN_A28_ADD9.md"
    if not report_.exists() or "ALL CHECKS PASSED" not in report_.read_text("utf-8"):
        sys.exit("refused: the dry run has not passed")
    missing = [rel(p) for p in hashed_files() if not Path(p).exists()]
    if missing:
        sys.exit(f"refused: files to hash are missing: {missing}")
    table_ = {rel(p): sha256(p) for p in hashed_files()}
    stamp = time.strftime("%Y-%m-%d %H:%M")
    HASHES_JSON.write_text(json.dumps(table_, indent=1), encoding="utf-8")
    L = [f"## A28 addition 9 hashes, written {stamp} before `score`\n",
         f"SHA-256 of the {len(table_)} files addition 9's `score` reads or rests on: the addition, its scorer, the "
         "hashed modules they import, the row files, A23.1's matrix and swap predictions, addition 7's replicate "
         "arrays and the dry run. `score` refuses if any file changes.\n", "| file | SHA-256 |", "|---|---|",
         *[f"| `{k}` | `{v}` |" for k, v in table_.items()]]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    A28.append_log("\n".join(L))
    print(f"hashed {len(table_)} files; wrote {rel(HASHES_MD)} and appended it to the amendment log")
    return 0


def run_score(before_audit):
    require_frozen()
    if LOCK.exists():
        sys.exit(f"refused: {rel(LOCK)} exists; addition 9's score runs once")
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
    LOCK.write_text(f"A28 addition 9 score started {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                    f"before audit: {before_audit}\n", encoding="utf-8")
    rows = A28.vm_rows("evaluation")[0]
    t0 = time.time()
    t, arrays = compute(A28.real_labels("evaluation", rows), REPS, "score")
    stamp, ok = time.strftime("%Y-%m-%d %H:%M"), not fails
    RESULTS.mkdir(parents=True, exist_ok=True)
    L = [f"## A28 addition 9 outcome -- {stamp}\n",
         f"`src/tds_a28_add9.py score` ran once ({time.time() - t0:.0f} s; before the human audit: {before_audit}). It "
         f"read the evaluation labels only. {'Every' if ok else 'NOT every'} check passed.\n", *lines, ""]
    if ok:
        t.to_csv(RESULTS / "swap_cells.csv", index=False, float_format="%.17g")
        np.savez_compressed(RESULTS / "bootstrap_cells.npz", **arrays)
        L += ["Post hoc. Full-sample estimate (bootstrap SD) and 95% percentile interval, B = 4,000.\n", *report(t), ""]
    text = "\n".join(L)
    (RESULTS / "A28_ADD9_RESULTS.md").write_text(text + "\n", encoding="utf-8")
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
