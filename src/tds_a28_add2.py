"""A28 addition 2: the bootstrap SD of A23's intercept-removed pooled RAVDESS contrast, INT - (U+E).

Protocol: outputs/revision/a28/A28_addition2.md. Replays A23's pooled column layout with `tds_external.per_group` and
`actor_boot` at RandomState(0), B = 4000; the raw pooled pair must return A28's replay of the A22 pooled RAVDESS row.

    python -X utf8 -I src/tds_a28_add2.py freeze   # append the frozen addition 2 to the log
    python -X utf8 -I src/tds_a28_add2.py dryrun   # B = 4000 on synthetic RAVDESS rates
    python -X utf8 -I src/tds_a28_add2.py hash     # SHA-256 of every input, code file and dry-run output
    python -X utf8 -I src/tds_a28_add2.py score    # once: replay gate, SDs and replicate arrays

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
import tds_a28 as A28  # noqa: E402
import tds_external as X  # noqa: E402

ADDITION2 = A28.OUT / "A28_addition2.md"
OUT = A28.OUT / "addition2"
DRY, RESULTS = OUT / "dryrun", OUT / "results"
HASHES_MD, HASHES_JSON, LOCK = OUT / "HASHES_A28_ADD2.md", OUT / "hashes_a28_add2.json", OUT / "score.lock"
ARCHIVE = A28.FIN / "results" / "r1_p1.csv"
# A28's own replay of the A22 pooled RAVDESS row (A22's columns): replicate arrays and observed values
STREAM = {"dryrun": (A28.DRY / "dryrun_bootstrap_contrasts.npz", A28.DRY / "dryrun_bootstrap_sd.csv"),
          "score": (A28.RESULTS / "bootstrap_contrasts.npz", A28.RESULTS / "bootstrap_sd.csv")}

# Frozen by A28 addition 2.
CORPUS, VIEW, CONTRAST = "ravdess", "pooled, training intercept removed", "INT - U+E"
REPS, SEED, GATE_TOL = A28.REPS, A28.SEED, A28.GATE_TOL

check, note, lines, fails, rel, sha256 = A28.check, A28.note, A28.lines, A28.fails, A28.rel, A28.sha256


def require_frozen():
    text = ADDITION2.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION2)} is not frozen")
    if text.splitlines()[0].encode("utf-8") not in A28.LOG.read_bytes():
        sys.exit(f"refused: {rel(ADDITION2)} is not in the amendment log; run `freeze` first")


def replay(lab, e, fold, actor, names, y, reps):
    """A23's pooled RAVDESS bootstrap with A23's columns: the intercept-removed rows, and the raw pair."""
    if list(X.ENCODERS) != list(A28.ENCODERS):
        sys.exit("the encoder order differs from A23's")
    K = len(names)
    P, ix = A28.cols_linear(CORPUS, lab)
    models = [m for enc in X.ENCODERS for m in A28.LINEAR]
    if [ix[(enc, m)] for enc in X.ENCODERS for m in A28.LINEAR] != list(range(len(models))):
        sys.exit("the linear columns are not in A23's order")
    rec = []
    for enc in X.ENCODERS:
        t = pd.read_csv(A28.FIN / "preds" / f"rec_{CORPUS}_{enc}.csv")
        A28.same_ids(t["clip"], lab["clip"], f"A23 {CORPUS} {enc} REC-I")
        rec.append(t["REC"].to_numpy(np.float64))
    n = P.shape[1]
    Pp = np.column_stack([P, A.zscore_within(P, fold, e), P - A.training_intercepts(y, e, fold, models)] + rec)
    Rp, Ep = X.per_group(y, Pp, e, K, X.EMO_MIN_N)
    RpB, EpB = X.actor_boot(y, Pp, {"emotion": (e, K, X.EMO_MIN_N)}, actor, reps,
                            np.random.RandomState(SEED))["emotion"]
    out, raw = [], {}
    for offset, key in [(2 * n, "intercept removed"), (0, "raw")]:
        obs, bt = [], []
        for enc in X.ENCODERS:
            a, b = offset + ix[(enc, "INT")], offset + ix[(enc, "U+E")]
            obs.append(float(X.paired(Rp, Ep, a, b, None)))
            bt.append(X.paired(RpB, EpB, a, b, None))
        for who, o, d in list(zip(X.ENCODERS, obs, bt)) + [("encoder mean", np.mean(obs), np.mean(bt, 0))]:
            if key == "raw":
                raw[who] = (float(o), np.asarray(d, np.float64))
            else:
                out.append(A28.record("A23", CORPUS, VIEW, who, CONTRAST, o, d, ARCHIVE, corpus=CORPUS,
                                      support="registered", view=VIEW, who=who, contrast=CONTRAST))
    return out, raw


def stream_check(mode, raw):
    """The raw pooled pair must return A28's replay of the A22 pooled RAVDESS row, replicate by replicate."""
    npz, sd = STREAM[mode]
    z, g = np.load(npz), pd.read_csv(sd)
    worst = 0.0
    for who, (o, d) in raw.items():
        key = f"A22|{CORPUS}|R_target pooled out-of-fold|{who}|{CONTRAST}"
        row = g[(g.analysis == "A22") & (g.place == CORPUS) & (g.view == "R_target pooled out-of-fold")
                & (g.who == who) & (g.contrast == CONTRAST)]
        if len(row) != 1 or key not in z.files:
            sys.exit(f"A28's {mode} replay of the pooled RAVDESS row is missing for {who}")
        ref = z[key]
        if ref.shape != d.shape or not (np.isnan(ref) == np.isnan(d)).all():
            worst = np.inf
            continue
        worst = max(worst, abs(o - float(row["observed"].iloc[0])), float(np.nanmax(np.abs(ref - d))))
    check(f"same actor stream: the raw pooled INT - U+E returns A28's {mode} replay of the A22 pooled RAVDESS "
          f"row (observed values and all {REPS:,} replicates, three rows)", worst <= GATE_TOL,
          f"max |difference| {worst:.1e}")


def write_outputs(folder, prefix, g, rec):
    g.to_csv(folder / f"{prefix}bootstrap_sd.csv", index=False, float_format="%.17g")
    np.savez_compressed(folder / f"{prefix}bootstrap_contrasts.npz",
                        **{f"{r['analysis']}|{r['place']}|{r['view']}|{r['who']}|{r['contrast']}": r["boot"]
                           for r in rec})


def run_freeze():
    text = ADDITION2.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION2)} is not frozen")
    if text.splitlines()[0].encode("utf-8") in A28.LOG.read_bytes():
        print(f"already in the log: {rel(ADDITION2)}")
        return 0
    A28.append_log(text)
    print(f"appended {rel(ADDITION2)} to {rel(A28.LOG)}")
    return 0


def run_dryrun():
    require_frozen()
    DRY.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lab, e, fold, actor, names = A28.acted_rows(CORPUS)
    rec, raw = replay(lab, e, fold, actor, names, A28.synthetic_labels(CORPUS, len(lab)), REPS)
    g = A28.gate(rec)
    stream_check("dryrun", raw)
    rejected = int((~g["gate_pass"]).sum())
    check("negative control: the replay gate rejects the synthetic replay of every row", rejected == len(g),
          f"{rejected} of {len(g)} rows rejected")
    check(f"every replayed row has {REPS:,} valid replicates on the synthetic rates",
          bool((g["valid_reps"] == REPS).all()), f"minimum {int(g['valid_reps'].min())}")
    note(f"run time {time.time() - t0:.0f} s at B = {REPS}")
    write_outputs(DRY, "dryrun_", g, rec)
    m = g[g["who"] == "encoder mean"].iloc[0]
    L = [f"# A28 addition 2: dry run on synthetic rates (B = {REPS})\n",
         "Generated by `src/tds_a28_add2.py dryrun`. No real RAVDESS rate and no VoiceMOS label was read: the rates "
         "are A28's synthetic ones, k/10 with k ~ Binomial(10, 0.6) (seed 30), and they also feed the training "
         "intercepts.\n",
         f"Example, encoder mean: {m.observed:+.4f}, bootstrap SD {m.boot_sd:.4f}, interval [{m.lo95:+.4f}, "
         f"{m.hi95:+.4f}] (synthetic; it must not match the archive).\n", *lines, "",
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails)) + "**"]
    (DRY / "DRYRUN_A28_ADD2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def hashed_files():
    src = ROOT / "src"
    return [ADDITION2, src / "tds_a28_add2.py", src / "tds_a28.py",
            *[src / f for f in ("tds_a23.py", "tds_external.py", "tds_phase1.py", "tds_phase2.py", "tds_a26.py",
                                "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")],
            X.P3 / "labels" / f"labels_{CORPUS}.csv", ARCHIVE,
            *[X.P4 / "preds" / f"{CORPUS}_{enc}_linear.csv" for enc in X.ENCODERS],
            *[A28.FIN / "preds" / f"rec_{CORPUS}_{enc}.csv" for enc in X.ENCODERS],
            *STREAM["dryrun"], *STREAM["score"], *sorted(DRY.glob("*"))]


def run_hash():
    require_frozen()
    report = DRY / "DRYRUN_A28_ADD2.md"
    if not report.exists() or "ALL CHECKS PASSED" not in report.read_text("utf-8"):
        sys.exit("refused: the B = 4000 dry run has not passed")
    table = {rel(p): sha256(p) for p in hashed_files()}
    a28 = json.loads(A28.HASHES_JSON.read_text(encoding="utf-8"))
    moved = [k for k, v in table.items() if k in a28 and a28[k] != v]
    if moved:
        sys.exit(f"refused: files A28 hashed have changed since: {moved}")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    HASHES_JSON.write_text(json.dumps(table, indent=1), encoding="utf-8")
    L = [f"## A28 addition 2 hashes, written {stamp} before `score`\n",
         f"SHA-256 of the {len(table)} files addition 2's `score` reads or rests on: the addition, its scorer, the "
         "hashed A28 scorer and the original modules they import, the RAVDESS label file, the linear and REC-I "
         "predictions, A23's archived rows, A28's own replays of the pooled RAVDESS row (dry run and score) and "
         f"the B = {REPS} dry run. The {sum(k in a28 for k in table)} files A28 also hashed still have A28's "
         "hashes. `score` refuses if any file changes.\n",
         "| file | SHA-256 |", "|---|---|", *[f"| `{k}` | `{v}` |" for k, v in table.items()]]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    A28.append_log("\n".join(L))
    print(f"hashed {len(table)} files; wrote {rel(HASHES_MD)} and appended it to the amendment log")
    return 0


def run_score(before_audit):
    require_frozen()
    if LOCK.exists():
        sys.exit(f"refused: {rel(LOCK)} exists; addition 2's score runs once")
    if not HASHES_JSON.exists():
        sys.exit("refused: run `hash` first")
    if "Status: NOT STARTED" in A28.AUDIT_FORM.read_text(encoding="utf-8") and not before_audit:
        sys.exit("refused: the human audit form says NOT STARTED; as in A28, score after the audit "
                 "(or pass --before-audit, which the outcome records)")
    table = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    changed = [k for k, v in table.items() if sha256(ROOT / k) != v]
    if changed:
        sys.exit(f"refused: {len(changed)} hashed files changed: {changed[:5]}")
    if HASHES_MD.read_text(encoding="utf-8").strip() not in A28.LOG.read_text(encoding="utf-8").replace("\r\n", "\n"):
        sys.exit("refused: the hash table does not stand in the amendment log")
    LOCK.write_text(f"A28 addition 2 score started {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                    f"before audit: {before_audit}\n", encoding="utf-8")
    RESULTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lab, e, fold, actor, names = A28.acted_rows(CORPUS)
    rec, raw = replay(lab, e, fold, actor, names, A28.real_labels(CORPUS, lab), REPS)
    g = A28.gate(rec)
    stream_check("score", raw)
    failed = g[~g["gate_pass"]]
    check("replay gate: every replayed row returns its archived interval", failed.empty,
          f"{len(g) - len(failed)} of {len(g)} rows; worst |difference| {g['gate_max_abs_diff'].max():.1e}")
    secs, stamp, ok = time.time() - t0, time.strftime("%Y-%m-%d %H:%M"), not fails
    if ok:
        write_outputs(RESULTS, "", g, rec)
    else:
        failed.to_csv(RESULTS / "gate_failure.csv", index=False, float_format="%.17g")
    L = [f"## A28 addition 2 outcome -- {stamp}\n",
         f"`src/tds_a28_add2.py score` ran once ({secs:.0f} s; before the human audit: {before_audit}). "
         f"{'Every' if ok else 'NOT every'} check passed.\n", *lines, ""]
    if ok:
        L += ["Full-sample estimate (paired bootstrap SD), with the archived interval kept for the record.\n",
              "| corpus | view | who | contrast | estimate | bootstrap SD | archived 95% | source |",
              "|---|---|---|---|---|---|---|---|",
              *[f"| {r.place} | {r.view} | {r.who} | {r.contrast} | {r.observed:+.4f} | {r.boot_sd:.4f} "
                f"| [{r.lo95:+.4f}, {r.hi95:+.4f}] | `{r.source}` |" for r in g.itertuples()], ""]
    text = "\n".join(L)
    (RESULTS / "A28_ADD2_RESULTS.md").write_text(text + "\n", encoding="utf-8")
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
