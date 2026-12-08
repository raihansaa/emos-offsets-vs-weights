"""A28 addition 4 (post hoc): eGeMAPSv02 numbers for the letter.

Protocol: outputs/revision/a28/A28_addition4.md. Part 1 replays A25.2's eGeMAPS contrasts on A25's draws and adds
bootstrap SDs. Part 2 runs A25.2's VoiceMOS read-outs on the development partition. Part 3 adds bootstrap SDs to
A25.2's tie-exact cue panel and extends it to all 88 functionals.

    python -X utf8 -I src/tds_a28_add4.py freeze    # append the frozen addition 4 to the log
    python -X utf8 -I src/tds_a28_add4.py predict   # development features and read-outs; no label
    python -X utf8 -I src/tds_a28_add4.py dryrun    # B = 4000 on synthetic labels
    python -X utf8 -I src/tds_a28_add4.py hash      # SHA-256 of every input, code file and dry-run output
    python -X utf8 -I src/tds_a28_add4.py score     # once: real labels, gates, results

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
import tds_a25_cuecheck as CC  # noqa: E402
import tds_a26 as a26  # noqa: E402
import tds_a28 as A28  # noqa: E402
import tds_external as X  # noqa: E402
import tds_phase1 as p1  # noqa: E402
from spl_audit import interval  # noqa: E402

ADDITION4 = A28.OUT / "A28_addition4.md"
OUT = A28.OUT / "addition4"
FEATS, PREDS, DRY, RESULTS = OUT / "feats", OUT / "preds", OUT / "dryrun", OUT / "results"
HASHES_MD, HASHES_JSON, LOCK = OUT / "HASHES_A28_ADD4.md", OUT / "hashes_a28_add4.json", OUT / "score.lock"
STREAM = A28.RESULTS / "bootstrap_contrasts.npz"                 # A28's replicate arrays, real labels
A25_SCORES = A28.FIN / "results" / "a25_scores.csv"
TIE_EXACT = A28.FIN / "results" / "a25_cue_panel_tie_exact.csv"
A25_EVAL_PREDS = A28.A25D / "preds" / "egemaps_voicemos_linear.csv"
DEV_FEATS, DEV_IDS, DEV_META = (FEATS / "egemaps_voicemos_dev.npy", FEATS / "egemaps_voicemos_dev_rows.csv",
                                FEATS / "egemaps_dev_meta.json")
DEV_PREDS = PREDS / "egemaps_voicemos_dev_linear.csv"
PREDICT_MD = PREDS / "PREDICT_A28_ADD4.md"

# Frozen by A28 addition 4.
PAIRS = [("INT", "U+E"), ("T", "U+E"), ("INT", "T")]
LINEAR = T.LINEAR                                                 # U, U+E, T, INT
DRYRUN_SEEDS = {"evaluation": 34, "development": 35, "ravdess": 36, "cremad": 37, "training": 38}
REPS, SEED, GATE_TOL = A28.REPS, A28.SEED, A28.GATE_TOL
FEAT_TOL, CHECK_CLIPS = 1e-9, 5
DOMINANT = A28.DOMINANT

check, note, lines, fails, rel, sha256 = A28.check, A28.note, A28.lines, A28.fails, A28.rel, A28.sha256
ENCODERS = A28.ENCODERS


def require_frozen():
    text = ADDITION4.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION4)} is not frozen")
    if text.splitlines()[0].encode("utf-8") not in A28.LOG.read_bytes():
        sys.exit(f"refused: {rel(ADDITION4)} is not in the amendment log; run `freeze` first")


def synthetic_labels(name, n):
    """A28's synthetic scheme with this addition's seeds: VoiceMOS draws from training EMOS, acted binomial tenths."""
    rng = np.random.RandomState(DRYRUN_SEEDS[name])
    if name in ("evaluation", "development", "training"):
        return rng.choice(p1.load_rows()[0]["eMOS_mean"].to_numpy(np.float64), n)
    return rng.binomial(10, 0.6, n) / 10.0


def summary(d):
    """Mean, 95% percentile interval, share above zero, valid replicates (spl_audit.interval) and SD (ddof = 1)."""
    d = np.asarray(d, np.float64)
    f = d[np.isfinite(d)]
    if len(f) < 2:
        return {"boot_mean": np.nan, "boot_sd": np.nan, "lo95": np.nan, "hi95": np.nan, "frac_positive": np.nan,
                "valid_reps": int(len(f))}
    mean, lo, hi, frac, n = interval(d)
    return {"boot_mean": mean, "boot_sd": float(np.std(f, ddof=1)), "lo95": lo, "hi95": hi, "frac_positive": frac,
            "valid_reps": int(n)}


def side(lo, hi):
    return "includes zero" if lo <= 0 <= hi else ("above zero" if lo > 0 else "below zero")


def against_stream(key, d, mode, what):
    """Score: the array equals A28's saved one.  Dry run: it must not (synthetic labels)."""
    z = np.load(STREAM)
    if key not in z.files:
        sys.exit(f"A28's replicate array {key} is missing")
    ref = z[key]
    same_nan = bool((np.isnan(ref) == np.isnan(d)).all())
    fin = np.isfinite(ref) & np.isfinite(d)
    worst = float(np.max(np.abs(ref[fin] - d[fin]))) if fin.any() else np.inf
    if mode == "score":
        check(f"{what}: the draws are A28's (`{key}` comes back)", same_nan and worst <= GATE_TOL,
              f"max |difference| {worst:.1e}")
    else:
        check(f"negative control, {what}: the synthetic array is not A28's `{key}`", worst > 1e-6,
              f"max |difference| {worst:.2e}")


# Part 1: SDs for A25.2's archived contrasts


def part1(labels_for, reps, mode):
    rec, out = [], {}
    rows, emo, cid, sid = A28.vm_rows("evaluation")
    y = labels_for("evaluation", rows)
    P, ix = A28.cols_a25("voicemos", rows)
    same = bool((P[:, ix[("egemaps", "INT")]] == P[:, ix[("egemaps", "T")]]).all())
    note(f"evaluation: the eGeMAPS INT and T predictions are {'identical' if same else 'not identical'} "
         "(INT's selected penalties are the T limit)")
    for sname, m in {"all systems": np.ones(len(rows), bool),
                     f"no {DOMINANT['evaluation']}": (rows["system"] != DOMINANT["evaluation"]).to_numpy()}.items():
        obs, u1, _ = p1.metrics(y[m], P[m], cid[m], emo[m])
        bt, u2 = p1.boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(SEED))
        O, B = obs["R_target"], bt["R_target"]
        view = f"R_target, {sname}"
        for a, b in PAIRS:
            ja, jb = ix[("egemaps", a)], ix[("egemaps", b)]
            rec.append(A28.record("A25.2", "evaluation", view, "egemaps", f"{a} - {b}", O[ja] - O[jb],
                                  B[:, ja] - B[:, jb], A25_SCORES, part="A25.2", corpus="voicemos", view=view,
                                  who="egemaps", contrast=f"{a} - {b}"))
        if sname == "all systems":
            d = np.mean([B[:, ix[(enc, "T")]] - B[:, ix[(enc, "REC-L")]] for enc in ENCODERS], 0)
            against_stream("A25.1|evaluation|R_target, all systems|encoder mean|T - REC-L", d, mode,
                           "Part 1, evaluation")
        note(f"Part 1, evaluation, {sname}: {u1 + u2} undefined correlations")
    for corpus in A28.CORPORA:
        lab, e, fold, actor, names = A28.acted_rows(corpus)
        y = labels_for(corpus, lab)
        P16, ix25 = A28.cols_a25(corpus, lab)
        g = {"emotion": (e, len(names), X.FOLD_MIN_N)}
        R0, E0 = X.by_fold(y, P16, g, fold)["emotion"]
        RB, EB = X.fold_boot(y, P16, g, actor, fold, reps, np.random.RandomState(SEED))["emotion"]
        for a, b in PAIRS:
            ja, jb = ix25[("egemaps", a)], ix25[("egemaps", b)]
            rec.append(A28.record("A25.2", corpus, "fold-wise", "egemaps", f"{a} - {b}",
                                  float(X.fold_paired(R0, E0, ja, jb, None)), X.fold_paired(RB, EB, ja, jb, None),
                                  A25_SCORES, part="A25.2", corpus=corpus, view="fold-wise", who="egemaps",
                                  contrast=f"{a} - {b}"))
        d = np.mean([X.fold_paired(RB, EB, ix25[(enc, "T")], ix25[(enc, "REC-L")], None) for enc in ENCODERS], 0)
        against_stream(f"A25.1|{corpus}|fold-wise|encoder mean|T - REC-L", d, mode, f"Part 1, {corpus}")
    gt = A28.gate(rec)
    if mode == "score":
        for r in gt.itertuples():
            check(f"Part 1: {r.place}, {r.view}, eGeMAPS {r.contrast} returns its archived row {r.source}",
                  bool(r.gate_pass), f"max |difference| {r.gate_max_abs_diff:.1e}, {r.valid_reps} valid")
    else:
        prim = gt[gt.contrast == "INT - U+E"]
        check("negative control, Part 1: no synthetic INT - U+E estimate returns its archived row",
              bool((prim.gate_max_abs_diff > 1e-6).all()),
              f"smallest max |difference| {prim.gate_max_abs_diff.min():.2e}")
    if same:
        r = next(x for x in rec if x["place"] == "evaluation" and x["view"] == "R_target, all systems"
                 and x["contrast"] == "INT - T")
        check("Part 1: on VoiceMOS the eGeMAPS INT - T is exactly 0 in every replicate",
              bool((r["boot"] == 0).all()) and r["observed"] == 0.0)
    for r in rec:
        out[f"{r['analysis']}|{r['place']}|{r['view']}|{r['who']}|{r['contrast']}"] = r["boot"]
    return gt, out


# Part 2: the development partition


def extract(s, wav, index, wav_id):
    o, n = int(index.at[wav_id, "offset"]), int(index.at[wav_id, "length"])
    return s.process_signal(np.asarray(wav[o:o + n], dtype=np.float32), X.SR)


def run_predict():
    require_frozen()
    if DEV_PREDS.exists():
        sys.exit(f"refused: {rel(DEV_PREDS)} exists; `predict` runs once")
    FEATS.mkdir(parents=True, exist_ok=True)
    PREDS.mkdir(parents=True, exist_ok=True)
    s, names = T.egemaps_extractor()                      # pins opensmile 2.6.0 and the 88 names in order
    w = T.Where()
    # gate: five evaluation clips re-extracted against A25's stored values
    ev = p1.load_rows()[1]
    evwav = np.load(T.WORKDIR / "wav16k_eval.npy", mmap_mode="r")
    evidx = pd.read_csv(T.WORKDIR / "wav16k_eval_index.csv").set_index("wav_id")
    stored = T.egemaps(w, "voicemos_eval", ev["wav_id"])
    worst = 0.0
    for i in np.random.RandomState(0).choice(len(ev), CHECK_CLIPS, replace=False):
        f = extract(s, evwav, evidx, ev["wav_id"].iloc[i])
        if list(f.columns) != names:
            sys.exit("openSMILE returned columns in another order")
        worst = max(worst, float(np.max(np.abs(f.to_numpy(np.float64)[0] - stored[i]))))
    check(f"Part 2: {CHECK_CLIPS} evaluation clips re-extracted reproduce A25's stored eGeMAPS values",
          worst <= FEAT_TOL, f"max |difference| {worst:.1e}")
    if fails:
        sys.exit("stopped before any development feature: the extraction does not reproduce A25's")
    # the development features, from the waveforms A26's features read
    rows = a26.dev_rows()
    wav = np.load(T.WORKDIR / "wav16k.npy", mmap_mode="r")
    index = pd.read_csv(T.WORKDIR / "wav16k_index.csv").set_index("wav_id")
    F = np.empty((len(rows), T.EGEMAPS_N))
    t0 = time.time()
    for i, wid in enumerate(rows["wav_id"]):
        F[i] = extract(s, wav, index, wid).to_numpy(np.float64)[0]
    bad = np.argwhere(~np.isfinite(F))
    if len(bad):
        sys.exit(f"non-finite eGeMAPS values, e.g. {[(rows.wav_id.iloc[r], names[c]) for r, c in bad[:10]]}")
    unvoiced = rows["wav_id"][F[:, names.index("VoicedSegmentsPerSec")] == 0].astype(str).tolist()
    np.save(DEV_FEATS, F)
    pd.DataFrame({"id": rows["wav_id"]}).to_csv(DEV_IDS, index=False)
    check("Part 2: every development eGeMAPS value is finite", True,
          f"{len(rows)} clips in {time.time() - t0:.0f} s; {len(unvoiced)} without voiced frames (kept)")
    # the read-outs: A25.2's VoiceMOS path (`tds_a25.predict_egemaps`), then the development rows
    g, rnd = T.final_grids(w, T.VM)
    saved = pd.read_csv(w.sel / f"egemaps_{T.VM}_chosen_round{rnd}.csv")
    d = T.selection_inputs(w, T.VM)
    _, chosen = T.select_corpus(d, g, T.VM)
    check("Part 2: A25.2's VoiceMOS selection comes back as recorded", bool(T.same_choice(chosen, saved)),
          ", ".join(f"{m} ({c.lambda_w:g}, {c.lambda_delta:g})" for m, c in chosen["all"].items()))
    tr, ev2, _, _, _, eev = T.vm_train()
    pe = T.vm_linear_predict(d["F"], T.egemaps(w, "voicemos_eval", ev2["wav_id"]), d["y"], d["e"], eev, chosen,
                             T.Standardise)
    ref = pd.read_csv(A25_EVAL_PREDS)
    A28.same_ids(ref["wav_id"], ev2["wav_id"], "A25.2 evaluation predictions")
    worst = max(float(np.max(np.abs(np.asarray(pe[m]) - ref[m].to_numpy(np.float64)))) for m in LINEAR)
    check("Part 2: the refit reproduces A25.2's hashed evaluation predictions", worst <= FEAT_TOL,
          f"max |difference| {worst:.1e}")
    if fails:
        sys.exit("stopped before any development prediction")
    pdv = T.vm_linear_predict(d["F"], F, d["y"], d["e"], p1.emo_codes(rows), chosen, T.Standardise)
    frame = pd.DataFrame({"wav_id": rows["wav_id"], **{m: np.asarray(pdv[m], np.float64) for m in LINEAR}})
    if not np.isfinite(frame[LINEAR].to_numpy()).all():
        sys.exit("a development prediction is not finite")
    frame.to_csv(DEV_PREDS, index=False, float_format="%.17g")
    note(f"Part 2: development INT and T predictions differ by at most "
         f"{float((frame['INT'] - frame['T']).abs().max()):.1e} (INT's selected penalties are the T limit)")
    meta = {"opensmile": T.OPENSMILE, "feature_set": "eGeMAPSv02", "feature_level": "Functionals",
            "names_sha256": T.EGEMAPS_NAMES_SHA, "input": "work/wav16k.npy via work/wav16k_index.csv, the "
            "SV56-normalized 16 kHz waveforms A26's features read; whole clips; one process_signal call per clip",
            "rows": int(len(rows)), "rows_file": rel(A28.A26D / "dev_rows.csv"),
            "rows_sha256": sha256(A28.A26D / "dev_rows.csv"), "features_sha256": sha256(DEV_FEATS),
            "no_voiced_frames": unvoiced, "evaluation_clips_reextracted": CHECK_CLIPS,
            "predictions_sha256": sha256(DEV_PREDS)}
    DEV_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    L = ["# A28 addition 4: development features and read-outs\n",
         "Generated by `src/tds_a28_add4.py predict`. No evaluation, development or acted-corpus label was read.\n",
         *lines, "", "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED") + "**"]
    PREDICT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def part2(labels_for, reps, mode):
    rows, emo, cid, sid = A28.vm_rows("development")
    y = labels_for("development", rows)
    Pssl, lab_ssl = A28.cols_a26(rows)
    eg = pd.read_csv(DEV_PREDS)
    A28.same_ids(eg["wav_id"], rows["wav_id"], "development eGeMAPS predictions")
    P = np.column_stack([Pssl] + [eg[m].to_numpy(np.float64) for m in LINEAR])
    labels = lab_ssl + [f"egemaps->{m}" for m in LINEAR]
    j = {k: i for i, k in enumerate(labels)}
    out, arrays = [], {}
    for sname, m in {"all systems": np.ones(len(rows), bool),
                     f"no {DOMINANT['development']}": (rows["system"] != DOMINANT["development"]).to_numpy()}.items():
        obs, u1, _ = p1.metrics(y[m], P[m], cid[m], emo[m])
        bt, u2 = p1.boot(y[m], P[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(SEED))
        O, B = obs["R_target"], bt["R_target"]
        ssl = np.mean([B[:, j[f"{enc}->INT"]] - B[:, j[f"{enc}->U+E"]] for enc in ENCODERS], 0)
        if mode == "score":
            if sname == "all systems":
                saved = (pd.read_csv(A28.A26D / "scores.csv").query("subset == 'all systems'")
                         .set_index(["encoder", "model"])["R_target"])
                worst = max(abs(O[j[f"{e_}->{m_}"]] - saved[(e_, m_)]) for (e_, m_) in saved.index
                            if f"{e_}->{m_}" in j)
                check("Part 2: the SSL read-outs' development R_target equals A26's archived values",
                      worst <= GATE_TOL, f"max |difference| {worst:.1e}")
            against_stream(f"A26|development|R_target, {sname}|encoder mean|INT - U+E", ssl, mode,
                           f"Part 2, {sname}")
        else:
            o0, _, _ = p1.metrics(y[m], Pssl[m], cid[m], emo[m])
            b0, _ = p1.boot(y[m], Pssl[m], cid[m], sid[m], emo[m], reps, np.random.RandomState(SEED))
            w1 = float(np.max(np.abs(O[:Pssl.shape[1]] - o0["R_target"])))
            ref = np.mean([b0["R_target"][:, lab_ssl.index(f"{enc}->INT")]
                           - b0["R_target"][:, lab_ssl.index(f"{enc}->U+E")] for enc in ENCODERS], 0)
            w2 = float(np.nanmax(np.abs(ssl - ref)))
            check(f"Part 2, {sname}: adding the eGeMAPS columns leaves the SSL estimates and draws unchanged",
                  max(w1, w2) <= GATE_TOL, f"max |difference| {max(w1, w2):.1e}")
        note(f"Part 2, {sname}: {u1 + u2} undefined correlations")
        view = f"R_target, {sname}"
        for mod in LINEAR:
            jj = j[f"egemaps->{mod}"]
            out.append({"part": "2", "place": "development", "view": view, "who": "egemaps", "quantity": mod,
                        "observed": float(O[jj]), **summary(B[:, jj])})
        for a, b in PAIRS:
            d = B[:, j[f"egemaps->{a}"]] - B[:, j[f"egemaps->{b}"]]
            key = f"A28.4|development|{view}|egemaps|{a} - {b}"
            arrays[key] = d
            out.append({"part": "2", "place": "development", "view": view, "who": "egemaps",
                        "quantity": f"{a} - {b}", "observed": float(O[j[f"egemaps->{a}"]] - O[j[f"egemaps->{b}"]]),
                        **summary(d)})
        for mod in ["U+E", "T", "INT"]:
            je = j[f"egemaps->{mod}"]
            do = float(np.mean([O[je] - O[j[f"{enc}->{mod}"]] for enc in ENCODERS]))
            d = np.mean([B[:, je] - B[:, j[f"{enc}->{mod}"]] for enc in ENCODERS], 0)
            out.append({"part": "2", "place": "development", "view": view, "who": "egemaps vs SSL encoder mean",
                        "quantity": f"{mod} (eGeMAPS) - {mod} (SSL)", "observed": do, **summary(d)})
    return pd.DataFrame(out), arrays


# Part 3: the cue panel


def panel(y, e, group, F, K):
    """`tds_a25_cuecheck.cue_panel`'s tie-exact statistic for every column of F at once."""
    R = np.full((K, F.shape[1]), np.nan)
    info = []
    for k in range(K):
        r = np.flatnonzero(e == k)
        _, inv, cnt = np.unique(group[r], return_inverse=True, return_counts=True)
        keep = cnt[inv] >= T.CUE_MIN_CLIPS
        rr, gi = r[keep], inv[keep]
        n_groups = int((cnt >= T.CUE_MIN_CLIPS).sum())
        info.append((int(len(rr)), n_groups))
        if not len(rr) or n_groups < T.CUE_MIN_GROUPS:
            continue
        yr = np.round(y[rr] - A.group_mean(y[rr], gi), CC.DECIMALS)
        XR = np.round(F[rr] - A.group_mean(F[rr], gi), CC.DECIMALS)
        if np.ptp(yr) == 0:
            continue
        ok = np.ptp(XR, 0) > 0
        if ok.any():
            R[k, ok] = p1.rank_corr(yr, XR[:, ok])
    return R, info


def part3(y, reps, mode):
    w = T.Where()
    tr, _, _, etr, _, _ = T.vm_train()
    F = T.egemaps(w, "voicemos_train", tr["wav_id"])
    names = json.loads((w.feats / "egemaps_meta.json").read_text("utf-8"))["names"]
    cj = [names.index(c) for _, c in T.CUES]
    group = tr["system"].to_numpy()
    K = len(T.VM_CATS)
    R, info = panel(y, etr, group, F, K)
    ref = pd.DataFrame(CC.cue_panel(T.VM, y, etr, group, F[:, cj], T.VM_CATS))
    got = np.array([R[T.VM_CATS.index(r.emotion), names.index(r.feature)] for r in ref.itertuples()])
    same_nan = bool((np.isnan(got) == ref.rho.isna().to_numpy()).all())
    worst = float(np.nanmax(np.abs(got - ref.rho.to_numpy())))
    check("Part 3: the 88-column panel equals tds_a25_cuecheck.cue_panel on the eight cues (same labels)",
          same_nan and worst <= GATE_TOL, f"max |difference| {worst:.1e}")
    arch = pd.read_csv(TIE_EXACT).query("corpus == 'voicemos'")
    got = np.array([R[T.VM_CATS.index(r.emotion), names.index(r.feature)] for r in arch.itertuples()])
    worst = float(np.nanmax(np.abs(got - arch.rho.to_numpy())))
    if mode == "score":
        check("Part 3: the full-sample panel returns the archived tie-exact panel in every cell",
              len(arch) == 40 and bool((np.isnan(got) == arch.rho.isna().to_numpy()).all()) and worst <= GATE_TOL,
              f"{len(arch)} cells, max |difference| {worst:.1e}")
    else:
        check("negative control, Part 3: the synthetic panel is not the archived one", worst > 1e-6,
              f"max |difference| {worst:.2e}")
    sid = tr["system"].astype("category").cat.codes.to_numpy()
    cid = (tr["system"] + "|" + tr["target_emotion"]).astype("category").cat.codes.to_numpy()
    RB = np.full((reps, K, F.shape[1]), np.nan)
    t0 = time.time()
    for b, (idx, bcid) in enumerate(A.vm_resamples(sid, cid, reps, np.random.RandomState(SEED))):
        RB[b] = panel(y[idx], etr[idx], bcid, F[idx], K)[0]
        if (b + 1) % 1000 == 0:
            print(f"  Part 3: {b + 1}/{reps} replicates [{time.time() - t0:.0f} s]", flush=True)
    cue_of = {c: label for label, c in T.CUES}
    out = []
    for k, emo in enumerate(T.VM_CATS):
        for jf, feat in enumerate(names):
            out.append({"emotion": emo, "feature": feat, "cue": cue_of.get(feat, ""),
                        "prespecified": feat in cue_of, "rho": float(R[k, jf]), "clips": info[k][0],
                        "groups": info[k][1], **summary(RB[:, k, jf])})
    t = pd.DataFrame(out)
    t["interval"] = [side(lo, hi) if np.isfinite(lo) else "undefined" for lo, hi in zip(t.lo95, t.hi95)]
    arrays = {f"{emo}|{T.CUES[i][1]}": RB[:, k, cj[i]] for k, emo in enumerate(T.VM_CATS) for i in range(len(cj))}
    return t, arrays


def letter_summary(t):
    """The addition's rules: (a) cues with two emotions whose intervals exclude zero on opposite sides;
    (b) the cue with the largest spread between its highest and lowest correlation.
    """
    c = t[t.prespecified]
    a = [cue for cue, s in c.groupby("cue", sort=False)
         if (s.interval == "above zero").any() and (s.interval == "below zero").any()]
    spread = {cue: s.rho.max() - s.rho.min() for cue, s in c.groupby("cue", sort=False)}
    top = max(spread, key=spread.get)
    s = c[c.cue == top]
    hi, lo = s.loc[s.rho.idxmax()], s.loc[s.rho.idxmin()]
    every = sum(bool((s.interval == "above zero").any() and (s.interval == "below zero").any())
                for _, s in t.groupby("feature", sort=False))
    return {"a_cues": a, "b_cue": top, "b_spread": float(spread[top]), "b_high": hi, "b_low": lo,
            "all88_opposite": int(every)}


def compute(labels_for, train_y, reps, mode):
    t0 = time.time()
    g1, arr1 = part1(labels_for, reps, mode)
    print(f"  Part 1 done ({time.time() - t0:.0f} s)", flush=True)
    t2, arr2 = part2(labels_for, reps, mode)
    print(f"  Part 2 done ({time.time() - t0:.0f} s)", flush=True)
    t3, arr3 = part3(train_y, reps, mode)
    print(f"  Part 3 done ({time.time() - t0:.0f} s)", flush=True)
    return g1, {**arr1, **arr2}, t2, t3, arr3, time.time() - t0


def write_outputs(folder, prefix, g1, arrays, t2, t3, arr3):
    folder.mkdir(parents=True, exist_ok=True)
    g1.to_csv(folder / f"{prefix}replay_sd.csv", index=False, float_format="%.17g")
    t2.to_csv(folder / f"{prefix}development.csv", index=False, float_format="%.17g")
    t3.to_csv(folder / f"{prefix}cue_panel_sd.csv", index=False, float_format="%.17g")
    np.savez_compressed(folder / f"{prefix}bootstrap_contrasts.npz", **arrays)
    np.savez_compressed(folder / f"{prefix}cue_panel_boot.npz", **arr3)


def report(g1, t2, t3):
    f = lambda v: f"{v:+.4f}"
    L = ["Part 1, archived eGeMAPS contrasts with their bootstrap SD (the letter uses INT − U+E):\n",
         "| set | view | contrast | estimate (SD) | 95% percentile | valid | gate |", "|---|---|---|---:|---|---:|---|"]
    for r in g1.itertuples():
        L.append(f"| {r.place} | {r.view} | {r.contrast} | {f(r.observed)} ({r.boot_sd:.4f}) | "
                 f"[{f(r.lo95)}, {f(r.hi95)}] | {r.valid_reps} | {'pass' if r.gate_pass else 'FAIL'} |")
    L += ["", "Part 2, the development partition (eGeMAPS read-outs refit with A25.2's recorded penalties):\n",
          "| view | quantity | estimate (SD) | 95% percentile | valid |", "|---|---|---:|---|---:|"]
    for r in t2.itertuples():
        L.append(f"| {r.view} | {r.who}: {r.quantity} | {f(r.observed)} ({r.boot_sd:.4f}) | "
                 f"[{f(r.lo95)}, {f(r.hi95)}] | {r.valid_reps} |")
    c = t3[t3.prespecified]
    L += ["", "Part 3, the prespecified cue panel on the training rows, rho (bootstrap SD); * interval excludes zero:\n",
          "| cue | " + " | ".join(T.VM_CATS) + " |", "|---|" + "---:|" * len(T.VM_CATS)]
    for cue, s in c.groupby("cue", sort=False):
        s = s.set_index("emotion")
        L.append(f"| {cue} | " + " | ".join(
            f"{f(s.at[e_, 'rho'])} ({s.at[e_, 'boot_sd']:.3f}){'*' if s.at[e_, 'interval'] in ('above zero', 'below zero') else ''}"
            for e_ in T.VM_CATS) + " |")
    ls = letter_summary(t3)
    L += ["", "Letter summary, by the rules fixed in the addition:\n",
          f"- (a) cues, of eight, with two emotions whose intervals both exclude zero on opposite sides: "
          f"{len(ls['a_cues'])} ({', '.join(ls['a_cues']) or 'none'});",
          f"- (b) widest spread: {ls['b_cue']}, {f(ls['b_high'].rho)} ({ls['b_high'].boot_sd:.3f}) for "
          f"{ls['b_high'].emotion.lower()} and {f(ls['b_low'].rho)} ({ls['b_low'].boot_sd:.3f}) for "
          f"{ls['b_low'].emotion.lower()} (intervals: {ls['b_high'].interval}, {ls['b_low'].interval});",
          f"- repository only: {ls['all88_opposite']} of 88 functionals have two emotions whose intervals exclude "
          "zero on opposite sides (post hoc, uncorrected)."]
    return L


def run_freeze():
    text = ADDITION4.read_text(encoding="utf-8")
    if "Status: FROZEN" not in text:
        sys.exit(f"refused: {rel(ADDITION4)} is not frozen")
    if text.splitlines()[0].encode("utf-8") in A28.LOG.read_bytes():
        print(f"already in the log: {rel(ADDITION4)}")
        return 0
    A28.append_log(text)
    print(f"appended {rel(ADDITION4)} to {rel(A28.LOG)}")
    return 0


def run_dryrun():
    require_frozen()
    if not DEV_PREDS.exists() or "ALL CHECKS PASSED" not in PREDICT_MD.read_text("utf-8"):
        sys.exit("refused: run `predict` first, and it must pass")
    DRY.mkdir(parents=True, exist_ok=True)
    g1, arrays, t2, t3, arr3, secs = compute(lambda name, rows: synthetic_labels(name, len(rows)),
                                             synthetic_labels("training", len(p1.load_rows()[0])), REPS, "dryrun")
    write_outputs(DRY, "dryrun_", g1, arrays, t2, t3, arr3)
    note(f"run time {secs:.0f} s at B = {REPS}")
    L = [f"# A28 addition 4: dry run on synthetic labels (B = {REPS})\n",
         "Generated by `src/tds_a28_add4.py dryrun`. No evaluation, development or acted-corpus label was read, and "
         "the training labels of Part 3 are synthetic too (seeds 34 to 38), so the values below mean nothing and "
         "must not match the archive.\n", *lines, "", *report(g1, t2, t3), "",
         "**" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: " + "; ".join(fails)) + "**"]
    (DRY / "DRYRUN_A28_ADD4.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 1 if fails else 0


def hashed_files():
    src = ROOT / "src"
    files = [ADDITION4, src / "tds_a28_add4.py", src / "tds_a28.py", src / "tds_a25.py", src / "tds_a25_cuecheck.py",
             *[src / f for f in ("tds_a23.py", "tds_external.py", "tds_phase1.py", "tds_phase2.py", "tds_a26.py",
                                 "spl_audit.py", "spl_probe.py", "spl_nlprobe.py", "train.py")],
             A28.PROBE / "train_rows.csv", A28.PROBE / "eval_rows.csv", A28.A26D / "dev_rows.csv", A28.DEV_LABELS,
             A25_SCORES, TIE_EXACT, STREAM, A28.RESULTS / "bootstrap_sd.csv", A28.A26D / "scores.csv",
             A28.A25D / "feats" / "egemaps_meta.json", A28.A25D / "selection" / "egemaps_grids.json",
             A28.A25D / "selection" / "egemaps_voicemos_chosen_round1.csv",
             DEV_FEATS, DEV_IDS, DEV_META, DEV_PREDS, PREDICT_MD]
    for name in ["voicemos_train", "voicemos_eval", *A28.CORPORA]:
        files += [A28.A25D / "feats" / f"egemaps_{name}.npy", A28.A25D / "feats" / f"egemaps_{name}_rows.csv"]
    for name in ["voicemos", *A28.CORPORA]:
        files.append(A28.A25D / "preds" / f"egemaps_{name}_linear.csv")
        for enc in ENCODERS:
            files.append(A28.A25D / "preds" / f"recl_{name}_{enc}.csv")
            files.append(A28.FIN / "preds" / f"rec_{name}_{enc}.csv")
    for enc in ENCODERS:
        files += [A28.P2 / "preds" / f"{enc}_preds.csv", A28.A26D / "preds" / f"{enc}_dev_preds.csv"]
        files += [X.P4 / "preds" / f"{c}_{enc}_linear.csv" for c in A28.CORPORA]
    files += [X.P3 / "labels" / f"labels_{c}.csv" for c in A28.CORPORA]
    return files + sorted(DRY.glob("*"))


def run_hash():
    require_frozen()
    report_ = DRY / "DRYRUN_A28_ADD4.md"
    if not report_.exists() or "ALL CHECKS PASSED" not in report_.read_text("utf-8"):
        sys.exit("refused: the B = 4000 dry run has not passed")
    missing = [rel(p) for p in hashed_files() if not Path(p).exists()]
    if missing:
        sys.exit(f"refused: files to hash are missing: {missing}")
    table_ = {rel(p): sha256(p) for p in hashed_files()}
    a28 = json.loads(A28.HASHES_JSON.read_text(encoding="utf-8"))
    moved = [k for k, v in table_.items() if k in a28 and a28[k] != v]
    if moved:
        sys.exit(f"refused: files A28 hashed have changed since: {moved}")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    HASHES_JSON.write_text(json.dumps(table_, indent=1), encoding="utf-8")
    L = [f"## A28 addition 4 hashes, written {stamp} before `score`\n",
         f"SHA-256 of the {len(table_)} files addition 4's `score` reads or rests on: the addition, its scorer, the "
         "hashed modules they import, the row and label files, the archived scores and cue panel, A28's replicate "
         "arrays, the eGeMAPS features, selections and predictions (A25.2's and the new development ones) and the "
         f"B = 4000 dry run. The {sum(k in a28 for k in table_)} files A28 also hashed still have A28's hashes. "
         "`score` refuses if any file changes.\n",
         "| file | SHA-256 |", "|---|---|", *[f"| `{k}` | `{v}` |" for k, v in table_.items()]]
    HASHES_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    A28.append_log("\n".join(L))
    print(f"hashed {len(table_)} files; wrote {rel(HASHES_MD)} and appended it to the amendment log")
    return 0


def run_score(before_audit):
    require_frozen()
    if LOCK.exists():
        sys.exit(f"refused: {rel(LOCK)} exists; addition 4's score runs once")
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
    LOCK.write_text(f"A28 addition 4 score started {time.strftime('%Y-%m-%d %H:%M:%S')}; "
                    f"before audit: {before_audit}\n", encoding="utf-8")
    g1, arrays, t2, t3, arr3, secs = compute(A28.real_labels, T.vm_train()[2], REPS, "score")
    stamp, ok = time.strftime("%Y-%m-%d %H:%M"), not fails
    RESULTS.mkdir(parents=True, exist_ok=True)
    L = [f"## A28 addition 4 outcome -- {stamp}\n",
         f"`src/tds_a28_add4.py score` ran once ({secs:.0f} s; before the human audit: {before_audit}). It read the "
         "training labels, the evaluation labels, the acted-corpus labels and, for the eighth time, the development "
         f"labels. {'Every' if ok else 'NOT every'} check passed.\n", *lines, ""]
    if ok:
        write_outputs(RESULTS, "", g1, arrays, t2, t3, arr3)
        L += ["Post hoc. Full-sample estimate (paired bootstrap SD) and 95% percentile interval, B = 4,000.\n",
              *report(g1, t2, t3), ""]
    text = "\n".join(L)
    (RESULTS / "A28_ADD4_RESULTS.md").write_text(text + "\n", encoding="utf-8")
    A28.append_log(text)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "predict", "dryrun", "hash", "score"])
    ap.add_argument("--before-audit", action="store_true")
    a = ap.parse_args()
    if a.cmd == "freeze":
        return run_freeze()
    if a.cmd == "predict":
        return run_predict()
    if a.cmd == "dryrun":
        return run_dryrun()
    if a.cmd == "hash":
        return run_hash()
    return run_score(a.before_audit)


if __name__ == "__main__":
    sys.exit(main())
