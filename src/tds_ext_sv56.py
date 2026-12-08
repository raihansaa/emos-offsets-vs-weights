"""SV56 level normalisation of RAVDESS and CREMA-D with the organizers' unmodified `sv56scripts/batch_normRMSE.sh`, as
the VoiceMOS audio was normalised. Runs under WSL, stdlib only:

    wsl python3 src/tds_ext_sv56.py

First, the five two-channel RAVDESS files are reduced to their first channel (both channels hold the same samples), and
the four CREMA-D clips the corpus README lists as presented with the wrong audio are left out. Output:
`work/tds_ext/sv56/<corpus>/`, with a manifest in `outputs/tds/phase3/audit/sv56_manifest.json`.
"""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

VMC = Path("/mnt/c/Users/Raihan/Desktop/vmc")
KIT = VMC / "vmc2026-track2"
SV56_DIR = KIT / "STL-2009" / "src" / "sv56"
SCRIPTS = KIT / "sv56scripts"
AUDIT = VMC / "outputs" / "tds" / "phase3" / "audit"
DEST = VMC / "work" / "tds_ext" / "sv56"
STAGE = Path("/tmp/tds_sv56")
LEVEL = "-26"   # batch_normRMSE.sh hard-codes LEV=26; checked below, not passed


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    env = dict(os.environ, PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:"
                                + str(SV56_DIR))
    for tool in ["sox", "sv56demo"]:
        if subprocess.run(["which", tool], env=env, capture_output=True).returncode != 0:
            sys.exit(f"ERROR: {tool} not on PATH")
    for script in ["batch_normRMSE.sh", "sub_normRMSE.sh"]:
        if "LEV=26" not in (SCRIPTS / script).read_text():
            sys.exit(f"ERROR: {script} no longer sets LEV=26")

    checks = json.loads((AUDIT / "audio_checks.json").read_text())
    if not all(checks["checks"].values()):
        sys.exit("ERROR: the audio audit has a failed check -- rerun tds_phase3.py audio")
    dropped = set(checks["cremad_presented_wrong"])
    with open(AUDIT / "audio_inventory.csv", newline="") as f:
        inv = list(csv.DictReader(f))

    manifest = {"tools": {"sv56demo_sha256": sha(SV56_DIR / "sv56demo"),
                          "batch_normRMSE.sh_sha256": sha(SCRIPTS / "batch_normRMSE.sh"),
                          "sub_normRMSE.sh_sha256": sha(SCRIPTS / "sub_normRMSE.sh"),
                          "sox": subprocess.run(["sox", "--version"], capture_output=True,
                                                text=True).stdout.strip(),
                          "command": "sv56demo -q -sf <native rate> -lev -26"},
                "corpora": {}}
    for corpus in ["ravdess", "cremad"]:
        rows = [r for r in inv if r["corpus"] == corpus and r["clip"] not in dropped]
        out = DEST / corpus
        if out.exists() and any(out.iterdir()):
            sys.exit(f"ERROR: {out} is not empty -- delete it to redo the normalisation")
        stage = STAGE / corpus
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        reduced = []
        for r in rows:
            src = VMC / r["path"].replace("\\", "/")
            dst = stage / (r["clip"] + ".wav")
            if int(r["channels"]) == 1:
                shutil.copy(src, dst)
            else:
                subprocess.run(["sox", str(src), str(dst), "remix", "1"], env=env, check=True)
                reduced.append(r["clip"])
        print(f"{corpus}: staged {len(rows)} files ({len(reduced)} reduced to one channel, "
              f"{sum(r['corpus'] == corpus for r in inv) - len(rows)} left out)", flush=True)

        r = subprocess.run(["bash", str(SCRIPTS / "batch_normRMSE.sh"), str(stage)],
                           env=env, capture_output=True, text=True)
        if r.returncode != 0 or r.stdout.strip():
            print(r.stdout[-2000:], r.stderr[-2000:])
            sys.exit(f"ERROR: {corpus}: normalisation reported a problem")
        normed = sorted(stage.glob("*_norm.wav"))
        if len(normed) != len(rows):
            sys.exit(f"ERROR: {corpus}: {len(normed)} normalised files for {len(rows)} staged")
        small = [n.name for n in normed if n.stat().st_size <= 44]
        if small:
            sys.exit(f"ERROR: {corpus}: empty outputs, e.g. {small[:3]}")
        out.mkdir(parents=True, exist_ok=True)
        for n in normed:
            shutil.move(str(n), str(out / (n.name[: -len("_norm.wav")] + ".wav")))
        landed = len(list(out.glob("*.wav")))
        if landed != len(rows):
            sys.exit(f"ERROR: {corpus}: {landed} files landed, {len(rows)} expected")
        shutil.rmtree(stage, ignore_errors=True)
        manifest["corpora"][corpus] = {"files": landed, "reduced_to_one_channel": reduced,
                                       "left_out": sorted(dropped) if corpus == "cremad" else [],
                                       "destination": str(out.relative_to(VMC))}
        print(f"{corpus}: {landed} normalised files in {out}", flush=True)

    (AUDIT / "sv56_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {AUDIT / 'sv56_manifest.json'}")


if __name__ == "__main__":
    main()
