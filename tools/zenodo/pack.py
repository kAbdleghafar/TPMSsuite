"""Pack the large result files of TPMSsuite for a Zenodo data record.

    python tools/zenodo/pack.py OUT          # build the archives in OUT and check them (about 1.4 GB, a few minutes)
    python tools/zenodo/pack.py --check      # check the files of this checkout against the list

The files are read from commit COMMIT, not from the working folder, so the archives come out identical on every computer,
also after the files have been taken out of the branch. Needs only Python and git (no numpy).

OUT gets the files to upload: three .zip archives, README.md, keyhole_runs.csv (one line per run) and MANIFEST.sha256
(checksum of every file inside the archives; its copy in this folder is what the archives are checked against).
Paths inside the archives are those of the repository: unpack them in the repository root and every script finds its data.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
COMMIT = "67c8dbd"
RUNS = "tools/lbm/keyhole_runs"
ARCHIVES = {
    "keyhole_runs.zip": [RUNS],
    "printed_gyroids.zip": ["gyroid_contour", "gyroid_comp", "gyroid_cal", "gyroid_cal_a50", "gyroid_v10"],
    "literature_fields.zip": ["benchmarks/literature/results/cantor_gyroid_residual.npz",
                              "benchmarks/literature/results/pf3d_in625_eds_3d_W10.npz"],
}
LEFT_OUT = (".log",)                       # console output; holds folder names of the computer it ran on
MANIFEST = os.path.join(HERE, "MANIFEST.sha256")


def git(*args):
    return subprocess.run(["git", "-C", ROOT, *args], check=True, stdout=subprocess.PIPE).stdout


def members(paths):
    names = git("ls-tree", "-r", "-z", "--name-only", COMMIT, "--", *paths).decode().split("\0")
    return sorted(n for n in names if n and not n.endswith(LEFT_OUT))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest():
    with open(MANIFEST) as fh:
        return {n: s for s, n in (line.rstrip("\n").split("  ", 1) for line in fh)}


def run_table(blobs):
    """One line per flow-solver run. Depth: mean over the second half of the time the laser is on (straight tracks only)."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["run", "case", "scenario", "power_W", "speed_m_per_s", "spot_radius_um", "cell_um", "precision", "surface_temperature",
                "vapour", "properties", "k_over_n", "finished", "xray_depth_um", "depth_um"])
    for name in sorted(blobs):
        d = json.loads(blobs[name])
        if not (isinstance(d, dict) and "P" in d and "log" in d):
            continue
        depth = ""
        on = [r for r in d["log"] if r.get("laser_on")]
        if d.get("scenario") == "track" and on:
            half = [r["depth"] for r in on if r["t"] >= 0.5 * on[-1]["t"] and r["depth"] == r["depth"]]
            depth = f"{1e6 * sum(half) / len(half):.1f}"
        um = lambda v: "" if v is None else f"{1e6 * v:.4g}"
        w.writerow([name[len(RUNS) + 1:-5], d.get("case") or "", d.get("scenario") or "", d["P"], d["v"], um(d.get("r0")), um(d.get("dx")),
                    d.get("dtype") or "", d.get("surface_T") or "", d.get("vapour") or "", d.get("props") or "", d.get("k_over_n") or "",
                    "yes" if d.get("finished") else "no", um(d.get("measured_depth")), depth])
    return out.getvalue()


def pack(out, write_manifest):
    os.makedirs(out, exist_ok=True)
    want = None if write_manifest else read_manifest()
    sums, blobs = {}, {}
    for archive, paths in ARCHIVES.items():
        names = members(paths)
        target = os.path.join(out, archive)
        with zipfile.ZipFile(target + ".part", "w", zipfile.ZIP_STORED) as z:   # the .npz files are compressed already
            for n in names:
                data = git("cat-file", "blob", f"{COMMIT}:{n}")
                sums[n] = hashlib.sha256(data).hexdigest()
                info = zipfile.ZipInfo(n, (2027, 1, 2, 0, 0, 0))               # fixed date and system: same bytes everywhere
                info.create_system, info.external_attr = 3, 0o644 << 16
                z.writestr(info, data)
                if n.startswith(RUNS) and n.endswith(".json"):
                    blobs[n] = data
        os.replace(target + ".part", target)
        print(f"{archive:24s} {len(names):4d} files {os.path.getsize(target) / 1e6:7.0f} MB", flush=True)
    lists = [os.path.join(out, "MANIFEST.sha256")] + ([MANIFEST] if write_manifest else [])
    for path in lists:
        with open(path, "w", newline="\n") as fh:
            fh.writelines(f"{sums[n]}  {n}\n" for n in sorted(sums))
    if not write_manifest and sums != want:
        sys.exit("the files differ from MANIFEST.sha256: do not upload")
    for archive in ARCHIVES:                                                   # read the archives back from the disk
        with zipfile.ZipFile(os.path.join(out, archive)) as z:
            for n in z.namelist():
                if hashlib.sha256(z.read(n)).hexdigest() != sums[n]:
                    sys.exit(f"{archive}: {n} is damaged")
    with open(os.path.join(out, "keyhole_runs.csv"), "w", newline="") as fh:
        fh.write(run_table(blobs))
    shutil.copy(os.path.join(HERE, "README.md"), out)
    print(f"{len(sums)} files checked. Upload everything in {os.path.abspath(out)}:")
    for f in sorted(os.listdir(out)):
        print(f"  {f:24s} {os.path.getsize(os.path.join(out, f)):>11d} bytes  sha256 {sha(os.path.join(out, f))}")


def check():
    bad = missing = 0
    want = read_manifest()
    for n, s in want.items():
        p = os.path.join(ROOT, n)
        if not os.path.exists(p):
            missing += 1
        elif sha(p) != s:
            bad += 1
            print("differs:", n)
    print(f"{len(want) - bad - missing} files right, {missing} missing, {bad} different")
    return 1 if bad or missing else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", help="folder for the files to upload")
    ap.add_argument("--check", action="store_true", help="only check the files of this checkout")
    ap.add_argument("--write-manifest", action="store_true", help="make the list anew (after changing COMMIT or ARCHIVES)")
    a = ap.parse_args()
    if a.check:
        sys.exit(check())
    if not a.out:
        ap.error("give a folder for the files to upload, or --check")
    pack(a.out, a.write_manifest)
