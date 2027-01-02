"""Get the large result files from Zenodo, https://doi.org/10.5281/zenodo.25908563.

    python tools/zenodo/stored.py                       # list the files and say which are missing here
    python tools/zenodo/stored.py gyroid_v10            # get the missing files with this text in their path
    python tools/zenodo/stored.py C10_dx2.5um T6_dx2.5um_sTx
    python tools/zenodo/stored.py --all                 # everything, 1.3 GB

Only the files asked for are downloaded, not the whole archives. Each one is compared with its checksum in MANIFEST.sha256 and
put where the scripts look for it. Files that are there already are never touched. Needs only Python.
"""
import argparse
import hashlib
import http.client
import io
import os
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DOI = "10.5281/zenodo.25908563"
URL = "https://zenodo.org/api/records/25908563/files/{}/content"


def manifest():
    with open(os.path.join(HERE, "MANIFEST.sha256")) as fh:
        return {n: s for s, n in (line.rstrip("\n").split("  ", 1) for line in fh)}


def archive_of(name):
    return ("keyhole_runs.zip" if name.startswith("tools/") else
            "literature_fields.zip" if name.startswith("benchmarks/") else "printed_gyroids.zip")


def stored(path):
    """``path`` itself; if the file is missing but kept on Zenodo, stop and say how to get it."""
    if not os.path.exists(path):
        name = os.path.relpath(os.path.abspath(path), ROOT).replace(os.sep, "/")
        if name in manifest():
            sys.exit(f"{name} is kept on Zenodo (https://doi.org/{DOI}). Get it with\n    python tools/zenodo/stored.py {name}")
    return path


def read(archive, start, stop):
    """Bytes ``start`` to ``stop`` of an archive on Zenodo."""
    for attempt in range(4):
        try:
            rq = urllib.request.Request(URL.format(archive), headers={"Range": f"bytes={start}-{stop - 1}"})
            with urllib.request.urlopen(rq, timeout=120) as r:
                if r.status != 206:
                    raise OSError("the server sent the whole archive instead of a part")
                data = r.read()
            if len(data) != stop - start:
                raise OSError("the download was cut off")
            return data
        except (OSError, http.client.HTTPException) as e:
            if attempt == 3:
                sys.exit(f"download failed: {e}")
            time.sleep(2 ** (attempt + 1))


def size(archive):
    rq = urllib.request.Request(URL.format(archive), headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(rq, timeout=120) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def contents(archive):
    """The list of files at the end of the archive: name -> (start, length)."""
    n = size(archive)
    tail = min(n, 1 << 17)
    buf = io.BytesIO(read(archive, n - tail, n))
    with zipfile.ZipFile(buf) as z:                         # positions count from the start of this piece
        return {i.filename: (i.header_offset + n - tail, i.file_size) for i in z.infolist()}


def keep_out_of_git(names):
    """List the files in .git/info/exclude, so that ``git add`` does not bring them back."""
    try:
        p = subprocess.run(["git", "-C", ROOT, "rev-parse", "--path-format=absolute", "--git-path", "info/exclude"],
                           check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    old = open(p).read() if os.path.exists(p) else ""
    new = [f"/{n}" for n in names if f"/{n}" not in old.split("\n")]
    if new:
        with open(p, "a") as fh:
            fh.write(("" if old.endswith("\n") or not old else "\n") + "\n".join(new) + "\n")


def get(names):
    sums, index = manifest(), {}
    for n in names:
        a = archive_of(n)
        if a not in index:
            index[a] = contents(a)
        start, length = index[a][n]
        head = read(a, start, start + 30)
        skip = 30 + sum(struct.unpack("<HH", head[26:30]))   # the file's name stands between the head and the data
        data = read(a, start + skip, start + skip + length)
        if hashlib.sha256(data).hexdigest() != sums[n]:
            sys.exit(f"{n}: wrong checksum, not saved")
        p = os.path.join(ROOT, n)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".part", "wb") as fh:
            fh.write(data)
        os.replace(p + ".part", p)
        print(f"{length / 1e6:7.1f} MB  {n}", flush=True)
        if n.endswith(".npz"):
            keep_out_of_git([n])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="part of the path of the files to get")
    ap.add_argument("--all", action="store_true", help="get every missing file")
    a = ap.parse_args()
    names = [n for n in manifest() if not a.text or any(t in n for t in a.text)]
    missing = [n for n in names if not os.path.exists(os.path.join(ROOT, n))]
    if not names:
        sys.exit("no file on Zenodo has this text in its path")
    if a.text or a.all:
        get(missing)
        print(f"{len(names)} files in place")
    else:
        for n in names:
            print("missing " if n in missing else "here    ", n)
        print(f"{len(missing)} of {len(names)} files missing. They are on https://doi.org/{DOI}")
