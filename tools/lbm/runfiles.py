"""Run files that survive a preempted VM: every write goes to a temporary file first and then
replaces the old one in a single rename, so a run stopped in the middle of a save keeps the
previous complete file. A checkpoint that still cannot be read is set aside and the run starts
again instead of crashing.

    from runfiles import write_json, read_json, savez, resume
"""
import json
import os
import time

import numpy as np


def _replace(path, write):
    path = os.fspath(path)
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def write_json(obj, path, indent=1):
    _replace(path, lambda fh: fh.write(json.dumps(obj, indent=indent).encode()))


def read_json(path):
    """The JSON at ``path``, or {} if it is missing or unreadable (cut off by an old crash)."""
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def savez(path, compressed=True, **arrays):
    _replace(path, lambda fh: (np.savez_compressed if compressed else np.savez)(fh, **arrays))


def resume(md, ck):
    """Load the checkpoint ``ck`` into ``md``. If it cannot be read (written before the atomic
    saves and cut off by a preemption), rename it to *_checkpoint_broken_<time>.npz, say so and
    return False: the run then starts from the beginning."""
    try:
        md.load_state(ck)
        return True
    except Exception as e:                         # BadZipFile, EOFError, KeyError, ValueError, ...
        bad = ck.replace("_checkpoint.npz", f"_checkpoint_broken_{int(time.time())}.npz")
        os.replace(ck, bad)
        print(f"checkpoint {ck} unreadable ({type(e).__name__}: {e}); moved to {bad}, starting again",
              flush=True)
        return False
