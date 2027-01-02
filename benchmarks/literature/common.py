"""Shared helpers for the literature benchmarks."""
import json
import os

import numpy as np


def richardson(h, f):
    """Grid-convergence analysis from three solutions on grids h1 < h2 < h3 (any ratios).

    Solves for the observed order p (Celik et al. 2008, J. Fluids Eng. 130:078001) and
    returns the extrapolated value and GCI of the finest grid (safety factor 1.25)."""
    h1, h2, h3 = h
    f1, f2, f3 = f
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = f2 - f1, f3 - f2
    spread = float((max(f) - min(f)) / abs(f1))
    if e21 == 0 or e32 / e21 <= 0 or abs(e21) >= abs(e32):
        # oscillatory, or changes not shrinking with refinement: not in the
        # asymptotic range -> no extrapolation; report the finest value and
        # the spread of the three grids as the uncertainty
        return dict(p=float("nan"), f_ext=float(f1), gci=float("nan"), monotone=False, spread=spread)
    s = np.sign(e32 / e21)
    p = 1.0
    for _ in range(200):
        q = np.log((r21**p - s) / (r32**p - s))
        p_new = abs(np.log(abs(e32 / e21)) + q) / np.log(r21)
        if abs(p_new - p) < 1e-10:
            break
        p = p_new
    f_ext = (r21**p * f1 - f2) / (r21**p - 1)
    gci = 1.25 * abs((f1 - f2) / f1) / (r21**p - 1)
    return dict(p=float(p), f_ext=float(f_ext), gci=float(gci), monotone=True, spread=spread)


def power_fit(rho, y):
    """Gibson-Ashby fit y = C rho^n (least squares in log space)."""
    n, logC = np.polyfit(np.log(rho), np.log(y), 1)
    return float(np.exp(logC)), float(n)


class ResultStore:
    """Append-only JSON cache so long benchmark runs can be resumed. Keys written by other
    processes since this store was opened are kept (merged on every put). The file is replaced
    in one step, so an interrupted write keeps the previous one; two processes that put at the
    same instant can still lose one of the two keys."""

    def __init__(self, path):
        self.path = path
        self.data = json.load(open(path)) if os.path.exists(path) else {}

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        if os.path.exists(self.path):                 # merge: another process may have added keys
            try:
                self.data = {**json.load(open(self.path)), **self.data}
            except ValueError:
                pass
        self.data[key] = value
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = f"{self.path}.{os.getpid()}.part"
        with open(tmp, "w") as fh:
            json.dump(self.data, fh, indent=1)
        os.replace(tmp, self.path)


def download(url, path, timeout=120):
    """Fetch ``url`` to ``path``. The file appears under its name only once it is complete, so an
    interrupted download is not taken for a cached one."""
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "tpmsfem-benchmark/0.1"})
    tmp = f"{path}.{os.getpid()}.part"
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as fh:
            data = r.read()
            want = r.headers.get("Content-Length")
            if want is not None and len(data) != int(want):
                raise OSError(f"{url}: got {len(data)} of {want} bytes")
            fh.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
