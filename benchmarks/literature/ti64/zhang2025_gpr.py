"""The Ti-6Al-4V training set of Zhang et al.'s absorptance model (IJHMT 250 (2025) 127279):
25 rows of laser power, scan speed, surface spot radius and laser absorptance [%] stored inside
their MATLAB Gaussian-process model GPRTi.mat (github.com/Barry-ZhangUofT/
ML-model-for-the-Laser-absorptance, commit 7f37150). Two rows (200 and 254 W at 0.7 m/s,
r0 60 um) are measured absorptance (NIST integrating sphere); the other 23 are the absorptance
their CFD model needed to reproduce the X-ray keyhole depths (their Sec. 3.2).

    python benchmarks/literature/ti64/zhang2025_gpr.py path/to/GPRTi.mat

walks the MAT-file's subsystem stream (the model is a MATLAB object, which scipy cannot load)
and prints the (25, 3) predictor matrix with its (25, 1) response, as stored in properties.json
("absorptance_zhang2025"). Needs only numpy and scipy.
"""
import struct
import sys
import zlib

import numpy as np
import scipy.io as sio

DTYPES = {1: "<i1", 2: "<u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 9: "<f8"}


def elements(buf, off=0):
    while off + 8 <= len(buf):
        typ, n = struct.unpack_from("<II", buf, off)
        if typ >> 16:                                       # small data element
            yield typ & 0xFFFF, buf[off + 4:off + 4 + (typ >> 16)]
            off += 8
            continue
        yield typ, buf[off + 8:off + 8 + n]
        off += 8 + n + ((8 - n % 8) % 8 if typ != 15 else 0)


def matrix(body, out):
    els = list(elements(body))
    if len(els) < 3:
        return
    cls = struct.unpack_from("<I", els[0][1])[0] & 0xFF
    dims = np.frombuffer(els[1][1], np.int32)
    if cls == 6 and len(els) >= 4 and els[3][0] in DTYPES:      # a double array
        a = np.frombuffer(els[3][1], DTYPES[els[3][0]]).astype(float)
        if a.size == np.prod(dims):
            out.append(a.reshape(dims[::-1]).T)
    for t, d in els[2:]:                                        # nested arrays (cells, structs)
        if t == 14:
            matrix(d, out)


def doubles(buf, out):
    for t, d in elements(buf):
        if t == 15:                                             # miCOMPRESSED
            doubles(zlib.decompress(d), out)
        elif t == 14:                                           # miMATRIX
            matrix(d, out)


def training_set(path):
    ws = sio.loadmat(path)["__function_workspace__"].tobytes()
    arrs = []
    doubles(ws[8:], arrs)
    X = next(a for a in arrs if a.shape == (25, 3) and a.max() > 100)
    Y = next(a for a in arrs if a.shape == (25, 1) and a.max() > 50)
    o = np.lexsort((X[:, 0], X[:, 1], X[:, 2]))
    return X[o], Y[o, 0]


if __name__ == "__main__":
    X, Y = training_set(sys.argv[1])
    print("P_W,v_mm_s,r0_um,absorptance_pct")
    for (p, v, r), y in zip(X, Y):
        print(f"{p:.2f},{v:.0f},{r:.0f},{y:g}")
