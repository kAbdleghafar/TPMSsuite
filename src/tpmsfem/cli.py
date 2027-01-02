"""Command line entry point: ``tpmsfem info | compare | voxelize``."""
from __future__ import annotations

import argparse
import sys


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["compare"]:                    # it has its own parser: pass everything on, --help included
        from .bench.compare import _main

        _main(argv[1:], prog="tpmsfem compare")
        return 0
    from . import __version__

    ap = argparse.ArgumentParser(prog="tpmsfem")
    ap.add_argument("--version", action="version", version=f"tpmsfem {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="backend / device information")
    sub.add_parser("compare", help="compare results with Abaqus/CalculiX (tpmsfem compare --help)")
    v = sub.add_parser("voxelize", help="voxel mesh of a TPMS block -> .vtu/.inp")
    v.add_argument("out")
    v.add_argument("--surface", default="gyroid")
    v.add_argument("--kind", default="sheet")
    v.add_argument("--cell", type=float, default=3.0)
    v.add_argument("--density", type=float, default=0.3)
    v.add_argument("--size", type=float, default=6.0)
    v.add_argument("--h", type=float, default=0.1)
    a = ap.parse_args(argv)

    if a.cmd == "info":
        from importlib.util import find_spec

        from .backend import device_info

        print(f"TPMSsuite (tpmsfem {__version__}): {device_info()}")
        print(f"numba: {'available' if find_spec('numba') else 'not installed (pip install numba)'}")
    elif a.cmd == "voxelize":
        from .geometry import TPMS, box
        from .mesh import voxelize

        lat = TPMS(a.surface, cell_size=a.cell, kind=a.kind, density=a.density)
        m = voxelize(box((0, 0, 0), (a.size,) * 3) & lat, (0, 0, 0), (a.size,) * 3, a.h)
        m.save(a.out)
        print(m.summary(), "->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
