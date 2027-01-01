"""Print the 316L gyroid of Carraturo et al. (SSRN 7540141, 2026) with the heat-only powder-bed printer.

    python benchmarks/literature/carraturo_gyroid.py --P 200 --out c200                 # outline, then the inside
    python benchmarks/literature/carraturo_gyroid.py --P 200 --hatch-offset 0 --out c200f   # outline and the whole wall

From the paper: one 2 mm cell, 41 layers of 48 um, 1.2 m/s, 120 um hatch, 46 um spot, 150-250 W. Read off its Fig. 2:
wall 0.23 mm, origin shifted by a quarter cell. Assumed, because the paper does not say: the scan path (outline on the
edge of the slice, hatch turned by 67 degrees per layer). Any option of ``print_gyroid_powderbed.py`` can be added."""
import importlib.util
import os
import sys

import numpy as np

from tpmsfem.geometry.tpms import sheet_with_thickness

MARGIN, CELL, WALL, HEIGHT = 0.2, 2.0, 0.23, 41 * 0.048       # mm; the box is the cell plus the margin of powder

_sheet = sheet_with_thickness("gyroid", CELL, WALL, origin=(MARGIN, MARGIN - 0.25 * CELL, 0.0))


def part(x, y, z):
    """Negative inside the part."""
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    box = np.maximum.reduce([MARGIN - x, x - MARGIN - CELL, MARGIN - y, y - MARGIN - CELL, z - HEIGHT])
    return np.maximum(np.asarray(_sheet(x, y, z)), box)


SETTINGS = ["--material", "316L", "--cell-size", "2.4", "--repeat", "1", "--extra-layers", "0", "--dx", "12e-6", "--dt", "5e-6",
            "--layer", "48e-6", "--v", "1.2", "--r0", "23e-6", "--absorptivity", "auto", "--melt-spread", "55e-6",
            "--depth", "60e-6", "--hatch", "120e-6", "--hatch-offset", "60e-6", "--contour", "--contour-offset", "0",
            "--frames-per-layer", "0", "--print-only"]


def main():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "lbm", "print_gyroid_powderbed.py")
    spec = importlib.util.spec_from_file_location("print_gyroid_powderbed", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    tool.TPMS = lambda *args, **kwargs: part
    sys.argv[1:1] = SETTINGS
    tool.main()


if __name__ == "__main__":
    main()
