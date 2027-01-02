# Test walls: one laser track per layer

Settles how wide one track is at this printer's settings, which decides the shape and stiffness of the predicted
gyroid ([docs/powder_bed_print.md](../docs/powder_bed_print.md)). Predictions were written down before the print.

![Print and cutting guide](print_and_cut_guide.png)

One page to print out: [print_and_cut_guide.pdf](print_and_cut_guide.pdf). Put only photographs and numbers from real walls into this
folder's measurements, never simulated ones.

## Print

* Ti-6Al-4V powder, 50 um layers, 210 W, the beam used so far (76 um, 1/e^2 diameter). Write down the real values if
  they differ: the predictions have to be repeated for them.
* Four walls on the plate, each **10 mm long and 2 mm high (40 layers), at least 3 mm apart**, at 0.8, 1.0, 1.2 and 1.5 m/s.
* **One straight track per layer on the same line.** Program it as a single line, not as a thin solid: from a solid the
  slicer may add contour and hatch tracks. No contour, no re-melting, no beam compensation.
* If there is room: three copies of each wall, and one single track per speed on the bare plate with one powder layer.
* Do not sand-blast, etch or heat-treat before measuring. Brush off loose powder only.

## Measure

* Cut across the walls (y-z plane), mount, polish, etch, and photograph with a scale bar. At least three sections per wall.
  Micro-CT with voxels of 5 um or less also works.
* Leave out the lowest and the uppermost 0.3 mm.
* Two mean thicknesses per section, each as **area divided by height**, not the widest spot:
  * `solid_um`: everything attached, powder grains included.
  * `metal_um`: the melted wall without attached grains.
* Single tracks: width at the plate surface and depth below it.
* Fill in `measurements.csv`, one line per section, and add the photographs if you can.

## Predictions (calibrated printer, 10 um cells)

**With the measured absorption (added 31 December 2026, before any wall was printed; use these):**

| Speed | Absorbed | Wall, solid / metal | Track, width / depth |
|---|---|---|---|
| 0.8 m/s | 0.60 | 134 / 127 um | 119 / 72 um |
| 1.0 m/s | 0.55 | 117 / 111 um | 110 / 58 um |
| 1.2 m/s | 0.50 | 103 / 92 um | 94 / 40 um |
| 1.5 m/s | 0.45 | 80 / 63 um | 69 / 20 um |

The absorbed share comes from published calorimetry
([docs/powder_bed_print.md](../docs/powder_bed_print.md), `--absorptivity auto`). The first predictions, for two fixed shares:

| Speed | J/mm | Wall, solid / metal, absorbing 0.68 | Wall, solid / metal, absorbing 0.50 | Track, width / depth, 0.68 | Track, width / depth, 0.50 |
|---|---|---|---|---|---|
| 0.8 m/s | 0.26 | 139 / 137 um | 125 / 118 um | 128 / 80 um | 113 / 60 um |
| 1.0 m/s | 0.21 | 129 / 120 um | 114 / 104 um | 113 / 70 um | 105 / 50 um |
| 1.2 m/s | 0.18 | 119 / 114 um | 103 / 91 um | 112 / 60 um | 94 / 40 um |
| 1.5 m/s | 0.14 | 108 / 96 um | 88 / 74 um | 96 / 49 um | 78 / 29 um |

* 0.8 and 1.0 m/s lie within the energy per length of the tracks the model was calibrated on (0.20 J/mm and up); 1.2 and
  1.5 m/s do not.
* On the calibration's test tracks the width was off by 10 % (one standard deviation), so judge by all four walls, not one.
* The flow solver gives 151 / 144 um at 1.5 m/s; it makes tracks 31 % too wide on average.
* Walls thicker than the 0.68 column mean that the melt spreads more than the calibration has it.
