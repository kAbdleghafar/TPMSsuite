# Printing a gyroid from a powder bed: shape, residual stress, compression

`tools/lbm/print_gyroid_powderbed.py` prints a Ti-6Al-4V gyroid sheet layer by layer from discrete
powder on the GPU, then computes its residual stress and compresses it. This page says what the model
contains, what was checked, and what it cannot tell you.

```bash
python tools/lbm/print_gyroid_powderbed.py --out gyroid_10um            # 2x2x2 cells of 1 mm, dx = 10 um
python tools/lbm/print_gyroid_powderbed.py --contour --out gyroid_c     # with an outline scan
# tracks set in by the melt they make (the 70 um hold in this heat-only model; see "Checking the melt width")
python tools/lbm/print_gyroid_powderbed.py --melt-width 70e-6 --z-comp 30e-6 --out gyroid_comp
python tools/lbm/print_gyroid_powderbed.py --rs-only --pore-scf --out gyroid_10um
```

## Model

* **Heat conduction, no melt flow.** Marangoni flow, recoil and the keyhole are not in this tool, so it
  gives no keyhole pores and no balling. `print_gyroid_lattice.py` uses the free-surface flow solver.
* **Densification.** Loose powder is about half gas. A powder cell that melts becomes metal, and molten
  metal sinks into the gas under it, one cell per `dx / --v-settle`, while the gas rises to the surface.
  Metal and heat move with the cell. A melted 50 um layer therefore ends well below the blade, and the
  next recoat fills the hollow, as in a real bed. Gas that the melt freezes over stays as a pore.
* **Recoating.** Powder goes into every cell with open gas above it, up to the blade. Grains are cut where
  they meet the surface.
* **Extra layers** (`--extra-layers`, 3) are printed above the part and cut off.
* **Between layers** the slab is set to a uniform temperature. Heat does not build up over the part.

## Residual stress

`solve_residual_stress(..., layer_mm=...)` adds the part in super-layers. Each is born free of stress and
shrinks by `alpha (T_relax - T0)` on what is already there (`residual.am.AMProcess`). Voxels that hang free
when their layer is built join with the layer that connects them to the plate. Without `layer_mm` everything
that melted shrinks in one step. That is meant for a melt track on a cold plate; in a part that melted
everywhere it leaves stress only near the clamp.

`uniaxial_compression_test(..., T_peak_grid=...)` builds the part this way, cuts it off the plate, and
compresses it from that state.

The contraction strain is an estimate, not calibrated against a measurement. Use the stresses to compare
shapes, not as absolute values.

**Pores.** `pore_scf` is the peak stress next to a pore over the stress in the same place with the pore
filled, so it needs a second solution (`--pore-scf`). `pore_peak_over_median` is peak over fusion-zone median.
It is above 1 even without a pore and is not a stress concentration.

## Checks

The kernels were compiled for the CPU and run there (`tests/test_powderbed_kernels.py`). The explicit heat step
and the settling also ran on a Tesla T4 (result below). The RKL2 step (`--rkl2-stages`) and the changed solute
kernel of the free-surface solver have not been run on a GPU since these changes.

| Check | Result |
|---|---|
| Energy stored / absorbed, no losses | 0.999 (solid plate), 1.003 (powder) |
| Metal cells before and after settling | equal |
| Hatched block, 9 layers: metal 3 layers down | 97 % (75 % without settling) |
| Same, settling speed 0.7 / 2 / 6 m/s | 96.0 / 96.5 / 96.5 % |
| Gyroid wall of 97 um, hatches only | 60 % metal, 30 % unmelted powder, 10 % gas in the design volume |
| Same with `--contour` | 94 % metal, 4 % powder, 1 % gas; solid outside the design 24 % of its volume |

The last two rows are one 0.5 mm cell at 60 % density, which has the wall thickness of a 1 mm cell at 30 %,
compared with the design at the height where the print lies (next section). With 70 um hatches and no outline
scan, much of so thin a wall is never melted. This follows from the scan strategy, not from the powder model.

## Comparing the print with the design

A melted layer sinks to its packing fraction, so in the steady state the metal lies
`layer (1 / packing - 1)` below the slice it was scanned from: 48 um for 50 um layers at 51 % packing. The
whole part is lower by that much; its shape is not wrong by it. The tool therefore moves the design down to
the best overlap before comparing (`compare_with_design`) and also reports the comparison without the move
(`as_scanned`).

## Result: 2x2x2 cells of 1 mm at 30 %, outline scan (`gyroid_contour/`, Tesla T4)

![Design, distance of the printed surface from it, and residual stress](img/gyroid_contour_print.png)

*ParaView, surfaces smoothed from the 10 um voxels. Middle: the design is moved down by 60 um; the blue bands are
the cut faces of the block, which lie inside the wall. Right: von Mises stress while still on the plate.*

| | Design | Printed | Printed, with printing stress |
|---|---|---|---|
| Solid fraction (10 um voxels) | 0.296 | 0.349 | |
| Solid fraction in the compression mesh (20 um) | 0.304 | 0.366 | 0.366 |
| Stiffness | 10.8 GPa | 13.4 GPa | 13.2 GPa |
| 0.2 % yield | 106 MPa | 119 MPa | 105 MPa |
| Stress at 3 % strain | 128 MPa | 152 MPa | 150 MPa |

* The part lies 60 um low. Aligned: overlap 76 %, 89 % of the design is metal (8 % powder, 2 % gas), and solid
  outside the design is 24 % of its volume. The files were written before the alignment was added and hold the
  unaligned numbers (57 %, 76 %, 38 %).
* The print carries more because it is heavier: 20 % more solid in the mesh gives 24 % more stiffness and 13 %
  more yield strength. A tenth of its solid is powder that only reached the sintering temperature
  (`--T-sinter`) and counts here as dense metal, so the printed values are upper estimates.
* The printing stress lowers the yield strength by 12 % and hardly changes stiffness or the stress at 3 %.
* Enclosed pores are 1.0 % of the part, at most 40 um across and mostly single voxels. The 30 um stress mesh
  keeps 28 of 12,601, so this run says nothing about their stress concentration.

## Setting the tracks in by the melt they make

The run above came out 18 % too heavy. Two options correct the scan path:

* `--melt-width`: the outline runs half of the width one track melts inside the edge of the slice; one track follows
  the centre line where two do not fit. It replaces `--contour` and both offsets.
* `--z-comp`: the lowest part of each overhang is not scanned, since the melt of the layers above reaches it.

Flat 97 um walls, solid over design volume (CPU):

| Tilt from vertical | `--contour` | `--melt-width 70e-6` | and `--z-comp 30e-6` |
|---|---|---|---|
| 0 | 1.22 | 1.01 | 1.01 (no underside) |
| 30 | 1.28 | 1.10 | 1.01 |
| 45 | 1.29 | 1.12 | 1.03 |
| 60 | 1.15 | 1.13 | 0.86 |

One 1 mm gyroid cell at 30 % (CPU; the `--contour` row is the 2x2x2 T4 run), at the best alignment:

| Path | Solid / design | Overlap | Design that is metal | Solid outside |
|---|---|---|---|---|
| `--contour` | 1.18 | 0.76 | 0.89 | 0.24 |
| melt width 70, no z-comp | 1.18 | 0.76 | 0.89 | 0.24 |
| melt width 70, z-comp 20 | 1.10 | 0.79 | 0.88 | 0.17 |
| **melt width 70, z-comp 30** | **1.04** | **0.80** | **0.84** | **0.13** |
| melt width 60, z-comp 30 | 1.11 | 0.79 | 0.88 | 0.18 |
| melt width 80, z-comp 30 | 0.85 | 0.72 | 0.70 | 0.07 |

* With 70 and 30 um the cell has the stiffness of the design (9.0 against 9.1 GPa for one cell, 20 um mesh; 11.1 GPa
  without `--z-comp`). It is one piece, and 3.0 % of the middle surface of the wall is missing.
* The melt width was read from an upright wall built with one track per layer (71 um). Both values belong to these
  laser settings, layer height and powder: 210 W, 1.5 m/s, 50 um. Measure them again for others.
* Two values cannot suit every tilt. The flat wall at 60 degrees came out thin; the gyroid below did not.

### The corrected 2x2x2 print (`gyroid_comp/`, Tesla T4)

![Outline scan and corrected scan: distance from the design; stress of the corrected print](img/gyroid_comp_print.png)

| | Design | `--contour` | melt width 70, z-comp 30 |
|---|---|---|---|
| Solid / design (10 um voxels) | 1 | 1.18 | 1.025 |
| Overlap with the design | 1 | 0.76 | 0.79 |
| Design that is metal | 1 | 0.89 | 0.82 |
| Solid outside, share of the design | 0 | 0.24 | 0.13 |
| Stiffness | 10.8 GPa | 13.4 GPa | 11.0 GPa |
| 0.2 % yield, no printing stress | 106 MPa | 119 MPa | 110 MPa |
| 0.2 % yield, with printing stress | | 105 MPa | 92 MPa |
| Stress at 3 % strain, with printing stress | 128 MPa | 150 MPa | 129 MPa |

* Solid over design is 1.00-1.06 for wall tilts of 0-75 degrees and 1.13 for the flattest walls. The part is one piece;
  3.3 % of the middle surface of the wall is missing (share of the 10 um cells along it that are not solid).
* The printing stress lowers the 0.2 % yield strength by 17 % (12 % in the heavier print) and the stress at 3 % strain by
  1 %.
* The match of volume and stiffness is that of two values tuned on this model. It is not a validation. With melt
  flow a single track builds a wall about twice as thick ([below](#checking-the-melt-width-with-the-flow-solver)).
* 11 % of the solid is sintered powder that counts as dense metal, and 18 % of the design volume is not metal. The
  stiffness agrees because solid outside the design makes up for it.

## Checking the melt width with the flow solver

The 70 um track width comes from the heat-only model, and **it is probably too small**. With melt flow, one track per
layer builds a wall of about 150 um; corrected with measured tracks, about 110-130 um.
[Calibrated to the tracks](#calibrating-the-heat-only-printer), this printer gives 108 um.

`tools/lbm/wall_lbm.py` builds the wall with the free-surface flow solver, with the laser, layer and powder of this
printer:

```bash
python tools/lbm/wall_lbm.py --out wall_lbm                              # one track per layer, 6 layers, dx = 5 um
python tools/lbm/wall_lbm.py --lines 2 --spacing 27e-6 --out wall_lbm_2  # the two tracks of a 97 um wall
```

* Physics of the X-ray-checked keyhole runs ([keyhole.md](keyhole.md)): ray-traced absorption (0.26 on the flat melt),
  recoil, evaporation, Marangoni flow, bubbles, `dt = dx / (250 m/s)`. The absorbed share is a result, not an input.
* The part is set back to room temperature between layers.
* The same command goes on after the last finished layer if a run stops.

### The wall (`wall_lbm/`, Tesla T4, 5 um cells, 51 minutes)

![The wall cut open with the outline of a 97 um design wall; melt pool and powder in the sixth layer](img/wall_lbm.png)

| One track per layer, 210 W, 1.5 m/s | Thickness, powder grains included | Melted metal | Absorbed share |
|---|---|---|---|
| Heat only (this printer) | 71 um | 66 um | 0.38 (set) |
| Heat only, absorbing 0.50 | 77 um | 74 um | 0.50 (set) |
| Heat only, absorbing 0.60 | 81 um | 78 um | 0.60 (set) |
| **With melt flow** | **151 um** | **144 um** | **0.45-0.52 (result)** |

* The extra absorption explains 6 of the 80 um. The rest comes with the flow, which the heat-only model leaves out.
* The metal that is melted along the whole wall is 100-125 um wide, so roughness is not the reason either.
* The wall is dense: 3 closed pores, under 0.01 %. The last track leaves a trough with raised rims.
* 151 um is measured from 50 to 175 um above the plate. The `result` block in the pushed `wall.json` says 141 um: the
  first version of the tool counted the ragged rim at the top as wall. The tool now ends the wall where its mean
  thickness falls to half.
* The heat in the metal is 3-6 % more than was absorbed less what was lost: too small to explain a doubled width. In a
  small CPU run the error (5 %) equals the residual the bounded heat transport books; `energy_residual` now records it.
* One run, one powder bed, one cell size. The box is 300 um wide and the track 400 um long, about as long as the melt
  pool.

### Both models against measured tracks (`wall_lbm_tracks/`, Tesla T4, 5 um cells)

Wang et al. ([LLNL-JRNL-737675](https://www.osti.gov/servlets/purl/1491650), Table 1) cut and measured 28 single
tracks of Ti-6Al-4V: 50 um of powder on a plate, 100-400 W, 0.2-1.6 m/s, beam diameter (D4 sigma) 54 um. The numbers are in
`benchmarks/literature/data/wang2017_ti64_tracks.json`. Their width is that of the bead at the plate surface (their
Figure 1b). None is narrower than 101 um.

| Track | Bead width: measured | Flow solver | Heat only | Depth: measured | Flow solver | Heat only |
|---|---|---|---|---|---|---|
| B8: 250 W, 1.2 m/s | 144 um | 152 um | 68 um | 84 um | 93 um | 51 um |
| A8: 300 W, 1.3 m/s | 117 um | 153 um | 68 um | 128 um | 103 um | 53 um |
| A12: 200 W, 0.8 m/s | 125 um | 169 um | 68 um | 70 um | 111 um | 57 um |
| B12: 150 W, 0.6 m/s | 116 um | 176 um | 68 um | 47 um | 108 um | 54 um |
| Mean model / measured | | 1.31 | 0.55 | | 1.45 | 0.75 |

* **The flow solver makes the bead 5-52 % too wide**, 31 % on average, and too flat (height 0.67 of the measured one). It
  is worst for the slow tracks, where it also melts up to 2.3 times too deep. It absorbs 0.62-0.72 of the laser there.
* **The heat-only model makes it about half as wide as measured**, and the same for all of these tracks: only powder
  under the beam melts, since loose powder hardly conducts and nothing draws it in. (10 um cells on the CPU.)
* Over all 28 tracks the heat-only depth is 38 % too small.
* The bead width here is that of the melted metal in the first cells above the plate (from `wall.npz`).
  `surface_width_um` in `wall.json` is the width melted into the plate, which is narrower: 128, 130, 144 and 148 um.

**Estimate of the real one-track wall at 210 W, 1.5 m/s: about 110-130 um.** Three rough ways to it:

| From | Wall or bead |
|---|---|
| Flow-solver wall (151 um) divided by its mean error, 1.31 | 115 um (99-144 with the smallest and largest error) |
| Heat-only wall (71 um) divided by its mean error, 0.55 | 129 um |
| Power law fitted to the 28 measured widths | 111 um (95 % range 82-151; the fit explains only 19 % of the scatter) |

This printer's energy per length (0.14 J/mm) is below that of every measured track (0.20 and up) and its beam is
wider (76 um), and a wall is not a track on a plate. Only a printed wall can settle the number.

The runs:

```bash
for t in "B8 250 1.2" "A8 300 1.3" "A12 200 0.8" "B12 150 0.6"; do set -- $t
  python tools/lbm/wall_lbm.py --layers 1 --r0 27e-6 --d-min 10e-6 --d-max 45e-6 --P $2 --v $3 --out wall_lbm_tracks/$1
done
```

### What follows for the gyroid

* `gyroid_comp` matches the design in the heat-only model only. A real print at 210 W and 1.5 m/s should be expected to
  come out thicker, heavier and stiffer.
* If the track is wider than the 97 um design wall, no offset can correct it: one track per wall is the least the scan
  path can do.
* The ways out are a thicker design wall (at 30 % relative density the wall grows with the cell: 116 um at
  [1.2 mm](#scan-path-for-12-mm-cells), 126 um at 1.3 mm), or laser settings with a narrower track. The narrowest of the 28 measured tracks is 101 um.
* The heat-only printer has to be calibrated to measured tracks before its shape can be used to choose offsets. The
  next section does that.

## Calibrating the heat-only printer

Three values bring the printer close to the measured tracks. They are options; the defaults are unchanged.

| Option | Default | Calibrated | Stands for |
|---|---|---|---|
| `--melt-spread` | 0 | 55e-6 | heat and melt carried sideways by the flow: a radius added in quadrature to `--r0` |
| `--absorptivity` | 0.38 | 0.68 (other lasers: `auto`, below) | reflections in the vapour cavity (the flow solver absorbs 0.62-0.72 on these tracks) |
| `--depth` | 28e-6 | 60e-6 | the depth over which the laser is absorbed |

The 28 tracks were sorted by energy per length. Every second one chose the values; the other 14 test them:

```bash
python tools/lbm/calibrate_powderbed.py --cpu                         # the 28 tracks, one or two minutes with g++
python tools/lbm/calibrate_powderbed.py --cpu --track 210 1.5 38e-6   # this printer: 96 um wide, 49 um deep
```

| The 14 test tracks, model / measured | Before | Calibrated |
|---|---|---|
| Bead width, mean and spread | 0.48 +- 0.04 | 0.95 +- 0.10 |
| Width within 20 % | 0 of 14 | 12 of 14 (worst: 22 % off) |
| Width, rms error | 71 um | 15 um |
| Depth, mean and spread | 0.56 +- 0.21 | 0.86 +- 0.30 |
| Depth, rms error | 84 um | 56 um |

* **What it can do.** The mean width is right, and wider tracks come out wider. The measured widths differ little from
  each other, though: guessing the mean of the fitted half for every track is off by 18 um.
* **What it cannot.** Depth: deep keyholes come out about half as deep as measured and shallow ones up to twice as
  deep. The error is as large as that of guessing the mean depth.
* **This printer's settings are outside the measured range** (0.14 J/mm against 0.20 and up, 76 um beam against 54 um).
  A one-track wall is 108 um thick with the calibrated values. If the laser absorbs only 0.50 there, as in the
  flow-solver wall, it is 88 um.
* It is a fit of the melt's size. The model still has no flow, keyhole pores or levelling.

### How much the laser delivers at other settings (`--absorptivity auto`)

Ye et al. ([LLNL-JRNL-763217](https://www.osti.gov/servlets/purl/1569671)) measured by calorimetry how much of the laser
power stays in Ti-6Al-4V, at 0.5-1.5 m/s with beams of 57-107 um, and fitted (their eq. 6)

`A = 0.70 (1 - exp(-0.66 x))`, `x = 0.26 P / (pi Hm v r0^2)`, `Hm` = 5233 J/cm^3, `r0` the 1/e^2 radius.

`--absorptivity auto` uses it. Nothing in it was fitted to this work.

| Laser | Measured law | Flow solver |
|---|---|---|
| Four measured tracks, 54 um beam (B8, A8, A12, B12) | 0.67, 0.67, 0.68, 0.68 | 0.64, 0.62, 0.69, 0.72 |
| This printer: 210 W, 1.5 m/s, 76 um beam | **0.45** | 0.45 first layer, 0.49-0.52 after |
| This printer at 1.2, 1.0, 0.8 m/s | 0.50, 0.55, 0.60 | not run |

* **0.68 is right for the calibration tracks and too high for this printer.** On the 28 tracks the law gives 0.66-0.70, so
  the calibration stands (test tracks: width 0.95 +- 0.10, rms error 15 um). At 1.5 m/s and 76 um the beam is too wide and too
  fast for a deep vapour cavity, and less light is caught.
* How sure: at 1.5 m/s and 200-300 W (57 um beam) the paper's points, read off its Figure 1, lie 0.06-0.08 below the
  curve. The curve was measured on bare plate; with 50-100 um of powder the paper finds the same values at high power.
* The melt spread (55 um) is still known only for tracks with a deep cavity. At 1.5 m/s the flow solver makes a much
  thicker wall (151 um) from the same absorbed power, so the wall thickness there stays open; the absorbed share does not.

### Scan path for 1.2 mm cells

The design wall has to be at least as thick as the track. At 30 % relative density that is 116 um for 1.2 mm cells. One
cell printed with the calibrated values (CPU, 10 um), at the best alignment:

| `--melt-width`, `--z-comp` | Solid / design | Overlap | Design that is metal | Solid outside | Middle surface missing |
|---|---|---|---|---|---|
| 108, 0 um | 1.16 | 0.75 | 0.88 | 0.24 | 1.3 % |
| 95, 20 um | 1.21 | 0.75 | 0.91 | 0.26 | 1.1 % |
| 108, 20 um | 1.06 | 0.77 | 0.83 | 0.17 | 1.8 % |
| **108, 40 um** | **0.99** | **0.77** | **0.80** | **0.12** | **2.9 %** |

* With 108 and 40 um the solid over the design is 0.90-0.92 for walls within 30 degrees of vertical, 1.00 at 30-45 degrees,
  1.13 at 45-75 and 0.96 for the flattest.
* Every cell is one piece. The middle of the wall has small gaps, about as many as in `gyroid_comp` (3.3 %).
  `--z-comp 20e-6` leaves fewer and a part that is 6 % too heavy.
* The path belongs to a 108 um track. The second command below shows how the same path prints if the laser absorbs less.

The 2x2x2 prints on a GPU:

```bash
python tools/lbm/print_gyroid_powderbed.py --cell-size 1.2 --melt-spread 55e-6 --absorptivity 0.68 --depth 60e-6 --melt-width 108e-6 --z-comp 40e-6 --out gyroid_cal
python tools/lbm/print_gyroid_powderbed.py --cell-size 1.2 --melt-spread 55e-6 --absorptivity 0.50 --depth 60e-6 --melt-width 108e-6 --z-comp 40e-6 --print-only --out gyroid_cal_a50
```

### The calibrated 2x2x2 prints (`gyroid_cal/`, `gyroid_cal_a50/`, Tesla T4)

![Design, print absorbing 0.68 and print absorbing 0.50: distance of the surface from the design](img/gyroid_cal_print.png)

*ParaView, surfaces smoothed from the 10 um voxels. The cut faces are blue because they lie inside the design.*

| Printed / design | `gyroid_comp`, not calibrated, 1 mm | `gyroid_cal`, absorbing 0.68 | `gyroid_cal_a50`, absorbing 0.50 |
|---|---|---|---|
| Solid volume | 1.02 | 0.99 | 0.79 |
| Overlap with the design | 0.79 | 0.78 | 0.70 |
| Middle surface missing | 3.3 % | 2.6 % | 5.5 % |
| Stiffness | 1.01 | 0.88 | 0.60 (one cell, CPU) |
| 0.2 % yield, no printing stress | 1.04 | 0.90 | |
| 0.2 % yield, with printing stress | 0.87 | 0.73 | |
| Stress at 3 % strain, with printing stress | 1.01 | 0.88 | |

* `gyroid_cal` against its design: stiffness 9.6 of 11.0 GPa, yield 96 of 106 MPa and 78 MPa with the printing stress.
* **Right volume, softer part.** The walls within 30 degrees of vertical are 6-8 % thin, and those at 45-75 degrees
  10-13 % thick. 12 % of the solid is sintered powder, counted as dense metal.
* **The absorbed share decides the result.** Between 0.68 and 0.50 the volume goes from 0.99 to 0.79 and the
  stiffness from 0.88 to 0.60 of the design. The measured law gives 0.45 at 210 W, 1.5 m/s and a 76 um beam, so
  `gyroid_cal_a50` is the nearer of the two and `gyroid_cal` is too good.
* To settle it: build a wall with one track per layer at these settings and measure its thickness (108 um with 0.68,
  88 um with 0.50; print plan and predictions: [test_walls](../test_walls/README.md)). Or print with settings inside the measured range (0.20 J/mm and up, 54 um beam).

### Which laser speed suits this design (`--absorptivity auto`)

One 1.2 mm cell at 210 W and a 76 um beam, with the absorbed share from the measured law and the path set in for the track
that each speed makes (CPU, 10 um; spread 55 um, depth 60 um):

| Speed | Absorbed | `--melt-width`, `--z-comp` | Solid / design | Overlap | Design that is metal | Solid outside | Middle surface missing | Stiffness / design |
|---|---|---|---|---|---|---|---|---|
| 1.5 m/s | 0.45 | 108, 40 um | 0.70 | 0.64 | 0.54 | 0.04 | 7.8 % | 0.49 |
| **1.0 m/s** | **0.55** | **117, 40 um** | **1.08** | **0.79** | **0.86** | **0.17** | **2.0 %** | **1.03** |
| 0.8 m/s | 0.60 | 134, 40 um | 1.25 | 0.75 | 0.95 | 0.28 | 1.1 % | 1.31 |
| 0.8 m/s | 0.60 | 134, 20 um | 1.30 | 0.73 | 0.96 | 0.33 | 0.6 % | 1.42 |

![Design and prints at 1.5, 1.0 and 0.8 m/s, coloured by distance from the design](img/gyroid_speed.png)

*ParaView, surfaces smoothed from the 10 um voxels, each print at its best alignment; the 0.8 m/s cell is the one with 40 um.*

* **1.0 m/s is the best of the three.** Its track (117 um) is as wide as the design wall (116 um). The part is 8 % too heavy,
  and the flattest walls (over 60 degrees from vertical) still miss 8-10 % of their middle surface.
* At 1.5 m/s the walls are thin and full of gaps; at 0.8 m/s they are closed but too thick. Speeds between 1.0 and 1.5 m/s
  were not run.
* Every cell is one piece. Stiffness is of the single cell (design 9.1 GPa), with sintered powder counted as dense metal.
* These are heat-only results. The flow solver makes wider tracks than this printer, so if it is right at these settings,
  1.0 m/s gives walls that are too thick and a faster scan is better. Only a printed wall can tell.

The 2x2x2 print at 1.0 m/s on a GPU:

```bash
python tools/lbm/print_gyroid_powderbed.py --cell-size 1.2 --v 1.0 --absorptivity auto --melt-spread 55e-6 --depth 60e-6 --melt-width 117e-6 --z-comp 40e-6 --out gyroid_v10
```

### The 2x2x2 print at 1.0 m/s (`gyroid_v10/`, Tesla T4)

![Design, print at 1.0 m/s, residual elastic strain and compression curves](img/gyroid_v10.png)

*ParaView, surfaces smoothed from the 10 um voxels, print at its best alignment (40 um low), cut faces grey in the
distance picture. The strain is taken from the saved stresses, on the plate.*

| Printed / design | One cell, CPU | 2x2x2, T4 |
|---|---|---|
| Solid volume | 1.08 | 1.08 |
| Overlap with the design | 0.79 | 0.79 |
| Middle surface missing | 2.0 % | 2.5 % |
| Stiffness | 1.03 | 1.02 (11.25 of 10.98 GPa) |
| 0.2 % yield, no printing stress | | 0.99 (104.9 of 106.3 MPa) |
| 0.2 % yield, with printing stress | | 0.83 (88.2 MPa) |
| Stress at 3 % strain, with printing stress | | 1.00 (128.9 MPa) |

* **The single cell predicted the full print.** The part is as stiff as the design and carries the same stress at 3 % strain.
* **The printing stress costs 16 % of the yield** (104.9 to 88.2 MPa). On the plate the median von Mises stress is 361 MPa
  (95th percentile 830 MPa) and the elastic strain is about 0.2 % (rms: xx 0.18, yy 0.18, zz 0.22 %). It is highest at the
  plate: median 579 MPa in the lowest fifth, 285 MPa in the highest.
* **It matches partly because extra metal makes up for gaps.** The part is 8 % too heavy; the walls 45-60 degrees from
  vertical miss 5 % of their middle surface and flatter ones 10-12 %. 10 % of the solid is sintered powder, counted as dense metal.
* The shrinkage behind the stress (0.74 %, from 800 C) is assumed, and no print has been measured. The yield is read from
  curves with five load steps. The limits of the heat-only track width above apply here too.

### When does it crack? (`--fracture li2024`)

![Design and print of gyroid_v10, coloured by how much of the ductility is used up](img/first_crack.png)

*ParaView, smoothed surfaces, 1.2 mm cells, 40 um voxels, 12 % shortening. Blue: where the first voxel cracks.*

The compression test can now crack the metal (`tpmsfem.fem.fracture`). Each voxel adds up its plastic strain, divided by
the strain at which this metal fails under the local stress state: 0.07 when pulled, 0.36 when sheared, never when squeezed
hard. At a sum of 1 the voxel is taken out, with anything it held, and the load is found again at the same shortening.

Hardening and fracture constants are those of [Li et al. 2024](https://opus.lib.uts.edu.au/bitstream/10453/186084/2/1-s2.0-S2214860424002380-main.pdf)
for printed Ti-6Al-4V heated to 800 C for 40 min. Nothing is fitted here.

![Load curve against the tested lattice, and cracked metal in design and print](img/first_crack_curves.png)

| Shortening at which | first voxel cracks, 40 / 50 um | 0.05 % of the metal has cracked, 40 / 50 um |
|---|---|---|
| Design | 4.6 / 8.1 % | 8.5 / 9.5 % |
| Print | 3.6 / 3.8 % | 7.25 / 7.75 % |

* **The print cracks before the design**, by either measure and on both grids: 1.25 and 1.75 points earlier for the 0.05 %
  measure. In three of the four runs the first cracks include the same spot (blue), in the fourth the matching spot one cell below.
* **Do not quote the first voxel of the design.** One voxel decides it, and it moves from 4.6 to 8.1 % with the grid. Use
  `CompressionTestResult.strain_at_cracked_share()`, the 0.05 % measure, to compare parts.
* The load hardly reacts: after its peak (108 MPa at 7.25 %) the print has lost 3 % by 12 % shortening; the design, 1 %.

**Against the test.** Li et al. compressed 5 x 5 x 10 cells of 4 mm at 27 % density. Our blocks have 2 or 3 cells per side.

| | Peak load per area | First voxel cracks | 0.05 % cracked |
|---|---|---|---|
| Test (read off their Fig. 6) | 109 MPa at 8 % | not reported | not reported |
| 2 cells, 0.20 mm voxels | 90 MPa | 8.0 % | 11.75 % |
| 2 cells, 0.16 mm voxels | 92 MPa | 8.9 % | 11.75 % |
| 2 cells, 0.16 mm, half the ductility | 91 MPa at 6.75 % | 5.5 % | 6.75 % |
| 3 cells, 0.16 mm voxels | 96 MPa | 9.2 % | not by 12 % |

* The peak is 12 % low with 3 cells, and it still rises with the number of cells.
* **The load drop is not predicted.** The test loses 31 % of its load between 8 and 14 %; the model stays flat to 12 %. The
  authors explain the drop by deformation that concentrates in the middle of the lattice. That needs large shape changes and
  walls that touch, and this solver has neither.
* So this is an estimate of where and roughly when cracking starts, not of how the part collapses.
* **The alloy decides the number**: half the ductility brings 0.05 % cracked from 11.75 to 6.75 %. Printed
  Ti-6Al-4V varies that much: 2.8 to 10.4 % in tension are the values quoted by [Furton et al. 2023](https://par.nsf.gov/servlets/purl/10411116). Tension and compression tests of
  your own alloy are needed for a real prediction.
* The constants were fitted with 0.15 mm elements; the runs of our print use 0.04-0.05 mm. Smaller elements see larger
  strains, which tends to make cracks come too early. Printing stress is not in these runs. A 0.125 mm run of the tested lattice was
  stopped because its solver stalled, so there is no third grid.

The fields of the prints on this page are on Zenodo ([10.5281/zenodo.25908563](https://doi.org/10.5281/zenodo.25908563)); the first command gets those of `gyroid_v10`.

```bash
python tools/zenodo/stored.py gyroid_v10
```

```bash
cp -r gyroid_v10 gyroid_v10_crack
```

```bash
python tools/lbm/print_gyroid_powderbed.py --mech-only --fracture li2024 --out gyroid_v10_crack
```

```bash
python benchmarks/literature/li_gyroid_fracture.py print --h 0.05 --to 0.105
```

The third command needs a GPU and adds the case with printing stress; its fracture option has not been run yet. It writes over
the compression results in `--out`, hence the copy. The last command runs on a CPU (18 min) and is how the numbers above were made (`benchmarks/literature/results/li_gyroid_fracture/runs.json`).

## Against printed steel gyroids (`carraturo_gyroid/`)

Carraturo et al. (preprint, SSRN 7540141, 2026) printed one 2 mm gyroid cell of 316L at 150 to
250 W and show one CT slice of each part. `benchmarks/literature/carraturo_gyroid.py` prints that cell with
`--material 316L`, the melt spread and depth fitted on Ti-6Al-4V tracks and the measured absorption law.

| Laser | Metal in the slice, CT | Model | Overlap |
|---|---|---|---|
| 150 W | 2.35 mm2 | 0.98-1.03 mm2 | 39-40 % |
| 200 W | 2.46 mm2 | 1.54-1.68 mm2 | 58-62 % |
| 200 W, outline and whole wall scanned | 2.46 mm2 | 1.77-1.93 mm2 | 67-72 % |
| 250 W | 2.61 mm2 | 1.87-2.04 mm2 | 69-72 % |

* **The model does not reproduce these parts.** It puts the walls in the right place and gets denser with power, but melts too
  little steel: the walls are porous and too thin. The real walls stand about 0.1 mm beyond the drawing on each side.
* The height of the CT slice is not given; the ranges cover the four heights that fit it equally well. The scan path is not given
  either. The third row was set up after the first comparison, so it is not blind.
* A single 316L track comes out 56, 75 and 90 um wide at 150, 200 and 250 W. The melt spread is not calibrated for steel,
  and fitting it to the four bare 316L tracks above does not help: at this 46 um spot it gives even narrower tracks (43-48 um at best fit).
* The metal kept below the layer is not the cause: 0.6 mm instead of 0.2 mm changes neither the lower half of this print (checked up
  to 0.8 mm) nor one cell of the Ti-6Al-4V print above (solid fraction 0.321 and 0.323).

### Steel tracks with melt flow (`steel_tracks/`)

The heat-only printer leaves the flow out. `tools/lbm/wall_lbm.py --props ss316l` melts single 316L tracks with the free-surface
flow solver (properties and their sources: `benchmarks/literature/ss316l_material.py`), and `--bare` leaves the powder out.

```bash
bash tools/lbm/run_steel_tracks_gpu.sh     # five tracks on a GPU, into steel_tracks/; finished ones are skipped
```

![Cross-sections of the five tracks with the heat-only and the measured melt sizes](img/steel_tracks.png)

*Sections near the middle of each track, outlines smoothed. The blue curves are parabolas through the width and depth.*

| Laser settings of the gyroids, 48 um of powder | Flow solver: bead width, depth | Heat only | Absorbed: flow solver, heat only |
|---|---|---|---|
| 150 W | 108 um, 43 um | 56 um, 8 um | 0.60, 0.55 |
| 200 W | 118 um, 64 um | 75 um, 36 um | 0.64, 0.61 |
| 250 W | 120 um, 82 um | 90 um, 54 um | 0.64, 0.65 |

| Bare plate, 100 um spot | Measured width, depth | Flow solver |
|---|---|---|
| N04: 260 W, 1.47 m/s | 94 um, 61 um | 110 um, 40 um |
| N06: 440 W, 1.47 m/s | 98 um, 104 um | 160 um, 70 um |

* **With flow the tracks are 1.3-1.9 times as wide** at nearly the same absorbed power. The flow accounts for the difference, not the
  absorption law.
* **The flow solver does not match the measured bare tracks**: 17 and 63 % too wide, a third too shallow. The source does not define its
  spot size, and the surface tension slope (sulphur) is not known for its steel. The powder tracks may be too wide as well.
* The heat-only printer cannot make these tracks with the measured absorption: spreading the same heat makes them shallow. With
  `--absorptivity 1.0 --melt-spread 60e-6 --depth 45e-6` it gives 101 x 41, 115 x 56 and 120 x 65 um. That absorption is a fitted
  number that makes up for the missing flow, not a physical one.

### The steel gyroids again, with the track size of the flow solver

```bash
python benchmarks/literature/carraturo_gyroid.py --P 200 --absorptivity 1.0 --melt-spread 60e-6 --depth 45e-6 --out c200
```

![CT slices of the printed parts above the slices of these prints](img/carraturo_gyroid.png)

| Laser | Metal in the slice, CT | Before | With the flow-solver track size | Overlap before | Overlap now | Closed pores: CT, model |
|---|---|---|---|---|---|---|
| 150 W | 2.35 mm2 | 0.98-1.03 mm2 | 1.90-2.06 mm2 | 39-40 % | 68-73 % | 0.18 %, 4.3 % |
| 200 W | 2.46 mm2 | 1.54-1.68 mm2 | 2.13-2.30 mm2 | 58-62 % | 73-77 % | 0.08 %, 1.8 % |
| 250 W | 2.61 mm2 | 1.87-2.04 mm2 | 2.27-2.45 mm2 | 69-72 % | 77-83 % | 0.01 %, 0.6 % |

* The track size comes from the flow solver, not from these CT slices. The scan path is that of the first runs.
* **Overhanging and steep walls now fit to within about 45 um** of the CT outline on average. The upward-facing sides do not: the
  real metal stands about 90-125 um beyond the drawing there, the model's 20-45 um.
* **The pores are still far too many**, 20 to 50 times the measured share.
* The scan path and the height of the CT slice are assumed, as above. One slice per part is no test of the whole shape.

## Limits

* The melt settles vertically only. Capillary levelling between columns is missing, so surfaces come out
  rougher than with flow.
* The Ti-6Al-4V prints have not been compared with a printed gyroid, its porosity or its measured stress.

## Related options of the free-surface solver

* **Defocused beam** (`RayTracer(rayleigh=, defocus=)`): the rays follow the Gaussian radius
  `w0 sqrt(1 + (z/z_R)^2)` at every height, the focus included.
* **Volatile element** (`track_composition=True`): the advection step does not conserve the element by itself.
  Every `solute_fix_every` steps the depletion of the melt is scaled so that metal plus booked vapour keeps
  its total. The total is exact; where the depletion sits is as accurate as the advection.
* **Blade spreading** (`spread_powder_dem`): uses the given `gravity` and the Stokes drag of the process gas.
  Without cohesion and rolling resistance. A 45 um layer of 15-36 um powder spreads thin (solid fraction about
  0.2), a 90 um layer packs to about 0.37.
* **Checkpoints** keep the solidification record and the powder labels.
* **Unmelted powder** (`LBMResult.powder`) is left out of the stress solution.
