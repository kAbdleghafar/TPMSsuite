# Printing a gyroid from a powder bed: shape, residual stress, compression

`tools/lbm/print_gyroid_powderbed.py` prints a Ti-6Al-4V gyroid sheet layer by layer from discrete
powder on the GPU, then computes its residual stress and compresses it. This page says what the model
contains, what was checked, and what it cannot tell you.

```bash
python tools/lbm/print_gyroid_powderbed.py --out gyroid_10um            # 2x2x2 cells of 1 mm, dx = 10 um
python tools/lbm/print_gyroid_powderbed.py --contour --out gyroid_c     # with an outline scan
# tracks set in by the melt they make (recommended for thin walls)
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
  without `--z-comp`). It is one piece, and 0.2 % of the middle surface of the wall is missing.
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
  0.06 % of the middle surface of the wall is missing.
* The printing stress lowers the 0.2 % yield strength by 17 % (12 % in the heavier print) and the stress at 3 % strain by
  1 %.
* The match of volume and stiffness is that of two values tuned on this model. It is not a validation.
* 11 % of the solid is sintered powder that counts as dense metal, and 18 % of the design volume is not metal. The
  stiffness agrees because solid outside the design makes up for it.

## Checking the melt width with the flow solver

The 70 um track width comes from the heat-only model. Flow draws powder into the melt and rounds it, so the real
track can differ. `tools/lbm/wall_lbm.py` builds one thin wall with the free-surface flow solver, with the laser,
layer and powder of this printer, and measures it in the same way:

```bash
python tools/lbm/wall_lbm.py --out wall_lbm                              # one track per layer, 6 layers, dx = 5 um
python tools/lbm/wall_lbm.py --lines 2 --spacing 27e-6 --out wall_lbm_2  # the two tracks of a 97 um wall
```

* Physics of the X-ray-checked keyhole runs ([keyhole.md](keyhole.md)): ray-traced absorption (0.26 on the flat melt),
  recoil, evaporation, Marangoni flow, bubbles, `dt = dx / (250 m/s)`. The absorbed share is a result, not an input.
* The part is set back to room temperature between layers.
* The same command goes on after the last finished layer if a run stops.
* Compare `thickness_solid_um` in `wall.json` with 71 um (one track) and 103 um (two tracks).
* `remelt_depth_um` is the depth to weigh `--z-comp` against.
* Not yet run on a GPU. A trial on the CPU with 10 um cells, a 160 um track and 3 layers gave a wall of 125 um. The
  cells are too coarse and the box too narrow for that to count as a result.

## Limits

* The melt settles vertically only. Capillary levelling between columns is missing, so surfaces come out
  rougher than with flow.
* Nothing here has been compared with a printed gyroid, its porosity or its measured stress.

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
