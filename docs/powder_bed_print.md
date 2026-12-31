# Printing a gyroid from a powder bed: shape, residual stress, compression

`tools/lbm/print_gyroid_powderbed.py` prints a Ti-6Al-4V gyroid sheet layer by layer from discrete
powder on the GPU, then computes its residual stress and compresses it. This page says what the model
contains, what was checked, and what it cannot tell you.

```bash
python tools/lbm/print_gyroid_powderbed.py --out gyroid_10um            # 2x2x2 cells of 1 mm, dx = 10 um
python tools/lbm/print_gyroid_powderbed.py --contour --out gyroid_c     # with an outline scan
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
