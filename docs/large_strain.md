# Large shape changes (`tpmsfem.fem.large_strain`)

Two solvers, two jobs:

| | `SolidModel` | `LargeStrainModel` |
|---|---|---|
| For | stiffness, yield, residual stress | necking, folding, breaking |
| Shape changes | small | any |
| Method | equilibrium at each load step (Newton) | explicit time steps, nothing to converge |
| Runs on | CPU, GPU | CPU (numba) |

They share the voxel mesh, the hardening tables and the fracture laws (`Damage` works with both), but no mechanics code, so each
can check the other. Contact between walls is an option (`contact=True`); without it they pass through each other.

```python
from tpmsfem.fem.large_strain import considere, uniaxial_test
from tpmsfem.fem.fracture import TI6AL4V_LI2024

r = uniaxial_test(solid, h, TI6AL4V_LI2024, to=-0.10)      # press a voxel part by 10 % (to > 0 pulls)
r["strain"], r["stress"], r["imbalance"], r["kinetic_share"]
```

The method is described at the top of the module. Three signs that a run is slow enough: the two ends carry the same load
(`imbalance`), the kinetic energy is a small share (`kinetic_share`), and a run at a quarter of the speed gives the same curve.

## Test 1: pulled bar without pores

![Bar of 1 x 1 x 6 mm, pulled by 30 %](img/large_strain_bar.png)

*ParaView. Stand-in curve, 0.0625 mm voxels; one eighth was computed and mirrored.*

A uniform bar stays uniform until thinning outruns hardening, so its largest load follows from the hardening curve alone
(Considere; `considere(material)`).

![Load curves against theory, and the effect of speed and grid](img/large_strain_bar_curves.png)

| Hardening curve | Theory | Solver, clamped ends |
|---|---|---|
| Li et al. 2024 | 763.5 MPa at 3.4 % | 764.2 MPa at 2.4 % |
| Built-in Ti-6Al-4V | 945.7 MPa at 5.5 % | 946.9 MPa at 5.5 % |
| Stand-in | 864.1 MPa at 15.2 % | 865.3 MPa at 12.7 % |
| Stand-in, ends free to thin | 864.1 MPa at 15.2 % | 864.9 MPa at 15.2 % |

* **Passed: the peak load is within 0.15 % of theory** for all three curves. Then the middle thins and the load falls.
* **Clamped ends bring the peak forward**, to 12.7 %; a bar twice as long peaks at 14.2 %, and with ends free to thin at 15.2 %. The
  curve is flat there: between 11.3 and 13.8 % it stays within 0.1 % of its peak.
* A quarter of the speed changes the peak by 0.1 MPa and the load at 25 % stretch by 4 %.
* **The load late in the neck depends on the voxels**: 544 MPa at 25 % with 0.10 mm, 498 MPa with 0.0625 mm. At 30 % a few elements
  are drawn out to a point; real metal has broken by then. Fracture has to be made independent of the voxel size before this
  part of a curve can be trusted.

**The stand-in curve is not a measurement.** It was made before the curve behind the target of 861 MPa at 15 % was known here; that one is
used from test 2 on, and its theory is indeed 860.9 MPa (856.3 MPa with elastic thinning). The stand-in is a Swift law starting at 750 MPa, made so that true stress / stretch peaks there. The exact rule gives
864.1 MPa for it because elastic deformation makes the bar slightly less thin.

```bash
python benchmarks/large_strain_bar.py --metal standin
```

## Tests 2 to 4: parts with pores and a printed gyroid, against another solver

The other solver is the explicit finite-element code of the repository cg-hea-tpms. Shapes, pore positions, hardening curve and break
rule (a voxel is taken out at a mean plastic strain of 0.62) were passed on as numbers; its code was not looked at. Voxels of 0.025 mm
in both, ends held, no contact.

| | Peak load, other | here | 10 % lost, other | here |
|---|---|---|---|---|
| Pulled bar, three pores | 884 MPa | 880 MPa | 19 % | 17.6 % |
| Pulled plate with a slit | 661 MPa | 655 MPa | 9 % | 8.1 % |
| Pressed cylinder, pore set 0 | 1338 MPa | 1335 MPa | 23.4 % | 23.6 % |
| Pressed cylinder, pore set 1 | | 1378 MPa | 25.1 % | 25.2 % |
| Pressed cylinder, pore set 2 | | 1329 MPa | 23.9 % | 24.0 % |
| Pressed printed gyroid, no pores | 132.1 MPa | 131.8 MPa | 15.1 % | 15.0 % |

![Load curves of the four parts in both solvers](img/large_strain_parts_curves.png)

![The pressed printed gyroid at 0, 10 and 18 % squeeze](img/large_strain_gyroid.png)

* **Passed.** Peaks agree within 1 %, the pressed parts break at the same squeeze within 0.2 points. The pulled parts break 1 to 1.5
  points earlier here because the other solver pulled too fast: repeated there at a quarter of its speed, the bar loses 10 % at 17.9 %
  and peaks at 851 MPa per area of metal (here 17.6 % and 850 MPa), the plate at 8.3 % and 654 MPa (here 8.1 % and 655 MPa).
* **A quarter of the speed** gives the same cylinder: 1334 MPa and 23.4 %.
* **The gyroid** (2 x 2 x 2 cells, 288,245 voxels, the shape from the simulated print) was run at 8000 mm/s only; with pores and contact half that
  speed gives the same curve (see Contact). The loads at its
  two ends differ by up to 3.3 % and motion holds up to 2.6 % of the energy, more than in the small parts. 0.5 % of the voxels are broken at
  18 %. Without contact the load after the collapse is too low.
* **Loads are divided by pi R^2, but voxels do not fill a circle exactly.** Those of the bar fill 3.4 % more, so 884 MPa is 854 MPa
  per area of metal, just below the theory for this curve. Those of the cylinder fill 1 % less.
* **Extra mass.** The few voxels that are badly distorted would set the time step of the whole part. They get extra mass instead, up to
  6 % of the cylinder's mass. Its effect shrinks with the square of the speed, so the slow run shows that it does no harm.

```bash
python benchmarks/large_strain_parts.py cylinder
```

## Against `SolidModel` at small strain

One cell of the gyroid design (1.2 mm, 0.08 mm voxels, curve of Li et al., ends free to slide), nominal stress in MPa:

| Strain | `SolidModel` | pressed | pulled | mean of the two |
|---|---|---|---|---|
| 0.2 % | 15.79 | 15.78 | 15.89 | 15.83 |
| 1.0 % | 60.81 | 59.79 | 61.79 | 60.79 |
| 2.0 % | 73.87 | 71.48 | 75.57 | 73.52 |

Pressing folds the walls and lowers the load, pulling straightens them and raises it. `SolidModel` cannot tell the two apart and
lies between them, as it should. The difference is 3 % at 2 % squeeze already.

## Fracture constants

* The constants of `BaoWierzbicki` are those of Table 4 of Li et al. **The jump at a triaxiality of 0.3, from 0.44 to 0.07, is in
  their equation 16 as printed**, not a typing error here. It sits just below uniaxial tension (0.33), so small
  changes of the stress state decide whether a voxel cracks early or late.
* Li et al. follow a crack after it starts with a fracture energy of 1 N/mm (Table 4). `uniaxial_test(..., law=..., energy=1.0)` does
  the same: at full damage a voxel does not vanish but loses its strength over a fixed displacement, so that a crack costs the same
  energy per area in voxels of any size (tested with 0.1 and 0.025 mm). The strain up to full damage still depends on the voxel size.
* **In a whole part the fracture energy changes little.** A block of 2 x 2 x 4 cells of the Li et al. lattice, squeeze at which 10 % and 30 % of
  the load are lost:

  | Voxel | Peak | with fracture energy | voxels break at once |
  |---|---|---|---|
  | 0.10 mm | 87 MPa | 10.1 and 13.0 % | not run |
  | 0.125 mm | 90 MPa | 11.1 and 13.6 % | not run |
  | 0.16 mm | 88 MPa | 10.9 and 13.4 % | 10.8 and 13.2 % |
  | 0.20 mm | 86 MPa | 11.2 and 13.6 % | 11.0 and 13.4 % |
  | 0.25 mm | 90 MPa | 13.0 and 16.0 % | 12.8 and 15.8 % |

  It delays the collapse by 0.1 to 0.2 points, the voxel size by up to 3 points. The walls are about 0.35 mm thick, so a 0.25 mm voxel leaves
  only one or two voxels across them: too coarse to bend or to concentrate strain. Use 0.20 mm or finer here.
* **The collapse is not yet independent of the voxel size.** The peak is: 86 to 90 MPa without a trend. From 0.20 to 0.125 mm the start of
  the collapse stays within 0.3 points, but with 0.10 mm it comes 1 point earlier. Read it with an uncertainty of about 1 point. The
  fracture energy does not remove this, because it acts only after full damage; the strain up to full damage needs a limit
  fitted for each voxel size.

## Contact

`uniaxial_test(..., contact=True)`, code in `fem/contact.py`; no friction. Written without looking at the other solver's contact.

* **Crack faces.** A crack has no width, but a voxel taken out leaves a slot. So a broken voxel stays and keeps its resistance to losing
  volume, nothing else. It pushes on pairs of opposite faces, with equal and opposite forces, and only where both are held by metal
  or an end plane, directly or through other broken voxels. It counts only the volume these faces sweep. Simpler rules failed: counting
  the free sides too created energy and the pressed cylinder burst at 27 % squeeze; pushing on single faces left the loads of the two
  ends 23 % apart. A column with one fully broken layer is as strong under pressure as the column without that layer (within 5 %), and
  carries nothing when pulled.
* **Walls and end planes.** Outer voxel faces that overlap resist further overlap.
* **Pressures stop at the hardness**, three times the largest flow stress.

The pressed cylinder loses 10 % of its load at this squeeze:

| Pore set | No contact, other solver | here | With contact, other solver | here |
|---|---|---|---|---|
| 0 | 23.4 % | 23.6 % | 24.9 % | 26.9 % |
| 1 | 25.1 % | 25.2 % | 28.9 % | 29.2 % |
| 2 | 23.9 % | 24.0 % | 25.3 % | 26.7 % |

Contact delays the collapse in both, and the order of the sets is the same. The two solvers agree less closely than without contact. A broken voxel is dropped when
it has been smeared out to 16 times the stiffness of a cube, a choice without a measurement behind it: with 6 times, set 0 gives 25.8 %.

**The printed gyroid with pores (set 0) and contact**, 25 % squeeze, averaged over 1 % of squeeze:

| | Peak | 10 % lost | at 15 % | 18 % | 20 % | 22 % | 24 % |
|---|---|---|---|---|---|---|---|
| Other solver | 130 MPa | 16.1 % | 124 | 107 | 93 | 90 | 91 MPa |
| here | 130 MPa | 16.5 % | 126 | 105 | 99 | 98 | 98 MPa |
| Other solver, no contact | 130 MPa | 14.9 % | 116 | 87 | 72 | 61 | 52 MPa |

![Load of the printed gyroid with and without contact](img/large_strain_gyroid_contact_curves.png)

![The printed gyroid with pores at 0, 18 and 25 % squeeze](img/large_strain_gyroid_contact.png)

* **Passed.** Same peak, and 10 % lost 0.4 points apart. In both solvers the load settles after the collapse, here 6 to 9 % higher.
* **Speed does not matter here.** At half the speed (4000 mm/s, to 19 % squeeze) the peak is the same 130 MPa, 10 % is lost at 16.2
  instead of 16.5 %, and the loads differ by less than 2 % up to there and less than 3 % after it. The two ends then differ by 0.3 instead of 3.3 %, and motion holds 0.6
  instead of 2.6 % of the energy. The settled load after the collapse was not repeated.
* Only one of the three pore sets; the other solver gives nearly the same curve for all three.

## Test 5: the lattice of Li et al.

`benchmarks/large_strain_li.py`: sheet gyroid, 27 % dense, cells of 4 mm, with their hardening curve, fracture locus and fracture
energy. Nothing is fitted. Contact is on.

![The tested block before, at 8 % and at 15 % squeeze](img/large_strain_li.png)

![Load against squeeze, test and model](img/large_strain_li_curves.png)

| | Peak load | 10 % lost | 30 % lost |
|---|---|---|---|
| Test, 5 x 5 x 10 cells, give of the machine taken out | 109 MPa | about 9 % | about 12 % |
| **5 x 5 x 10 cells, 0.20 mm voxels (540,000)** | **94 MPa** | **11.3 %** | **13.0 %** |
| 3 x 3 x 6 cells, 0.20 mm voxels | 91 MPa | 11.7 % | 13.6 % |
| 2 x 2 x 4 cells, 0.20 mm voxels | 86 MPa | 11.2 % | 13.6 % |
| the same, a quarter of the speed | 86 MPa | 10.8 % | 13.2 % |
| 2 x 2 x 4 cells, 0.16 mm voxels | 88 MPa | 10.9 % | 13.4 % |
| 2 x 2 x 4 cells, 0.125 mm voxels | 90 MPa | 11.1 % | 13.6 % |
| 2 x 2 x 4 cells, 0.10 mm voxels | 87 MPa | 10.1 % | 13.0 % |
| 2 x 2 x 4 cells with 30 % metal | 96 MPa | 12.9 % | not by 14 % |

* **The lattice collapses in the model, in a band at half height.** The authors, too, explain the drop by deformation that
  concentrates in the middle. The small-strain solver stayed flat.
* **The peak is 14 % too low.** Model and test agree up to 2 % squeeze; after that the test keeps rising and the model levels off.
  Voxel size (down to 0.10 mm), speed and number of cells do not explain the gap. Thicker walls could: 30 % metal
  instead of 27 % gives 12 % more load. But they also delay the collapse, which is late already, so they cannot be the whole answer. A
  harder, less ductile metal than in their Table 5 would move both the right way; not tested.
* **The collapse starts about 2 points of squeeze late** (finer voxels may take away up to 1 point, seen in the small block only) **and goes further**: the test levels off near 75 MPa, the model falls to 56 MPa.
* The full block was run at one speed only. Its two ends differ by less than 3 % after 3 % squeeze, but by up to 16 % before that, so
  its stiffness (3.8 GPa) is not meaningful. The quarter-speed run gives 8.8 GPa.
* **The measured curve holds the give of the testing machine.** It is taken out by making its straight part as steep as the
  quarter-speed run, an estimate: the raw curve has its peak at 8 % and 10 % lost at 10.6 %.

## Still to do, in this order

1. The lattice of Li et al.: why the peak is 14 % low (metal share of the printed block, hardening curve).
2. A fracture limit fitted for each voxel size, so that the collapse no longer depends on it.
