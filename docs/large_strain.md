# Large shape changes (`tpmsfem.fem.large_strain`)

Two solvers, two jobs:

| | `SolidModel` | `LargeStrainModel` |
|---|---|---|
| For | stiffness, yield, residual stress | necking, folding, breaking |
| Shape changes | small | any |
| Method | equilibrium at each load step (Newton) | explicit time steps, nothing to converge |
| Runs on | CPU, GPU | CPU (numba) |

They share the voxel mesh, the hardening tables and the fracture laws (`Damage` works with both), but no mechanics code, so each
can check the other. **Contact is not in yet: walls pass through each other.**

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

**The stand-in curve is not a measurement.** The target for this test was 861 MPa at 15 % stretch, and no curve in this repository
gives that. The stand-in is a Swift law starting at 750 MPa, made so that true stress / stretch peaks there. The exact rule gives
864.1 MPa for it because elastic deformation makes the bar slightly less thin.

```bash
python benchmarks/large_strain_bar.py --metal standin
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
* Li et al. follow a crack after it starts with a fracture energy of 1 N/mm and a length of 0.5 mm (Table 4). We take the voxel out at once,
  which makes cracking depend on the voxel size. Not fixed yet.

## Still to do, in this order

1. Pulled bar with pores, pressed cylinder with pores, printed gyroid without pores. These need the hardening curve, geometry
   and pore data behind the target values.
2. Contact.
3. Fracture limit that does not depend on the voxel size.
4. The lattice of Li et al., with contact, against their test: 109 MPa at 8 %, 31 % lost by 14 %.
