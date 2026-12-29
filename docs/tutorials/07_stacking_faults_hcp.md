# Tutorial 7: Where could twins or HCP start, and how much HCP forms?

**Goal.** For a compressed FCC lattice (CoCrFeMnNi), map where the local stress can extend
stacking faults, the precursor of deformation twins and of the FCC → HCP transformation
(Level 0). Then, for a metastable alloy that does transform (Fe50Mn30Co10Cr10), estimate how
much HCP forms (Level 1b). About 2 minutes.

**You will learn**
* the leading-partial criterion and its threshold;
* orientation sampling;
* the Olson–Cohen kinetics fitted to measured HCP fractions;
* what the full studies found.

## Background

A stacking fault in FCC extends when the shear stress on the leading Shockley partial,
τ\*, overcomes the fault energy, τ\* ≥ τ_c. For CoCrFeMnNi, τ_c = 360 MPa reproduces the
measured twinning onset (720 MPa uniaxial, Laplanche et al. 2016) in the best-oriented grains.
A lower τ_c stands for a lower fault energy (cryogenic temperature, Mn/Fe-rich variants).

## Step 1: Schmid factors and the onset stress of single crystals

```python
import numpy as np
from tpmsfem.post import fcc_faults as FF

R = FF.random_rotations(2000, seed=0)                      # random grain orientations
m_c = FF.uniaxial_factor(R, (0, 0, 1), -1)                 # leading-partial factor, compression
m_t = FF.uniaxial_factor(R, (0, 0, 1), +1)                 # tension
print(f"compression: max {m_c.max():.3f}, median {np.median(m_c):.3f};  tension: max {m_t.max():.3f}, median {np.median(m_t):.3f}")
g001 = np.eye(3)[None]                                     # a crystal with [001] along the load
print(f"[001] crystal: compression {FF.uniaxial_factor(g001, (0, 0, 1), -1)[0]:.3f}, "
      f"tension {FF.uniaxial_factor(g001, (0, 0, 1), +1)[0]:.3f}")
on = FF.onset_stress_uniaxial(R, 20.0)                     # uniaxial stress to extend a 20 mJ/m^2 fault
print(f"onset stress for 20 mJ/m^2, best grain: {np.nanmin(np.where(np.isfinite(on), on, np.nan)):.0f} MPa")
```

Output (from the test run):

```text
compression: max 0.500, median 0.360;  tension: max 0.500, median 0.437
[001] crystal: compression 0.471, tension 0.236
onset stress for 20 mJ/m^2, best grain: 272 MPa
```

The leading partial is pushed ahead in some orientations and held back in others: the
asymmetry between tension and compression in twinning comes from this.

## Step 2: a compressed lattice

```python
import tpmsfem as tf
from tpmsfem.fem.materials import Material
from tpmsfem.geometry import TPMS, lattice_cube
from tpmsfem.mesh import voxelize

cantor = Material("CoCrFeMnNi_LPBF", E=203e3, nu=0.25, yield_stress=757.0, hardening=1500.0)
mesh = voxelize(lattice_cube(TPMS("gyroid", cell_size=4.0, density=0.35), 4.0, plate=0.5), (0, 0, 0), (4, 4, 4), 0.25)
md = tf.SolidModel(mesh, cantor)
z = mesh.points[:, 2]
top = np.flatnonzero(z > 4 - 1e-9)
md.fix(np.flatnonzero(z < 1e-9))
md.fix(top, (0, 1), 0.0)
rot = FF.random_rotations(300)
for strain in (0.01, 0.02, 0.03):
    md.fix(top, (2,), -strain * 4.0)
    md.solve(n_inc=2)
    sig = md.stress().mean(axis=1)                         # element stresses [MPa]
    yielded = md.plastic_strain()[1].mean(axis=1) > 0      # faults nucleate where dislocations move
    tau = FF.leading_partial_stress(sig, rot)              # (elements, orientations)
    f360 = ((tau >= 360.0).mean(axis=1) * yielded).mean()
    f240 = ((tau >= 240.0).mean(axis=1) * yielded).mean()
    print(f"{100 * strain:.0f} % strain: faults can extend in {100 * f360:.1f} % (tau_c 360 MPa), "
          f"{100 * f240:.1f} % (240 MPa) of the lattice")
```

Output (from the test run):

```text
1 % strain: faults can extend in 3.9 % (tau_c 360 MPa), 22.2 % (240 MPa) of the lattice
2 % strain: faults can extend in 6.1 % (tau_c 360 MPa), 28.8 % (240 MPa) of the lattice
3 % strain: faults can extend in 7.5 % (tau_c 360 MPa), 31.7 % (240 MPa) of the lattice
```

## Step 3: the stricter free-partials bound

If both partials glide freely (Byun's picture), only the difference of their shear stresses
works against the fault. That needs about twice the measured twinning stress:

```python
g_lead = FF.fault_energy_capacity(sig, rot, criterion="leading")    # mJ/m^2 the stress can overcome
g_byun = FF.fault_energy_capacity(sig, rot, criterion="byun")
print(f"largest fault energy overcome: leading-partial {g_lead.max():.0f} mJ/m^2, free partials {g_byun.max():.0f} mJ/m^2 "
      f"(CoCrFeMnNi: ~20-30 mJ/m^2)")
```

Output (from the test run):

```text
largest fault energy overcome: leading-partial 74 mJ/m^2, free partials 21 mJ/m^2 (CoCrFeMnNi: ~20-30 mJ/m^2)
```

## Step 4: HCP embryos (Olson–Cohen)

An HCP embryo n planes thick costs γ_SF − 2σ(1 − 1/n) per unit area: thick embryos form more
easily when the FCC/HCP interface energy σ is large.

```python
for n in (1, 2, 4, 8):
    print(f"n = {n}: effective fault energy {FF.olson_cohen_threshold(25.0, 8.0, n):5.1f} mJ/m^2")
```

Output (from the test run):

```text
n = 1: effective fault energy  25.0 mJ/m^2
n = 2: effective fault energy  17.0 mJ/m^2
n = 4: effective fault energy  13.0 mJ/m^2
n = 8: effective fault energy  11.0 mJ/m^2
```

## Step 5: how much HCP (Level 1b)

`hcp_kinetics` turns plastic strain into an HCP fraction with an Olson–Cohen law. It is fitted to
LPBF Fe50Mn30Co10Cr10: 0.94 % HCP as built, 20.6 % at 10 % strain and 28.1 % at 20 %. Below 10 %
nothing was measured, so two shapes (n = 1 and 2) give a band. `TransformingSolid` couples the
transformation to the stresses:
* HCP is denser than FCC, so the metal contracts where it transforms;
* the rate depends on the stress state (11 % slower in compression than in tension);
* the HCP hardens the metal.

```python
from tpmsfem.fem.materials import FlowTable
from tpmsfem.fem.transformation import TransformingSolid
from tpmsfem.post import hcp_kinetics as HK

flow = FlowTable(HK.FEMNCOCR_FLOW["eps_p"], HK.FEMNCOCR_FLOW["sigma"], tail_slope=1300.0)   # measured curve
femncocr = Material("Fe50Mn30Co10Cr10_LPBF", E=200e3, nu=0.28, flow=flow)
dV = HK.volume_change(**HK.FEMNCOCR_LATTICE)
print(f"volume change {100 * dV:.2f} %")
for n in (2, 1):
    mt = tf.SolidModel(mesh, femncocr)
    mt.fix(np.flatnonzero(z < 1e-9))
    mt.fix(top, (0, 1), 0.0)
    ts = TransformingSolid(mt, HK.femncocr_lpbf_two_point(n), dV=dV, stress_factor=HK.StressStateFactor(dV),
                           hardening=500.0)                # MPa per unit HCP fraction
    mt.fix(top, (2,), -0.03 * 4.0)                         # 3 % compression
    ts.solve(n_inc=12)
    f = ts.fraction().mean(axis=1)                         # HCP fraction of each element
    print(f"n = {n}: HCP mean {100 * f.mean():.2f} %, 95th percentile {100 * np.percentile(f, 95):.2f} %")
```

Output (from the test run):

```text
volume change -0.87 %
n = 2: HCP mean 2.55 %, 95th percentile 10.85 %
n = 1: HCP mean 3.50 %, 95th percentile 13.14 %
```

The solver's state is updated after each load increment, so use enough of them: steps of 0.25 %
nominal strain are fine here. `StrainInducedHCP.fit_points` fits your own two measurements,
`StrainInducedHCP.fit` a single one. Without the coupling, `law.fraction(peeq)` on the plastic
strain of any run is much faster and, for lattices like this, within about 4 %.

## View it in ParaView

```python
from tpmsfem.io import paraview as PV

cap = g_lead.max(axis=-1) if g_lead.ndim > 1 else g_lead         # per element: the best-oriented grain
print(PV.export_model(md, "faults_hcp.vtu", extra_cell=dict(fault_energy_capacity=cap, hcp_fraction=f)))
```

Output (from the test run):

```text
faults_hcp.vtu
```

Open them in ParaView (File > Open) or with the TPMSsuite viewer, which sets up the view for each module:

<!-- not run -->
```bash
pvpython tools/paraview/tpmssuite_view.py faults_hcp.vtu
```

Colour by `fault_energy_capacity` [mJ/m^2] or `hcp_fraction` (cell data) to see where faults and HCP can form. Conventions, the other modules and the combined scene: [Tutorial 24](24_paraview.md).

## Results so far (full studies)

The full studies use the graded gyroid column of the CoCrFeMnNi study (4 × 4 × 8 mm, walls
0.2 → 0.6 mm, 0.1 mm voxels) and the grain-CA textures:

| compression (nominal) | 1 % | 2 % | 3 % |
|---|---|---|---|
| faults can extend, τ_c 360 MPa, stress-free start | 6.2 % | 10.4 % | 13.1 % |
| faults can extend, τ_c 240 MPa | 27.8 % | 43.6 % | 51.7 % |
| from the as-built residual stress, τ_c 360 MPa | 9.4 % | 13.6 % | 16.2 % |
| FeMnCoCr gyroid: HCP lattice mean (n = 1 / n = 2) | 1.6 / 1.1 % | 2.6 / 1.6 % | 3.5 / 2.2 % |

* Faults can extend as soon as the walls yield, because the as-built yield (757 MPa) exceeds
  the twinning stress (720 MPa); they sit in the bending hinges of the inclined walls.
* The as-built residual stresses bring the onset forward: 6.5× the fault-prone volume at 0.4 %
  strain.
* In the metastable alloy little HCP forms on average (4–5 % at 5 % strain), but 15–16 % in the
  hinges.
* Starting that alloy from its as-built residual stress gives 2.2× the new HCP at 0.4 % strain, but
  only 1.01× at 5 %.
* With grains (Level 2, crystal plasticity in one hinge) the hinge gets 14–15 % HCP instead of 25 %, because HCP
  forms about half as fast in compression and shear as in tension. The orientation of a grain decides how
  much it gets: 2–36 %.

![HCP from the as-built state, rendered in ParaView](../img/femncocr_gyroid_hcp_asbuilt.png)

![HCP grain by grain in one hinge](../img/femncocr_hinge_crystal.png)

Details: [process_models.md](../process_models.md) §7.5–§7.10; scripts
`benchmarks/literature/cantor_gyroid_faults*.py`, `femncocr_gyroid_hcp_1b.py`,
`femncocr_gyroid_hcp_asbuilt.py`, `femncocr_crystal_calibration.py`, `femncocr_hinge_crystal.py`.

## Limits
* Each grain takes its element's stress (Sachs-type); grain-to-grain stresses need crystal
  plasticity.
* Level 0 says where faults can extend, not whether twins or HCP form: that is set by the
  FCC/HCP free-energy difference.

## Next
[Tutorial 8: implants and fatigue](08_implants_fatigue.md).
