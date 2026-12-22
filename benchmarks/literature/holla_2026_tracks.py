"""Holla, Kopp, Redford & Kollmannsberger 2026 (Integr. Mater. Manuf. Innov.,
doi:10.1007/s40192-026-00486-x), optimization case 1 before optimization: a fixed Gaussian
beam scanning IN625 back and forth with 0.5 ms between tracks, so that heat builds up.

CODE-TO-CODE comparison, not a validation: their numbers are simulated (transient heat
conduction, hp-finite elements, Crank-Nicolson), and so are ours (finite volumes, explicit).

Their inputs, used as published (Tables 1 and 2, Eqs. 2-5); nothing is fitted:
* 285 W, 960 mm/s, absorptivity 0.54, D4sigma 85 um (1/e^2 radius 42.5 um; the peak intensity
  2P/(pi w^2) = 10.0 MW/cm^2 is the top of their Fig. 3 colour bar), 110 um hatch, 1 mm tracks;
* the absorbed power enters as a surface flux; every other face, and the rest of the top, is
  adiabatic: no radiation, convection or evaporation. Peak temperatures are therefore unphysical;
* rho 8440 kg/m^3, c = 410 + 0.276 min(T, Ts), k = 9.8 + 0.0153 min(T, Ts), L 2.8e5 J/kg,
  Ts 1290 C, Tl 1350 C, T0 20 C; block 1500 x 720 x 300 um, 250 um beyond the scan.

Quantities (T >= Ts): the pool's extent across the tracks seen from above, over all molten
material (as the arrows in their Figs. 3c and 9 are drawn), and its largest depth.

Rule, fixed before the first run: within +-10 % for each of the six three-track numbers of
Fig. 3 on the finest grid. The ten-track numbers (Figs. 11, 12) are reported, not judged,
because they run on a coarser grid.

    python benchmarks/literature/holla_2026_tracks.py run 3 10      # tracks, cell size [um]
    python benchmarks/literature/holla_2026_tracks.py run 3 10 --losses   # + radiation, evaporation
    python benchmarks/literature/holla_2026_tracks.py report
    python benchmarks/literature/holla_2026_tracks.py figure        # docs/img/holla2026_tracks.png
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tpmsfem as tf  # noqa: E402
from tpmsfem.fem.materials import ThermalProperties  # noqa: E402
from tpmsfem.process import Evaporation, Laser, MeltPoolModel, ScanVector  # noqa: E402

OUT = os.path.join(HERE, "results", "holla2026")
TS, TL = 1290.0, 1350.0
P, V, A, W_BEAM, HATCH, TRACK, T_OFF, EDGE = 285.0, 960.0, 0.54, 0.0425, 0.110, 1.0, 0.5e-3, 0.25
T_TRACK = TRACK / V
FIG3 = {"t_ms": (0.5, 2.1, 3.6), "width": (153.0, 213.0, 248.0), "depth": (69.0, 81.0, 86.0)}
FIG9_START2 = 230.0                              # width at the start of track 2
TEXT_TRACK3 = 261.0                              # largest width in track 3
FIG11 = {"width": (153.0, 421.0), "depth": (69.0, 94.0)}      # first and tenth track


def material():
    T = np.array([-100.0, TS, 40000.0])
    c, k = 410.0 + 0.276 * np.minimum(T, TS), 9.8 + 15.3e-3 * np.minimum(T, TS)
    return tf.Material("IN625 (Holla 2026)", 208_000.0, 0.278,
                       thermal=ThermalProperties.from_si(T, k, c, 8440.0, 2.8e5, TS, TL))


def path(n, y0):
    """n tracks along x, alternating, with the laser off for T_OFF while it steps over."""
    v = []
    for i in range(n):
        a, b = (EDGE, EDGE + TRACK) if i % 2 == 0 else (EDGE + TRACK, EDGE)
        y = y0 + i * HATCH
        if i:
            v.append(ScanVector(a, y - HATCH, a, y, HATCH / T_OFF, 0.0))
        v.append(ScanVector(a, y, b, y, V))
    return v


def ends(m, x, level):
    """First and last coordinate where the profile m(x) crosses level (linear), or None."""
    i = np.flatnonzero(m >= level)
    if not len(i):
        return None
    a, b = i[0], i[-1]
    lo = x[a] if a == 0 else x[a] - (x[a] - x[a - 1]) * (m[a] - level) / (m[a] - m[a - 1])
    hi = x[b] if b == len(x) - 1 else x[b] + (x[b + 1] - x[b]) * (m[b] - level) / (m[b] - m[b + 1])
    return lo, hi


def pool(T, y, z):
    """[extent across the tracks, largest width at one x, largest depth] in um, and the peak T."""
    s = 1.5 * T[:, :, -1] - 0.5 * T[:, :, -2]                # surface, extrapolated
    e = ends(s.max(axis=0), y, TS)
    if e is None:
        return [0.0, 0.0, 0.0, float(s.max())]
    w = max(b - a for a, b in (ends(r, y, TS) for r in s if r.max() >= TS))
    d = ends(np.r_[T.max(axis=(0, 1)), s.max()], np.r_[z, 0.0], TS)
    return [1e3 * (e[1] - e[0]), 1e3 * w, -1e3 * d[0], float(s.max())]


def name(n, h_um, losses, cfl=0.9):
    return os.path.join(OUT, f"gauss_{n}tracks_h{h_um:g}um{'_losses' if losses else ''}"
                             f"{'' if cfl == 0.9 else f'_cfl{cfl:g}'}.json")


def run(n, h_um, losses=False, cfl=0.9):
    h = h_um * 1e-3
    width = 0.72 if n == 3 else 1.5
    y0 = -width / 2 + EDGE
    md = MeltPoolModel(material(), h, length=1.5, width=width, depth=0.3, T0=20.0, symmetric_y=False,
                       emissivity=0.4 if losses else 0.0, h_conv=0.0, T_max=30000.0, cfl=cfl,
                       evaporation=Evaporation() if losses else None)
    vecs = path(n, y0)
    t_end = n * T_TRACK + (n - 1) * T_OFF
    times = np.unique(np.r_[np.arange(2e-5, t_end, 2e-5), np.array(FIG3["t_ms"]) * 1e-3, t_end - 1e-9])
    print(f"{n} tracks, h = {h_um:g} um, grid {md.shape}, dt = {md.dt * 1e6:.2f} us, ~{t_end / md.dt:.0f} steps", flush=True)
    r = md.run(Laser(P, A, W_BEAM), vecs, snapshot_times=times, verbose=True,
               snapshot_reduce=lambda T: pool(T, md.y, md.z))
    # melted cross-section at mid-track (their "melt track shape", Fig. 3d)
    i = int(np.argmin(np.abs(md.x - (EDGE + TRACK / 2))))
    Tp = r.T_peak[i]
    sec = []
    for j in range(n):
        near = np.abs(md.y - (y0 + j * HATCH)) <= HATCH / 2
        c = Tp[near].max(axis=0)
        sec.append(-1e3 * ends(np.r_[c, 1.5 * c[-1] - 0.5 * c[-2]], np.r_[md.z, 0.0], TS)[0])
    out = dict(tracks=n, h_um=h_um, losses=losses, cfl=cfl, dt_us=r.dt * 1e6, steps=r.steps, seconds=r.seconds,
               energy_balance=r.energy_balance, absorbed_mJ=r.absorbed_energy,
               absorbed_expected_mJ=n * A * P * 1e3 * T_TRACK, section_depth_um=sec,
               t_ms=[1e3 * t for t, _ in r.snapshots], extent_um=[s[0] for _, s in r.snapshots],
               width_um=[s[1] for _, s in r.snapshots], depth_um=[s[2] for _, s in r.snapshots],
               T_max_C=[s[3] for _, s in r.snapshots])
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(name(n, h_um, losses, cfl), "w"), indent=0)
    print(f"done in {r.seconds:.0f} s; energy balance {r.energy_balance:.1e}", flush=True)
    return out


def numbers(d):
    """The paper's quantities from a stored run."""
    t, e, dep = (np.array(d[k]) for k in ("t_ms", "extent_um", "depth_um"))
    per = 1e3 * (T_TRACK + T_OFF)
    on = [(t >= i * per) & (t <= i * per + 1e3 * T_TRACK) for i in range(d["tracks"])]
    at = [int(np.argmin(np.abs(t - x))) for x in FIG3["t_ms"]]
    return dict(width=[e[i] for i in at], depth=[dep[i] for i in at], section=d["section_depth_um"],
                max_width=[e[m].max() for m in on], max_depth=[dep[m].max() for m in on])


def report():
    fs = sorted(f for f in os.listdir(OUT) if f.endswith(".json"))
    ds = sorted((json.load(open(os.path.join(OUT, f))) for f in fs), key=lambda d: (d["tracks"], d["losses"], -d["h_um"], -d["dt_us"]))
    for d in ds:
        n = numbers(d)
        print(f"\n== {d['tracks']} tracks, h = {d['h_um']:g} um{', with losses' if d['losses'] else ''} "
              f"(dt {d['dt_us']:.2f} us, {d['steps']} steps, {d['seconds']:.0f} s, energy balance {d['energy_balance']:.0e}, "
              f"absorbed {d['absorbed_mJ'] / d['absorbed_expected_mJ'] - 1:+.1%}, T_max {max(d['T_max_C']):.0f} C)")
        if d["tracks"] == 3:
            for q, u in (("width", n["width"]), ("depth", n["depth"])):
                for tm, ref, v in zip(FIG3["t_ms"], FIG3[q], u):
                    print(f"  {q} at {tm} ms: {v:6.1f}  paper {ref:5.0f}  {100 * (v / ref - 1):+5.1f} %")
            print("  melted section, depth per track:", " ".join(f"{x:.1f}" for x in n["section"]))
            print(f"  largest width in track 2: {n['max_width'][1]:.0f} (paper, at its start {FIG9_START2:.0f}); "
                  f"track 3: {n['max_width'][2]:.0f} (paper {TEXT_TRACK3:.0f})")
        else:
            for q in ("width", "depth"):
                m = n["max_" + q]
                f, l = FIG11[q]
                print(f"  {q}: first {m[0]:.0f} (paper {f:.0f}), last {m[-1]:.0f} (paper {l:.0f}, {100 * (m[-1] / l - 1):+.0f} %); "
                      f"growth {100 * (m[-1] / m[0] - 1):+.0f} % (paper {100 * (l / f - 1):+.0f} %)")
                print("    per track:", " ".join(f"{x:.0f}" for x in m))


def figure():
    """Pool width and depth against time on the finest stored grids, with the paper's quoted numbers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ds = [json.load(open(os.path.join(OUT, f))) for f in os.listdir(OUT) if f.endswith(".json")]
    INK, BLUE, GREY = "#16181c", "#2a78d6", "#dddcd7"
    fig, axs = plt.subplots(2, 2, figsize=(9.5, 5.6), sharex="col", gridspec_kw=dict(width_ratios=[1, 1.7]))
    per = 1e3 * (T_TRACK + T_OFF)
    for c, n in enumerate((3, 10)):
        d = min((d for d in ds if d["tracks"] == n and not d["losses"]), key=lambda d: d["h_um"])
        t = np.array(d["t_ms"])
        if n == 3:
            refs = {"width": (FIG3["t_ms"], FIG3["width"]), "depth": (FIG3["t_ms"], FIG3["depth"])}
        else:                                    # drawn at our own peak time: the paper gives values, not times
            m = numbers(d)
            tw = [t[int(np.argmin(np.abs(np.array(d[k]) - m[q][i]) + 1e3 * ~((t >= i * per) & (t <= i * per + 1e3 * T_TRACK))))]
                  for k, q in (("extent_um", "max_width"), ("depth_um", "max_depth")) for i in (0, -1 % n)]
            refs = {"width": (tw[:2], FIG11["width"]), "depth": (tw[2:], FIG11["depth"])}
        for r, (q, k) in enumerate((("width", "extent_um"), ("depth", "depth_um"))):
            ax = axs[r, c]
            for i in range(n - 1):
                ax.axvspan(i * per + 1e3 * T_TRACK, (i + 1) * per, color=GREY, lw=0)
            ax.plot(t, d[k], color=BLUE, lw=1.4, label=f"TPMSsuite, {d['h_um']:g} µm cells")
            ax.plot(*refs[q], "o", mfc="white", mec=INK, mew=1.5, ms=7, label="Holla et al. 2026")
            ax.set_ylim(0, None)
            ax.margins(x=0.01)
            ax.spines[["top", "right"]].set_visible(False)
            if c == 0:
                ax.set_ylabel(f"melt-pool {q} [µm]")
            if r == 1:
                ax.set_xlabel("time [ms]")
            else:
                ax.set_title(f"{n} tracks", loc="left", fontsize=11)
        axs[1, c].legend(loc="lower right", fontsize=8, framealpha=0.95)
    fig.text(0.01, 0.005, "Fixed Gaussian beam, IN625, 285 W, 960 mm/s, 110 µm hatch. Grey: laser off (0.5 ms). "
             "Both sets of numbers are simulated.", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = os.path.join(HERE, "..", "..", "docs", "img", "holla2026_tracks.png")
    fig.savefig(out, dpi=160)
    print("wrote", os.path.normpath(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "report", "figure"])
    ap.add_argument("tracks", nargs="?", type=int, default=3)
    ap.add_argument("h_um", nargs="?", type=float, default=10.0)
    ap.add_argument("--losses", action="store_true")
    ap.add_argument("--cfl", type=float, default=0.9, help="time step as a fraction of the diffusion limit")
    a = ap.parse_args()
    if a.what == "run":
        run(a.tracks, a.h_um, a.losses, a.cfl)
    if a.what == "figure":
        figure()
    else:
        report()
