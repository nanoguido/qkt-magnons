"""
Owerre (2016): bands, Berry curvature, Chern numbers and thermal Hall conductivity of the honeycomb ferromagnet with
NNN exchange and NNN DMI, qkt-magnons against the closed formulas of the paper (reference.py).

  1. bands (Eq. 4) and Berry curvature (Eqs. 3 + 7) on a grid, Fig. 2 parameters: the k map is the identity
     (same cell, same orientation) and D_pkg = +D, both found by matching to machine precision;
     gaps at Gamma (h) and K (2 Delta = 6 sqrt3 DS); Chern numbers;
  2. kappa_xy(T), Fig. 2 parameters, 0.02 <= T <= 10, per unit area, three ways:
       hall_api : responses.linear(g, T, "heat", "gradient")["hall"] / cell_area  (the documented interface;
                  its dM/dT is a central difference with step 0.01 T)
       hall_fd4 : the same local term plus dM/dT with step 1e-5 T (package functions only)
       hall_mm  : engines.kinetic.linear_MM (closed Matsumoto-Murakami formula; already per area)
     against Eq. (12) implemented in reference.py;
  3. high-T limit, Eq. (13): kappa at T = 50, 100, 200 extrapolated as kappa_inf + a/T + b/T^2;
  4. low-T law at h = 0 (gapless Goldstone mode), 0.004 <= T <= 0.04: kappa ~ T^4 (derived asymptote in
     reference.kappa_lowT), against the T^2 of the paper's Eq. (16), which is the kappa_E part only;
  5. fixed sign: sign(kappa) over a (J'/J, D/J) grid at T = 1.5, h = 0.1 (as Fig. 4a) and over an (h, T) grid
     (as Fig. 4b); the ranges are chosen here (the figure axes are not in the text).
Cost: about 10-20 min on one core (largest grids N = 1000, two bands).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qktmag import config as C, QKTGrid, responses as R, analysis as AN  # noqa: E402
from qktmag.engines import responses as ER  # noqa: E402
from qktmag.engines.kinetic import band_curvature, linear_MM  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TS = np.geomspace(0.02, 10.0, 30)
T_HIGH = np.array([50.0, 100.0, 200.0])
T_LOW = np.geomspace(0.004, 0.04, 8)
JP_SCAN = np.linspace(0.0, 0.5, 6)
D_SCAN = np.linspace(0.02, 0.5, 6)
H_SCAN = np.linspace(0.0, 1.0, 6)
T_SCAN = np.geomspace(0.05, 10.0, 8)


def params(**over):
    p = dict(REF.FIG2); p.update(over); return p


def model(S=0.5, J=1.0, Jp=0.1, D=0.1, h=0.1):
    """Package model for the paper's parameters: J1 = -J, J2 = -J', D_pkg = +D, Bz = h."""
    c = C.load(os.path.join(HERE, "model.toml"))
    c["model"]["S"] = S
    c["interaction"][0]["J"] = -J
    c["interaction"][1]["J"] = -Jp
    c["interaction"][2]["D"] = D
    c["field"]["Bz"] = h
    return C.model_from_config(c), c


def grid_N(T):
    """Resolve the thermal magnons near Gamma: k_T ~ sqrt(T / c), c ~ 0.6; spectral accuracy above."""
    return int(min(1000, max(120, 64 / np.sqrt(T))))


def hall_three_ways(g, T):
    A = g.cell_area
    d = R.linear(g, T, "heat", "gradient")
    hs = 1e-5 * T
    dM = (ER.magnetization(g, T + hs, "heat") - ER.magnetization(g, T - hs, "heat")) / (2 * hs)
    return d["hall"] / A, (d["hall_local"] + dM) / A, linear_MM(g, T)[0], d["hall_local"] / A


def structure_checks(out):
    p = params(); m, _ = model(**p)
    g = QKTGrid(m, N=90, shift=0.37)
    k = g.k.reshape(-1, 2); L = g.L.reshape(-1, 2); Om = band_curvature(g).reshape(-1, 2)
    em, ep = REF.bands(k[:, 0], k[:, 1], **p); om_m, om_p = REF.omega(k[:, 0], k[:, 1], **p)
    out["band_err"] = max(np.abs(L[:, 0] - em).max(), np.abs(L[:, 1] - ep).max())
    out["curv_err"] = max(np.abs(Om[:, 0] - om_m).max(), np.abs(Om[:, 1] - om_p).max())
    out["curv_max"] = np.abs(om_m).max()
    o8 = REF.omega_eq8(k[:, 0], k[:, 1], **p)[0]
    out["eq8_over_eq7"] = np.median(o8 / om_m)                        # -1: Eq. (8) has the opposite sign
    out["chern_pkg"] = AN.chern_numbers(g)
    out["chern_ref"] = np.array(REF.chern(120, **p))
    kG = np.zeros((1, 2)); kK = np.array([[4 * np.pi / (3 * np.sqrt(3)), 0.0]])
    eG = np.linalg.eigvalsh(m["H"](kG))[0]; eK = np.linalg.eigvalsh(m["H"](kK))[0]
    out["gap_gamma"] = eG[0]; out["gap_K"] = eK[1] - eK[0]
    out["gap_K_paper"] = 6 * np.sqrt(3) * p["D"] * p["S"]
    print(f"bands {out['band_err']:.1e}, curvature {out['curv_err']:.1e}, Chern {out['chern_pkg']}, "
          f"gaps {out['gap_gamma']:.6f} {out['gap_K']:.6f} ({out['gap_K_paper']:.6f})", flush=True)


def main():
    t0 = time.time(); out = {"T": TS, "T_high": T_HIGH, "T_low": T_LOW}
    structure_checks(out)

    p = params(); m, cfg = model(**p)                                 # 2. kappa(T)
    rows = []
    for T in TS:
        N = grid_N(T); g = QKTGrid(m, N=N, shift=0.5)
        api, fd4, mm, loc = hall_three_ways(g, T)
        ref = REF.kappa(T, N=N, **p)
        rows.append((api, fd4, mm, loc, ref))
        print(f"T={T:.4f} N={N}: api {api/ref:.6f}  fd4 {fd4/ref:.8f}  MM {mm/ref:.10f}  ref {ref:+.6e}"
              f"  ({time.time()-t0:.0f} s)", flush=True)
    rows = np.array(rows)
    for j, name in enumerate(("hall_api", "hall_fd4", "hall_mm", "hall_local", "ref")):
        out[name] = rows[:, j]
    out["eq16"] = np.array([REF.kappa_E_eq16(T, **p) for T in TS])

    g = QKTGrid(m, N=120, shift=0.5)                                  # 3. high-T limit
    out["high_pkg"] = np.array([hall_three_ways(g, T)[1] for T in T_HIGH])
    kinf = np.polyfit(1 / T_HIGH, out["high_pkg"], 2)[-1]           # kappa_inf + a/T + b/T^2
    out["kinf_pkg"] = kinf; out["kinf_eq13"] = REF.kappa_inf(N=300, **p)
    print(f"kappa_inf: extrapolated {kinf:.8f}, Eq. (13) {out['kinf_eq13']:.8f}", flush=True)

    p0 = params(h=0.0); m0, _ = model(**p0)                            # 4. low-T law, h = 0
    low = []
    for T in T_LOW:
        N = grid_N(T); g = QKTGrid(m0, N=N, shift=0.5)
        api, fd4, mm, loc = hall_three_ways(g, T)
        low.append((api, fd4, mm, loc, REF.kappa(T, N=N, **p0), REF.kappa_lowT(T, **p0), REF.kappa_E_eq16(T, **p0)))
        print(f"h=0 T={T:.4f} N={N}: fd4/ref {fd4/low[-1][4]:.8f}  ref/asymptote {low[-1][4]/low[-1][5]:.5f}"
              f"  ({time.time()-t0:.0f} s)", flush=True)
    low = np.array(low)
    for j, name in enumerate(("api", "fd4", "mm", "local", "ref", "asym", "eq16")):
        out[f"low_{name}"] = low[:, j]

    sg = []                                                           # 5. sign scans
    for Jp in JP_SCAN:
        for D in D_SCAN:
            q = params(Jp=Jp, D=D); mq, _ = model(**q); g = QKTGrid(mq, N=90, shift=0.5)
            sg.append((Jp, D, 1.5, 0.1, hall_three_ways(g, 1.5)[1], REF.kappa(1.5, N=90, **q),
                       REF.chern(90, **q)[0]))
    for h in H_SCAN:
        q = params(h=h); mq, _ = model(**q)
        for T in T_SCAN:
            N = grid_N(T); g = QKTGrid(mq, N=N, shift=0.5)
            sg.append((0.1, 0.1, T, h, hall_three_ways(g, T)[1], REF.kappa(T, N=N, **q), REF.chern(90, **q)[0]))
    out["sign_scan"] = np.array(sg)          # columns: J', D, T, h, kappa_pkg, kappa_ref, C_- (reference)

    common.save(__file__, out, dict(model=cfg, params=p, T=TS, T_high=T_HIGH, T_low=T_LOW,
                                     grid="N = min(1000, max(120, 64/sqrt(T))), shift 0.5",
                                     k_map="identity (same cell and orientation); D_pkg = +D",
                                     scans=dict(Jp=JP_SCAN, D=D_SCAN, h=H_SCAN, T=T_SCAN)))
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
