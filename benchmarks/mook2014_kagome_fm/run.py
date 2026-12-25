"""
Mook, Henk and Mertig (2014): kagome ferromagnet with J_N, J_NN and NN DMI.  qkt-magnons against the closed
formulas of the paper (reference.py) and the numbers given in its text.  Units: meV, K, W/K (one kagome layer).

  1. structure: bands (Eqs. 18-22 plus the dropped constant 4 (J_N + J_NN) s) and Berry curvature to machine
     precision (k_paper = 2 R(60 deg) k_pkg; Omega_pkg = -4 Omega_Eq11 in the position gauge; D_pkg = -D);
     K-point levels (Eqs. 24-26, as printed and corrected); gap closings at the boundaries Eq. (27) (K) and
     Eq. (28) (Gamma), including Fig. 5 (D = J_N, J_NN/J_N = (3 -+ sqrt3)/6); the nonlinear boundary on Gamma-K
     at D = J_N (Fig. 5b: J_NN/J_N = 0.82);
  2. Chern numbers along the cuts D/J_N = 1/4 (Fig. 7) and D/J_N = 1 (Fig. 5): phases of Fig. 6(d);
  3. kappa_xy(T), 2 K <= T <= 600 K, J_N = 4 meV, D/J_N = 1/4, J_NN/J_N = 0.1, 0.3, 0.4, 387/800, 0.5, 0.75:
     package (documented interface and linear_MM) against Eq. (12); zeros (T_s = 113 K of Fig. 11); the
     high-T limit (extrapolated) against Eq. (34) and Fig. 7 / Fig. 11.
Cost: about 20-40 min on one core (grids up to N = 600 at the lowest T).
"""
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qktmag import config as C, QKTGrid, responses as R, analysis as AN  # noqa: E402
from qktmag.engines.kinetic import band_curvature, linear_MM  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
JN = 4.0
TK = np.geomspace(2.0, 600.0, 40)                                  # K
T_HIGH_MEV = np.array([500.0, 1000.0, 2000.0])                     # meV, for the extrapolation T -> infinity
R_KAPPA = np.array([0.1, 0.3, 0.4, 387 / 800, 0.5, 0.75])          # J_NN/J_N at D/J_N = 1/4
CUTS = {0.25: np.array([0.1, 0.3, 387 / 800, 0.5, 0.65, 0.75, 0.9]),
        1.0: np.array([0.0, 0.5, 0.7, 0.75, 0.8, 0.9, 1.0])}
ROT = np.radians(60.0)
MAP = 2 * np.array([[np.cos(ROT), -np.sin(ROT)], [np.sin(ROT), np.cos(ROT)]])   # k_paper = MAP k_pkg
W_PER_MEV = REF.KB * REF.MEV / REF.HBAR                            # package kappa (meV, per area) -> W/K


def model(JN=JN, D=1.0, JNN=0.0, s=1.0, h=0.0):
    """Package model for the paper's parameters: J1 = -J_N, J2 = -J_NN, D_pkg = -D, Bz = h."""
    c = C.load(os.path.join(HERE, "model.toml"))
    c["model"]["S"] = s
    c["interaction"][0]["J"] = -JN
    c["interaction"][1]["J"] = -JNN
    c["interaction"][2]["D"] = -D
    c["field"]["Bz"] = h
    return C.model_from_config(c), c


def pkg_levels(m, k_paper):
    k_pkg = np.linalg.solve(MAP, np.asarray(k_paper, float))
    return np.linalg.eigvalsh(m["H"](k_pkg[None, :]))[0]


def grid_N(T_meV):
    return int(min(600, max(120, 64 / np.sqrt(T_meV / JN))))


def structure(out):
    be, ce, ke = [], [], []
    for p in (REF.FIG3, REF.FIG11):
        m, _ = model(**{k: p[k] for k in ("JN", "D", "JNN", "s")})
        g = QKTGrid(m, N=60, shift=0.37)
        kp = g.k.reshape(-1, 2) @ MAP.T
        E, Om = REF.bands_and_curvature(kp[:, 0], kp[:, 1], gauge="position", **p)
        E0 = np.linalg.eigvalsh(REF.hamiltonian(kp[:, 0], kp[:, 1], constant=False, **p))   # Eq. (19): H_AA = 0
        L = g.L.reshape(-1, 3)
        be.append(np.abs(L - E).max())
        ke.append(np.abs((L - E0) - REF.onsite(**p)).max())             # bands = Eq. (18) + 4 (J_N + J_NN) s
        ce.append(np.abs(band_curvature(g).reshape(-1, 3) + 4 * Om).max())
    out["band_err"], out["curv_err"], out["const_err"] = max(be), max(ce), max(ke)
    # gauge independence of the gauge-invariant quantities (reference only)
    q = REF.FIG11
    out["gauge_diff"] = max(abs(REF.kappa(113.0, N=90, **q) / REF.kappa(113.0, N=90, gauge="position", **q) - 1),
                            abs(REF.kappa_lim(N=90, **q) / REF.kappa_lim(N=90, gauge="position", **q) - 1),
                            np.abs(REF.chern(90, **q) - REF.chern(90, gauge="position", **q)).max())
    # K-point levels: numerical H(K) of Eqs. (18)-(22) vs Eqs. (24)-(26) as printed
    q = dict(s=1.0, JN=4.0, D=1.0, JNN=1.3)
    num = np.linalg.eigvalsh(REF.hamiltonian(np.array(REF.K_POINT[0]), np.array(REF.K_POINT[1]), constant=False, **q))
    out["K_levels_numeric"] = num; out["K_levels_eq26"] = REF.k_point_levels(**q)
    w = np.exp(-2j * np.pi / 3)                                    # corrected phase of the J_NN term in Eq. (24)
    x = -(q["JN"] + 1j * q["D"]) * (1 + np.conj(w)) - 2 * q["JNN"] * w
    out["K_levels_corrected"] = np.sort([2 * x.real, -x.real + np.sqrt(3) * abs(x.imag), -x.real - np.sqrt(3) * abs(x.imag)])
    # gap closings: Eq. (27) at K, Eq. (28) at Gamma (package energies)
    cl = []
    for Dr in (0.25, 1.0):
        for r in REF.boundary_K(Dr):
            cl.append(np.diff(pkg_levels(model(D=Dr * JN, JNN=r * JN)[0], REF.K_POINT)).min())
        for r in REF.boundary_gamma(Dr):
            cl.append(np.diff(pkg_levels(model(D=Dr * JN, JNN=r * JN)[0], [0.0, 0.0])).min())
    out["closing_gaps"] = np.array(cl)
    out["fig5_K_boundaries"] = np.array(REF.boundary_K(1.0))       # = (3 -+ sqrt3)/6
    # nonlinear boundary on Gamma-K at D = J_N: minimum of gap_12 over (J_NN/J_N, zeta)
    def gap12(v):
        r, z = v
        k = z * REF.K_POINT
        E = pkg_levels(model(JN=1.0, D=1.0, JNN=r)[0], k)
        return E[1] - E[0]
    res = minimize(gap12, x0=[0.816, 0.858], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-12))
    out["nonlinear_boundary"] = np.array([res.x[0], res.x[1], res.fun])
    print(f"bands {out['band_err']:.1e}, curvature {out['curv_err']:.1e}, constant {out['const_err']:.1e}, "
          f"gauge {out['gauge_diff']:.1e}, closings {np.max(np.abs(cl)):.1e}, nonlinear boundary {res.x}", flush=True)


def main():
    t0 = time.time()
    out = {"T": TK, "R_kappa": R_KAPPA}
    structure(out)

    for Dr, rs in CUTS.items():                                     # 2. Chern numbers
        cp, cr = [], []
        for r in rs:
            p = dict(s=1.0, JN=JN, D=Dr * JN, JNN=r * JN)
            cp.append(AN.chern_numbers(QKTGrid(model(D=p["D"], JNN=p["JNN"])[0], N=240, shift=0.37)))
            cr.append(REF.chern(240, **p))
        out[f"chern_pkg_D{Dr}"] = np.array(cp); out[f"chern_ref_D{Dr}"] = np.array(cr); out[f"cut_D{Dr}"] = rs
        print(f"D/J_N = {Dr}: package Chern {np.round(cp, 3).tolist()}", flush=True)

    for r in R_KAPPA:                                               # 3. kappa(T) and kappa_lim
        p = dict(s=1.0, JN=JN, D=JN / 4, JNN=r * JN); m, _ = model(D=p["D"], JNN=p["JNN"])
        api, mm, ref = [], [], []
        for T in TK:
            t = T * REF.K_TO_MEV; N = grid_N(t); g = QKTGrid(m, N=N, shift=0.5)
            api.append(R.linear(g, t, "heat", "gradient")["hall"] / g.cell_area * W_PER_MEV)
            mm.append(linear_MM(g, t)[0] * W_PER_MEV)
            ref.append(REF.kappa(T, N=N, **p))
        key = f"{r:.5f}"
        out[f"api_{key}"], out[f"mm_{key}"], out[f"ref_{key}"] = np.array(api), np.array(mm), np.array(ref)
        g = QKTGrid(m, N=150, shift=0.5)
        hi = [linear_MM(g, t)[0] * W_PER_MEV for t in T_HIGH_MEV]
        out[f"klim_pkg_{key}"] = np.polyfit(1 / T_HIGH_MEV, hi, 2)[-1]
        out[f"klim_ref_{key}"] = REF.kappa_lim(N=240, **p)
        out[f"C_eq11_{key}"] = REF.chern(240, **p)
        out[f"zeros_pkg_{key}"] = REF.zero_crossings(TK, out[f"api_{key}"])
        out[f"zeros_ref_{key}"] = REF.zero_crossings(TK, out[f"ref_{key}"])
        print(f"J_NN/J_N = {r:.5f}: zeros {np.round(out[f'zeros_pkg_{key}'], 2)} K (ref "
              f"{np.round(out[f'zeros_ref_{key}'], 2)}), kappa_lim {out[f'klim_pkg_{key}']:.4e} / "
              f"{out[f'klim_ref_{key}']:.4e} W/K  ({time.time()-t0:.0f} s)", flush=True)

    _, cfg = model()
    common.save(__file__, out, dict(model=cfg, JN_meV=JN, s=1.0, T_K=TK, R_kappa=R_KAPPA,
                                     cuts={str(k): v for k, v in CUTS.items()},
                                     grid="N = min(600, max(120, 64/sqrt(T/J_N))), shift 0.5",
                                     k_map="k_paper = 2 R(60 deg) k_pkg; D_pkg = -D; J1 = -J_N, J2 = -J_NN"))
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
