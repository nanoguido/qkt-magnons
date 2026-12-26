"""
Cornelissen, Peters, Bauer, Duine and van Wees (2016): nonlocal magnon spin transport in YIG|Pt, diffusion of the
magnon chemical potential.  Writes results/data.npz and results/meta.json.

  1. 1D model (their Fig. 3, t_Pt = 10 nm): current transfer efficiency eta(d), d = 50 nm .. 100 um, two readings of
     the Pt spin conductance (f = 1/2 of their Eq. 1, the default; f = 1 of their closed Eqs. 15-17);
  2. lateral 2D model (their Fig. 7, geometries A and B of Table III): first-harmonic R_nl / length (ohm/m) and the
     Joule-heating (2 omega) signal V / I^2 per length, on the production grid and on a grid refined twice;
  3. fit of the lateral curve B (d >= 2 um) with the Nat. Phys. 2015 function -> decay length;
  4. thermal sign-change distance vs YIG thickness and heater interface conductance (Shan et al. 2016 trend);
  5. engine bridge: sigma_m(T), L(T), kappa_m(T) of the stand-in layer model (model.toml), tau = 0.1 ps,
     next to the 3D parabolic closed forms (CPBDW Table I, with sigma_m read with zeta(3/2), see README).
Seconds to a minute on a laptop; a cluster job is not needed but run.py is the reproducible record.
"""
import os
import sys
import time

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qinetic import config as C, QKTGrid  # noqa: E402
from qinetic.experiments import nonlocal_pt as NL  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MEV = 1.602176634e-22
YIG = NL.MagnonChannel(sigma_m=REF.SIGMA_M, lambda_m=REF.LAMBDA_M, T=REF.T0)


def pt(geom=None, **kw):
    base = dict(sigma_e=REF.SIGMA_PT, theta=REF.THETA, lambda_s=REF.LAMBDA_S, g_s=REF.G_S, length=1.0)
    if geom is not None:
        base.update(width=REF.GEOMETRY[geom]["width"], thickness=REF.GEOMETRY[geom]["thickness"])
    base.update(kw)
    return NL.PtContact(**base)


def curve_1d():
    d = np.geomspace(50e-9, 100e-6, 80)
    out = {"d1": d}
    for f in (0.5, 1.0):
        p = pt(width=1.0, thickness=REF.T_PT_FIG3, spin_factor=f)
        out[f"eta1d_f{f}"] = np.array([NL.nonlocal_1d(p, p, YIG, x)["eta"] for x in d])
    return out


def lateral(geom, refine=1, L=0.0, mode="electrical", d=None):
    g = REF.GEOMETRY[geom]
    p = pt(geom)
    ch = NL.with_(YIG, L=L)
    d = np.linspace(*g["d"], 12) if d is None else d
    R = [NL.lateral_nonlocal(p, p, ch, x, g["t_yig"], mode=mode, nz=16 * refine,
                             hmin=min(g["width"], g["t_yig"]) / (6 * refine), current=REF.CURRENT).R_per_length
         for x in d]
    return d, np.array(R)


def engine_bridge():
    m = C.model_from_config(C.load(os.path.join(HERE, "model.toml")))
    g = QKTGrid(m, N=240, shift=0.5)
    TK = np.array([20, 50, 100, 150, 200, 250, 300.0])
    rows = []
    for T in TK:
        b = NL.bulk_from_engine(g, T, 1e-13, energy_unit=MEV, length_unit=REF.A_YIG, layer_spacing=REF.A_YIG)
        P = NL.parabolic_coefficients(REF.J_S, T, 1e-13)
        rows.append([b.sigma_m, b.L, b.kappa_m, P["sigma_m"], P["L"], P["kappa_m"]])
    return TK, np.array(rows)


def main():
    t0 = time.time()
    out = curve_1d()
    print(f"1D curves ({time.time() - t0:.1f} s)", flush=True)
    L300 = NL.parabolic_coefficients(REF.J_S, REF.T0, 1e-13)["L"]
    for geom in ("A", "B"):
        d, R = lateral(geom)
        out[f"d_{geom}"], out[f"Rnl_{geom}"] = d, R
        out[f"Rnl_{geom}_refined"] = lateral(geom, refine=2, d=d[:4])[1]
        out[f"R2w_{geom}"] = lateral(geom, L=L300, mode="thermal", d=d)[1]
        print(f"lateral {geom} ({time.time() - t0:.1f} s)", flush=True)
    f = lambda x, Cc, lam: (Cc / lam) * np.exp(x / lam) / (np.exp(2 * x / lam) - 1)
    popt, _ = curve_fit(f, out["d_B"], out["Rnl_B"], p0=(out["Rnl_B"][0] * 5e-6, 1e-5))
    out["lambda_fit_B"] = popt[1]
    # Onsager across different strips (A injects into B and back)
    A, B = pt("A"), pt("B")
    out["onsager"] = np.array([NL.lateral_nonlocal(A, B, YIG, 4e-6, 200e-9).R,
                               NL.lateral_nonlocal(B, A, YIG, 4e-6, 200e-9).R])
    # thermal sign change vs YIG thickness and heater interface conductance
    ds = np.geomspace(0.3e-6, 30e-6, 25)
    tFs, gis = np.array([100e-9, 200e-9, 500e-9, 1e-6, 2e-6]), np.array([1e10, 1e11, 1e12, REF.G_S])
    d0 = np.full((len(gis), len(tFs)), np.nan)
    for i, gi in enumerate(gis):
        for j, tF in enumerate(tFs):
            R = np.array([NL.lateral_nonlocal(pt("B", g_s=gi), pt("B"), NL.with_(YIG, L=L300), x, tF,
                                              mode="thermal").R for x in ds])
            k = np.where(np.diff(np.sign(R)) != 0)[0]
            if len(k):
                k = k[0]
                d0[i, j] = ds[k] - R[k] * (ds[k + 1] - ds[k]) / (R[k + 1] - R[k])
    out.update(sign_d=ds, sign_tF=tFs, sign_gi=gis, sign_d0=d0)
    print(f"sign-change map ({time.time() - t0:.1f} s)", flush=True)
    out["TK"], out["bridge"] = engine_bridge()
    common.save(__file__, out, dict(parameters={k: getattr(REF, k) for k in
                                                ("SIGMA_M", "LAMBDA_M", "G_S", "SIGMA_PT", "LAMBDA_S", "THETA", "T0")},
                                    geometry=REF.GEOMETRY, L_300K=L300, tau=1e-13,
                                    grid="lateral: nz = 16, hmin = min(w, t_YIG)/6, ratio 1.15; refined x2"))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
