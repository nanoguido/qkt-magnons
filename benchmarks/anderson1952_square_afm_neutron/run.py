"""
Square-lattice Heisenberg AFM, LSWT neutron scattering: qkt-magnons (experiments/neutron.py, BdG with local frames)
against the closed LSWT formulas (reference.py).

  1. energies, transverse weights S^xx = S^yy and first moments at 4000 random q (extended zone), T = 0;
  2. zero-point moment reduction Delta S on extended-zone grids N = 50 ... 400, extrapolated in 1/N, against the
     quadrature of reference.delta_S() and Anderson's 0.197;
  3. one-magnon total-moment sum rule S (1 + 2 <n>) at T = 0, 0.5, 1;
  4. intensity map (polarization factor, Cu2+ form factor with a = 3.9 Angstrom, Gaussian FWHM 0.1 J) along
     (0,0)-(pi,0)-(pi,pi)-(0,0) and a constant-energy cut at E = 1.5 J (figures only).
Cost: about 30 s on one core (largest grid 800 x 800 points of 4 x 4 matrices).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qktmag import config as C  # noqa: E402
from qktmag.experiments import neutron as NE  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NS = np.array([50, 100, 200, 400])
TS = np.array([0.0, 0.5, 1.0])


def main():
    t0 = time.time()
    cfg = C.load(os.path.join(HERE, "model.toml")); m = C.model_from_config(cfg); S = cfg["model"]["S"]
    out = {}
    q = np.random.default_rng(11).uniform(-2 * np.pi, 2 * np.pi, (4000, 2))           # 1
    md = NE.lswt_modes(m, q)
    out["err_eps"] = np.abs(np.sort(md.energies[:, :2], 1) - REF.eps(q[:, 0], q[:, 1], S)[:, None]).max()
    wr = REF.weight_xx(q[:, 0], q[:, 1], S)                                        # relative (diverges at M)
    out["err_wxx"] = np.abs(md.weights[..., 0, 0].real.sum(1) / wr - 1).max()
    out["err_wyy"] = np.abs(md.weights[..., 1, 1].real.sum(1) / wr - 1).max()
    out["max_wzz"] = np.abs(md.weights[..., 2, 2]).max()
    out["err_m1"] = np.abs(np.sum(md.energies * md.weights[..., 0, 0].real, 1)
                           - REF.first_moment_xx(q[:, 0], q[:, 1], S)).max()
    print(f"closed forms: eps {out['err_eps']:.1e}, S^xx {out['err_wxx']:.1e}, first moment {out['err_m1']:.1e}")

    dS = np.array([NE.mean_occupation(m, NE.extended_zone_grid(m["lattice"], N=int(N), M=2)) for N in NS])   # 2
    out["N"], out["dS"] = NS, dS
    A = np.vstack([np.ones(len(NS) - 1), 1.0 / NS[1:]]).T
    out["dS_extrap"] = np.linalg.lstsq(A, dS[1:], rcond=None)[0][0]
    out["dS_quad"] = REF.delta_S()
    print(f"Delta S: grids {dS}, extrapolated {out['dS_extrap']:.6f}, quadrature {out['dS_quad']:.6f}")

    qe = NE.extended_zone_grid(m["lattice"], N=100, M=2)                                     # 3
    out["T"] = TS
    out["sum_rule"] = np.array([[NE.one_magnon_total_weight(m, qe, T), S * (1 + 2 * NE.mean_occupation(m, qe, T))]
                                for T in TS])

    pts = [[1e-3, 1e-3], [np.pi, 0.0], [np.pi, np.pi], [1e-3, 1e-3]]                        # 4
    om = np.linspace(0.0, 2.6, 261)
    x, ticks, _, I = NE.spectrum_along_path(m, pts, om, n=120, T=0.0, fwhm=0.1, ion="Cu2+", length_unit_angstrom=3.9)
    out.update(path_x=x, path_ticks=ticks, omega=om, path_I=I)
    g = np.linspace(-np.pi, np.pi, 121) + 1e-3
    out["cut_q"] = g
    out["cut_I"] = NE.constant_energy_cut(m, 1.5, g, g, fwhm=0.1)
    common.save(__file__, out, dict(model=cfg, N=NS, T=TS, path=pts, fwhm=0.1, cut_energy=1.5))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
