"""
Triangular-lattice Heisenberg AFM, 120-degree order: harmonic LSWT structure factor of qkt-magnons
(experiments/neutron.py, non-collinear local frames) against Mourigal et al. (2013), Eqs. (4), (5), (11), (14)
in the harmonic limit (reference.py).

  1. energies (three modes at q, q +- Q in the magnetic cell), out-of-plane weight and the in-plane (laboratory)
     weight at 4000 random q;
  2. zero-point reduction Delta S, extended-zone grids N = 30 ... 240 (M = 3), extrapolated in 1/N, against the
     quadrature of reference.delta_S() and the published 0.261;
  3. sum rule S (1 + 2 <n>) at T = 0, 0.3; first-moment identity; detailed balance (T = 0.4);
  4. intensity maps along Gamma-K-M-Gamma: out-of-plane S^zz, in-plane S^xx + S^yy and the unpolarized neutron
     intensity for Q in the plane (Gaussian FWHM 0.05 J), as the harmonic panels of the paper's Fig. 3.
Cost: about one minute on one core.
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
NS = np.array([30, 60, 120, 240])


def main():
    t0 = time.time()
    cfg = C.load(os.path.join(HERE, "model.toml")); m = C.model_from_config(cfg); S = cfg["model"]["S"]
    out = {}
    q = np.random.default_rng(13).uniform(-8, 8, (4000, 2))                                 # 1
    md = NE.lswt_modes(m, q)
    E = np.sort(np.stack([REF.eps(q, S), REF.eps(q + REF.Q, S), REF.eps(q - REF.Q, S)], 1), 1)
    out["err_eps"] = np.abs(np.sort(md.energies[:, :3], 1) - E).max()
    out["err_out"] = np.abs(md.weights[..., 2, 2].real.sum(1) / REF.out_of_plane(q, S) - 1).max()
    ip_ref = 0.5 * (REF.in_plane_local(q + REF.Q, S) + REF.in_plane_local(q - REF.Q, S))
    out["err_in"] = np.abs((md.weights[..., 0, 0] + md.weights[..., 1, 1]).real.sum(1) / ip_ref - 1).max()
    print(f"closed forms: eps {out['err_eps']:.1e}, out-of-plane {out['err_out']:.1e}, in-plane {out['err_in']:.1e}")

    dS = np.array([NE.mean_occupation(m, NE.extended_zone_grid(m["lattice"], N=int(N), M=3)) for N in NS])    # 2
    A = np.vstack([np.ones(len(NS) - 1), 1.0 / NS[1:]]).T
    out.update(N=NS, dS=dS, dS_extrap=np.linalg.lstsq(A, dS[1:], rcond=None)[0][0], dS_quad=REF.delta_S())
    print(f"Delta S: {dS}, extrapolated {out['dS_extrap']:.6f}, quadrature {out['dS_quad']:.6f}")

    qe = NE.extended_zone_grid(m["lattice"], N=40, M=3)                                      # 3
    out["sum_rule"] = np.array([[NE.one_magnon_total_weight(m, qe, T), S * (1 + 2 * NE.mean_occupation(m, qe, T))]
                                for T in (0.0, 0.3)])
    qs = q[:500]
    out["err_m1"] = max(np.abs(np.subtract(*NE.first_moment(m, qs, a))).max() for a in range(3))
    T = 0.4
    mp, mm = NE.lswt_modes(m, qs, T), NE.lswt_modes(m, -qs, T)
    err = 0.0
    for i in range(len(qs)):
        for k in range(3):
            Ek = mp.energies[i, k]
            sp = np.abs(mp.energies[i] - Ek) < 1e-8; sm = np.abs(mm.energies[i] + Ek) < 1e-8
            for a in range(3):
                wp = mp.weights[i][sp][:, a, a].real.sum(); wm = mm.weights[i][sm][:, a, a].real.sum()
                scale = np.abs(mp.weights[i][:, a, a]).max()                 # relative to the largest weight
                err = max(err, abs(wm - np.exp(-Ek / T) * wp) / scale)
    out["err_db"] = err

    K = np.array([4 * np.pi / 3, 0.0]); Mp = np.array([np.pi, np.pi / np.sqrt(3)])         # 4
    pts = [[1e-3, 1e-3], K + 1e-3, Mp, [1e-3, 1e-3]]
    om = np.linspace(0.0, 2.0, 201)
    qp, x, ticks = NE.k_path(pts, 120)
    Sab = NE.structure_factor(m, qp, om, fwhm=0.05)
    out.update(path_x=x, path_ticks=ticks, omega=om, path_out=Sab[..., 2, 2].real,
               path_in=(Sab[..., 0, 0] + Sab[..., 1, 1]).real,
               path_I=NE.intensity(m, np.hstack([qp, np.zeros((len(qp), 1))]), om, fwhm=0.05))
    common.save(__file__, out, dict(model=cfg, N=NS, path=np.array(pts), fwhm=0.05))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
