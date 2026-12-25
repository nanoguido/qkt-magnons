"""
Ishizuka and Sato (2019), PRB 100, 224411: dc magnon spin current driven by a linearly polarized ac magnetic field
parallel to the Neel moments of a dimerized two-sublattice chain (their Sec. III), computed with the light engine of
qkt-magnons (optics.photocurrent) and compared with the formulas of the paper (reference.py).

The ac Zeeman coupling  H_Z = -(h e^{iwt} + c.c.) sum_r (gA S^z_A + gB S^z_B)  is passed to the engine through the
generic light-vertex hook model.light (the vertex of the field component pol[0]); in the reduced basis
psi = (a_A, b^dag_B) it is the k-independent matrix  H1 = diag(g_i s_i) = diag(gA, -gB)  (constants dropped), with
no two-photon term (H2 = 0) and, being on-site, no field-dependent current (D_k H1 = 0).

  1. J_x(w) for w in [0.2, 4.4] at T = 1e-3 (their T = 0), damping gamma = 0.04, 0.02, 0.01 (gamma = 1/(2 tau) of
     the paper), grid N x N with N = 1600 (kx step 0.0039; the y direction carries no dispersion), and N = 1200 at
     gamma = 0.01 for convergence; injection and vertex parts recorded separately;
  2. selection rules on N = 400: delta -> -delta, gA = gB, delta = 0, Ds = 0.05 (h- != 0), and gA <-> gB;
  3. the reference curves of reference.py on the same frequencies: Eq. (10) on a fine grid (Nk = 400000) and on the
     kx points of the package grid (Nk = N_MAIN, same midpoints), the closed forms, Eq. (24) as printed.

Usage:  python run.py            (converged; a cluster job, about 1-2 h on 4 workers, peak memory ~3 GB per worker)
        python run.py --quick    (seconds; small grid, a few frequencies, nothing saved)
"""
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qktmag import config as C, QKTGrid  # noqa: E402
from qktmag.engines import optics  # noqa: E402

T = 1e-3                          # their T = 0: the two-magnon gap is w_c1 = 0.40, so n_B(eps) < e^{-200}
GAMMAS = (0.04, 0.02, 0.01)
N_MAIN, N_CONV, N_SYM = 1600, 1200, 400
OMEGAS = np.round(np.arange(0.20, 4.4001, 0.05), 4)
OMEGAS_SYM = np.array([0.6, 1.0, 2.0, 3.0, 3.6])
GAMMA_SYM = 0.05
WORKERS = 4


def model(delta=0.25, D=0.01, Ds=0.0, gA=1.0, gB=0.5, J=1.0):
    """Package model of their Eq. (11c) (h = 0) with the ac Zeeman vertex of Eq. (11d) in model.light."""
    c = C.load(os.path.join(HERE, "model.toml"))
    c["interaction"][0]["J"] = J * (1 + delta)
    c["interaction"][1]["J"] = J * (1 - delta)
    c["anisotropy"]["K"] = [-(D + Ds), -(D - Ds)]
    m = C.model_from_config(c)
    s = np.array(c["lattice"]["spins"], float)
    H1 = np.diag(np.array([gA, gB]) * s).astype(complex)          # -sum g_i S^z_i = sum g_i s_i n_i + const
    Z = np.zeros((2, 2), complex)
    m.light = dict(H1_hop=[{(0, 0): H1}, {(0, 0): Z}],
                   H2_hop=[[{(0, 0): Z}, {(0, 0): Z}], [{(0, 0): Z}, {(0, 0): Z}]])
    return m, c


def photo(g, w, gamma):
    """(total, inj, coh, vertex) of J_x for a unit field amplitude |h| = 1 (pol along the Zeeman component)."""
    with warnings.catch_warnings(), np.errstate(over="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        tot, p = optics.photocurrent(g, w, (1.0, 0.0), T, gamma=gamma, kind="spin")
    return np.array([tot[0], p["inj"][0], p["coh"][0], p["vertex"][0], tot[1]])


def _sweep(args):
    N, gamma, omegas = args
    m, _ = model()
    g = QKTGrid(m, N=N, shift=0.5)
    return np.array([photo(g, w, gamma) for w in omegas])


def sweep(N, gamma, omegas, workers=1):
    """J(w) on an N x N grid; the frequencies are split over workers (each builds its own grid)."""
    if workers <= 1:
        return _sweep((N, gamma, omegas))
    chunks = [c for c in np.array_split(omegas, workers) if len(c)]
    with Pool(len(chunks)) as pool:
        return np.vstack(pool.map(_sweep, [(N, gamma, c) for c in chunks]))


def symmetry_runs(N=N_SYM, omegas=OMEGAS_SYM, gamma=GAMMA_SYM):
    out = {}
    for name, kw in (("base", {}), ("minus_delta", dict(delta=-0.25)), ("gA_eq_gB", dict(gA=0.75, gB=0.75)),
                     ("delta0", dict(delta=0.0)), ("Ds", dict(Ds=0.05)), ("swap_g", dict(gA=0.5, gB=1.0))):
        m, _ = model(**kw)
        g = QKTGrid(m, N=N, shift=0.5)
        out[f"sym_{name}"] = np.array([photo(g, w, gamma) for w in omegas])
    return out


def references(omegas):
    return dict(ref_corrected=REF.dc_current(REF.sigma_corrected(omegas)),
                ref_printed24=REF.dc_current(REF.sigma_clean(omegas, printed=True)),
                ref_eq25_printed=REF.dc_current(REF.eq25_printed(omegas)),
                **{f"ref_eq10_corrected_g{gm}": REF.dc_current(REF.sigma_eq10(omegas, gm, printed=False, Nk=400000))
                   for gm in GAMMAS},
                **{f"ref_eq10_corrected_samegrid_g{gm}": REF.dc_current(REF.sigma_eq10(omegas, gm, printed=False,
                                                                                       Nk=N_MAIN)) for gm in GAMMAS})


def main(quick=False):
    t0 = time.time()
    if quick:
        om = np.array([0.6, 1.0, 2.0, 3.0, 3.6])
        r = sweep(240, 0.05, om)
        ref = REF.dc_current(REF.sigma_eq10(om, 0.05, printed=False))
        for w, row, rf in zip(om, r, ref):
            print(f"w={w}: J_pkg {row[0]:+.5e} (inj {row[1]:+.1e}, vertex {row[3]:+.1e})  4pi*Eq.(10)corr {rf:+.5e}"
                  f"  ratio {row[0] / rf:.4f}")
        print(f"quick run {time.time() - t0:.1f} s")
        return
    out = dict(omega=OMEGAS, omega_sym=OMEGAS_SYM, gammas=np.array(GAMMAS), omega_c=np.array(REF.omega_c()))
    out.update(references(OMEGAS))
    out.update(symmetry_runs())
    print(f"symmetry runs done ({time.time() - t0:.0f} s)", flush=True)
    for gm in GAMMAS:
        out[f"pkg_N{N_MAIN}_g{gm}"] = sweep(N_MAIN, gm, OMEGAS, WORKERS)
        print(f"N={N_MAIN} gamma={gm} done ({time.time() - t0:.0f} s)", flush=True)
    out[f"pkg_N{N_CONV}_g{GAMMAS[-1]}"] = sweep(N_CONV, GAMMAS[-1], OMEGAS, WORKERS)
    print(f"N={N_CONV} done ({time.time() - t0:.0f} s)", flush=True)
    _, cfg = model()
    common.save(__file__, out, dict(model=cfg, light_vertex="H1 = diag(gA, -gB) = diag(1, -0.5), H2 = 0, pol = (1, 0)",
                                     T=T, gammas=list(GAMMAS), N_main=N_MAIN, N_conv=N_CONV, N_sym=N_SYM,
                                     omegas=OMEGAS, omegas_sym=OMEGAS_SYM, gamma_sym=GAMMA_SYM,
                                     columns="total_x, inj_x, coh_x, vertex_x, total_y"))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
