"""
Wang, Zhu and Su (arXiv:2307.10882): magnon spin photogalvanic effect of a breathing kagome ferromagnet driven by
the electric field of light through the Aharonov-Casher phase -- the package's default light coupling, so the
engine is used exactly as `qkt run` does ([light] table), with the field polarization rotated by E x z
(experiments.photocurrent_detection).

  1. bands at Gamma, K, -K for delta = 0, 0.05, 0.1 (Fig. 3a) and the K-point gap vs delta (delta_c);
  2. LP response J_x for E along x (eta^xxx of Fig. 3b) vs delta in [0, 0.08] at hbar Omega = 0.15, T = 50 K
     (reading 'axis': J = 1 meV), dampings gamma = 0.04, 0.02, 0.01 on N = 600 and gamma = 0.01 on N = 900;
     parts inj, coh, vertex recorded;  the paper's gamma = alpha Omega = 1.5e-3 is below what a grid resolves;
  3. the same at the caption reading (J = 3.405 meV: Omega = 0.044 J, T = 1.27 J), gamma = 0.01, N = 600;
  4. full polarization response (L0, L2c, L2s, C) at delta = 0.03 and delta_c (selection rules of Table 2);
  5. magnitude in SI for Lu2V2O7 (a = 7.024 A, kagome layers a / sqrt 3 apart) at E0 = 1e3 V/m.

Usage:  python run.py            (cluster, ~1 h on 4 workers)
        python run.py --quick    (seconds; nothing saved)
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qinetic import config as C, QKTGrid  # noqa: E402
from qinetic.experiments import photocurrent_detection as PD  # noqa: E402

S3 = np.sqrt(3.0)
DELTAS = np.round(np.arange(0.0, 0.08001, 0.0025), 5)
GAMMAS = (0.04, 0.02, 0.01)
N_MAIN, N_CONV = 600, 900
WORKERS = 4


def config(delta, eta=2.0, J=1.0, D=0.3, Bz=0.0):
    """TOML dictionary of Eqs. (35)-(36) for a breathing delta (intracell bonds of length 1 + delta)."""
    c = C.load(os.path.join(HERE, "model.toml"))
    d1 = 1 + delta
    c["lattice"]["sites"] = [[0.0, 0.0], [d1, 0.0], [d1 / 2, d1 * S3 / 2]]
    f = S3 * eta * delta
    if abs(delta) < 1e-12:
        c["interaction"] = [dict(type="heisenberg", J=-J, shell=1), dict(type="dmi", D=D, shell=1)]
    else:
        up, dn = (2, 1) if delta > 0 else (1, 2)
        c["interaction"] = [dict(type="heisenberg", J=-(1 - f) * J, shell=up),
                            dict(type="heisenberg", J=-(1 + f) * J, shell=dn),
                            dict(type="dmi", D=(1 - f) * D, shell=up), dict(type="dmi", D=(1 + f) * D, shell=dn)]
    if Bz:
        c["field"] = dict(Bz=Bz)
    return c


def model(delta, **kw):
    return C.model_from_config(config(delta, **kw))


def bands(delta, eta=2.0):
    """Band energies at Gamma, K, -K (ascending)."""
    m = model(delta, eta=eta)
    lat = m["lattice"]
    K = (2 * lat.b1 + lat.b2) / 3
    ev = lambda k: np.linalg.eigvalsh(m["H"](np.asarray(k, float)[None, None, :])[0, 0])
    return dict(G=ev(np.zeros(2)), K=ev(K), Km=ev(-K))


def gap_K(delta, eta=2.0):
    b = bands(delta, eta)
    return min(b["K"][1] - b["K"][0], b["Km"][1] - b["Km"][0])


def photo(g, w, T, gamma, pol_E=(1.0, 0.0)):
    """(total_x, inj_x, coh_x, vertex_x, total_y) for E along pol_E, unit engine amplitude."""
    r = PD.bulk_photocurrent(g, w, pol_E, T, gamma, PD.Coupling("ac"))
    return np.array([r["total"][0], r["inj"][0], r["coh"][0], r["vertex"][0], r["total"][1]])


def _sweep(args):
    N, gamma, deltas, reading = args
    w, T, _ = REF.omega_T_gamma(reading)
    return np.array([photo(QKTGrid(model(dl), N=N, shift=0.5), w, T, gamma) for dl in deltas])


def sweep(N, gamma, reading="axis", deltas=None, workers=1):
    deltas = DELTAS if deltas is None else deltas
    if workers <= 1:
        return _sweep((N, gamma, deltas, reading))
    chunks = [c for c in np.array_split(deltas, workers) if len(c)]
    with Pool(len(chunks)) as pool:
        return np.vstack(pool.map(_sweep, [(N, gamma, c, reading) for c in chunks]))


def polarization(delta, N, gamma, reading="axis"):
    w, T, _ = REF.omega_T_gamma(reading)
    r = PD.polarization_response(QKTGrid(model(delta), N=N, shift=0.5), w, T, gamma, PD.Coupling("ac"))["total"]
    return np.concatenate([r["L0"], r["L2c"], r["L2s"], r["C"]])


def magnitude(J_code, E0=1e3):
    """SI spin current for Lu2V2O7 (kagome NN distance a/2, layers a/sqrt3 apart, J = 3.405 meV) at a linear field
    of peak value E0: the engine current J_code was computed with J = 1 as the energy unit (reading 'axis'); for
    the material the energy unit is 3.405 meV (same D/J)."""
    lu = REF.LU2V2O7
    smp = PD.Sample(energy_meV=lu["J1_meV"], length_A=lu["nn_A"], layer_spacing=lu["layer_spacing"])
    aE = E0 / 2
    amp = PD.Coupling("ac").code_amplitude(aE, smp.energy_meV, smp.length_A)
    js = PD.spin_current_SI(J_code, amp, smp.energy_meV, smp.length_A, smp.layer_spacing)
    return dict(amplitude=amp, j2D=js["j2D"], j3D=js["j3D"], sigma=js["j3D"] / aE ** 2,
                j3D_charge_equiv=js["j3D_charge_equiv"])


def main(quick=False):
    t0 = time.time()
    if quick:
        print("delta_c from the K gap (eta = 2):", [round(gap_K(d), 4) for d in (0.0, 0.05, 0.1)])
        r = sweep(150, 0.04, deltas=np.array([0.0, 0.025, 0.05, 0.075]))
        for dl, row in zip([0.0, 0.025, 0.05, 0.075], r):
            print(f"delta={dl}: J_x {row[0]:+.4f} (inj {row[1]:+.4f}, coh {row[2]:+.4f}, vertex {row[3]:+.4f})")
        print("SI at delta_c, E0 = 1e3 V/m:", magnitude(r[2, 0]), " paper:", REF.magnitude_claim())
        print(f"quick run {time.time() - t0:.1f} s")
        return
    out = dict(deltas=DELTAS, gammas=np.array(GAMMAS))
    out["bands"] = np.array([np.concatenate([bands(d)["G"], bands(d)["K"], bands(d)["Km"]]) for d in (0.0, 0.05, 0.1)])
    dfine = np.linspace(0.0, 0.1, 201)
    out["gap_delta"], out["gap_K"] = dfine, np.array([gap_K(d) for d in dfine])
    for gm in GAMMAS:
        out[f"pkg_N{N_MAIN}_g{gm}"] = sweep(N_MAIN, gm, workers=WORKERS)
        print(f"N={N_MAIN} gamma={gm} done ({time.time() - t0:.0f} s)", flush=True)
    out[f"pkg_N{N_CONV}_g{GAMMAS[-1]}"] = sweep(N_CONV, GAMMAS[-1], workers=WORKERS)
    out[f"caption_N{N_MAIN}_g{GAMMAS[-1]}"] = sweep(N_MAIN, GAMMAS[-1], reading="caption", workers=WORKERS)
    print(f"convergence and caption reading done ({time.time() - t0:.0f} s)", flush=True)
    out["pol_0.03"] = polarization(0.03, N_MAIN, GAMMAS[-1])
    out["pol_0.05"] = polarization(0.05, N_MAIN, GAMMAS[-1])
    jc = out[f"pkg_N{N_MAIN}_g{GAMMAS[-1]}"][np.argmin(np.abs(DELTAS - REF.DELTA_C)), 0]
    mg = magnitude(jc)
    out["magnitude"] = np.array([mg["amplitude"], mg["j2D"], mg["j3D"], mg["sigma"]])
    common.save(__file__, out, dict(model=config(0.03), params=REF.PARAMS, gammas=list(GAMMAS), N_main=N_MAIN,
                                     N_conv=N_CONV, deltas=DELTAS, coupling="ac (default), E along x",
                                     columns="total_x, inj_x, coh_x, vertex_x, total_y",
                                     pol_columns="L0_x, L0_y, L2c_x, L2c_y, L2s_x, L2s_y, C_x, C_y",
                                     magnitude_columns="amplitude, j2D (J/m), j3D (J/m^2), sigma (C^2/J)"))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
