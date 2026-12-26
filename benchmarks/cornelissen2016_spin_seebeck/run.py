"""
Longitudinal spin Seebeck effect: CPBDW Sec. III D (Fig. 11) and the antiferromagnetic field sweep.
Writes results/data.npz and results/meta.json.

  1. sigma_SSE(d / l_m), d / l_m = 1e-3 .. 20 (Fig. 11): exact 1D solution of spin_seebeck.lsse_1d (Pt tanh factors
     kept) and Eq. 30; the opaque and transparent saturation values (Eqs. 31, 32) and a g_s sweep between them;
  2. ferromagnet vs temperature with the engine: the YIG stand-in of ../cornelissen2016_nonlocal_pt/model.toml,
     tau = 0.1 ps, l_m = 9.4 um, g_s(T) from the band weight (g_s scales with the thermal magnon population, Eq. 10),
     both magnetization directions (sign reversal);
  3. antiferromagnet (model.toml, MnPS3 exchange, easy axis) vs field through the spin-flop at T = 10, 20, 40 K:
     L(B), sigma_m(B), gap(B) and sigma_SSE(B); in the canted phase the spin charge is not conserved in the engine
     (flagged, nan).
Step 3 rebuilds and relaxes the model for every field: about 10 minutes on one core (cluster:
sbatch --array=0-0 benchmarks/cluster/bench.sbatch cornelissen2016_spin_seebeck).  `python run.py --quick` makes a local smoke
run (5 fields, 20 K, N = 30; about 30 s) that compare.py also accepts.
"""
import copy
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qinetic import config as C  # noqa: E402
from qinetic.experiments import nonlocal_pt as NL, spin_seebeck as SS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MEV = 1.602176634e-22
PT = NL.PtContact(thickness=REF.T_PT, sigma_e=REF.SIGMA_PT, theta=REF.THETA, lambda_s=REF.LAMBDA_S, g_s=REF.G_S)
YIG = NL.MagnonChannel(sigma_m=REF.SIGMA_M, lambda_m=REF.LAMBDA_M, L=REF.L_table(), T=REF.T0)
A_YIG = 12.376e-10


def fig11():
    x = np.geomspace(1e-3, 20, 120)
    d = x * REF.LAMBDA_M
    ours = np.array([SS.lsse_1d(v, YIG, PT)["sigma_sse"] for v in d])
    paper = np.array([REF.sigma_sse(v) for v in d])
    gss = np.geomspace(1e8, 1e16, 33)
    sat = np.array([SS.lsse_1d(1e3 * REF.LAMBDA_M, YIG, NL.with_(PT, g_s=g))["sigma_sse"] for g in gss])
    return dict(x=x, sse_ours=ours, sse_eq30=paper, gs_sweep=gss, sat_sweep=sat,
                sat_opaque=REF.sigma_sse_opaque(), sat_transparent=REF.sigma_sse_transparent())


def fm_temperature():
    cfg = C.load(os.path.join(HERE, "..", "cornelissen2016_nonlocal_pt", "model.toml"))
    TK = np.array([30, 50, 100, 150, 200, 250, 300.0])
    s_yig = 10 / A_YIG ** 3                                   # spin density of YIG, CPBDW Table II
    out = {}
    for s in (1, -1):
        c = copy.deepcopy(cfg)
        c["lattice"]["spins"] = [s]; c["field"]["Bz"] = s * abs(cfg["field"]["Bz"])
        g = SS.build_grid(c, N=200)
        r = SS.lsse_from_engine(g, TK, 1e-13, 1e-6, PT, energy_unit=MEV, length_unit=A_YIG, layer_spacing=A_YIG,
                                lambda_m=REF.LAMBDA_M, g_mix=1.6e14, spin_density=s_yig)
        for k, v in r.items():
            out[f"fm{'+' if s > 0 else '-'}_{k}"] = v
    return out


def afm_field(quick=False):
    cfg = C.load(os.path.join(HERE, "model.toml"))
    B = np.round(np.concatenate([np.linspace(0.0, 0.8, 17), [0.82, 0.84, 0.86, 0.9, 1.0, 1.2]]), 4)
    out = {"afm_B": B, "afm_T": np.array([10.0, 20.0, 40.0])}
    N = 60
    if quick:                                     # local smoke run: 5 fields, one temperature, coarse grid
        B = np.array([0.0, 0.3, 0.6, 0.8, 1.0]); N = 30
        out = {"afm_B": B, "afm_T": np.array([20.0])}
    pt = NL.with_(PT, g_s=1e13)
    for T in out["afm_T"]:
        r = SS.field_sweep(cfg, B, T, 1e-12, 1e-6, pt, energy_unit=MEV, length_unit=3.51e-10, layer_spacing=6.5e-10,
                           N=N, lambda_m=1e-6)
        for k in ("gap", "sigma_m", "L", "sigma_sse", "spin_conserved"):
            out[f"afm_{k}_T{T:g}"] = r[k]
        print(f"  AFM T = {T:g} K done", flush=True)
    return out


def main(quick=False):
    t0 = time.time()
    out = fig11(); print(f"Fig. 11 ({time.time() - t0:.1f} s)", flush=True)
    out.update(fm_temperature()); print(f"FM vs T ({time.time() - t0:.1f} s)", flush=True)
    out.update(afm_field(quick)); print(f"AFM vs B ({time.time() - t0:.1f} s)", flush=True)
    common.save(__file__, out, dict(parameters=dict(J_S=REF.J_S, LAMBDA_M=REF.LAMBDA_M, SIGMA_M=REF.SIGMA_M,
                                                    G_S=REF.G_S, SIGMA_PT=REF.SIGMA_PT, LAMBDA_S=REF.LAMBDA_S,
                                                    THETA=REF.THETA, T0=REF.T0, T_PT=REF.T_PT, TAU=REF.TAU),
                                    L_table=REF.L_table(),
                                    fm=dict(model="../cornelissen2016_nonlocal_pt/model.toml", N=200, tau=1e-13,
                                            g_mix=1.6e14, film=1e-6),
                                    quick=quick,
                                    afm=dict(model="model.toml", N=30 if quick else 60, tau=1e-12, lambda_m=1e-6, g_s=1e13,
                                             film=1e-6, layer_spacing=6.5e-10)))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
