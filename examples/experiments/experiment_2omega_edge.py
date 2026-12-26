"""
Virtual experiments 1 and 3 on MnPS3 (examples/mnps3.toml), with the coefficients of the engine:

  1. Hall bar with an AC heater and lock-in detection: Delta T_perp at omega and 2 omega vs heater current, bar
     orientation and temperature (qinetic.experiments.lockin_2omega);
  3. edge spin accumulation from the magnon spin Nernst effect, open edges and side Pt contacts: S^z(y) profile and
     ISHE voltage (qinetic.experiments.edge_accumulation).

    python examples/experiments/experiment_2omega_edge.py        (about 20 s)

Inputs not given by the engine (phonon conductivity, relaxation times, spin diffusion length, interface and Pt
parameters, geometry) are set below with typical values: change them for a given sample.
"""
import os

import numpy as np

from qinetic import config as C, QKTGrid
from qinetic.analysis.tools import MEV, KB, HBAR
from qinetic.experiments import lockin_2omega as X
from qinetic.experiments import edge_accumulation as E

HERE = os.path.dirname(os.path.abspath(__file__))
cfg = C.load(os.path.join(HERE, "..", "mnps3.toml"))
E0_MEV, A_ANG = cfg["units"]["energy_meV"], cfg["units"]["length_A"]
LAYER_A = 6.5                         # MnPS3 interlayer distance (Angstrom)
TAU_PS = 10.0                         # magnon momentum relaxation time
N = 90                                # k grid (use 150 or more for converged numbers)

g = QKTGrid(C.model_from_config(cfg), N=N, shift=0.5)
code_T = lambda TK: TK * KB / (E0_MEV * MEV)
tau = TAU_PS * 1e-12 * E0_MEV * MEV / HBAR

# ------------------------------------------------------------------ 1. Hall bar, lock-in at omega and 2 omega
L, W, t = 200e-6, 40e-6, 50e-9                       # bar length, width, thickness (m)
R_h = 100.0                                          # heater resistance (Ohm), heater at the far end, sink at x = 0
heater = lambda I: X.Heater(0.95 * L, L, 0.0, W, X.joule_heater(0.0, I, R_h))   # AC current at omega/2 -> power at 0, omega
print("1. Hall bar: Delta T_perp at the centre (complex amplitudes, K); power referred to omega")


def signals(TK, I, angle):
    tens = X.tensors_from_engine(g, code_T(TK), tau, E0_MEV, A_ANG, t, layer_spacing_A=LAYER_A,
                                 kappa_phonon=1.0, C=1.5e5)
    bar = X.HallBar(L, W, t, [heater(I)], angle=angle, nx=101, ny=21)
    # the Joule power of a current at omega_I has harmonics 0 and 2 omega_I: refer them to omega = 2 omega_I
    bar.heaters[0].power = {0: bar.heaters[0].power[0], 1: bar.heaters[0].power[2]}
    r = X.solve(bar, tens, omega=2 * np.pi * 13.0)
    return (r.longitudinal(1, 0.3 * L, 0.7 * L), r.transverse(1, 0.5 * L, order=1), r.transverse(1, 0.5 * L, order=2),
            r.transverse(2, 0.5 * L), X.diffusion_time(bar, tens) * 2 * np.pi * 13.0)


I0 = 20e-6
for I in (0.5 * I0, I0, 2 * I0):
    dpar, p1, p1nl, p2, wt = signals(30.0, I, 30.0)
    print(f"   I = {I*1e6:.0f} uA: |dT_par(w)| = {abs(dpar):.3e} K; dT_perp(w): linear {abs(p1):.1e} K (PT: no Hall),"
          f" second order {abs(p1nl):.2e} K; |dT_perp(2w)| = {abs(p2):.3e} K   (omega tau_th = {wt:.2f})")
for ang in (0.0, 15.0, 30.0, 45.0, 60.0):
    p2 = signals(30.0, I0, ang)[3]
    print(f"   angle {ang:4.0f} deg: Re dT_perp(2w) = {p2.real:+.3e} K   (trefoil: ~ sin 3 theta)")
for TK in (10.0, 20.0, 40.0, 60.0):
    p2 = signals(TK, I0, 30.0)[3]
    print(f"   T = {TK:4.0f} K: |dT_perp(2w)| = {abs(p2):.3e} K")

# ------------------------------------------------------------------ 3. edge spin accumulation and ISHE
print("3. Edge accumulation, 1 K/mm, lambda_m = 1 um, bar 20 um wide")
w, dxT = 20e-6, 1e3
for TK in (10.0, 20.0, 40.0):
    mag = E.coefficients_from_engine(g, code_T(TK), tau, E0_MEV, A_ANG, LAYER_A, length=1e-6)
    pt = E.MetalContact(G_s=1000.0 * mag.chi, thickness=10e-9, lambda_e=1.5e-9, sigma_c=5e6, theta_SH=0.1,
                        length=1e-3)
    ro, rp = E.solve(mag, w, dxT), E.solve(mag, w, dxT, pt, pt)
    y = np.linspace(-w / 2, w / 2, 5)
    print(f"   T = {TK:4.0f} K: alpha_xy = {mag.alpha_xy:+.2e} 1/(m s K), D = {mag.D:.2e} m^2/s;"
          f" S^z(y) open = {np.array2string(ro.spin_density(y), precision=2)} hbar/m^3;"
          f" V_ISHE (Pt both edges) = {rp.V_top:+.2e} V")
