"""
Virtual 2-omega experiment (set-up 1, qinetic.experiments.lockin_2omega): the two-heater lock-in protocol of Hirata
et al. (arXiv:2507.03249) applied to a flake of a MnPS3-like antiferromagnet, with the thermal tensors of the engine.

Geometry: a flake of width W = 5 um, thickness 20 nm, clamped between two heat sinks at its ends (sink = 'both'),
with two heaters (5 um wide, 5 um from each clamp) and a central segment of length l (20, 40, 60 um as in Hirata
et al.) 10 um away from each heater.  Probes: Delta T_par between the ends of the segment, Delta T_perp across the
width at its centre.  Drive: V_i(t) = V0 + Va sin(w t + phi_i), phi_1 = 0, phi_2 = phi, f = 6.723 Hz.

  1. engine tensors K (magnon + phonon background), K2 = sum_n tau^n kappa^(n) at T = 10 ... 60 K;
  2. phase law: the subtracted 2 omega signal (full drive minus V0 = 0) against sin^2(phi/2) e^{i phi};
  3. quadratic law: Delta T_2w against Delta T_par(omega), Va swept at fixed V0;
  4. length law: transverse Delta T_2w / Delta T_par(omega)^2 ~ W/l^2 (the local Hall-bar law); the longitudinal
     2 omega difference (bar along the crystal x axis, where the longitudinal trefoil is largest) is recorded as a
     diagnostic: in a closed heat circuit it is not local (see README);
  5. crystal orientation of the bar: trefoil (C3) in the transverse 2 omega signal;
  6. temperature dependence of Delta T_perp(2 omega) per (Delta T_par(omega))^2;
  7. linear thermal Hall bar check: the honeycomb AFM of examples/afm_honeycomb.toml in a field (PT broken),
     Delta T_perp/Delta T_par
     against (W/l) kappa_xy/kappa_yy;
  8. quasi-static check: the heat capacity of MnPS3 at 6.723 Hz against c = 0.
Writes results/data.npz and results/meta.json.  Cost: the engine at N = 150 for a few temperatures, and about
200 finite-element solutions (0.1-0.5 s each).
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
from qinetic import config as C, QKTGrid  # noqa: E402
from qinetic.analysis.tools import MEV, KB  # noqa: E402
from qinetic.experiments import lockin_2omega as X  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = C.load(os.path.join(HERE, "model.toml"))

ENERGY_MEV, LENGTH_A, LAYER_A = 1.0, 3.5, 6.5     # model energy unit, Mn-Mn distance, layer spacing
THICK = 20e-9                                     # flake thickness (m)
TAU_PS = 5.0                                      # magnon momentum relaxation time (ps)
K_PHONON = 1.0                                    # phonon background, W/m/K (order of magnitude for MnPS3)
C_VOL = 1.5e5                                     # MnPS3 heat capacity near 30 K, J/m^3/K (about 10 J/mol/K)
FREQ = 6.723                                      # Hz (Hirata et al.)
R_HEATER = 1e3                                    # heater resistance (Ohm)
W, S_CLAMP, HW, GAP = 5e-6, 5e-6, 5e-6, 10e-6
LENGTHS = np.array([20e-6, 40e-6, 60e-6])
TK = np.array([10.0, 20.0, 30.0, 40.0, 60.0])
T_REF = 30.0
ANGLE = 30.0                                      # bar axis from the crystal x axis: maximum of the transverse trefoil
N_MAIN = 150


# ------------------------------------------------------------------ geometry and drive
def geometry(l):
    xa = S_CLAMP + HW + GAP
    return dict(Ltot=2 * xa + l, xa=xa, xb=xa + l, xc=xa + 0.5 * l)


def bar(l, V0, Va, phi, angle=ANGLE, nx_per_um=3, ny=21):
    gm = geometry(l)
    h1 = X.Heater(S_CLAMP, S_CLAMP + HW, 0.0, W, X.biased_ac_heater(V0, Va, R_HEATER, 0.0))
    h2 = X.Heater(gm["Ltot"] - S_CLAMP - HW, gm["Ltot"] - S_CLAMP, 0.0, W, X.biased_ac_heater(V0, Va, R_HEATER, phi))
    nx = int(gm["Ltot"] * 1e6 * nx_per_um) + 1
    return X.HallBar(gm["Ltot"], W, THICK, [h1, h2], angle=angle, sink="both", nx=nx, ny=ny), gm


def protocol(tens, l, V0, Va, phi, angle=ANGLE, omega=0.0, **kw):
    """Signals of one measurement: Delta T_par(omega), and the 2 omega signals (longitudinal over the segment,
    transverse at its centre), raw and after the subtraction of the V0 = 0 run (Hirata et al.)."""
    out = {}
    for key, v0 in (("full", V0), ("amp", 0.0)):
        b, gm = bar(l, v0, Va, phi, angle, **kw)
        r = X.solve(b, tens, omega=omega)
        out[key] = dict(par1=r.longitudinal(1, gm["xa"], gm["xb"]), par2w=r.longitudinal(2, gm["xa"], gm["xb"]),
                        perp2w=r.transverse(2, gm["xc"]), perp1=r.transverse(1, gm["xc"]),
                        perp2w_lin=r.transverse(2, gm["xc"], order=1))
    s = {k: out["full"][k] - out["amp"][k] for k in ("par2w", "perp2w")}
    return dict(par1=out["full"]["par1"], perp1=out["full"]["perp1"], par2w=s["par2w"], perp2w=s["perp2w"],
                par2w_raw=out["full"]["par2w"], perp2w_raw=out["full"]["perp2w"],
                perp2w_lin=out["full"]["perp2w_lin"])


def drive_for(tens, l, dT_target=1.0, Va_over_V0=0.5):
    """V0 giving |Delta T_par(omega)| = dT_target (the response is quadratic in the voltages)."""
    b, gm = bar(l, 1.0, Va_over_V0, np.pi)
    r = X.solve(b, tens)
    d = abs(r.longitudinal(1, gm["xa"], gm["xb"]))
    V0 = np.sqrt(dT_target / d)
    return V0, Va_over_V0 * V0


# ------------------------------------------------------------------ engine
def config(D2=0.21, Bz=0.0):
    c = copy.deepcopy(BASE)
    c["interaction"][1]["D"] = D2
    c["field"] = {"Bz": Bz}
    return c


def tensors(TK_, N, Bz=0.0, k_phonon=K_PHONON, C=0.0):
    g = QKTGrid(C_model(Bz), N=N, shift=0.5)
    T = TK_ * KB / (ENERGY_MEV * MEV)
    tau = TAU_PS * 1e-12 * ENERGY_MEV * MEV / 1.054571817e-34
    return X.tensors_from_engine(g, T, tau, ENERGY_MEV, LENGTH_A, THICK, layer_spacing_A=LAYER_A,
                                 kappa_phonon=k_phonon, C=C)


def hall_tensors(N, T=0.6, Bz=0.2):
    """Magnon tensors (no phonons) of the honeycomb AFM of examples/afm_honeycomb.toml in a field Bz = 0.2 (PT
    broken: a linear thermal Hall effect), T = 0.6 J, energy unit 1 meV."""
    c = C.load(os.path.join(HERE, "..", "..", "examples", "afm_honeycomb.toml"))
    c["field"] = {"Bz": Bz}
    g = QKTGrid(C.model_from_config(c), N=N, shift=0.5)
    tau = TAU_PS * 1e-12 * MEV / 1.054571817e-34
    return X.tensors_from_engine(g, T, tau, 1.0, LENGTH_A, THICK, layer_spacing_A=LAYER_A)


def C_model(Bz=0.0):
    return C.model_from_config(config(Bz=Bz))


# ------------------------------------------------------------------ main
def main(N=N_MAIN, quick=False):
    t0 = time.time(); out = {"TK": TK, "lengths": LENGTHS}
    tens = {T: tensors(T, N) for T in TK}
    for T, t in tens.items():
        h = X.angular_harmonics(t.K2)
        out[f"K_{T:.0f}"] = t.K; out[f"K2_{T:.0f}"] = t.K2
        print(f"T = {T:.0f} K: K_xx = {t.K[0,0]:.3e} W/K, |K2| trefoil = {np.hypot(h['t3c'], h['t3s']):.3e} W m/K^2,"
              f" theta-part {max(abs(h['t1c']), abs(h['t1s'])):.1e}  ({time.time()-t0:.0f} s)", flush=True)
    t = tens[T_REF]
    l0 = 40e-6
    V0, Va = drive_for(t, l0)

    phis = np.linspace(0.0, 2 * np.pi, 7 if quick else 25)                                # 2. phase law
    ph = [protocol(t, l0, V0, Va, p) for p in phis]
    out.update(phis=phis, phase_perp=np.array([p["perp2w"] for p in ph]),
               phase_par=np.array([p["par2w"] for p in ph]),
               phase_perp_raw=np.array([p["perp2w_raw"] for p in ph]), phase_ref=REF.phase_law(phis))
    print(f"phase scan done ({time.time()-t0:.0f} s)", flush=True)

    fr = np.array([0.25, 0.5, 1.0, 2.0])                                                    # 3. quadratic law
    am = [protocol(t, l0, V0, f * Va, np.pi) for f in fr]
    out.update(amp_par1=np.array([a["par1"] for a in am]), amp_perp2w=np.array([a["perp2w"] for a in am]),
               amp_par2w=np.array([a["par2w"] for a in am]))

    le = [protocol(t, l, *drive_for(t, l), np.pi) for l in LENGTHS]                          # 4. length law
    l0d = [protocol(t, l, *drive_for(t, l), np.pi, angle=0.0) for l in LENGTHS]              # (longitudinal trefoil)
    out.update(len_par1=np.array([a["par1"] for a in le]), len_perp2w=np.array([a["perp2w"] for a in le]),
               len_par2w_angle0=np.array([a["par2w"] for a in l0d]),
               len_par1_angle0=np.array([a["par1"] for a in l0d]))
    print(f"length scan done ({time.time()-t0:.0f} s)", flush=True)

    angs = np.arange(0.0, 360.0, 30.0 if quick else 10.0)                                    # 5. orientation
    an = [protocol(t, l0, V0, Va, np.pi, angle=a) for a in angs]
    out.update(angles=angs, ang_perp2w=np.array([a["perp2w"] for a in an]),
               ang_par2w=np.array([a["par2w"] for a in an]),
               ang_par1=np.array([a["par1"] for a in an]))

    tt = []                                                                                  # 6. temperature
    for T in TK:
        v0, va = drive_for(tens[T], l0)
        p = protocol(tens[T], l0, v0, va, np.pi)
        tt.append(p["perp2w"] / abs(p["par1"]) ** 2)
    out["T_perp2w_per_dT2"] = np.array(tt)

    th = hall_tensors(N)                                                                     # 7. linear Hall bar
    b, gm = bar(l0, 1.0, 0.5, np.pi)
    r = X.solve(b, th)
    out.update(hall_ratio=r.transverse(1, gm["xc"], order=1) / r.longitudinal(1, gm["xa"], gm["xb"], order=1),
               hall_ratio_ref=REF.hall_ratio(th.K[0, 1], th.K[1, 1], W, l0), hall_K=th.K)

    tc = tensors(T_REF, N, C=C_VOL)                                                          # 8. quasi-static
    pc = protocol(tc, l0, V0, Va, np.pi, omega=2 * np.pi * FREQ)
    p0 = protocol(t, l0, V0, Va, np.pi)
    b, gm = bar(l0, V0, Va, np.pi)
    out.update(qs_dynamic=np.array([pc["par1"], pc["perp2w"]]), qs_static=np.array([p0["par1"], p0["perp2w"]]),
               diffusion_time=X.diffusion_time(b, tc), omega=2 * np.pi * FREQ)
    print(f"done ({time.time()-t0:.0f} s)", flush=True)
    if not quick:
        common.save(__file__, out, dict(model=config(), N=N, energy_meV=ENERGY_MEV, length_A=LENGTH_A,
                                        layer_A=LAYER_A, thickness=THICK, tau_ps=TAU_PS, k_phonon=K_PHONON,
                                        C_vol=C_VOL, freq=FREQ, W=W, lengths=LENGTHS, TK=TK, T_ref=T_REF))
    return out


if __name__ == "__main__":
    main()
