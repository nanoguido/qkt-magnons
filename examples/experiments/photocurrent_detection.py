"""
Virtual experiment 6: detection of light-driven magnon spin currents -- ISHE voltage in a Pt side contact under
continuous-wave THz light (vs frequency, linear angle, helicity, intensity), absorbance, and the THz field emitted
under a pulse.

    python examples/experiments/photocurrent_detection.py

Two couplings of the electric field of light:
  (A) the package default, the Aharonov-Casher phase (examples/kagome_breathing_fm.toml, a breathing kagome FM),
  (B) an exchange-striction polarization vertex (alternating Neel chain of Fujiwara, Kitamura and Morimoto,
      PRB 107, 064403 (2023)), passed to the engine as model.light,
with the same laser, sample geometry and Pt detector, to show the size of each.  Runs in a few seconds; writes
results/photocurrent_detection.png.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qinetic import config as C, QKTGrid
from qinetic.experiments import photocurrent_detection as PD

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)

# ---- laser, sample and detector (SI)
E0 = 1e6                               # V/m, peak field of a linearly polarized CW wave (10 kV/cm, intense THz)
I = PD.C_LIGHT * PD.EPS0 * E0 ** 2 / 2  # W/m^2
pt = PD.PtDetector(length=1e-3)        # Pt of Vaidya et al. (2020), 1 mm between the voltage leads, side contact
                                       # (spin flow along x, spin along z, voltage along n x s)

# ---- (A) Aharonov-Casher coupling, breathing kagome FM (energy unit 1 meV, NN distance 3.5 A)
cfgA = C.load(os.path.join(HERE, "..", "kagome_breathing_fm.toml"))
gA = QKTGrid(C.model_from_config(cfgA), N=40, shift=0.0)
smpA = PD.Sample(energy_meV=1.0, length_A=3.5, layer_spacing=0.7e-9, n_layers=10)
TA, gamA = 0.5, 0.1
cpA = PD.Coupling("ac")
wA = np.linspace(0.5, 7.5, 15)
JA = np.array([PD.bulk_photocurrent(gA, w, PD.linear(0.0), TA, gamA, cpA)["total"][0] for w in wA])
PA = np.array([PD.bulk_absorption(gA, w, PD.linear(0.0), TA, gamA, cpA) for w in wA])
iA = int(np.argmax(np.abs(JA)))
rA = PD.polarization_response(gA, wA[iA], TA, gamA, cpA)["total"]
labA = PD.detect(JA[iA], I, smpA, cpA, pt, P_code=PA[iA])

# ---- (B) exchange-striction vertex, alternating Neel chain (energy unit 10 meV, bond 3 A, Pi_1 = 8e-32 C m)
chain = """
[model]
name = "alternating Neel chain"
S = 0.5
[lattice]
a1 = [2.0, 0.0]
a2 = [0.0, 1.0]
sites = [[0.0, 0.0], [1.0, 0.0]]
spins = [1, -1]
[[interaction]]
type = "heisenberg"
J = 0.8
bonds = [[0, 1, 0, 0]]
[[interaction]]
type = "heisenberg"
J = 1.2
bonds = [[1, 0, 1, 0]]
"""
path = os.path.join(OUT, "_chain.toml")
with open(path, "w") as f:
    f.write(chain)
cB = C.load(path); mB = C.model_from_config(cB)
cP = C.load(path); cP["interaction"][0]["J"], cP["interaction"][1]["J"] = 0.9, 1.1
H1 = C.model_from_config(cP)["hoppings"]; Z = {k: np.zeros_like(v) for k, v in H1.items()}
mB.light = dict(H1_hop=[H1, Z], H2_hop=[[Z, Z], [Z, Z]])
os.remove(path)
gB = QKTGrid(mB, N=200, shift=0.5)
smpB = PD.Sample(energy_meV=10.0, length_A=3.0, layer_spacing=1e-9, n_layers=10)
TB, gamB = 1e-3, 0.02
cpB = PD.Coupling("dipole", dipole=8e-32)     # Pi_1 ~ 250 uC/m^2 x cell volume (Fujiwara et al., Sec. V)
wB = np.linspace(0.2, 2.3, 15)
JB = np.array([PD.bulk_photocurrent(gB, w, PD.linear(0.0), TB, gamB, cpB)["total"][0] for w in wB])
iB = int(np.argmax(np.abs(JB)))
labB = PD.detect(JB[iB], I, smpB, cpB, pt)

print(f"laser: E0 = {E0:.1e} V/m, I = {I:.2e} W/m^2, B0 = {2 * labA['a_B']:.2e} T")
print(f"(A) AC phase, kagome FM, hbar w = {wA[iA]:.2f} meV ({PD.code_to_frequency(wA[iA], 1.0) / 1e12:.2f} THz): "
      f"engine amplitude {labA['amplitude']:.2e}, j_3D = {labA['j3D']:.2e} J/m^2, V_ISHE = {labA['V_ISHE']:.2e} V, "
      f"absorbance {labA['absorbance']:.1e}")
print(f"    polarization: J_x(theta) = {rA['L0'][0]:+.3e} {rA['L2c'][0]:+.3e} cos2t {rA['L2s'][0]:+.3e} sin2t, "
      f"helicity-odd {rA['C'][0]:+.1e} (C3: trefoil only)")
print(f"(B) exchange striction, chain, hbar w = {10 * wB[iB]:.1f} meV ({PD.code_to_frequency(wB[iB], 10.0) / 1e12:.2f} THz): "
      f"engine amplitude {labB['amplitude']:.2e}, j_3D = {labB['j3D']:.2e} J/m^2 "
      f"((2e/hbar) j = {labB['j3D_charge_equiv']:.2e} A/m^2), efficiency {labB['efficiency']:.2f}, "
      f"V_ISHE = {labB['V_ISHE']:.2e} V")
print(f"AC / Zeeman vertex ratio for 1 meV, 3.5 A: {PD.ac_to_zeeman_ratio(1.0, 3.5):.1e}")

# ---- pulse: 2 ps multi-cycle THz pulse, chain (B), shift current instantaneous, Pt sheet radiates
t = np.linspace(-6e-12, 12e-12, 3001)
It = I * np.exp(-4 * np.log(2) * t ** 2 / 2e-12 ** 2)
j_inj = PD.j_charge_to_spin(PD.edge_injection(labB["j3D_charge_equiv"] * It / I, smpB.L, smpB.lambda_m, smpB.sigma_m,
                                              pt.G_eff))
E_THz = PD.emitted_field_pt(j_inj, pt, n_sub=2.0)
print(f"pulse (2 ps, peak {I:.1e} W/m^2): peak THz field from the Pt sheet {np.abs(E_THz).max():.2e} V/m")

fig, ax = plt.subplots(1, 3, figsize=(10, 3))
green, blue = "#2e8b57", "#1f5fa8"
ax[0].plot(PD.code_to_frequency(wA, 1.0) / 1e12, np.abs([PD.detect(J, I, smpA, cpA, pt)["V_ISHE"] for J in JA]),
           color=green, label="(A) AC phase")
ax[0].plot(PD.code_to_frequency(wB, 10.0) / 1e12, np.abs([PD.detect(J, I, smpB, cpB, pt)["V_ISHE"] for J in JB]),
           color=blue, label="(B) exchange striction")
ax[0].set_yscale("log"); ax[0].set_xlabel("f (THz)"); ax[0].set_ylabel(r"$|V_{\rm ISHE}|$ (V)"); ax[0].legend(fontsize=7)
th = np.linspace(0, np.pi, 91)
ax[1].plot(np.degrees(th), PD.current_vs_angle(rA, th)[:, 0], color=green)
ax[1].set_xlabel(r"linear angle $\theta_E$ (deg)"); ax[1].set_ylabel(r"$J_x$ (code, (A))")
ax[2].plot(t * 1e12, E_THz, color=blue)
ax[2].set_xlabel("t (ps)"); ax[2].set_ylabel(r"$E_{\rm THz}$ (V/m), (B)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "photocurrent_detection.png"), dpi=150)
print("figure ->", os.path.join(OUT, "photocurrent_detection.png"))
