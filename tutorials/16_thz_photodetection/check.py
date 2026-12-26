"""Tutorial 16: ISHE detection of a light-driven magnon spin current against the detector formula of Vaidya et al.
(2020), Eq. (4): V proportional to the lead distance L and to the square of the field, and the absolute voltage per
spin current (back-flow and inverse spin Hall factors of Eq. 4)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_16")
va = reference("vaidya2020_subthz_spin_pumping_pt")
cfg = inputs(out)
ex, u = cfg["experiment"], cfg["units"]
runs = [load(out, f"experiment_{k}_photodetector.json") for k in range(1, len(ex) + 1)]
E, HBAR, H = va.E, va.HBAR, va.H
MEV, C, MU_B = 1.602176634e-22, 299792458.0, 9.2740100783e-24

r = Report("Tutorial 16: THz photodetection with a Pt contact, Vaidya et al. (2020) Eq. (4)")
V1, V2, V3 = runs[0]["V_ISHE"][0], runs[1]["V_ISHE"][0], runs[2]["V_ISHE"][0]
r.close("V(2 E0) / V(E0)", V2 / V1, (ex[1]["E0_V_per_m"] / ex[0]["E0_V_per_m"]) ** 2, rtol=1e-10,
        source="Eq. (4): V ~ (field)^2")
r.close("V(2 L) / V(L)", V3 / V1, ex[2]["pt_length_mm"] / ex[0]["pt_length_mm"], rtol=1e-10, source="Eq. (4): V ~ L")
k = np.array(runs[0]["V_ISHE"]) / np.array(runs[0]["J_code"])
r.close(f"spread of V / J over {len(k)} photon energies", np.ptp(k) / abs(np.mean(k)), 0.0, atol=1e-10,
        source="linear detector")

# absolute: engine current -> SI spin current -> side contact -> Eq. (4) of Vaidya et al.
Lu, Eu, c = u["length_A"] * 1e-10, u["energy_meV"] * MEV, u["layer_spacing_A"] * 1e-10
L = ex[0]["pt_length_mm"] * 1e-3
amp = 2 * MU_B / (HBAR * C ** 2) * (ex[0]["E0_V_per_m"] / 2) * Lu      # Aharonov-Casher amplitude, g = 2
j3 = runs[0]["J_code"][0] * amp ** 2 * Eu / Lu / c                     # spin current density, J/m^2
P, g_r = va.precession_factor(), va.P["measurement"]["g_r_extracted"]
K_ishe = va.eq4(L, 1e6) / (HBAR / (4 * np.pi) * 1e6 * P)              # Eq. (4) per spin current entering Pt (g_r -> 0)
backflow = va.eq4(L, g_r) / (g_r * va.eq4(L, 1e6) / 1e6)              # Eq. (4): 1 / (1 + G_s r_N)
G_eff = E ** 2 * g_r / H * backflow                                     # S/m^2
# side contact of the illuminated magnet (fixed by the photodetector set-up: sigma_m = 3.7e5 S/m,
# lambda_m = 9.4 um, illuminated length 20 um), Cornelissen et al. (2016) diffusion model
sm, lm, Ls = 3.7e5, 9.4e-6, 20e-6
eff = -G_eff * (1 - 1 / np.cosh(Ls / lm)) / (G_eff + sm / lm * np.tanh(Ls / lm))
r.close("V_ISHE at 0.15 meV (V)", V1, K_ishe * eff * j3, rtol=1e-6, source="Eq. (4) chain")
r.finish()
