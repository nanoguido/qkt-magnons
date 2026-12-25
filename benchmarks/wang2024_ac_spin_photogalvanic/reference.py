"""
Reference data of Wang, Zhu and Su, arXiv:2307.10882 (v2, 2024): magnon spin photogalvanic effect from the
Aharonov-Casher phase in a breathing kagome ferromagnet (Sec. III.1, Fig. 3(a)-(b), Sec. III.2).

The paper gives no closed formula for the model; its numbers are figures.  What is used:
  * Fig. 3(a), band energies at Gamma and K (read from the figure, +-0.05), which fix J = 1, D = 0.3 in the units
    of the axis (labelled meV) and eta = 2 (gap closing at K at delta_c = 0.05);
  * Fig. 3(b), LP photoconductivities eta^xxx(delta) at hbar Omega = 0.15, T = 50 K, alpha = 1e-2 (read by eye,
    +-0.5 in the figure's unit "1e-3 eV^-1"; the unit carries the factored-out constant nu_c / 2 =
    g^2 mu_B^2 / (2 hbar^2 c^4) and an unspecified k-measure, so only shapes and signs are compared);
  * Sec. III.2, magnitude estimate for Lu2V2O7: sigma ~ 1e-2 e/V near the transition, E ~ 1e3 V/m,
    J_s ~ 1e-2 eV/cm^2; lattice constant a = 7.024 Angstrom, J1 = 3.405 meV, T = 50 K.
"""
import numpy as np

PARAMS = dict(J=1.0, D=0.3, eta=2.0, hbar_omega=0.15, T_K=50.0, alpha=1e-2)
CAPTION = dict(J_meV=3.405, D_meV=1.02)                 # caption values (same D/J = 0.2996)
DELTA_C = 0.05

# Fig. 3(a): band energies (lower, middle, upper) at Gamma and K, read from the figure
FIG3A = {0.0: dict(G=(0.0, 4.95, 7.05), K=(2.5, 3.5, 6.0)),
         0.05: dict(K_cross=2.9)}

# Fig. 3(b): eta^xxx (1e-3 eV^-1), read by eye
FIG3B = dict(
    total=dict(delta=[0.0, 0.025, 0.0375, 0.05, 0.0625, 0.075], value=[0.0, -1.6, -4.0, 3.0, -9.5, -15.5]),
    drude=dict(delta=[0.0, 0.025, 0.05, 0.075], value=[0.0, -1.5, -6.0, -14.0]),
    injection_peak=dict(delta=0.049, value=7.5),
    shift_min=dict(delta=0.048, value=-2.8),
    rectification_peak=dict(delta=0.05, value=4.0),
)


def omega_T_gamma(reading="axis"):
    """(hbar Omega, T, gamma) in code units (energy unit = J).
    'axis': J = 1 meV (the band energies of Fig. 3a);  'caption': J = 3.405 meV.
    gamma = alpha Omega (Table 1: varsigma = alpha Omega = 1 / tau)."""
    E = 1.0 if reading == "axis" else CAPTION["J_meV"]
    kT = 8.617333262e-2 * PARAMS["T_K"] / E                    # k_B T in meV / E
    w = PARAMS["hbar_omega"] / E
    return w, kT, PARAMS["alpha"] * w


def magnitude_claim():
    """Sec. III.2 numbers in SI: sigma (C^2/J), E (V/m), J_s (J/m^2); and sigma E^2 for comparison."""
    e = 1.602176634e-19
    sigma = 1e-2 * e                                           # 1e-2 e/V = 1e-2 e C / J ... = C^2/J
    E = 1e3
    Js_quoted = 1e-2 * e / 1e-4                                # 1e-2 eV/cm^2 in J/m^2
    return dict(sigma=sigma, E=E, Js_quoted=Js_quoted, sigma_E2=sigma * E ** 2)


LU2V2O7 = dict(a_A=7.024, nn_A=7.024 / 2, layer_spacing=7.024e-10 / np.sqrt(3), J1_meV=3.405, T_K=50.0)
