"""
Reference laws of the AC (lock-in) measurement of a second-order thermal response, independent of the package.

Hirata, Kikkawa, Arisawa and Saitoh, "Nonlinear Seebeck effect in Ni81Fe19|Pt at room temperature",
arXiv:2507.03249 (2025):
  * two heaters on either side of the sample, each driven by a biased AC voltage
        V_i(t) = V_i0 + V_i,amp sin(w t + phi_i),   phi_1 = 0,  phi_2 = phi  (phi = pi in most data);
    the gradient across the sample is d T ~ r1 V1(t)^2 - r2 V2(t)^2 (their Eq. 4);
  * the 2 omega voltage after subtracting the run with only the V_amp terms (V_i0 = 0) is
        V~_2w  ~  (Delta T)^2                      (their Fig. 3b),
        V~_2w  ~  sin^2(phi/2) cos(phi)            (phase dependence, text),
        V~_2w / (V_1w)^2  ~  1/l                   (their Fig. 4d; l the length of the bar),
    with V_1w = S_1 Delta T the linear signal.
The thermal analogues here: Delta T_par (between the ends of the central segment of length l) plays V_1w,
the longitudinal second-order temperature difference over the same segment plays V~_2w, and the transverse one
(Delta T_perp at the centre) is the Hall-bar signal of set-up 1, with the scaling W / l^2.

Derivation of the phase law (quasi-static, gradient local and proportional to P_1 - P_2 at the omega harmonic):
    P_i,omega = -2 i V0 Va e^{i phi_i} / R   ->   g_omega ~ 1 - e^{i phi} = -2 i sin(phi/2) e^{i phi/2},
    second order at 2 omega ~ g_omega^2 / 2 ~ (1 - e^{i phi})^2 = -4 sin^2(phi/2) e^{i phi},
together with (-2i)^2 = -4 from the drive: in-phase part ~ sin^2(phi/2) cos(phi), quadrature ~ sin^2(phi/2) sin(phi).

Linear thermal Hall bar (e.g. Onose et al., Science 329, 297 (2010)): with adiabatic side walls,
    Delta T_perp / Delta T_par = (W / l) kappa_xy / kappa_yy   (kappa_yx = -kappa_xy).
"""
import numpy as np


def phase_law(phi):
    """Complex 2 omega signal vs the heater phase phi, normalised to its value at phi = pi:
    -sin^2(phi/2) e^{i phi}  (in-phase part -sin^2(phi/2) cos(phi), the law of Hirata et al. up to the overall sign,
    which depends on the sign of the coefficient)."""
    phi = np.asarray(phi, float)
    return -np.sin(phi / 2) ** 2 * np.exp(1j * phi)


def power_law_exponent(x, y):
    """Slope of log|y| against log|x| (least squares)."""
    return float(np.polyfit(np.log(np.abs(x)), np.log(np.abs(y)), 1)[0])


def hall_ratio(Kxy, Kyy, W, l):
    """Delta T_perp / Delta T_par of a linear thermal Hall bar."""
    return W / l * Kxy / Kyy
