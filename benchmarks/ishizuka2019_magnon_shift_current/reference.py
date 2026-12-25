"""
Reference of Ishizuka and Sato, PRB 100, 224411 (2019) [arXiv:1907.02734], Sec. III: photogalvanic (shift) spin
current of magnons in a dimerized two-sublattice chain driven by an ac magnetic field PARALLEL to the moments.
Implemented independently of the package, in the frame of the paper (hbar = 1, chain along x, unit cell length 1,
A(r) at r, B(r) at r + x/2; bond A(r)-B(r) is J(1+delta), bond B(r)-A(r+x) is J(1-delta)).

Model, Eqs. (11c)-(11d):
  H1D = sum J(1+d) S_A(r).S_B(r) + J(1-d) S_A(r+x).S_B(r) - (D+Ds)(S^z_A)^2 - (D-Ds)(S^z_B)^2 - h(gA S^z_A + gB S^z_B)
  H_Z = -(h_w e^{iwt} + h.c.) sum_r (gA S^z_A + gB S^z_B)
Spin waves, Eqs. (15)-(17), psi_k = (a_k, b^dag_-k):
  h0 = h+ + J(SA+SB),  hx = 2J sqrt(SASB) cos(k/2),  hy = -2J d sqrt(SASB) sin(k/2),  hz = h- - J(SA-SB)
  h+ = D(SA+SB-1) + Ds(SA-SB) + h(gA-gB)/2,  h- = D(SA-SB) + Ds(SA+SB-1) + h(gA+gB)/2
Bogoliubov, Eqs. (18)-(22):  a = ch alpha + sh beta^dag,  b^dag = e^{iPhi}(sh alpha + ch beta^dag),
  e^{iPhi} = (hx + i hy)/|hx + i hy|,  cosh 2Th = h0/E,  sinh 2Th = -|hx + i hy|/E,  E = sqrt(h0^2 - hx^2 - hy^2),
  eps_alpha = hz + E,  eps_beta = -hz + E.
Vertex, Eq. (23):  B_aa = gA ch^2 - gB sh^2,  B_bb = gA sh^2 - gB ch^2,  B_ab = B_ba = (gA-gB)/2 sinh 2Th.
Current, Eq. (24):  J_aa = J_bb = J sqrt(SASB) sinh2Th (sin(k/2) cos Phi + d cos(k/2) sin Phi),
  J_ab (coefficient of alpha^dag beta^dag) = J sqrt(SASB) [cosh2Th (cos Phi sin(k/2) - d sin Phi cos(k/2))
                                                         + i (sin Phi sin(k/2) + d cos Phi cos(k/2))],  J_ba = J_ab*.
Conductivity, Eq. (10) = (A10), T = 0:
  Re sigma(0; w, -w) = -(1/pi) sum_k Re{ B_ba J_ab (B_bb + B_aa) / (w^2 - (eps_a + eps_b + i/2tau)^2) }.
Closed form, Eq. (25), edges Eqs. (26)-(27), edge asymptotics Eqs. (28)-(29).

FINDINGS (derived here, see README):
 * The off-diagonal element of Eq. (24) is NOT the Bogoliubov transform of the current operator.  The current of
   Eq. (12) is, as an operator, proportional to sum_k psi^dag dH(k)/dk psi (position-including gauge, nearest-
   neighbour bonds of length 1/2); its transform T^dag (dH/dk) T has the diagonal of Eq. (24) (up to sign) but the
   off-diagonal  J sqrt(SASB) [cosh2Th (sin(k/2) cos Phi + d cos(k/2) sin Phi) + i (sin(k/2) sin Phi - d cos(k/2) cos Phi)]
   (written for the S^z current -dH/dk), i.e. Eq. (24) with d -> -d in its off-diagonal element.
   current(k, printed=False) uses this corrected element; printed=True uses Eq. (24) as printed.
 * With Eq. (24) as printed, Eq. (10) is reproduced in closed form by Eq. (25) after three corrections of misprints:
   (w/4)^2 -> (w/2)^2 and J(SASB) -> J(SA+SB) in the square root, and -2J^2SASB(1+d^2) -> +8J^2SASB(1+d^2) together
   with an overall sign in the numerator: eq25_misprints_fixed().  Its edge limits are Eqs. (28)-(29) exactly.
 * With the corrected current element, Im X = 4 (gA-gB)^2 J^2 d SASB h0 / w^2 > 0 on the resonance, so
       Re sigma = (gA-gB)^2 d h0 J^2 SASB / (pi w^2 sqrt(4J^4SA^2SB^2(1-d^2)^2 - [(w/2)^2 + 2J^2SASB(1+d^2) - h0^2]^2))
   (sigma_corrected), which has NO sign change inside [w_c1, w_c2]; its edge limits have the magnitudes of
   Eqs. (28)-(29) exactly (only the sign at the upper edge differs).

Normalization: sum_k -> int dk/(2 pi) (per unit cell of the chain, cell length 1).  The dc current for a field
h(t) = h_w e^{iwt} + c.c. follows from Eq. (4):  J_dc = 2 pi |h_w|^2 [sigma(0;w,-w) + sigma(0;-w,w)]
= 4 pi |h_w|^2 Re sigma(0;w,-w)   (dc_current()).
"""
import numpy as np

# Parameters of Fig. 2 (caption): J = 1, delta = 1/4, SA = SB = 1, gA = 1, gB = 1/2, h- = 0, h+ = 1/100
FIG2 = dict(J=1.0, delta=0.25, SA=1.0, SB=1.0, gA=1.0, gB=0.5, hplus=0.01, hminus=0.0)


def _p(par):
    q = dict(FIG2)
    q.update(par or {})
    return q


def hvec(k, par=None):
    """(h0, hx, hy, hz) of Eq. (16)."""
    p = _p(par)
    J, d, SA, SB = p["J"], p["delta"], p["SA"], p["SB"]
    k = np.asarray(k, float)
    h0 = p["hplus"] + J * (SA + SB) + 0 * k
    hx = 2 * J * np.sqrt(SA * SB) * np.cos(k / 2)
    hy = -2 * J * d * np.sqrt(SA * SB) * np.sin(k / 2)
    hz = p["hminus"] - J * (SA - SB) + 0 * k
    return h0, hx, hy, hz


def H_matrix(k, par=None):
    """Bloch matrix of Eq. (15), basis (a_k, b^dag_-k), shape (..., 2, 2)."""
    h0, hx, hy, hz = hvec(k, par)
    return np.stack([np.stack([h0 + hz, hx - 1j * hy], -1), np.stack([hx + 1j * hy, h0 - hz], -1)], -2)


def bogoliubov(k, par=None):
    """Theta, Phi, E, eps_alpha, eps_beta of Eqs. (20)-(22)."""
    h0, hx, hy, hz = hvec(k, par)
    r = np.hypot(hx, hy)
    E = np.sqrt(h0 ** 2 - r ** 2)
    Phi = np.arctan2(hy, hx)
    Th = 0.5 * np.arcsinh(-r / E)                                   # sinh 2Th = -r/E  (then cosh 2Th = h0/E)
    return Th, Phi, E, hz + E, -hz + E


def T_matrix(k, par=None):
    """psi = T (alpha, beta^dag)^T from Eqs. (18)-(19)."""
    Th, Phi, *_ = bogoliubov(k, par)
    c, s, P = np.cosh(Th), np.sinh(Th), np.exp(1j * Phi)
    return np.stack([np.stack([c, s], -1), np.stack([s * P, c * P], -1)], -2)


def vertex(k, par=None):
    """(B_aa, B_ab = B_ba, B_bb) of Eq. (23) (per unit field amplitude)."""
    p = _p(par)
    Th, *_ = bogoliubov(k, par)
    ch2, sh2 = np.cosh(Th) ** 2, np.sinh(Th) ** 2
    gA, gB = p["gA"], p["gB"]
    return gA * ch2 - gB * sh2, 0.5 * (gA - gB) * np.sinh(2 * Th), gA * sh2 - gB * ch2


def current(k, par=None, printed=True):
    """(J_aa = J_bb, J_ab) of Eq. (24) (printed=True) or with the corrected off-diagonal element (printed=False)."""
    p = _p(par)
    J, d, SA, SB = p["J"], p["delta"], p["SA"], p["SB"]
    Th, Phi, *_ = bogoliubov(k, par)
    k = np.asarray(k, float)
    s, c = np.sin(k / 2), np.cos(k / 2)
    pre = J * np.sqrt(SA * SB)
    Jd = pre * np.sinh(2 * Th) * (s * np.cos(Phi) + d * c * np.sin(Phi))
    dd = d if printed else -d
    Jab = pre * (np.cosh(2 * Th) * (np.cos(Phi) * s - dd * np.sin(Phi) * c) + 1j * (np.sin(Phi) * s + dd * np.cos(Phi) * c))
    return Jd, Jab


def X(k, par=None, printed=True):
    """B_ba J_ab (B_bb + B_aa), the numerator of Eq. (10), and the pair energy eps_a + eps_b."""
    Baa, Bab, Bbb = vertex(k, par)
    _, Jab = current(k, par, printed)
    _, _, _, ea, eb = bogoliubov(k, par)
    return Bab * Jab * (Bbb + Baa), ea + eb


def omega_c(par=None):
    """Eqs. (26)-(27): bottom and top of the two-magnon band."""
    p = _p(par)
    h0 = p["hplus"] + p["J"] * (p["SA"] + p["SB"])
    a = p["J"] ** 2 * p["SA"] * p["SB"]
    return 2 * np.sqrt(h0 ** 2 - 4 * a), 2 * np.sqrt(h0 ** 2 - 4 * p["delta"] ** 2 * a)


def sigma_eq10(w, eta, par=None, printed=True, Nk=200000):
    """Eq. (10) at finite broadening eta = 1/(2 tau), midpoint rule over Nk points of the zone (sum_k -> int dk/2pi)."""
    k = -np.pi + 2 * np.pi * (np.arange(Nk) + 0.5) / Nk
    Xk, E2 = X(k, par, printed)
    w = np.atleast_1d(np.asarray(w, float))
    out = [-np.mean(np.real(Xk / (wi ** 2 - (E2 + 1j * eta) ** 2))) / np.pi for wi in w]
    return np.array(out)


def _root(w, par):
    """k > 0 with eps_a + eps_b = 2E(k) = w, and |d(4E^2)/dk| there; None outside the pair band."""
    p = _p(par)
    J, d, SA, SB = p["J"], p["delta"], p["SA"], p["SB"]
    h0 = p["hplus"] + J * (SA + SB)
    a = 2 * J ** 2 * SA * SB
    c = (h0 ** 2 - a * (1 + d ** 2) - w ** 2 / 4) / (a * (1 - d ** 2))     # cos k
    if abs(c) >= 1:
        return None
    k = np.arccos(c)
    return k, 4 * a * (1 - d ** 2) * abs(np.sin(k))


def sigma_clean(w, par=None, printed=True):
    """Eq. (10) for tau -> infinity, evaluated directly: Re[X/(x - i0)] -> -Im X pi delta(x), x = w^2 - (2E)^2,
    so Re sigma = sum_{k = +-k_w} Im X(k) / (2 pi |dx/dk|).  (Re X is odd in k and drops out.)"""
    out = []
    for wi in np.atleast_1d(np.asarray(w, float)):
        r = _root(wi, par)
        if r is None:
            out.append(0.0); continue
        k, dx = r
        Xk, _ = X(np.array([k, -k]), par, printed)
        out.append(float(np.sum(np.imag(Xk)) / (2 * np.pi * dx)))
    return np.array(out)


def _rad(w, par, misprint=False):
    p = _p(par)
    J, d, SA, SB = p["J"], p["delta"], p["SA"], p["SB"]
    h0 = p["hplus"] + J * (SA + SB)
    a = 4 * J ** 4 * SA ** 2 * SB ** 2 * (1 - d ** 2) ** 2
    if misprint:
        inner = (w / 4) ** 2 + 2 * J ** 2 * SA * SB * (1 + d ** 2) - (p["hplus"] + J * (SA * SB)) ** 2
    else:
        inner = (w / 2) ** 2 + 2 * J ** 2 * SA * SB * (1 + d ** 2) - h0 ** 2
    return a - inner ** 2


def _closed(w, par, numerator, misprint=False):
    p = _p(par)
    out = []
    for wi in np.atleast_1d(np.asarray(w, float)):
        rad = _rad(wi, par, misprint)
        w1, w2 = omega_c(par)
        inside = rad > 0 and (misprint or w1 < wi < w2)
        out.append(numerator(wi, p) / np.sqrt(rad) if inside else 0.0)
    return np.array(out)


def eq25_printed(w, par=None):
    """Eq. (25) exactly as printed (zero where its square root is imaginary)."""
    def num(w, p):
        h0 = p["hplus"] + p["J"] * (p["SA"] + p["SB"])
        return ((p["gA"] - p["gB"]) ** 2 * p["delta"] * h0
                * (w ** 2 - 4 * h0 ** 2 - 2 * p["J"] ** 2 * p["SA"] * p["SB"] * (1 + p["delta"] ** 2))
                / (8 * np.pi * (1 - p["delta"] ** 2) * w ** 2))
    return _closed(w, par, num, misprint=True)


def eq25_misprints_fixed(w, par=None):
    """Eq. (25) with the misprints corrected; equals Eq. (10) with Eq. (24) AS PRINTED, at tau -> infinity."""
    def num(w, p):
        h0 = p["hplus"] + p["J"] * (p["SA"] + p["SB"])
        return ((p["gA"] - p["gB"]) ** 2 * p["delta"] * h0
                * (w ** 2 - 4 * h0 ** 2 + 8 * p["J"] ** 2 * p["SA"] * p["SB"] * (1 + p["delta"] ** 2))
                / (8 * np.pi * (1 - p["delta"] ** 2) * w ** 2))
    return _closed(w, par, num)


def sigma_corrected(w, par=None):
    """Closed form of Eq. (10) with the corrected current element (tau -> infinity), S^z current = -dH/dk."""
    def num(w, p):
        h0 = p["hplus"] + p["J"] * (p["SA"] + p["SB"])
        return (p["gA"] - p["gB"]) ** 2 * p["delta"] * h0 * p["J"] ** 2 * p["SA"] * p["SB"] / (np.pi * w ** 2)
    return _closed(w, par, num)


def eq28(w, par=None):
    """Eq. (28): asymptotic form at the lower edge, dw = w - w_c1 > 0."""
    p = _p(par)
    J, d, SA, SB = p["J"], p["delta"], p["SA"], p["SB"]
    h0 = p["hplus"] + J * (SA + SB)
    dw = np.asarray(w, float) - omega_c(par)[0]
    return (-(p["gA"] - p["gB"]) ** 2 * J ** 2 * d * SA * SB * h0 / (8 * np.pi * J * (h0 ** 2 - 4 * J ** 2 * SA * SB) ** 1.25)
            / np.sqrt((1 - d ** 2) * SA * SB * dw))


def eq29(w, par=None):
    """Eq. (29): asymptotic form at the upper edge, dw = w - w_c2 < 0."""
    p = _p(par)
    J, d, SA, SB = p["J"], p["delta"], p["SA"], p["SB"]
    h0 = p["hplus"] + J * (SA + SB)
    dw = np.asarray(w, float) - omega_c(par)[1]
    return ((p["gA"] - p["gB"]) ** 2 * J ** 2 * d * SA * SB * h0
            / (8 * np.pi * J * (h0 ** 2 - 4 * J ** 2 * d ** 2 * SA * SB) ** 1.25) / np.sqrt((1 - d ** 2) * SA * SB * np.abs(dw)))


def dc_current(sigma):
    """dc spin current (per unit cell, |h_w| = 1) from Re sigma, by Eq. (4):  J_dc = 4 pi Re sigma."""
    return 4 * np.pi * np.asarray(sigma)


def current_check(k, par=None):
    """Max deviation of the corrected current element from -T^dag (dH/dk) T built from Eqs. (15), (18), (19),
    and of Eq. (24) as printed (diagonal and off-diagonal reported separately)."""
    k = np.atleast_1d(np.asarray(k, float))
    h = 1e-6
    dH = (H_matrix(k + h, par) - H_matrix(k - h, par)) / (2 * h)
    T = T_matrix(k, par)
    Jb = -np.conj(np.swapaxes(T, -1, -2)) @ dH @ T
    Jd_p, Jab_p = current(k, par, True)
    _, Jab_c = current(k, par, False)
    return dict(diag=np.max(np.abs(Jb[:, 0, 0] - Jd_p)), offdiag_corrected=np.max(np.abs(Jb[:, 0, 1] - Jab_c)),
                offdiag_printed=np.max(np.abs(Jb[:, 0, 1] - Jab_p)))
