"""
Reference of Fujiwara, Kitamura and Morimoto, PRB 107, 064403 (2023) [arXiv:2210.17099], Sec. III.2.1, Fig. 3:
magnon spin shift current of the alternating Neel chain driven by the electric field of light through the
exchange-striction polarization.  Implemented independently of the package, in the notation of the paper
(hbar = e = 1, bond length a_x = 1, 2-site cell of length 2, Brillouin zone k in [-pi/2, pi/2)).

Model, Eqs. (31)-(32) in the 1D limit (all couplings given as the products 2SJ, 2S dJ, 2S Pi, 2S dPi):
    H_k  = [[J, gamma], [gamma*, J]],   gamma = J cos k - i dJ sin k
    Pi_k = [[Pi, eta], [eta*, Pi]],     eta   = Pi cos k - i dPi sin k
    E_k = sqrt(J^2 - dJ^2) |sin k|  (their 2S sqrt(J^2 - dJ^2)|sin k a_x|)
Light: H_tot = H - E.P,  P = - sum_k Psi^dag Pi_k Psi  ->  vertex + Pi_k per unit field.
Spin current, Eq. (17):  J = Psi^dag dH_k/dk Psi + E Psi^dag dPi_k/dk Psi  (J1 and J2).
Conductivity, Eq. (19): with O~ = V^-1 B O V, eps = B E, f = Bose function of eps (f = -1 for eps < 0 at T = 0)
    sigma(0; w, -w) = - int dk/2pi [ sum_ab J2~_ab Pi~_ba f_ab / (eps_ab + w + i delta)
                                    + sum_abc J1~_ac Pi~_cb Pi~_ba / (eps_ac + 2 i delta)
                                      ( f_ab / (eps_ab + w + i delta) + f_cb / (eps_bc - w + i delta) ) ]
                      + (w -> -w)
    (eq19; the damping of the second-order denominator, 2 delta in the paper, is a parameter delta2).
Clean limit, Eq. (23) (resonant part; the principal values cancel by the effective time reversal):
    sigma = -2 pi int dk/2pi [ sum Im(J2~_ab Pi~_ba) f_ab delta(eps_ab - w)
                              + sum Im(J1~_ac Pi~_cb Pi~_ba) f_ab / eps_ac (delta(eps_ab + w) + delta(eps_ab - w)) ]
    (eq23_lorentz: delta(x) -> a Lorentzian of half width delta, the broadening of their Fig. 3(b) curves, see README).
Closed form, Eq. (33), with 2S = 1:
    sigma = - dJ (J dPi - dJ Pi)^2 w / ((J^2 - dJ^2)^2 sqrt(4 (J^2 - dJ^2) - w^2)),  0 < w < 2 sqrt(J^2 - dJ^2).
(Eq. (33) as printed carries 2S a_x and (w/2S) with couplings not multiplied by 2S; everything depends only on the
products 2SJ, ..., so the printed form equals the one above only for 2S = 1, which is the reading taken.)

Normalization: int dk/(2 pi) per unit length of the chain; the dc current for E(t) = E e^{-iwt} + c.c. is
J = sigma |E|^2 (the (w -> -w) term is part of sigma, Eq. (18)).
"""
import numpy as np

FIG3 = dict(J=1.0, dJ=0.2, P=1.0, dP=0.1)          # 2SJ, 2S dJ, 2S Pi, 2S dPi of Fig. 3


def _p(par):
    q = dict(FIG3)
    q.update(par or {})
    return q


def matrices(k, par=None):
    """H_k, Pi_k, dH/dk, dPi/dk of Eqs. (31)-(32), shape (..., 2, 2)."""
    p = _p(par)
    k = np.asarray(k, float)
    c, s = np.cos(k), np.sin(k)

    def mat(A, dA, deriv):
        off = (-A * s - 1j * dA * c) if deriv else (A * c - 1j * dA * s)
        d = 0 * k if deriv else A + 0 * k
        return np.stack([np.stack([d + 0j, off], -1), np.stack([np.conj(off), d + 0j], -1)], -2)
    return mat(p["J"], p["dJ"], False), mat(p["P"], p["dP"], False), mat(p["J"], p["dJ"], True), mat(p["P"], p["dP"], True)


def omega_max(par=None):
    """Top of the two-magnon band, 2 sqrt(J^2 - dJ^2)."""
    p = _p(par)
    return 2 * np.sqrt(p["J"] ** 2 - p["dJ"] ** 2)


def _diag(k, par, T):
    """Para-unitary diagonalization of B H_k: eps (particle first), O -> O~ map, Bose function f(eps)."""
    H, Pi, J1, J2 = matrices(k, par)
    B = np.diag([1.0, -1.0])
    L, V = np.linalg.eig(B @ H)
    o = np.argsort(-L.real, -1)
    L = np.take_along_axis(L.real, o, -1)
    V = np.take_along_axis(V, o[..., None, :], -1)
    nrm = np.einsum("kia,ij,kja->ka", V.conj(), B, V).real
    V = V / np.sqrt(np.abs(nrm))[:, None, :]                    # V^dag B V = B
    Vi = np.linalg.inv(V)
    t = lambda O: Vi @ B @ O @ V
    with np.errstate(over="ignore"):
        f = 1.0 / np.expm1(L / T)
    return L, f, t(J1), t(J2), t(Pi)


def kgrid(Nk):
    """Midpoints of the Brillouin zone [-pi/2, pi/2) of the 2-site cell (length 2)."""
    return -np.pi / 2 + np.pi * (np.arange(Nk) + 0.5) / Nk


def eq19(w, delta, delta2=None, par=None, Nk=4000, T=1e-6, k=None):
    """Eq. (19) at damping delta (first order) and delta2 (second order; the paper: 2 delta), midpoint rule.
    Returns the real part (the imaginary part vanishes)."""
    d2 = 2 * delta if delta2 is None else delta2
    k = kgrid(Nk) if k is None else np.asarray(k, float)
    L, f, J1t, J2t, Pt = _diag(k, par, T)
    eab = L[:, :, None] - L[:, None, :]
    fab = f[:, :, None] - f[:, None, :]
    out = []
    for wi in np.atleast_1d(np.asarray(w, float)):
        tot = 0.0
        for om in (wi, -wi):
            G = fab / (eab + om + 1j * delta)
            s = np.einsum("kab,kba,kab->k", J2t, Pt, G)
            for a in range(2):
                for b in range(2):
                    for c in range(2):
                        s = s + (J1t[:, a, c] * Pt[:, c, b] * Pt[:, b, a] / (L[:, a] - L[:, c] + 1j * d2)
                                 * (fab[:, a, b] / (eab[:, a, b] + om + 1j * delta)
                                    + fab[:, c, b] / (-eab[:, c, b] - om + 1j * delta)))
            tot = tot - np.mean(s) * 0.5                              # int dk/2pi over a zone of length pi
        out.append(float(np.real(tot)))
    return np.array(out)


def eq23_lorentz(w, delta, par=None, Nk=20000, T=1e-6):
    """Resonant part, Eq. (23), with delta(x) -> (delta/pi) / (x^2 + delta^2)."""
    k = kgrid(Nk)
    L, f, J1t, J2t, Pt = _diag(k, par, T)
    dl = lambda x: delta / np.pi / (x ** 2 + delta ** 2)
    out = []
    for wi in np.atleast_1d(np.asarray(w, float)):
        s = 0.0
        for a in range(2):
            for b in range(2):
                if a == b:
                    continue
                fab = f[:, a] - f[:, b]; eab = L[:, a] - L[:, b]
                s = s + np.imag(J2t[:, a, b] * Pt[:, b, a]) * fab * dl(eab - wi)
                for c in range(2):
                    if c == a:
                        continue
                    s = s + np.imag(J1t[:, a, c] * Pt[:, c, b] * Pt[:, b, a]) * fab / (L[:, a] - L[:, c]) * (
                        dl(eab + wi) + dl(eab - wi))
        out.append(float(-2 * np.pi * np.mean(s) * 0.5))
    return np.array(out)


def eq33(w, par=None):
    """Closed form, Eq. (33) with 2S = 1 (zero outside the two-magnon band)."""
    p = _p(par)
    J, dJ, P, dP = p["J"], p["dJ"], p["P"], p["dP"]
    w = np.atleast_1d(np.asarray(w, float))
    rad = 4 * (J ** 2 - dJ ** 2) - w ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        val = -dJ * (J * dP - dJ * P) ** 2 * w / ((J ** 2 - dJ ** 2) ** 2 * np.sqrt(rad))
    return np.where((rad > 0) & (w > 0), val, 0.0)


def experimental_estimate():
    """Sec. V of the paper: NiO-like AFM, eps_ab ~ J ~ 10 meV, Pi/V = 250 uC/m^2, alpha = 2e-4:
    sigma_inj ~ 3e-22 C^2/J; with E ~ 1e4 V/cm, J_s ~ 3e-14 J/cm^2.  Returns (sigma_inj [C^2/J], E [V/m],
    J_s [J/m^2] = sigma E^2)."""
    sigma, E = 3e-22, 1e6
    return sigma, E, sigma * E ** 2
