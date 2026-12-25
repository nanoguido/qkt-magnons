"""
Inelastic neutron scattering: the linear-spin-wave dynamical structure factor S^{ab}(q, omega) and the unpolarized
magnetic cross section, for collinear and non-collinear orders (local frames of models/spins/noncollinear.py).

Definitions (per spin, hbar = k_B = 1, energies in the model unit, lengths in the lattice unit)
-----------------------------------------------------------------------------------------------
    S^a_q = sum_i e^{i q.r_i} S^a_i                (creates crystal momentum q; r_i = R + r_alpha, physical positions)

    S^{ab}(q, omega) = (1/N_s) sum_{m,n} p_m <m|(S^a_q)^dag|n> <n|S^b_q|m> delta(omega - E_n + E_m)
                     = (1/(2 pi N_s)) int dt e^{i omega t} <(S^a_q)^dag(t) S^b_q(0)>

omega > 0 is energy given to the magnet (neutron energy loss).  With this definition
    S^{ba}(-q, -omega) = exp(-omega/T) S^{ab}(q, omega)                (detailed balance)
and the unpolarized cross section (Squires; Toth and Lake, J. Phys.: Condens. Matter 27, 166002 (2015)) is

    d^2 sigma / dOmega dE  =  (gamma r_0 / 2)^2 (k_f / k_i) g^2 |F(|Q|)|^2 sum_ab (delta_ab - Qh_a Qh_b) S^{ab}(q, omega),

returned here without the constant (gamma r_0 / 2)^2 g^2 and without k_f / k_i (set-up dependent): the intensity
I(Q, omega) = |F(|Q|)|^2 sum_ab (delta_ab - Qh_a Qh_b) Re S^{ab}(q, omega).  For a 2D magnet Q = (q_x, q_y, q_z):
S depends on the in-plane q only; q_z enters the polarization factor and the form factor.

Linear spin waves (one-magnon part)
-----------------------------------
At site alpha the local triad {e^1, e^2, e^3} (e^3 along the ordered moment, e^{+-} = e^1 +- i e^2) is the one of the
BdG builder.  To linear order in the Holstein-Primakoff bosons

    delta S_{alpha R} = sqrt(S/2) [ e^-_alpha a_{alpha R} + e^+_alpha a^dag_{alpha R} ],

and with a_{alpha R} = N^{-1/2} sum_k e^{i k.R} a_{alpha k} and Psi_q = (a_q, a^dag_{-q}):

    delta S^b_q = sqrt(N S/2) Psi_q^dag u^b(q),   u^b_alpha(q) = e^{i q.r_alpha} (e^+_alpha)_b,
                                                 u^b_{n+alpha}(q) = e^{i q.r_alpha} (e^-_alpha)_b .

Colpa: Psi_q = T(q) Phi_q, K = eta H = T diag(L) T^-1, T^dag eta T = eta, L_mu signed (particles L > 0 first).
With w^b(q) = T(q)^dag u^b(q):

    S^{ab}(q, omega) = sum_mu  W^{ab}_mu(q) delta(omega - L_mu(q)),
    W^{ab}_mu = (S / 2n) eta_mu conj(w^a_mu) w^b_mu f_mu,       f_mu = 1 + n_B(L_mu - mu_m)   (particles, creation)
                                                                f_mu = -n_B(-L_mu - mu_m)      (holes, annihilation)

(n sites per magnetic cell, n_B the Bose function, mu_m an optional magnon chemical potential).  The spectral weight
A^{ab}_mu = (S/2n) eta_mu conj(w^a_mu) w^b_mu does not depend on T.

Exact LSWT identities used as tests
    one-magnon total-moment sum rule  <sum_b int d omega S^{bb}>_q = S (1 + 2 <n>)   (q averaged over a zone that
                                       contains every e^{i q.(r_alpha - r_beta)} phase: an extended zone)
    first moment   int omega [S^{aa}(q, omega) + S^{aa}(-q, omega)] d omega = (S/2n) u^a(q)^dag eta H(q) eta u^a(q)
                   (independent of T and of the diagonalization)
    ferromagnet    sum_{b = x, y} S^{bb} = S delta(omega - eps_q) at T = 0, i.e. S^{-+} = 2S delta(omega - eps_q).
The longitudinal two-magnon continuum and the elastic (Bragg) part are not included.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..engines.diagonalize import colpa_grid
from ..models.spins.noncollinear import spherical


# ------------------------------------------------------------------ magnetic form factors
# Dipole approximation F(Q) = <j0(s)> = A exp(-a s^2) + B exp(-b s^2) + C exp(-c s^2) + D, s = |Q| / (4 pi) in 1/Angstrom.
# Coefficients (A, a, B, b, C, c, D) from the Neutron Data Booklet (Brown, International Tables C, 4.4.5), as tabulated
# in SpinW (dat_files/magion.dat).
FORM_FACTOR_J0 = {
    "Cr3+": (-0.3094, 0.0274, 0.3680, 17.0355, 0.6559, 6.5236, 0.2856),
    "Cr2+": (1.2024, -0.0055, 0.4158, 20.5475, 0.6032, 6.9560, -1.2218),
    "Mn2+": (0.4220, 17.6840, 0.5948, 6.0050, 0.0043, -0.6090, -0.0219),
    "Mn3+": (0.4198, 14.2829, 0.6054, 5.4689, 0.9241, -0.0088, -0.9498),
    "Mn4+": (0.3760, 12.5661, 0.6602, 5.1329, -0.0372, 0.5630, 0.0011),
    "Fe2+": (0.0263, 34.9597, 0.3668, 15.9435, 0.6188, 5.5935, -0.0119),
    "Fe3+": (0.3972, 13.2442, 0.6295, 4.9034, -0.0314, 0.3496, 0.0044),
    "Co2+": (0.4332, 14.3553, 0.5857, 4.6077, -0.0382, 0.1338, 0.0179),
    "Ni2+": (0.0163, 35.8826, 0.3916, 13.2233, 0.6052, 4.3388, -0.0133),
    "Cu2+": (0.0232, 34.9686, 0.4023, 11.5640, 0.5882, 3.8428, -0.0137),
    "V2+": (0.4085, 23.8526, 0.6091, 8.2456, -0.1676, 0.0415, 0.1496),
}


def form_factor(Q, ion=None, coefficients=None):
    """Magnetic form factor F(|Q|) in the dipole approximation, <j0> only (|Q| in 1/Angstrom).
    ion: key of FORM_FACTOR_J0, or coefficients = (A, a, B, b, C, c, D).  Neither: F = 1."""
    Q = np.asarray(Q, float)
    if ion is None and coefficients is None:
        return np.ones_like(Q)
    A, a, B, b, C, c, D = FORM_FACTOR_J0[ion] if coefficients is None else coefficients
    s2 = (Q / (4 * np.pi)) ** 2
    return A * np.exp(-a * s2) + B * np.exp(-b * s2) + C * np.exp(-c * s2) + D


# ------------------------------------------------------------------ energy resolution
def gaussian(x, fwhm):
    """Unit-area Gaussian of full width at half maximum fwhm."""
    sig = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return np.exp(-0.5 * (x / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)


def lorentzian(x, fwhm):
    """Unit-area Lorentzian of full width at half maximum fwhm (half width gamma = fwhm / 2)."""
    g = 0.5 * fwhm
    return (g / np.pi) / (x ** 2 + g ** 2)


RESOLUTION = {"gaussian": gaussian, "lorentzian": lorentzian}


def bose(x, T):
    """n_B(x) = 1 / (exp(x/T) - 1); T <= 0 gives 0 for x > 0 (and -1 for x < 0)."""
    x = np.asarray(x, float)
    if T <= 0:
        return np.where(x > 0, 0.0, -1.0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return 1.0 / np.expm1(x / T)


# ------------------------------------------------------------------ modes
@dataclass
class Modes:
    """One-magnon modes at the momenta q (M, 2):
    energies : (M, 2n) signed energies L_mu (particles first, L > 0; holes L < 0)
    spectral : (M, 2n, 3, 3) A^{ab}_mu = (S/2n) eta_mu conj(w^a) w^b  (T independent)
    weights  : (M, 2n, 3, 3) W^{ab}_mu = A^{ab}_mu f_mu (thermal factor included; holes vanish at T = 0)
    ok       : (M,) False where H(q) is not positive definite (Goldstone point, unstable order): weights 0
    """
    q: np.ndarray
    energies: np.ndarray
    spectral: np.ndarray
    weights: np.ndarray
    ok: np.ndarray
    T: float = 0.0
    mu: float = 0.0


def _check_model(model):
    if not model.get("bdg", False) or model.get("directions") is None or model.get("classical") is None:
        raise ValueError("the structure factor needs a spin model in the BdG basis (built by "
                         "models/spins/noncollinear.build_model); for a collinear TOML input set [model] bdg = true")


def _colpa_safe(H, eta):
    """Para-unitary Colpa on a stack: K = eta H = T diag(L) T^-1 with T^dag eta T = eta (the engine's colpa_grid
    returns T with T^dag eta T = diag(1/L), i.e. T^dag H T = 1; the columns are rescaled by sqrt|L| here).
    Points where H is not positive definite are returned with ok = False (and T = 0)."""
    M, d = H.shape[0], H.shape[-1]
    try:
        L, T, _ = colpa_grid(H, eta)
        return L, T * np.sqrt(np.abs(L))[:, None, :], np.ones(M, bool)
    except np.linalg.LinAlgError:
        L = np.zeros((M, d)); T = np.zeros((M, d, d), complex); ok = np.zeros(M, bool)
        for i in range(M):
            try:
                Li, Ti, _ = colpa_grid(H[i:i + 1], eta)
                L[i], T[i], ok[i] = Li[0], Ti[0] * np.sqrt(np.abs(Li[0]))[None, :], True
            except np.linalg.LinAlgError:
                pass
        return L, T, ok


def spin_vertices(model, q):
    """u^b(q) (M, 2n, 3): delta S^b_q = sqrt(N S/2) Psi_q^dag u^b(q) (see the module docstring)."""
    dirs = np.asarray(model["directions"], float)
    n = len(dirs)
    nv = np.array([spherical(d) for d in dirs])             # (n, 3 [a], 3 [cart]); n^1 = e^-/sqrt2, n^2 = e^+/sqrt2
    e_minus, e_plus = np.sqrt(2) * nv[:, 0, :], np.sqrt(2) * nv[:, 1, :]
    r = np.asarray(model["pos"], float)[:n]
    ph = np.exp(1j * np.asarray(q, float) @ r.T)          # (M, n)
    u = np.empty((len(ph), 2 * n, 3), complex)
    u[:, :n, :] = ph[:, :, None] * e_plus[None]
    u[:, n:, :] = ph[:, :, None] * e_minus[None]
    return u


def lswt_modes(model, q, T=0.0, mu=0.0):
    """One-magnon energies and structure-factor weights at the in-plane momenta q (M, 2) or (M, 3) (q_z ignored).
    T: temperature (energy units); mu: magnon chemical potential (all bands; mu below the band bottom)."""
    _check_model(model)
    q = np.atleast_2d(np.asarray(q, float))[:, :2]
    S = float(model["classical"]["S"])
    eta = np.diag(np.asarray(model["metric"], float))
    n2 = len(eta); n = n2 // 2
    L, Tm, ok = _colpa_safe(model["H"](q), eta)
    w = np.einsum("mji,mjb->mib", np.conj(Tm), spin_vertices(model, q))      # w = T^dag u  (M, 2n, 3)
    A = (S / n2) * eta[None, :, None, None] * np.conj(w)[..., :, None] * w[..., None, :]
    f = np.empty_like(L)
    f[:, :n] = 1.0 + bose(L[:, :n] - mu, T)
    f[:, n:] = -bose(-L[:, n:] - mu, T)
    W = A * f[..., None, None]
    A[~ok] = 0.0; W[~ok] = 0.0
    return Modes(q=q, energies=L, spectral=A, weights=W, ok=ok, T=T, mu=mu)


# ------------------------------------------------------------------ S(q, omega)
def structure_factor(model, q, omega, T=0.0, fwhm=0.05, shape="gaussian", mu=0.0, thermal="mode", modes=None):
    """S^{ab}(q, omega) (M, n_omega, 3, 3), complex Hermitian in (a, b), per spin and per energy unit.
    Every delta(omega - L_mu) is replaced by a unit-area line of width fwhm (shape 'gaussian' or 'lorentzian'):
        thermal = 'mode' : sum_mu W_mu R(omega - L_mu)                (thermal factor at the mode energy)
        thermal = 'omega': f(omega) sum_mu A_mu R(omega - L_mu),  f = 1 + n_B(omega - mu sgn omega)
                           (detailed balance exact also for the broadened lines; the form for damped magnons)."""
    md = lswt_modes(model, q, T, mu) if modes is None else modes
    om = np.atleast_1d(np.asarray(omega, float))
    R = RESOLUTION[shape](om[None, :, None] - md.energies[:, None, :], fwhm)     # (M, n_omega, 2n)
    if thermal == "mode":
        return np.einsum("mwk,mkab->mwab", R, md.weights)
    if thermal == "omega":
        oms = np.where(om == 0, 1e-9 * fwhm, om)                      # f diverges at omega = 0 (chi'' -> 0)
        fw = 1.0 + bose(oms - mu * np.sign(oms), T)
        return fw[None, :, None, None] * np.einsum("mwk,mkab->mwab", R, md.spectral)
    raise ValueError("thermal: 'mode' or 'omega'")


def polarization_factor(Q):
    """delta_ab - Qh_a Qh_b for Q (M, 2) or (M, 3) (missing q_z = 0); Q = 0 gives (2/3) delta (powder-like average)."""
    Q = np.atleast_2d(np.asarray(Q, float))
    if Q.shape[1] == 2:
        Q = np.hstack([Q, np.zeros((len(Q), 1))])
    nq = np.linalg.norm(Q, axis=1)
    Qh = np.where(nq[:, None] > 0, Q / np.where(nq > 0, nq, 1.0)[:, None], 0.0)
    P = np.eye(3)[None] - Qh[:, :, None] * Qh[:, None, :]
    P[nq == 0] = (2.0 / 3.0) * np.eye(3)
    return P


def intensity(model, Q, omega, T=0.0, fwhm=0.05, shape="gaussian", ion=None, ff_coefficients=None, mu=0.0,
              thermal="mode", length_unit_angstrom=1.0):
    """Unpolarized neutron intensity I(Q, omega) = |F(|Q|)|^2 sum_ab (delta_ab - Qh_a Qh_b) Re S^{ab}(q, omega)
    (M, n_omega).  Q (M, 2) or (M, 3) in inverse lattice units; length_unit_angstrom converts |Q| to 1/Angstrom for
    the form factor (1 if the lattice is given in Angstrom)."""
    Q = np.atleast_2d(np.asarray(Q, float))
    Sab = structure_factor(model, Q[:, :2], omega, T, fwhm, shape, mu, thermal)
    P = polarization_factor(Q)
    F = form_factor(np.linalg.norm(Q, axis=1) / length_unit_angstrom, ion, ff_coefficients)
    return (np.abs(F) ** 2)[:, None] * np.einsum("mab,mwab->mw", P, Sab.real)


def mode_intensities(model, Q, T=0.0, ion=None, ff_coefficients=None, mu=0.0, length_unit_angstrom=1.0):
    """Energies (M, 2n) and unbroadened neutron weights (M, 2n) of every mode (polarization factor and |F|^2)."""
    Q = np.atleast_2d(np.asarray(Q, float))
    md = lswt_modes(model, Q[:, :2], T, mu)
    P = polarization_factor(Q)
    F = form_factor(np.linalg.norm(Q, axis=1) / length_unit_angstrom, ion, ff_coefficients)
    return md.energies, (np.abs(F) ** 2)[:, None] * np.einsum("mab,mkab->mk", P, md.weights.real)


# ------------------------------------------------------------------ paths and cuts
def k_path(points, n=100):
    """Straight segments through Cartesian points (list of 2- or 3-vectors).  Returns q (M, d), the path length x (M,)
    and the tick positions of the points."""
    P = np.asarray(points, float)
    qs, xs, ticks, x0 = [], [], [0.0], 0.0
    for a, b in zip(P[:-1], P[1:]):
        t = np.linspace(0.0, 1.0, n, endpoint=False)
        qs.append(a + t[:, None] * (b - a))
        xs.append(x0 + t * np.linalg.norm(b - a))
        x0 += np.linalg.norm(b - a); ticks.append(x0)
    qs.append(P[-1:]); xs.append(np.array([x0]))
    return np.vstack(qs), np.concatenate(xs), np.array(ticks)


def spectrum_along_path(model, points, omega, n=100, **kw):
    """Intensity map along a path: returns (x, ticks, omega, I (M, n_omega)); kw as in intensity()."""
    q, x, ticks = k_path(points, n)
    return x, ticks, np.asarray(omega, float), intensity(model, q, omega, **kw)


def constant_energy_cut(model, E, qx, qy, qz=0.0, **kw):
    """Intensity at energy transfer E on the in-plane grid qx x qy (1-D arrays); returns I (len(qx), len(qy))."""
    QX, QY = np.meshgrid(np.asarray(qx, float), np.asarray(qy, float), indexing="ij")
    Q = np.stack([QX.ravel(), QY.ravel(), np.full(QX.size, float(qz))], 1)
    return intensity(model, Q, [E], **kw)[:, 0].reshape(QX.shape)


# ------------------------------------------------------------------ sum rules and moments
def extended_zone_grid(lattice, N=24, M=6, shift=0.5):
    """q points on an (N M) x (N M) grid of the extended zone M b1 x M b2 (M a common multiple of the denominators of
    the fractional basis coordinates, e.g. 6 covers halves and thirds): the zone average of e^{i q.(r_alpha - r_beta)}
    then vanishes for alpha != beta, as the local sum rule needs."""
    u = (np.arange(N * M) + shift) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    return (U[..., None] * lattice.b1 + V[..., None] * lattice.b2).reshape(-1, 2)


def mean_occupation(model, q, T=0.0):
    """<a^dag_alpha a_alpha> averaged over the momenta q and the sites: the LSWT moment reduction Delta S
    (T = 0: zero-point; T > 0: plus the thermal part).  From <Psi Psi^dag> = T diag(1 + n_B, n_B) T^dag."""
    _check_model(model)
    q = np.atleast_2d(np.asarray(q, float))[:, :2]
    eta = np.diag(np.asarray(model["metric"], float)); n = len(eta) // 2
    L, Tm, ok = _colpa_safe(model["H"](q), eta)
    occ = np.empty_like(L)
    occ[:, :n] = 1.0 + bose(L[:, :n], T)
    occ[:, n:] = bose(-L[:, n:], T)
    hole = np.einsum("mik,mk,mik->mi", Tm[:, n:, :], occ, np.conj(Tm[:, n:, :])).real    # <a^dag_{-q} a_{-q}>
    return float(np.mean(hole[ok]))


def one_magnon_total_weight(model, q, T=0.0):
    """sum_b int d omega S^{bb}(q, omega), averaged over q: equals S (1 + 2 <n>) on an extended-zone grid."""
    md = lswt_modes(model, q, T)
    tot = np.einsum("mkbb->m", md.weights.real)
    return float(np.mean(tot[md.ok]))


def first_moment(model, q, a):
    """Both sides of the first-moment identity for the Cartesian component a (0, 1, 2) at the momenta q (M, 2):
    returns (lhs, rhs) with lhs = int omega [S^{aa}(q) + S^{aa}(-q)] d omega (from the modes, T = 0) and
    rhs = (S/2n) u^a(q)^dag eta H(q) eta u^a(q)."""
    q = np.atleast_2d(np.asarray(q, float))[:, :2]
    S = float(model["classical"]["S"])
    eta = np.diag(np.asarray(model["metric"], float))
    lhs = np.zeros(len(q))
    for s in (1.0, -1.0):
        md = lswt_modes(model, s * q, 0.0)
        lhs += np.sum(md.energies * md.weights[..., a, a].real, axis=1)
    u = spin_vertices(model, q)[..., a]
    H = model["H"](q)
    rhs = (S / len(eta)) * np.einsum("mi,i,mij,j,mj->m", np.conj(u), eta, H, eta, u).real
    return lhs, rhs
