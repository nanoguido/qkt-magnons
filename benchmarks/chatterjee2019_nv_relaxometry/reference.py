"""
NV / spin-qubit relaxation above a 2D magnet: closed forms (SI units; no package code).

Chatterjee, Rodriguez-Nieva, Demler, PRB 99, 104425 (2019):
  Eq. (8)   1/T1 = mu0^2 muB^4 / (8 a^2) coth(w/2T) int d^2q/(2pi)^2 e^{-2qd} q^2 [C''_{-+} + C''_{+-} + 4 C''_{zz}]
  Eq. (15)  C''_{+-}(q, w) = delta(w - eps_q),  eps_q = q^2 / 2m,  m = 2 / (3 J_H a^2)         (spin-1/2 FM)
  Eq. (16)  1/T1 = mu0^2 muB^4 w coth(w/2T) e^{-2 q_w d} / (36 pi a^6 J_H^2),  q_w = sqrt(4 w / 3 J_H) / a
            (hbar = 1; in SI the combination mu0 muB^2 / a^3 is an energy and w is an angular frequency)
  Neel AFM (text below Eq. 16): 1/T1 ~ w^4 coth(w/2T) e^{-2 q_w d} / J_H^2, q_w ~ w / (J_H a).

Closed forms derived here with the conventions of experiments/nv_relaxometry.py (spin-1 NV, axis z, golden rule,
relaxation rate = (Gamma_abs + Gamma_em)/2, magnet moments g muB S, n_s spins per area); see the module docstring:
  quadratic FM band eps = hbar(w_gap + A q^2), weight sum_b S^bb = S per spin at small q:
      Gamma = gamma^2 mu0^2 g^2 muB^2 n_s S (w - w_gap) coth(hbar w/2kT) e^{-2 q_w h} / (64 A^2),  q_w = sqrt((w - w_gap)/A)
  linear AFM band eps = hbar c q, transverse weight S q a / (2 sqrt2) per spin (both modes, honeycomb, a = NN distance):
      Gamma = (gamma^2/4) coth n_s (mu0 g muB/2)^2 (S a/(4 sqrt2)) q_w^4 e^{-2 q_w h} / c,  q_w = w / c
For a spin-1/2 qubit with H = muB sigma.B (Chatterjee et al.) the rate is the spin-1 rate with gamma = 2 muB/hbar,
divided by 2 (matrix element of sigma^+ vs S^+ of spin 1).
"""
import numpy as np

MU0 = 1.25663706212e-6
MU_B = 9.2740100783e-24
HBAR = 1.054571817e-34
K_B = 1.380649e-23


def coth_factor(w, T):
    x = HBAR * w / (2 * K_B * T)
    return 1.0 / np.tanh(x)


def eq16(w, T, d, J_H, a):
    """Chatterjee et al. Eq. (16) in SI: w (rad/s), T (K), d (m), J_H (J), a (m)."""
    q_w = np.sqrt(4 * HBAR * w / (3 * J_H)) / a
    Edip = MU0 * MU_B ** 2 / a ** 3
    return Edip ** 2 * w * coth_factor(w, T) * np.exp(-2 * q_w * d) / (36 * np.pi * J_H ** 2)


def fm_closed(w, T, h, A, n_s, S, gamma, g=2.0, w_gap=0.0):
    q_w = np.sqrt((w - w_gap) / A)
    return (gamma ** 2 * MU0 ** 2 * g ** 2 * MU_B ** 2 * n_s * S * (w - w_gap) * coth_factor(w, T)
            * np.exp(-2 * q_w * h) / (64 * A ** 2))


def afm_closed(w, T, h, c, n_s, S, a, gamma, g=2.0):
    q_w = w / c
    return ((gamma ** 2 / 4) * coth_factor(w, T) * n_s * (MU0 * g * MU_B / 2) ** 2 * (S * a / (4 * np.sqrt(2)))
            * q_w ** 4 * np.exp(-2 * q_w * h) / c)


def fm_form(w, T, d, A):
    """Scale-free form of Eq. (16): w coth(w/2T) e^{-2 q_w d}."""
    return w * coth_factor(w, T) * np.exp(-2 * np.sqrt(w / A) * d)


def afm_form(w, T, d, c):
    """Scale-free AFM law of the paper: w^4 coth(w/2T) e^{-2 q_w d}."""
    return w ** 4 * coth_factor(w, T) * np.exp(-2 * (w / c) * d)
