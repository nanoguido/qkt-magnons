"""
Formulas of other works, evaluated on the same magnon bands, to compare with this package.

  * kuwabara_nasu : intrinsic nonlinear thermal Hall conductivity of A. Kuwabara and J. Nasu,
                    Phys. Rev. B 114, 105107 (2026), Eqs. (89)-(91): kappa^TBCP, kappa^QM, kappa^disp.
                    The state is the local equilibrium f_eq(T(x)) without dynamics.
  * varshney_intrinsic : the tau^0 term of the quantum kinetic theory of S. Varshney et al., Phys. Rev. B 108,
                    165412 (2023): Luttinger's potential as a force, their source ordering, order n relaxing at
                    n/tau (adiabatic switching), response of the state only.

Both are returned PER UNIT AREA (as in those papers), with hbar = k_B = 1, as arrays [i, j, l] for
j_i = kappa_{i;jl} d_jT d_lT in their sign convention; responses.py works per unit cell with j = -kappa (dT)^2.
Number-conserving magnets only (ferromagnets: every band has eta = +1).
"""
import itertools
import numpy as np
from ..engines.kinetic import _c2

from ..engines import responses as R


def c2(n):
    """c_2[n] = (1 + n) ln^2((1 + n)/n) - ln^2 n - 2 Li_2(-n)  (Li_2(-n) = spence(1 + n) in scipy); -> 0 as n -> 0
    (the engine's own implementation, which handles n = 0 when E/T exceeds the float range)."""
    return _c2(n)


def _band_geometry(g):
    """Band energies eps_n, quantum metric G_n,ij = sum_m Re[r^i_nm r^j_mn] and thermal Berry-connection
    polarizability Gt_n,ij = sum_m (eps_n + eps_m)/(eps_m - eps_n) Re[r^i_nm r^j_mn] (for two bands,
    Gt_- = -Gt_+ = 2 h0 G / (eps_+ - eps_-), Eq. (88) of Kuwabara and Nasu)."""
    L = g.L
    if np.any(L <= 0):
        raise ValueError("literature formulas: number-conserving magnets only (all bands eta = +1)")
    off = g.offmask; ie = np.where(off, 1j * g.Lqp, 1.0)
    r = [np.where(off, g.to_qp(g.V[a]) / ie, 0) for a in (0, 1)]
    sw = lambda X: np.swapaxes(X, -1, -2)
    Q = {(i, j): np.real(r[i] * sw(r[j])) for i in (0, 1) for j in (0, 1)}            # [n, m]
    w = np.where(off, (L[..., :, None] + L[..., None, :]) / np.where(off, L[..., None, :] - L[..., :, None], 1.0), 0)
    G = {k: np.sum(np.where(off, v, 0), -1) for k, v in Q.items()}
    Gt = {k: np.sum(w * v, -1) for k, v in Q.items()}
    return L, G, Gt


def kuwabara_nasu(g, T):
    """Eqs. (89)-(91) of Kuwabara and Nasu: dict TBCP, QM, disp, total, each an array [i, j, l] per unit area."""
    L, G, Gt = _band_geometry(g)
    x = L / T; nb = 1 / np.expm1(x)
    n1 = -nb * (nb + 1) / T                                           # d n_B / d eps  (e^x n_B = n_B + 1:
    n2 = nb * (nb + 1) * (2 * nb + 1) / T ** 2                        # d^2 n_B / d eps^2   finite at large x)
    C2 = c2(nb)
    mean = lambda X: float(np.sum(X)) * g.meas                        # (1/V) sum_k = int d^2k/(2 pi)^2
    out = {k: np.zeros((2, 2, 2)) for k in ("TBCP", "QM", "disp")}
    de = [g.dk(L, a) for a in (0, 1)]
    for i, j, l in itertools.product((0, 1), repeat=3):
        out["TBCP"][i, j, l] = mean((g.dk(L * Gt[i, l], j) - g.dk(L * Gt[j, l], i)) / L * C2)
        dG = g.dk(G[j, l], i)
        out["QM"][i, j, l] = mean((2 * de[i] / L * G[j, l] + 2.5 * dG) * C2 - L ** 3 / (2 * T ** 2) * dG * n1)
        d3 = g.dk(g.dk(de[i], j), l)
        out["disp"][i, j, l] = mean(L ** 2 * d3 * (L * n2 - n1) / T ** 2) / 24
    out["total"] = out["TBCP"] + out["QM"] + out["disp"]
    return out


def varshney_intrinsic(g, T):
    """tau^0 heat response of Varshney et al. (force, their ordering, adiabatic switching, state only), per unit
    area, in the convention j_i = kappa_{i;jl} d_jT d_lT."""
    k = R.second_order(g, T, "heat", "force", transport=False, relaxation="adiabatic", ordering="varshney")[0]
    return -k / g.cell_area


def ours_intrinsic(g, T):
    """This package's transport kappa^(0) (statistical drive) and the current j^W of the local equilibrium alone,
    per unit area, in the same convention as above (for direct comparison)."""
    A = g.cell_area
    k0 = R.second_order(g, T, "heat", "gradient")[0]
    W = -A * R.moyal_tensor(g, T, "heat")
    return dict(kappa0=-k0 / A, jW=-W / A)
