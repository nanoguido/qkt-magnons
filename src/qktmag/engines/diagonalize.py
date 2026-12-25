"""
Diagonalization of quadratic Hamiltonians.

Bosons: Colpa's para-unitary diagonalization of a positive H with metric eta, K = eta H = T diag(L) T^-1,
T^dag eta T = eta.  colpa_grid works on a k grid (stack of matrices) with an ordering and a resolution of degenerate
bands; colpa is the single-matrix version used in real space (ascending eigenvalues).
Fermions (next version): unitary diagonalization (metric 1).
"""
import numpy as np


def colpa_grid(H, eta, Q=None):
    """Colpa's diagonalisation of a positive H(k) on a grid: K = eta H = T diag(L) T^-1 (Ti = T^-1).
    Normalization: T = C^-1 U, so T^dag H T = 1 and T^dag eta T = diag(1/L) -- NOT the para-unitary T^dag eta T = eta.
    The engines only use T together with Ti, which is normalization free; Bogoliubov amplitudes (structure
    factors, matrix elements) need the columns rescaled by sqrt(|L|) (see experiments.neutron).
    Order: particles first, by decreasing signed energy (as the eig branch).
    Q (optional, a conserved charge commuting with K, e.g. eta S^z of a collinear order): degenerate bands are
    resolved into eigenstates of Q (X = C Q C^-1 commutes with W, so W + delta X has the common eigenvectors and the
    energies are recomputed from W without any shift)."""
    Hh = 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))
    try:
        C = np.conj(np.swapaxes(np.linalg.cholesky(Hh), -1, -2))     # H = C^dag C
    except np.linalg.LinAlgError:
        raise np.linalg.LinAlgError("H(k) is not positive definite on the grid (zero or negative magnon energies): "
                                    "unstable order, or Goldstone modes at a grid point (use a shifted grid)")
    W = (C * eta[None, :]) @ np.conj(np.swapaxes(C, -1, -2))
    W = 0.5 * (W + np.conj(np.swapaxes(W, -1, -2)))
    if Q is not None:
        X = C @ Q @ np.linalg.inv(C)
        X = 0.5 * (X + np.conj(np.swapaxes(X, -1, -2)))
        comm = np.max(np.abs(W @ X - X @ W))
        if comm < 1e-9 * max(1.0, np.max(np.abs(W))):
            _, U = np.linalg.eigh(W + 1e-4 * X)
            L = np.real(np.einsum("...ji,...jk,...ki->...i", np.conj(U), W, U))
        else:
            L, U = np.linalg.eigh(W)
    else:
        L, U = np.linalg.eigh(W)
    order = np.argsort(-L, axis=-1)
    L = np.take_along_axis(L, order, -1)
    U = np.take_along_axis(U, order[..., None, :], -1)
    T = np.linalg.solve(C, U)
    Ti = np.conj(np.swapaxes(U, -1, -2)) @ C
    return L, T, Ti


_colpa = colpa_grid


def colpa(H, eta):
    """K = eta H = T diag(L) T^-1 with H > 0 (stable magnet), one matrix.  Returns L (ascending), T, Ti."""
    Lc = np.linalg.cholesky(0.5 * (H + H.conj().T))
    C = Lc.conj().T
    Wm = (C * eta[None, :]) @ C.conj().T
    L, U = np.linalg.eigh(0.5 * (Wm + Wm.conj().T))
    T = np.linalg.solve(C, U)
    Ti = U.conj().T @ C
    return L, T, Ti
