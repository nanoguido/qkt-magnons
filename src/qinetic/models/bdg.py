"""
Generic assembly of quadratic bosonic Hamiltonians, shared by spins, phonons, quadratic models and hybrids.

Real-space blocks are dictionaries {R: (n, n) array}, R = (n1, n2) the cell offset:
    H2 = sum_k [ a^dag M(k) a + (1/2)(a^dag P(k) a^dag^T + h.c.) ],   M(k) = sum_R M(R) e^{i k.R}, same for P.
"""
import numpy as np


def accumulate(D, n, R, i, j, v):
    """D[R][i, j] += v, creating the (n, n) block of offset R if needed (i, j may be slices)."""
    if R not in D:
        D[R] = np.zeros((n, n), complex)
    D[R][i, j] += v


def check_hermitian(blocks, what="Hamiltonian", atol=1e-12):
    """H(R)^dag = H(-R) for every offset (internal consistency of an assembled model)."""
    for R, X in blocks.items():
        mR = (-R[0], -R[1])
        if mR not in blocks or not np.allclose(X.conj().T, blocks[mR], atol=atol):
            raise RuntimeError(f"{what} is not Hermitian (internal error)")


def bloch(Rs, mats, lat):
    """H(k) = sum_R H(R) e^{i k.R} for the offsets Rs and blocks mats (k: array (..., 2))."""
    nvec = np.array(Rs, float)
    Rcart = nvec[:, :1] * lat.a1 + nvec[:, 1:] * lat.a2

    def H(k):
        ph = np.exp(1j * np.einsum("...i,ri->...r", k, Rcart))
        return np.einsum("...r,rab->...ab", ph, mats)
    return H


def assemble(M, P, n, lat):
    """BdG blocks H(R) = [[M(R), P(R)], [P(-R)^dag, M(-R)^T]] (pairing symmetrized, P(k) = P(-k)^T), checked
    Hermitian.  Returns (offsets, blocks, H(k))."""
    Rs = set(M) | set(P) | {(-R[0], -R[1]) for R in list(M) + list(P)}
    Z = np.zeros((n, n), complex)
    Ps = {R: 0.5 * (P.get(R, Z) + P.get((-R[0], -R[1]), Z).T) for R in Rs}
    Hb = {}
    for R in Rs:
        mR = (-R[0], -R[1])
        Hb[R] = np.block([[M.get(R, Z), Ps[R]], [Ps[mR].conj().T, M.get(mR, Z).T]])
    check_hermitian(Hb, "BdG Hamiltonian")
    Rs = sorted(Rs)
    mats = np.array([Hb[R] for R in Rs])
    return Rs, mats, bloch(Rs, mats, lat)


def assemble_fermion(M, P, n, lat):
    """Fermionic BdG blocks in the basis Psi_k = (c_k, c^dag_-k),  H = (1/2) sum_k Psi^dag H_BdG(k) Psi + const:
        H(R) = [[h(R), D(R)], [D(-R)^dag, -h(-R)^T]],   D antisymmetric: D(k) = -D(-k)^T
    P holds sum P_ij(R) c^dag_i c^dag_j(R), each bond entered twice (Delta at (R, i, j), -Delta at (-R, j, i)), so
    sum c^dag P c^dag = 2 Delta c^dag_i c^dag_j(R) and D = P (antisymmetrized here once more for safety).
    Particle-hole symmetry tau_x H(k)^* tau_x = -H(-k) holds by construction.  Returns (offsets, blocks, H(k))."""
    Rs = set(M) | set(P) | {(-R[0], -R[1]) for R in list(M) + list(P)}
    Z = np.zeros((n, n), complex)
    D = {R: 0.5 * (P.get(R, Z) - P.get((-R[0], -R[1]), Z).T) for R in Rs}
    Hb = {}
    for R in Rs:
        mR = (-R[0], -R[1])
        Hb[R] = np.block([[M.get(R, Z), D[R]], [D[mR].conj().T, -M.get(mR, Z).T]])
    check_hermitian(Hb, "fermionic BdG Hamiltonian")
    Rs = sorted(Rs)
    mats = np.array([Hb[R] for R in Rs])
    return Rs, mats, bloch(Rs, mats, lat)
