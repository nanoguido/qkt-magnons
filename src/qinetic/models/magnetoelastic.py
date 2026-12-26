"""
Magnon-phonon hybrid model: spin waves and lattice vibrations coupled by a magnetoelastic term linear in both.

    H = H_magnon + H_phonon + sum_{(i, j, R)} dS_i^T Lambda_ij(R) u_j(R)

dS_i is the transverse spin fluctuation of site i about its ordered direction n_i and u_j(R) the displacement of
atom j in cell R.  To bilinear order (Holstein-Primakoff in the local frame of every spin, as in noncollinear.py;
phonons in the (b, b^dag) basis of phonons.py):

    dS_i = sqrt(S) (n^1_i a_i + n^2_i a_i^dag),   n^1 = (e1 - i e2)/sqrt2,  n^2 = (e1 + i e2)/sqrt2,
    u_{j alpha} = (b_{j alpha} + b^dag_{j alpha}) / sqrt(2 w0 m_j),

so the coupling adds to the normal and pairing blocks of the joint basis (a, b, a^dag, b^dag)

    a^dag_i b_{j alpha}(R) :  c_alpha = sqrt(S) (n^2_i . Lambda)_alpha / sqrt(2 w0 m_j)       (M block, and its h.c.)
    a^dag_i b^dag_{j alpha}(R) : the same c_alpha                                              (P block)

The metric is diag(1, ..., -1, ...) on the joint basis: the para-unitary engine treats the hybrid as one boson
(magnon polarons).  The term linear in u alone, (S n_i)^T Lambda u_j, is a static force: the lattice is assumed to
be relaxed (equilibrium positions), so it is dropped.  S^z is no longer conserved by itself (spin angular momentum
is exchanged with the lattice); the spin charge is kept as a tracked density on the magnon components.

Examples of Lambda: the single-ion magnetostriction of Go, Kim and Lee, PRL 123, 107201 (2019) (square-lattice
ferromagnet, kappa (S^x S^z + S^z S^x) d_x u_z + (y)), discretized on the bonds to the neighbours of site i.
"""
import numpy as np

from .model import QuadraticModel, Species
from .spins.noncollinear import _bloch, spherical


def _blocks(model):
    """Normal M(R) and pairing P(R) blocks of a BdG QuadraticModel, H(R) = [[M(R), P(R)], [P(-R)^dag, M(-R)^T]]."""
    if not model.bdg:
        raise ValueError("magnetoelastic coupling needs BdG models (spins: [model] bdg = true is set automatically)")
    n = model.dim // 2
    M = {R: np.array(H[:n, :n]) for R, H in model.hoppings.items()}
    P = {R: np.array(H[:n, n:]) for R, H in model.hoppings.items()}
    return M, P, n


def couple(mag: QuadraticModel, ph: QuadraticModel, couplings, name="magnon-phonon"):
    """
    mag       : spin-wave model (BdG, with directions and classical data, from noncollinear.build_model)
    ph        : phonon model (from phonons.build_phonons) on the same lattice and sites
    couplings : iterable of (i, j, n1, n2, Lambda): spin of site i, displacement of atom j in cell (n1, n2),
                Lambda a 3x3 array (rows: spin components x, y, z; columns: displacement components x, y, z), in
                energy per unit length (the units of the springs)
    Returns the joint QuadraticModel (basis a_magnon, b_phonon, a^dag, b^dag).
    """
    Mm, Pm, nm = _blocks(mag)
    Mp, Pp, npn = _blocks(ph)
    lat = mag.lattice
    if ph.lattice.n != lat.n or not np.allclose(ph.lattice.sites, lat.sites):
        raise ValueError("magnon and phonon models must share the lattice and the sites")
    S = float(mag.classical["S"])
    dirs = np.asarray(mag.directions, float)
    masses = np.asarray(ph.extra["masses"], float)
    w0 = float(ph.extra["w0"])
    comp = ["xyz".index(c) for c in ph.extra["displacements"]]
    nd = len(comp)
    n = nm + npn
    Z = np.zeros((n, n), complex)
    M, P = {}, {}

    def acc(D, R, i, j, v):
        if R not in D:
            D[R] = Z.copy()
        D[R][i, j] += v
    for R, X in Mm.items():
        acc(M, R, slice(0, nm), slice(0, nm), X)
    for R, X in Pm.items():
        acc(P, R, slice(0, nm), slice(0, nm), X)
    for R, X in Mp.items():
        acc(M, R, slice(nm, n), slice(nm, n), X)
    for R, X in Pp.items():
        acc(P, R, slice(nm, n), slice(nm, n), X)
    for i, j, n1, n2, Lam in couplings:
        i, j = int(i), int(j); R = (int(n1), int(n2)); mR = (-R[0], -R[1])
        Lam = np.asarray(Lam, float).reshape(3, 3)
        n2v = spherical(dirs[i])[1]                                     # n^2_i, the vector of a_i^dag
        row = np.sqrt(S) * (n2v @ Lam) / np.sqrt(2.0 * w0 * masses[j])  # one entry per displacement component
        for ia, alpha in enumerate(comp):
            c = row[alpha]
            col = nm + j * nd + ia
            acc(M, R, i, col, c)                                       # a^dag_i b_{j alpha}(R)
            acc(M, mR, col, i, np.conj(c))                             # its Hermitian conjugate
            acc(P, R, i, col, 2.0 * c)                                 # a^dag_i b^dag_{j alpha}(R) (P symmetrized)
    Rs, mats, _ = _bloch(M, P, n, lat)
    eta = np.diag(np.r_[np.ones(n), -np.ones(n)])
    sz_m = np.real(np.diag(mag.species.charges["spin"]))[:nm]
    sz = np.r_[sz_m, np.zeros(npn)]
    species = Species("bose", eta, {"spin": np.diag(np.r_[sz, sz])}, nambu=0.5)
    pos_m, pos_p = mag.positions[:nm], ph.positions[:npn]
    model = QuadraticModel(lattice=lat, hoppings=dict(zip(Rs, mats)), positions=np.vstack([pos_m, pos_p, pos_m, pos_p]),
                           species=species, name=name, bdg=True, directions=mag.directions, classical=mag.classical)
    model.extra.update(n_magnon=nm, n_phonon=npn, masses=masses, w0=w0, displacements=ph.extra["displacements"],
                       force_blocks=ph.extra.get("force_blocks", []),                 # for the symmetry analysis
                       magnetoelastic=[(int(i), int(j), int(a), int(b), np.asarray(L, float).reshape(3, 3))
                                       for i, j, a, b, L in couplings])
    return model
