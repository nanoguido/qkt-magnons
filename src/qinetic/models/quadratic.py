"""
Quadratic models given directly by their one-body terms, without spins:

    H = sum_i eps_i a^dag_i a_i  +  sum_bonds [ t a^dag_i a_j(R) + h.c. ]  +  sum_bonds [ Delta a^dag_i a^dag_j(R) + h.c. ]

with complex t (Peierls or Aharonov-Casher phases, DMI-like terms) and Delta (Bogoliubov pairing).  Any boson with a
quadratic Hamiltonian fits: magnons written by hand, phonons in the (a, a^dag) basis, cavity photons, hybrids.

Without pairing the basis is (a_1 ... a_n), metric 1, nambu = 1.  With pairing it is the BdG basis
(a_1 ... a_n, a^dag_1 ... a^dag_n), metric diag(1, -1), nambu = 1/2, assembled as in noncollinear.py:
H(k) = [[M(k), P(k)], [P(k)^dag, M(-k)^T]].  Each bond is given once; its Hermitian conjugate is added.

Charges: one number per site for every tracked density, e.g. number = [1, 1] or spin = [-1, 1]; they enter the
Species (diag(q) per component; doubled in the BdG basis).

Fermions with pairing (superconductors): BdG basis (c_1 ... c_n, c^dag_1 ... c^dag_n) with H = (1/2) Psi^dag H_BdG Psi,
H_BdG = [[h(k), D(k)], [D(k)^dag, -h(-k)^T]] (bdg.assemble_fermion), metric 1, nambu = 1/2; a bond
Delta c^dag_i c^dag_j(R) + h.c. as given (an on-site pairing needs two orbitals, e.g. Delta c^dag_up c^dag_down).
A charge q of c becomes diag(q, -q): the hole component carries the opposite charge.  The Bogoliubov spectrum comes
in pairs +-E; the negative-energy half is filled (Fermi occupation of every BdG band, weighted by nambu = 1/2).
"""
import numpy as np

from .lattice import Lattice
from .model import QuadraticModel, Species
from .bdg import accumulate, assemble, assemble_fermion, check_hermitian


def build_quadratic(lat: Lattice, onsite=(), hoppings=(), pairings=(), charges=None, statistics="bose",
                    name="quadratic model", mu=0.0):
    """
    onsite   : iterable of (i, eps)
    hoppings : iterable of (i, j, n1, n2, t)          t complex:  t a^dag_i a_j(R) + h.c.
    pairings : iterable of (i, j, n1, n2, Delta)      Delta complex:  Delta a^dag_i a^dag_j(R) + h.c.
    charges  : {name: per-site list}
    statistics : 'bose' or 'fermi' (electrons, any fermion; with pairing: Bogoliubov-de Gennes)
    mu       : chemical potential, subtracted from the onsite energies (fermions: energies are measured from mu)
    """
    onsite = [(i, eps - mu) for i, eps in onsite] + ([(i, -mu) for i in range(lat.n)
                                                     if i not in {int(j) for j, _ in onsite}] if mu else [])
    n = lat.n
    onsite, hoppings, pairings = list(onsite), list(hoppings), list(pairings)
    data = dict(onsite=onsite, hoppings=hoppings, pairings=pairings)
    M, P = {}, {}

    acc = lambda D, R, i, j, v: accumulate(D, n, R, i, j, v)
    for i, eps in onsite:
        acc(M, (0, 0), int(i), int(i), float(eps))
    for i, j, n1, n2, t in hoppings:
        i, j, R = int(i), int(j), (int(n1), int(n2))
        acc(M, R, i, j, complex(t)); acc(M, (-R[0], -R[1]), j, i, np.conj(complex(t)))
    for i, j, n1, n2, d in pairings:
        i, j, R = int(i), int(j), (int(n1), int(n2))
        sg = -1.0 if statistics == "fermi" else 1.0          # a^dag_i a^dag_j = +- a^dag_j a^dag_i
        acc(P, R, i, j, complex(d)); acc(P, (-R[0], -R[1]), j, i, sg * complex(d))
    if not M:
        M[(0, 0)] = np.zeros((n, n), complex)
    charges = {k: np.broadcast_to(np.asarray(v, float), (n,)) for k, v in (charges or {}).items()}
    if P and statistics == "fermi":                           # superconductor: fermionic BdG
        Rs, mats, _ = assemble_fermion(M, P, n, lat)
        ch = {k: np.diag(np.r_[q, -q]) for k, q in charges.items()}
        species = Species(statistics, np.eye(2 * n), ch, nambu=0.5, mu=float(mu))
        return QuadraticModel(lattice=lat, hoppings=dict(zip(Rs, mats)), positions=np.vstack([lat.sites, lat.sites]),
                              species=species, name=name, bdg=True, extra=dict(quadratic=data, superconductor=True))
    if P:                                                     # BdG
        Rs, mats, _ = assemble(M, P, n, lat)
        metric = np.diag(np.r_[np.ones(n), -np.ones(n)])
        ch = {k: np.diag(np.r_[q, q]) for k, q in charges.items()}
        species = Species(statistics, metric, ch, nambu=0.5)
        return QuadraticModel(lattice=lat, hoppings=dict(zip(Rs, mats)), positions=np.vstack([lat.sites, lat.sites]),
                              species=species, name=name, bdg=True, extra=dict(quadratic=data))
    check_hermitian(M, "quadratic model")                    # number conserving
    species = Species(statistics, np.eye(n), {k: np.diag(q) for k, q in charges.items()}, nambu=1.0, mu=float(mu))
    return QuadraticModel(lattice=lat, hoppings=M, positions=lat.sites.copy(), species=species, name=name, bdg=False,
                          extra=dict(quadratic=data))
