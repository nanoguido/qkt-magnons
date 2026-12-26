"""
Self-consistent mean-field theory of the on-site Hubbard interaction: the first step beyond quadratic models.

    H = H_kin + U sum_i n_{i,up} n_{i,down},        H_kin = any quadratic fermion model (quadratic.py),

where i runs over the Hubbard sites, each a pair of orbitals (up, down) of the kinetic model at the same position.
Energies are measured from the chemical potential mu (as everywhere in Qinetic: H means H - mu N).

Decoupling (Hartree-Fock-Bogoliubov restricted to S^z-conserving order; the spin-flip Fock term <c^dag_up c_down>
vanishes for collinear order along z and is dropped):

    U n_up n_down  ->  U <n_down> n_up + U <n_up> n_down - U <n_up><n_down>                         (Hartree)
                     + U F_i c^dag_up c^dag_down + U F_i^* c_down c_up - U |F_i|^2,  F_i = <c_{i,down} c_{i,up}>
                                                                                                    (pairing)
so the mean-field Hamiltonian is again quadratic: on-site energies eps_{i,s} + U <n_{i,-s}> and the s-wave pairing
bond U F_i c^dag_{i,up} c^dag_{i,down} + h.c. (a [[pairing]] bond of quadratic.py, which then builds the fermionic
BdG model), plus the constant E_0 = -U sum_i ( <n_up><n_down> + |F_i|^2 ).

Order parameters (literature conventions):
  * BCS gap (attractive U < 0):  Delta_i = |U| <c_{i,down} c_{i,up}> = |U| F_i;  the pairing amplitude in H is
    U F_i = -Delta_i, i.e. H_MF = sum_k xi_k c^dag c - sum_i (Delta_i c^dag_up c^dag_down + h.c.) + |Delta|^2/|U|
    (Tinkham, Introduction to Superconductivity, 2nd ed., Ch. 3; BCS, Phys. Rev. 108, 1175 (1957)).
    Quasiparticle energies E_k = sqrt(xi_k^2 + Delta^2); gap equation 1 = |U| (1/N) sum_k tanh(E_k/2T) / (2 E_k).
  * magnetization (repulsive U > 0):  m_i = <n_{i,up}> - <n_{i,down}>  (in units of hbar/2; |m| <= 1).  Spin s
    sees the potential -s U m_i / 2 (exchange splitting U m).  Ferromagnet: Stoner criterion U rho(E_F) = 1, rho the
    density of states per spin and site (Stoner, Proc. R. Soc. A 165, 372 (1938)).  Neel antiferromagnet on a
    bipartite lattice at half filling: Delta_AF = U m / 2, E_k = sqrt(eps_k^2 + Delta_AF^2), single-particle gap
    2 Delta_AF = U m, gap equation 1 = U (1/N) sum_k tanh(E_k/2T) / (2 E_k), N the number of sites of one
    sublattice (Hirsch, Phys. Rev. B 31, 4403 (1985); Penn, Phys. Rev. 142, 350 (1966)).

Expectation values on a k grid (the same Monkhorst-Pack-like grid as QKTGrid, shift in units of the grid step):
  normal model:  <c^dag_a c_a> = (1/N) sum_k sum_n |U_an(k)|^2 f(eps_n(k))
  BdG model, Psi_k = (c_k, c^dag_-k), H = (1/2) sum_k Psi^dag H_BdG Psi + (1/2) sum_k Tr h(k),
  H_BdG = U diag(E) U^dag, Psi = U gamma, <gamma^dag_n gamma_n> = f(E_n) for all 2n Bogoliubov modes:
                 <Psi^dag_a Psi_b> = sum_n U_an^* U_bn f(E_n)
                 <c^dag_a c_a>      = (1/N) sum_k sum_n |U_an|^2 f(E_n)
                 <c_{dn} c_{up}>    = (1/N) sum_k sum_n U_{n+dn, n}^* U_{up, n} f(E_n)
Grand potential per cell (energies from mu; Omega = F - mu N):
  normal: Omega = (1/N) sum_k sum_n [-T ln(1 + e^{-eps_n/T})] + E_0
  BdG:    Omega = (1/N) sum_k { (1/2) sum_n [-T ln(1 + e^{-E_n/T})] + (1/2) Tr h(k) } + E_0
(T = 0: -T ln(1 + e^{-E/T}) -> min(E, 0)).  Omega is stationary at the self-consistent solution.

Iteration: x = (<n_up>_i, <n_down>_i, F_i), x_out = measure(H_MF[x_in]), error = max |x_out - x_in|, and simple
linear mixing x_in <- (1 - mixing) x_in + mixing x_out until error < tol.  Optionally the filling (electrons per
cell) is fixed: mu is then solved at every iteration (brentq) for the current mean fields.

Instabilities (second-order transitions): linearizing the self-consistency map around the converged unordered
solution, a small order parameter phi with the pattern of `order` is multiplied by the growth factor
lambda = phi_out / phi_in (= |U| chi_pair for BCS, U chi_spin for Stoner / Neel, chi the bare susceptibility); the
transition (T_c, T_N, U_c) is lambda = 1 (Thouless criterion, Ann. Phys. 10, 553 (1960); Stoner).
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from .quadratic import build_quadratic

ORDERS = ("para", "bcs", "ferro", "neel")


# ------------------------------------------------------------------ occupations at any T (T = 0 included)
def fermi_occupation(E, T):
    """f(E) = 1 / (e^{E/T} + 1), E measured from mu; T = 0: the step function, f(0) = 1/2."""
    E = np.asarray(E, float)
    if T <= 0:
        return np.where(E < 0, 1.0, np.where(E > 0, 0.0, 0.5))
    return 0.5 * (1.0 - np.tanh(0.5 * E / T))


def _minus_T_log(E, T):
    """-T ln(1 + e^{-E/T}), the grand potential of one fermion level (T = 0: min(E, 0))."""
    E = np.asarray(E, float)
    if T <= 0:
        return np.minimum(E, 0.0)
    return -T * np.logaddexp(0.0, -E / T)


# ------------------------------------------------------------------ the kinetic part
def _kinetic_data(kinetic):
    """The terms of a quadratic fermion model (built by quadratic.build_quadratic or from a TOML dict):
    lattice, on-site energies NOT shifted by mu, hoppings, pairings, per-orbital charges, mu, name."""
    if isinstance(kinetic, dict) and kinetic.get("_kinetic"):  # already extracted
        return kinetic
    if isinstance(kinetic, dict):
        from ..inputs.config import model_from_config
        kinetic = model_from_config(kinetic)
    data = kinetic.extra.get("quadratic")
    if data is None or kinetic.species.statistics != "fermi":
        raise ValueError("mean field: the kinetic part must be a quadratic fermion model (hamiltonian = 'quadratic', "
                         "statistics = 'fermi')")
    lat, mu = kinetic.lattice, float(kinetic.species.mu)
    n = lat.n
    eps = np.zeros(n)
    for i, e in data["onsite"]:                     # the builder stores eps - mu for every entry
        eps[int(i)] += float(e) + mu
    charges = {k: np.real(np.diag(Q))[:n].copy() for k, Q in kinetic.species.charges.items()}
    return dict(lattice=lat, eps=eps, hoppings=list(data["hoppings"]), pairings=list(data["pairings"]),
                charges=charges, mu=mu, name=kinetic.name, n=n, _kinetic=True)


def _build(kin, U, spins, nup, ndn, F, mu, hartree=True):
    """The mean-field model H_kin + Hartree potentials + on-site pairing U F_i c^dag_up c^dag_down + h.c."""
    eps = kin["eps"].copy()
    for s, (a, b) in enumerate(spins):
        if hartree:
            eps[a] += U * ndn[s]                    # spin up feels U <n_down>
            eps[b] += U * nup[s]                    # spin down feels U <n_up>
    pairings = list(kin["pairings"])
    for s, (a, b) in enumerate(spins):
        if F[s] != 0.0:
            pairings.append((a, b, 0, 0, U * F[s]))  # U F c^dag_up c^dag_down + h.c.
    onsite = [(i, eps[i]) for i in range(kin["n"])]
    return build_quadratic(kin["lattice"], onsite, kin["hoppings"], pairings, kin["charges"], statistics="fermi",
                           name=kin["name"] + " (mean field)", mu=mu)


def k_grid(lattice, N, shift=0.37):
    """k points of the N1 x N2 grid used by QKTGrid (same offset convention); a chain may use N = (N, 1)."""
    N1, N2 = (int(N), int(N)) if np.ndim(N) == 0 else (int(N[0]), int(N[1]))
    u1 = (np.arange(N1) + shift) / N1
    u2 = (np.arange(N2) + (shift if N2 > 1 else 0.0)) / N2
    U1, U2 = np.meshgrid(u1, u2, indexing="ij")
    return (U1[..., None] * lattice.b1 + U2[..., None] * lattice.b2).reshape(-1, 2)


def _diagonalize(model, k):
    H = model.H(k)
    E, V = np.linalg.eigh(H)
    return E, V, H


def _measure(model, k, T, spins, n, eig=None):
    """Densities <n_a> of every orbital, F_s = <c_dn c_up> of every Hubbard site, total density per cell and the
    band part of the grand potential per cell (see the module docstring)."""
    E, V, H = eig if eig is not None else _diagonalize(model, k)
    f = fermi_occupation(E, T)
    w = np.abs(V) ** 2 * f[:, None, :]                       # |U_an|^2 f(E_n)
    dens = np.mean(np.sum(w, axis=-1), axis=0)[:n].real     # particle components a < n
    if model.bdg:
        F = np.array([np.mean(np.sum(np.conj(V[:, n + b, :]) * V[:, a, :] * f, axis=-1)) for a, b in spins])
        trh = np.mean(np.trace(H[:, :n, :n], axis1=1, axis2=2).real)
        omega_band = 0.5 * np.mean(np.sum(_minus_T_log(E, T), axis=-1)) + 0.5 * trh
    else:
        F = np.zeros(len(spins), complex)
        omega_band = np.mean(np.sum(_minus_T_log(E, T), axis=-1))
    return dens, F, float(np.sum(dens)), float(omega_band)


def _solve_mu(kin, U, spins, nup, ndn, F, k, T, filling, mu0, hartree):
    """The chemical potential giving `filling` electrons per cell for fixed mean fields.  Normal model: one
    diagonalization, eps_n(mu) = eps_n(mu0) - (mu - mu0); BdG: re-diagonalized at every trial mu."""
    model = _build(kin, U, spins, nup, ndn, F, mu0, hartree)
    if not model.bdg:
        E, V, H = _diagonalize(model, k)
        dens = lambda d: np.mean(np.sum(fermi_occupation(E - d, T), axis=-1))
        lo, hi = E.min() - 1.0, E.max() + 1.0
        d = brentq(lambda d: dens(d) - filling, lo, hi, xtol=1e-14, rtol=1e-14) if T > 0 else _step_mu(E, filling)
        model = _build(kin, U, spins, nup, ndn, F, mu0 + d, hartree)
        return mu0 + d, model, (E - d, V, H - d * np.eye(H.shape[-1]))

    def dens(m):
        mod = _build(kin, U, spins, nup, ndn, F, m, hartree)
        return _measure(mod, k, T, spins, kin["n"])[2]
    w = 1.0
    while dens(mu0 - w) > filling or dens(mu0 + w) < filling:
        w *= 2.0
        if w > 1e6:
            raise RuntimeError("mean field: cannot bracket the chemical potential")
    m = brentq(lambda m: dens(m) - filling, mu0 - w, mu0 + w, xtol=1e-13, rtol=1e-14)
    return m, _build(kin, U, spins, nup, ndn, F, m, hartree), None


def _step_mu(E, filling):
    """T = 0, normal model: mu halfway between the last filled and the first empty level (grid average)."""
    e = np.sort(E.ravel())
    nk = E.shape[0]
    j = int(round(filling * nk))
    return 0.5 * (e[j - 1] + e[j]) if 0 < j < e.size else (e[0] - 1.0 if j == 0 else e[-1] + 1.0)


# ------------------------------------------------------------------ result
@dataclass
class MeanFieldResult:
    """Converged mean-field solution.
    model      : the mean-field Hamiltonian, an ordinary QuadraticModel (normal or BdG): every engine runs on it
    U, T, mu   : interaction, temperature, chemical potential (solved for when the filling is fixed)
    n_up, n_down : <n_{i,s}> per Hubbard site;  F : <c_{i,dn} c_{i,up}> per Hubbard site
    m          : n_up - n_down per site;  delta : |U| |F| per site (BCS gap)
    filling    : electrons per cell;  omega : grand potential per cell (Omega = F - mu N);  free_energy = omega + mu n
    iterations, error, converged : number of iterations, last max |x_out - x_in|, error < tol
    """
    model: object
    U: float
    T: float
    mu: float
    spins: list
    n_up: np.ndarray
    n_down: np.ndarray
    F: np.ndarray
    filling: float
    omega: float
    iterations: int
    error: float
    converged: bool
    pattern: np.ndarray = None
    history: list = field(default_factory=list)

    @property
    def m(self):
        return self.n_up - self.n_down

    @property
    def delta(self):
        """BCS gap Delta_i = |U| |<c_dn c_up>| (Tinkham's convention up to the global phase)."""
        return abs(self.U) * np.abs(self.F)

    @property
    def m_uniform(self):
        """Ferromagnetic moment per Hubbard site, (1/N_s) sum_i m_i."""
        return float(np.mean(self.m))

    @property
    def m_staggered(self):
        """Staggered moment (1/N_s) sum_i p_i m_i, p_i = +-1 the Neel pattern."""
        return float(np.mean(self.pattern * self.m))

    @property
    def free_energy(self):
        return self.omega + self.mu * self.filling

    def summary(self):
        return dict(U=self.U, T=self.T, mu=self.mu, filling=self.filling, n_up=self.n_up.tolist(),
                    n_down=self.n_down.tolist(), delta=self.delta.tolist(), m=self.m.tolist(), omega=self.omega,
                    iterations=self.iterations, error=self.error, converged=self.converged)


# ------------------------------------------------------------------ the self-consistency loop
def default_spins(n):
    """Orbitals (0, 1), (2, 3), ...: up and down of each site, as in the tutorials."""
    if n % 2:
        raise ValueError("mean field: give spins = [(up, down), ...]; the model has an odd number of orbitals")
    return [(2 * s, 2 * s + 1) for s in range(n // 2)]


def solve(kinetic, U, T, order="para", N=64, spins=None, pattern=None, filling=None, mixing=0.5, tol=1e-10,
          max_iter=2000, seed=0.3, hartree=True, shift=0.37, start=None, verbose=False):
    """Self-consistent Hubbard mean field on top of the quadratic fermion model `kinetic` (QuadraticModel or TOML
    dict).
    U        : on-site interaction (U < 0 attractive: pairing; U > 0 repulsive: magnetism)
    T        : temperature (k_B = 1; T = 0 allowed)
    order    : seed of the symmetry breaking: 'bcs' (F_i = seed), 'ferro' (m_i = seed), 'neel' (m_i = p_i seed),
               'para' (none).  Every channel is iterated freely; the seed only selects the solution.
    N        : k grid (N, or (N1, N2)), shifted by `shift` grid steps as in QKTGrid
    spins    : [(up, down), ...] orbital pairs of the Hubbard sites (default (0, 1), (2, 3), ...)
    pattern  : Neel signs p_i of the Hubbard sites (default +1, -1, +1, ...)
    filling  : electrons per cell; None keeps the mu of the kinetic model fixed
    mixing   : linear mixing x_in <- (1 - mixing) x_in + mixing x_out (0 < mixing <= 1)
    hartree  : include the Hartree potentials (False: reduced BCS Hamiltonian, Hartree shift absorbed into mu)
    start    : a previous MeanFieldResult to start from (continuation in T or U)
    """
    if order not in ORDERS:
        raise ValueError(f"mean field: order must be one of {ORDERS}")
    if not 0 < mixing <= 1:
        raise ValueError("mean field: 0 < mixing <= 1")
    kin = _kinetic_data(kinetic)
    n = kin["n"]
    spins = default_spins(n) if spins is None else [(int(a), int(b)) for a, b in spins]
    Ns = len(spins)
    pattern = np.array([(-1.0) ** s for s in range(Ns)]) if pattern is None else np.asarray(pattern, float)
    k = k_grid(kin["lattice"], N, shift)
    mu = kin["mu"]

    # initial densities: the non-interacting model (or a previous solution), plus the seed of the order
    if start is not None:
        nup, ndn, F, mu = start.n_up.copy(), start.n_down.copy(), start.F.astype(complex).copy(), start.mu
    else:
        z = np.zeros(Ns)
        m0 = _build(kin, 0.0, spins, z, z, z.astype(complex), mu, hartree)
        dens = _measure(m0, k, T, spins, n)[0]
        nup = np.array([dens[a] for a, b in spins]); ndn = np.array([dens[b] for a, b in spins])
        F = np.zeros(Ns, complex)
    if order == "bcs" and np.all(np.abs(F) < 1e-12):
        F = F + seed
    if order in ("ferro", "neel") and np.all(np.abs(nup - ndn) < 1e-12):
        p = np.ones(Ns) if order == "ferro" else pattern
        nup, ndn = nup + 0.5 * seed * p, ndn - 0.5 * seed * p

    history, err, it = [], np.inf, 0
    for it in range(1, max_iter + 1):
        if filling is not None:
            mu, model, eig = _solve_mu(kin, U, spins, nup, ndn, F, k, T, filling, mu, hartree)
        else:
            model, eig = _build(kin, U, spins, nup, ndn, F, mu, hartree), None
        dens, Fo, ntot, _ = _measure(model, k, T, spins, n, eig)
        nup_o = np.array([dens[a] for a, b in spins]); ndn_o = np.array([dens[b] for a, b in spins])
        err = float(max(np.max(np.abs(nup_o - nup)), np.max(np.abs(ndn_o - ndn)), np.max(np.abs(Fo - F))))
        history.append(err)
        if verbose:
            print(f"  iteration {it}: error {err:.3e}, mu {mu:.8g}, m {np.mean(nup_o - ndn_o):.8g}, "
                  f"|F| {np.mean(np.abs(Fo)):.8g}")
        nup = (1 - mixing) * nup + mixing * nup_o
        ndn = (1 - mixing) * ndn + mixing * ndn_o
        F = (1 - mixing) * F + mixing * Fo
        if err < tol:
            break
    F = np.where(np.abs(F) < 1e-14, 0.0, F)                 # an exactly normal solution: no BdG doubling
    if filling is not None:
        mu, model, eig = _solve_mu(kin, U, spins, nup, ndn, F, k, T, filling, mu, hartree)
    else:
        model, eig = _build(kin, U, spins, nup, ndn, F, mu, hartree), None
    dens, Fo, ntot, om_band = _measure(model, k, T, spins, n, eig)
    E0 = -U * np.sum((nup * ndn if hartree else 0.0) + np.abs(F) ** 2)
    res = MeanFieldResult(model=model, U=float(U), T=float(T), mu=float(mu), spins=spins, n_up=nup, n_down=ndn, F=F,
                          filling=ntot, omega=float(om_band + E0), iterations=it, error=err, converged=err < tol,
                          pattern=pattern, history=history)
    model.extra["meanfield"] = res.summary()
    return res


def omega_of(kinetic, U, T, n_up, n_down, F, N=64, spins=None, mu=None, hartree=True, shift=0.37):
    """Mean-field grand potential per cell Omega(x) for GIVEN mean fields x = (n_up, n_down, F) (not iterated):
    band part of H_MF[x] plus E_0 = -U sum_i (n_up n_down + |F|^2).  Stationary at the self-consistent x."""
    kin = _kinetic_data(kinetic)
    spins = default_spins(kin["n"]) if spins is None else spins
    F = np.asarray(F, complex)
    model = _build(kin, U, spins, np.asarray(n_up, float), np.asarray(n_down, float), F,
                   kin["mu"] if mu is None else mu, hartree)
    om = _measure(model, k_grid(kin["lattice"], N, shift), T, spins, kin["n"])[3]
    return om - U * np.sum((np.asarray(n_up) * np.asarray(n_down) if hartree else 0.0) + np.abs(F) ** 2)


# ------------------------------------------------------------------ instabilities (second-order transitions)
def growth_factor(kinetic, U, T, order, N=64, spins=None, pattern=None, filling=None, hartree=True, shift=0.37,
                  small=1e-7, tol=1e-12, mixing=0.5):
    """Leading growth factor lambda of the linearized self-consistency map for the order `order` ('bcs', 'ferro',
    'neel'): converge the unordered ('para') solution, add a small order parameter phi_in = small with the pattern
    of the order, apply the map once and return lambda = phi_out / phi_in.  lambda = |U| chi_pair (BCS) or
    U chi_spin (magnetism); lambda > 1: the unordered state is unstable (Thouless / Stoner criterion)."""
    kin = _kinetic_data(kinetic)
    n = kin["n"]
    spins = default_spins(n) if spins is None else spins
    Ns = len(spins)
    p = np.ones(Ns) if order != "neel" else (np.array([(-1.0) ** s for s in range(Ns)]) if pattern is None
                                              else np.asarray(pattern, float))
    para = solve(kin, U, T, "para", N=N, spins=spins, filling=filling, hartree=hartree, shift=shift, tol=tol,
                 mixing=mixing)
    k = k_grid(kin["lattice"], N, shift)
    nup, ndn, F = para.n_up.copy(), para.n_down.copy(), np.zeros(Ns, complex)
    if order == "bcs":
        F = F + small * p
    else:
        nup, ndn = nup + 0.5 * small * p, ndn - 0.5 * small * p
    model = _build(kin, U, spins, nup, ndn, F, para.mu, hartree)
    dens, Fo, _, _ = _measure(model, k, T, spins, n)
    if order == "bcs":
        return float(np.real(np.sum(p * Fo)) / (small * Ns))
    m_out = np.array([dens[a] - dens[b] for a, b in spins])
    return float(np.sum(p * m_out) / (small * Ns))


def critical_temperature(kinetic, U, order, T_low, T_high, **kw):
    """Mean-field T_c (or T_N): the temperature where the growth factor crosses 1 (brentq between T_low and
    T_high, which must bracket it)."""
    g = lambda T: growth_factor(kinetic, U, T, order, **kw) - 1.0
    return brentq(g, T_low, T_high, xtol=1e-12, rtol=1e-10)


def critical_coupling(kinetic, T, order, U_low, U_high, **kw):
    """Critical interaction (e.g. the Stoner U_c): the U where the growth factor crosses 1 at temperature T."""
    g = lambda U: growth_factor(kinetic, U, T, order, **kw) - 1.0
    return brentq(g, U_low, U_high, xtol=1e-12, rtol=1e-10)
