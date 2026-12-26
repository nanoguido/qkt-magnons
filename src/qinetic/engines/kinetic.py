"""
Kinetic engine: quantum Liouville equation with relaxation time tau for quadratic Hamiltonians on a lattice
(number-conserving or bosonic Bogoliubov), order by order in the drive.  It reads only the model contract
(models/model.py): lattice, Bloch table, positions, species (statistics, metric, charges).

FORMULATION (orbital basis, gauge invariant)
--------------------------------------------
For H = sum_k Psi^dag H(k) Psi with metric eta, the dynamical matrix K = eta H = T Lambda T^-1
(para-unitary for BdG). The density matrix N obeys
        dN/dt + i [K, N] + (n/tau) N = D(N)           (hbar = 1, order n)
and expectation values are <Psi^dag A Psi> = nambu * Tr[(eta A) N]. In equilibrium N0 = T w(Lambda) T^-1,
w = vacuum-subtracted Bose function of the signed energy.

Covariant derivative in the position-including gauge (basis positions r_o):
        D_k X = d_k X - i [r, X],   V_a = D_a K  (physical velocity).
Currents: heat j_a = (1/2){K, V_a}, spin j_a = (1/2){Q, V_a}, Q = eta Sz.

Thermal drives
  * force (Luttinger potential):  first_order / second_order / linear / nonlinear   (form 'luttinger' or 'varshney')
  * real temperature gradient (Wigner/Moyal, relaxation to the LOCAL equilibrium): realgrad_series / realgrad_exact
Units: hbar = k_B = 1; energies in the model unit, lengths in the lattice unit.

Pieces in sibling modules (re-exported here for earlier code):
  statistics.py   occupations (Bose of a signed energy, Fermi) and their temperature derivatives
  diagonalize.py  Colpa (para-unitary, bosons); a metric equal to the identity uses the unitary eigh (fermions)
  collisions.py   relaxation rates, tau(eps), pair rates, Kubo-Mori weights
  optics.py       absorption, circular dichroism, photocurrents
"""
import numpy as np
from scipy.special import spence as _spence

from .statistics import bose, fermi, w_occ, w_occ_dT, statistics_of   # noqa: F401  (also re-exported)
from .diagonalize import colpa_grid as _colpa                 # noqa: F401
from .collisions import relaxation_rate                       # noqa: F401



def bloch_derivative(hop, lat, pos, k, axes=()):
    """Exact covariant k-derivatives of a Bloch matrix X(k) = sum_R X(R) e^{i k.R} (periodic gauge) in the
    position-including gauge, D_a X = d_a X - i [r_a, X]:
        D_{a1} ... D_{am} X (k) = sum_R prod_l (i d_{al}) X(R) e^{i k.R},    d_ij = R + r_j - r_i.
    hop: {(n1, n2): matrix}; pos: (d, 2) positions of the components; axes: tuple of Cartesian axes."""
    Rs = list(hop)
    nvec = np.array(Rs, float)
    Rc = nvec[:, :1] * lat.a1 + nvec[:, 1:] * lat.a2                     # (nR, 2)
    mats = np.array([hop[R] for R in Rs], complex)                       # (nR, d, d)
    dvec = Rc[:, None, None, :] + pos[None, None, :, :] - pos[None, :, None, :]   # (nR, d, d, 2)
    for a in axes:
        mats = mats * (1j * dvec[..., a])
    ph = np.exp(1j * np.einsum("...i,ri->...r", k, Rc))
    return np.einsum("...r,rab->...ab", ph, mats)


class QKTGrid:
    """All k-resolved objects needed by the kinetic equation, on a periodic grid."""

    def __init__(self, model, N=150, fd_order=4, degen_tol=1e-7, shift=0.0):
        """N: points along b1 and b2 (an integer, or (N1, N2): e.g. (N, 1) for a chain with no couplings along a2,
        about N times cheaper than N x N).  shift: offset of the k grid in units of the grid step (0.5 avoids k = 0,
        e.g. Goldstone modes)."""
        N1, N2 = (int(N), int(N)) if np.ndim(N) == 0 else (int(N[0]), int(N[1]))
        self.model, self.N, self.N1, self.N2, self.tol, self.shift = model, N, N1, N2, degen_tol, shift
        lat = model.lattice
        self.lattice = lat
        B1, B2 = lat.b1, lat.b2
        self.b1, self.b2 = B1, B2
        self.cell_area = lat.cell_area
        u1 = (np.arange(N1) + shift) / N1
        u2 = (np.arange(N2) + (shift if N2 > 1 else 0.0)) / N2
        U, V = np.meshgrid(u1, u2, indexing="ij")
        self.k = U[..., None] * B1 + V[..., None] * B2
        self.dA = abs(B1[0] * B2[1] - B1[1] * B2[0]) / (N1 * N2)
        self.meas = self.dA / (2 * np.pi) ** 2
        self.eta = np.asarray(model.species.metric, float)
        self.stats = statistics_of(model.species)                      # Bose or Fermi: occupations, derivatives
        self.cache = {}                                                # derived arrays (light vertices, ...)
        self.d = self.eta.shape[0]
        self.herm = np.allclose(self.eta, np.eye(self.d))
        self.fd_order = fd_order
        # positions for every Psi component (hole components sit on the same sites)
        self.rhat = np.asarray(model.positions, float)                    # (d, 2)
        H = model.H(self.k)
        self.K = np.einsum("ij,...jk->...ik", self.eta, H)             # dynamical matrix
        if self.herm:
            L, T = np.linalg.eigh(self.K)
            Ti = np.conj(np.swapaxes(T, -1, -2))
        elif model.bdg:
            Qc = None if model.spin is None else np.diag(self.eta)[:, None] * np.asarray(model.spin, float)
            L, T, Ti = _colpa(H, np.diag(self.eta), Qc)                # para-unitary, robust with degeneracies
        else:
            L, T = np.linalg.eig(self.K)
            L = L.real
            order = np.argsort(-L, axis=-1)                            # particles first
            L = np.take_along_axis(L, order, -1)
            T = np.take_along_axis(T, order[..., None, :], -1)
            Ti = np.linalg.inv(T)
        self.L, self.T, self.Ti = L, T, Ti
        self.Lqp = L[..., :, None] - L[..., None, :]
        self.offmask = np.abs(self.Lqp) > degen_tol
        # velocity operators V_a = D_a K: exact from the Bloch table when the model has one (no finite differences)
        self._hop = model.bloch_table
        if self._hop is not None:
            self.V = [np.einsum("ij,...jk->...ik", self.eta, self.bloch_D(self._hop, (a,))) for a in (0, 1)]
        else:
            self.V = [self.Dk(self.K, a) for a in (0, 1)]
        Sz = model.spin                                           # no spin charge (e.g. phonons): asking for
        self.has_spin = Sz is not None                                 # a spin observable raises (see Q)
        self._Q = np.einsum("ij,jk->ik", self.eta, np.zeros_like(self.eta) if Sz is None else np.asarray(Sz, float))
        self.nambu = model.species.nambu
        self.min_gap = np.min(np.where(self.offmask, np.abs(self.Lqp), np.inf))
        n_deg = np.sum(~self.offmask) - np.prod(self.k.shape[:-1]) * self.d
        self.n_degenerate_pairs = int(n_deg)

    def invalidate(self):
        """Forget the derived arrays (e.g. after changing the model's light coupling in place)."""
        self.cache.clear()

    # ---------- derivatives
    def bloch_D(self, hop, axes=()):
        """Exact D_{a1}..D_{am} of the Bloch matrix with table hop, on the grid (see bloch_derivative)."""
        return bloch_derivative(hop, self.lattice, self.rhat, self.k, axes)

    def _d_uv(self, X, axis):
        n = self.N1 if axis == 0 else self.N2
        if n == 1:                                   # no dispersion along this reciprocal vector (e.g. a chain)
            return np.zeros_like(X)
        if self.fd_order == 4:
            return (-np.roll(X, -2, axis) + 8 * np.roll(X, -1, axis)
                    - 8 * np.roll(X, 1, axis) + np.roll(X, 2, axis)) * n / 12.0
        return (np.roll(X, -1, axis) - np.roll(X, 1, axis)) * n / 2.0

    def dk(self, X, a):
        """Plain Cartesian derivative of a zone-periodic array (grid axes 0, 1)."""
        Xu, Xv = self._d_uv(X, 0), self._d_uv(X, 1)
        Minv = np.linalg.inv(np.array([self.b1, self.b2]))                       # [du,dv] = M grad
        return Minv[a, 0] * Xu + Minv[a, 1] * Xv

    def Dk(self, X, a):
        """Covariant derivative D_a X = d_a X - i [r_a, X] (position-including gauge)."""
        r = self.rhat[:, a]
        comm = r[:, None] * X - X * r[None, :]
        return self.dk(X, a) - 1j * comm

    # ---------- basis changes and projections
    def to_qp(self, X):
        return self.Ti @ X @ self.T

    def from_qp(self, Xt):
        return self.T @ Xt @ self.Ti

    def Pd(self, X):
        Xt = self.to_qp(X)
        return self.from_qp(np.where(self.offmask, 0.0, Xt))

    def G(self, X, power=1):
        Xt = self.to_qp(X)
        den = np.where(self.offmask, 1j * self.Lqp, 1.0) ** power
        return self.from_qp(np.where(self.offmask, Xt / den, 0.0))

    def solve_exact(self, S, n, tau):
        """Exact order-n solution  N~_qp = S~_qp / (i L_qp + n/tau)."""
        St = self.to_qp(S)
        return self.from_qp(St / (1j * self.Lqp + n / tau))

    # ---------- equilibrium, driving term, currents
    def N0(self, T):
        W = self.occ(self.L, T)
        return self.T @ (W[..., :, None] * self.Ti)

    def occ(self, L, T):
        """Equilibrium occupation of the eigenvalues L.  Default: vacuum-subtracted Bose (magnons).
        Species statistics 'fermi': Fermi-Dirac; the chemical potential must already be in H (H - mu),
        so L is measured from mu and the heat current (1/2){K, V} is the heat (not energy) current."""
        return self.stats.occ(L, T)

    def DT(self, X, e, form="luttinger"):
        """Driving term for a unit field along the 2-vector e.  'luttinger'/'varshney': thermal (Luttinger
        potential psi, K -> K (1 + psi)).  'zeeman': a field gradient, K -> K + phi(r) Q with Q = eta S^z, i.e. the
        Zeeman energy of each magnon in a non-uniform field B(r) = phi(r) (force -q grad phi on a band of spin q).
        'electric': an electrostatic potential, K -> K + phi(r) eta C with C the charge 'charge' of the species
        (e.g. -1 per electron in units of e), so E = -grad phi."""
        DX = e[0] * self.Dk(X, 0) + e[1] * self.Dk(X, 1)
        if form in ("zeeman", "electric"):
            O = self.Q if form == "zeeman" else self.charge("charge")
            return -0.5 * (O @ DX + DX @ O)
        out = -0.5 * (self.K @ DX + DX @ self.K)
        if form == "varshney":
            Ve = e[0] * self.V[0] + e[1] * self.V[1]
            Voff = Ve - self.Pd(Ve)
            out = out - 0.5 * (Voff @ X + X @ Voff)
        elif form != "luttinger":
            raise ValueError("form must be 'luttinger', 'varshney', 'zeeman' or 'electric'")
        return out

    @property
    def Q(self):
        """Spin charge Q = eta S^z.  Raises for models without a spin charge (phonons, quadratic models without a
        'spin' charge) instead of silently giving zero spin currents."""
        if not self.has_spin:
            raise ValueError("this model has no spin charge (e.g. phonons, or a quadratic model without a 'spin' "
                             "charge): spin observables are not defined; use observable 'heat'")
        return self._Q

    def charge(self, kind):
        """Operator O of the observable, j = (1/2){O, V}:  'heat' -> K;  'spin' -> Q = eta S^z;  any other charge
        of the model's species (e.g. 'number') -> eta C."""
        if kind == "heat":
            return self.K
        if kind == "spin":
            return self.Q
        ch = self.model.species.charges
        if kind not in ch:
            raise ValueError(f"observable {kind!r}: the model has no such charge "
                             f"(available: 'heat'{''.join(', ' + repr(c) for c in ch if c != 'spin')}"
                             f"{', ' + repr('spin') if self.has_spin else ''})")
        return self.eta @ np.asarray(ch[kind], complex)

    def current(self, X, a, kind="heat"):
        """nambu * sum_k Tr[j_a X],  j = (1/2){O, V} with O = charge(kind) (heat: K;  spin: Q = eta S^z)."""
        O = self.charge(kind)
        j = 0.5 * (O @ self.V[a] + self.V[a] @ O)
        return float(np.real(np.sum(np.trace(j @ X, axis1=-2, axis2=-1)))) * self.meas * self.nambu

    # ---------- order-by-order density matrix
    def first_order(self, T, e, form="luttinger"):
        S0 = self.DT(self.N0(T), e, form)
        return dict(A1=self.Pd(S0), B1=self.G(S0), C1=-self.G(S0, 2))

    def second_order(self, T, e1, e2=None, form="luttinger", relaxation="same"):
        """Second-order pieces for fields e1 (first application) and e2 (second).
        For the symmetric response with a single field use e2 = e1.
        relaxation: 'same' (every order relaxes at 1/tau, as the statistical drive and the Boltzmann equation) or
        'adiabatic' (order n relaxes at n/tau, the switching-rate convention of Varshney et al.; Drude tau^2/2).
        With rate m/tau at second order: tau2 = Pd(DA)/m, tau1 = Pd(DB)/m + G(DA), tau0 = Pd(DC)/m + G(DB) - m G(DA,2)."""
        m = relaxation_rate(relaxation, 2)
        e2 = e1 if e2 is None else e2
        f1 = self.first_order(T, e1, form)
        DA, DB, DC = (self.DT(f1[k], e2, form) for k in ("A1", "B1", "C1"))
        return dict(tau2=self.Pd(DA) / m,
                    tau1=self.Pd(DB) / m + self.G(DA),
                    tau0=self.Pd(DC) / m + self.G(DB) - m * self.G(DA, 2),
                    parts=dict(tau1_diag=self.Pd(DB) / m, tau1_off=self.G(DA),
                               tau0_diag=self.Pd(DC) / m, tau0_oo=self.G(DB),
                               tau0_corr=-m * self.G(DA, 2)))

    # ---------- transport coefficients
    def linear(self, T, a, c, kind="heat", form="luttinger"):
        """Response J_a to unit E_T along c:  returns (Drude/tau, anomalous tau^0)."""
        e = np.eye(2)[c]
        f1 = self.first_order(T, e, form)
        return self.current(f1["A1"], a, kind), self.current(f1["B1"], a, kind)

    def nonlinear(self, T, a, c, d, kind="heat", form="luttinger", relaxation="same"):
        """Symmetrised second-order response X_acd  (J_a = X_acd E_c E_d).
        Returns dict tau2 (Drude/tau^2), tau1 (anomalous/tau), tau0 (intrinsic)."""
        ec, ed = np.eye(2)[c], np.eye(2)[d]
        s1 = self.second_order(T, ec, ed, form, relaxation)
        s2 = self.second_order(T, ed, ec, form, relaxation) if c != d else s1
        return {key: 0.5 * (self.current(s1[key], a, kind) + self.current(s2[key], a, kind))
                for key in ("tau2", "tau1", "tau0")}

    def nonlinear_exact(self, T, a, c, tau, kind="heat", form="luttinger", relaxation="same"):
        """Second-order current along a for E_T along c at FINITE tau (no expansion)."""
        e = np.eye(2)[c]
        N1 = self.solve_exact(self.DT(self.N0(T), e, form), 1, tau)
        N2 = self.solve_exact(self.DT(N1, e, form), relaxation_rate(relaxation, 2), tau)
        return self.current(N2, a, kind)

    # NOTE (2026-10-02).  first_order/second_order/linear/nonlinear/nonlinear_exact use the FORCE
    # picture of the thermal drive (Luttinger psi or Varshney form, D_T acting in k space).  It is
    # exact at LINEAR order but NOT equivalent to a real temperature gradient at second order (the
    # Drude term even changes sign in some models).  For second-order THERMAL responses use the
    # real-gradient Wigner methods below.  (Optics is unaffected: there the field is in H.)

    # ---------- real temperature gradient (Wigner / Moyal, local-equilibrium relaxation)
    def _dT_N0(self, T, h=None):
        """d_T N0 and d_T^2 N0: analytic derivatives of the occupation (Bose or Fermi); a finite-difference step h is
        used only when given (the research code used h = 1e-4 T, round-off ~1e-8 in the coefficients)."""
        if h is None:
            w1, w2 = self.stats.occ_dT(self.L, T)
            return (self.T @ (w1[..., :, None] * self.Ti), self.T @ (w2[..., :, None] * self.Ti))
        h = 1e-4 * T if h is None else h
        d1 = (self.N0(T + h) - self.N0(T - h)) / (2 * h)
        d2 = (self.N0(T + h) - 2 * self.N0(T) + self.N0(T - h)) / h ** 2
        return d1, d2

    def _drift(self, X, g):
        """-(1/2) sum_a g_a {V_a, X}   (Moyal first order, g = grad T)."""
        return -0.5 * sum(g[a] * (self.V[a] @ X + X @ self.V[a]) for a in (0, 1) if g[a] != 0)

    def _moyal2(self, d2N0, g):
        """(i/8) sum_ab g_a g_b [W_ab, d_T^2 N0]   (Moyal second order, quantum)."""
        W, _ = _vertex_derivatives(self)
        return (1j / 8) * sum(g[a] * g[b] * (W[a][b] @ d2N0 - d2N0 @ W[a][b])
                              for a in (0, 1) for b in (0, 1) if g[a] * g[b] != 0)

    def realgrad_series(self, T, gradT):
        """
        Real temperature gradient, uniform:  d_t rho = -i[K,rho] - (1/2){V,d_r rho}
        + (i/8)[W, d_r d_r rho] - (rho - rho_loc)/tau,  rho_loc = N0(T(r)).
        Static relaxation 1/tau at every order:  R = (i[K,.] + 1/tau)^{-1}
                                                   = tau Pd + G - G2/tau + ...
          rho1 = R(S1),  S1 = drift(d_T N0)                      -> tau A1 + B1 + C1/tau
          rho2 = R(drift(d_T rho1) + moyal2)
        Returns density-matrix pieces by power of tau, per gradT (not per E_T):
          'lin':  tau1 (A1), tau0 (B1);   'nl': tau2, tau1, tau0.
        Validated against an exact real-space ribbon (own_code/luttinger_ribbon.py,
        report codigos/report_wigner.pdf).
        """
        g = np.asarray(gradT, float)
        d1, d2 = self._dT_N0(T)
        S1, S1p = self._drift(d1, g), self._drift(d2, g)           # S1' = d_T S1
        A1, B1 = self.Pd(S1), self.G(S1)
        A1p, B1p, C1p = self.Pd(S1p), self.G(S1p), -self.G(S1p, 2)
        DA, DB, DC = self._drift(A1p, g), self._drift(B1p, g), self._drift(C1p, g)
        M = self._moyal2(d2, g)
        return dict(lin=dict(tau1=A1, tau0=B1),
                    nl=dict(tau2=self.Pd(DA),
                            tau1=self.Pd(DB) + self.G(DA) + self.Pd(M),
                            tau0=self.Pd(DC) + self.G(DB) - self.G(DA, 2) + self.G(M)))

    def realgrad_exact(self, T, gradT, tau):
        """Same, exact at finite tau.  Returns (rho1, rho2) per gradT."""
        g = np.asarray(gradT, float)
        d1, d2 = self._dT_N0(T)
        rho1 = self.solve_exact(self._drift(d1, g), 1, tau)
        drho1 = self.solve_exact(self._drift(d2, g), 1, tau)
        rho2 = self.solve_exact(self._drift(drho1, g) + self._moyal2(d2, g), 1, tau)
        return rho1, rho2

    def nonlinear_realgrad(self, T, a, c, d, kind="heat"):
        """
        Symmetrised second-order response to a REAL gradient, in the engine convention
        J_a = X_acd E_c E_d  with  E_T = -grad T / T  (so grad T = -T E_T, X = T^2 X_grad).
        Returns dict tau2, tau1, tau0 (coefficients of tau^n).  LOCAL current: it contains the
        curl of the energy magnetization (irrelevant for divergences, i.e. for devices).
        """
        def J(gv):
            s = self.realgrad_series(T, gv)["nl"]
            return {k: self.current(s[k], a, kind) for k in ("tau2", "tau1", "tau0")}
        ec, ed = np.eye(2)[c], np.eye(2)[d]
        if c == d:
            out = J(ec)
        else:
            Jcd, Jc, Jd = J(ec + ed), J(ec), J(ed)
            out = {k: 0.5 * (Jcd[k] - Jc[k] - Jd[k]) for k in Jcd}
        return {k: T ** 2 * v for k, v in out.items()}

    def nonlinear_realgrad_exact(self, T, a, c, tau, kind="heat"):
        """Second-order current along a for E_T along c, real gradient, finite tau (per E_T^2)."""
        _, rho2 = self.realgrad_exact(T, np.eye(2)[c], tau)
        return T ** 2 * self.current(rho2, a, kind)

    def linear_realgrad(self, T, a, c, kind="heat"):
        """First order, real gradient, per E_T:  (Drude/tau, tau^0).  LOCAL current."""
        s = self.realgrad_series(T, np.eye(2)[c])["lin"]
        return -T * self.current(s["tau1"], a, kind), -T * self.current(s["tau0"], a, kind)



def _c1(r):
    """c1(rho) = (1 + rho) ln(1 + rho) - rho ln rho;  c1 -> 0 as rho -> 0 (E/T beyond the float range of rho)."""
    r = np.asarray(r, float); rs = np.where(r > 0, r, 1.0)
    return np.where(r > 0, (1 + rs) * np.log1p(rs) - rs * np.log(rs), 0.0)


def _c2(r):
    """c2(rho) = (1 + rho) ln^2((1 + rho)/rho) - ln^2 rho - 2 Li2(-rho);  c2 -> 0 as rho -> 0."""
    r = np.asarray(r, float); rs = np.where(r > 0, r, 1.0)
    return np.where(r > 0, (1 + rs) * np.log((1 + rs) / rs) ** 2 - np.log(rs) ** 2 - 2 * _spence(1 + rs), 0.0)


def band_curvature(g):
    """Omega^{xy}_n for every eigenband of K (similarity basis = para-unitary for BdG)."""
    Vt = [g.to_qp(g.V[i]) for i in (0, 1)]
    R = [np.where(g.offmask, Vt[i] / np.where(g.offmask, 1j * g.Lqp, 1.0), 0.0) for i in (0, 1)]
    Om = 1j * (R[0] * np.swapaxes(R[1], -1, -2) - R[1] * np.swapaxes(R[0], -1, -2))
    return np.real(np.sum(Om, -1))


def linear_MM(g, T):
    """
    Magnetization-corrected (Matsumoto-Murakami) linear Hall coefficients.
    Physical modes: particle bands (L>0) and hole bands mapped q=-k (energy |L|, curvature -Omega),
    so   kappa_xy = -T sum_n s_n c2(rho(|L_n|)) Omega_n ,   s_n = sign(L_n)
         alpha^s_xy =   sum_n     c1(rho(|L_n|)) Omega_n q_n      (q_n = spin of the quasiparticle)
    Returns (kappa_xy, alpha_s_xy) in units k_B^2/hbar and k_B (spin in units of hbar).
    """
    if g.stats.name != "bose":
        raise NotImplementedError("linear_MM: closed forms c1, c2 are for bosons; use responses.linear")
    Om = band_curvature(g)
    s = np.sign(g.L)
    r = bose(np.abs(g.L), T)
    kxy = -T * np.sum(s * _c2(r) * Om) * g.meas * g.nambu
    qn = np.real(np.diagonal(g.to_qp(np.broadcast_to(g._Q, g.K.shape)), axis1=-2, axis2=-1))   # 0 if no spin
    asn = np.sum(qn * s * s * _c1(r) * Om) * g.meas * g.nambu
    return float(kxy), float(asn)


def semiclassical_bcd(g, T, a, c):
    """Boltzmann/Luttinger Berry-curvature-dipole current for E_T along c, current along a:
       J = tau (Lambda . E)(E x z),  Lambda_b = sum_n int eps^3 rho'(eps) v_b Omega  (physical bands)."""
    Om = band_curvature(g)
    Vt = [g.to_qp(g.V[i]) for i in (0, 1)]
    v = [np.real(np.diagonal(Vt[i], axis1=-2, axis2=-1)) for i in (0, 1)]
    L = g.L
    x = L / T
    with np.errstate(over="ignore"):                   # e^x/(e^x-1)^2 = 1/(4 sinh^2(x/2)): no inf/inf at large L/T
        drho = -0.25 / np.sinh(0.5 * x) ** 2 / T       # d w / dL (same for both signs of L)
    Lam = np.array([np.sum(L ** 3 * drho * v[b] * Om) for b in (0, 1)]) * g.meas * g.nambu
    E = np.eye(2)[c]
    Exz = np.array([E[1], -E[0]])
    return float((Lam @ E) * Exz[a])


# ======================================================= sliding bilayer (manuscript Eq. 2.8)


# light: in optics.py (re-exported here for earlier code)
from .optics import (absorption, circular_dichroism, _vertex_derivatives, _light_vertices, _trace,  # noqa: E402,F401
                     photocurrent, helicity_current)
