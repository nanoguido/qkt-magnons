"""
Kinetic engine: quantum Liouville equation with relaxation time tau for number-conserving and
bosonic Bogoliubov (BdG) magnon Hamiltonians, order by order in the drive.

Adapted from the research engine of G. Saez and R. E. Troncoso (qkt_engine.py). The only change is that the
Bravais lattice comes from the model (model['lattice']) instead of being fixed to the honeycomb.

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
Optics: absorption, circular_dichroism, photocurrent, helicity_current.
Units: hbar = k_B = 1; energies in the model unit, lengths in the lattice unit.
"""
import numpy as np
from scipy.special import spence as _spence


def relaxation_rate(relaxation, n):
    """Relaxation rate of order n in units of 1/tau: 1 ('same') or n ('adiabatic')."""
    if relaxation == "same":
        return 1
    if relaxation == "adiabatic":
        return n
    raise ValueError("relaxation must be 'same' or 'adiabatic'")


def bose(x, T):
    return 1.0 / np.expm1(x / T)


def fermi(L, T):
    """Fermi-Dirac occupation of energies L measured from the chemical potential."""
    return 0.5 * (1.0 - np.tanh(0.5 * L / T))


def w_occ(L, T):
    """Vacuum-subtracted Bose occupation of a signed energy."""
    out = np.zeros_like(L)
    pos = L > 0
    out[pos] = bose(L[pos], T)
    out[~pos] = -bose(-L[~pos], T)
    return out


def w_occ_dT(L, T):
    """Analytic first and second temperature derivatives of w_occ (exact; no finite differences).
    n = 1/(e^{E/T} - 1), E = |L|:  d_T n = (E/T^2) n (1+n),
    d_T^2 n = n (1+n) [ -2E/T^3 + (E/T^2)^2 (1+2n) ];  w = sign(L) n(|L|)."""
    E = np.abs(L); s = np.sign(L)
    n = bose(E, T); nn = n * (1 + n)
    d1 = (E / T ** 2) * nn
    d2 = nn * (-2 * E / T ** 3 + (E / T ** 2) ** 2 * (1 + 2 * n))
    return s * d1, s * d2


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


def _colpa(H, eta, Q=None):
    """Colpa's para-unitary diagonalisation of a positive H(k) on a grid: K = eta H = T diag(L) T^-1,
    T^dag eta T = eta.  Order: particles first, by decreasing signed energy (as the eig branch).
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


class QKTGrid:
    """All k-resolved objects needed by the kinetic equation, on a periodic grid."""

    def __init__(self, model, N=150, fd_order=4, degen_tol=1e-7, shift=0.0):
        """shift: offset of the k grid in units of the grid step (0.5 avoids k = 0, e.g. Goldstone modes)."""
        self.model, self.N, self.tol, self.shift = model, N, degen_tol, shift
        lat = model["lattice"]
        self.lattice = lat
        B1, B2 = lat.b1, lat.b2
        self.b1, self.b2 = B1, B2
        self.cell_area = lat.cell_area
        u = (np.arange(N) + shift) / N
        U, V = np.meshgrid(u, u, indexing="ij")
        self.k = U[..., None] * B1 + V[..., None] * B2
        self.dA = abs(B1[0] * B2[1] - B1[1] * B2[0]) / N ** 2
        self.meas = self.dA / (2 * np.pi) ** 2
        self.eta = np.asarray(model["metric"], float)
        self.d = self.eta.shape[0]
        self.herm = np.allclose(self.eta, np.eye(self.d))
        self.fd_order = fd_order
        # positions for every Psi component (hole components sit on the same sites)
        self.rhat = np.asarray(model["pos"], float)                    # (d, 2)
        H = model["H"](self.k)
        self.K = np.einsum("ij,...jk->...ik", self.eta, H)             # dynamical matrix
        if self.herm:
            L, T = np.linalg.eigh(self.K)
            Ti = np.conj(np.swapaxes(T, -1, -2))
        elif model.get("bdg", False):
            Qc = np.diag(self.eta)[:, None] * np.asarray(model["Sz"], float)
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
        self._hop = model.get("hoppings")
        if self._hop is not None:
            self.V = [np.einsum("ij,...jk->...ik", self.eta, self.bloch_D(self._hop, (a,))) for a in (0, 1)]
        else:
            self.V = [self.Dk(self.K, a) for a in (0, 1)]
        self.Q = np.einsum("ij,jk->ik", self.eta, np.asarray(model["Sz"], float))
        self.nambu = model.get("nambu", 1.0)
        self.min_gap = np.min(np.where(self.offmask, np.abs(self.Lqp), np.inf))
        n_deg = np.sum(~self.offmask) - np.prod(self.k.shape[:-1]) * self.d
        self.n_degenerate_pairs = int(n_deg)

    # ---------- derivatives
    def bloch_D(self, hop, axes=()):
        """Exact D_{a1}..D_{am} of the Bloch matrix with table hop, on the grid (see bloch_derivative)."""
        return bloch_derivative(hop, self.lattice, self.rhat, self.k, axes)

    def _d_uv(self, X, axis):
        if self.fd_order == 4:
            return (-np.roll(X, -2, axis) + 8 * np.roll(X, -1, axis)
                    - 8 * np.roll(X, 1, axis) + np.roll(X, 2, axis)) * self.N / 12.0
        return (np.roll(X, -1, axis) - np.roll(X, 1, axis)) * self.N / 2.0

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
        model['stat'] = 'fermi' (2026-11-05): Fermi-Dirac; the chemical potential must already be in H (H - mu),
        so L is measured from mu and the heat current (1/2){K, V} is the heat (not energy) current."""
        if self.model.get("stat", "bose") == "fermi":
            return fermi(L, T)
        return w_occ(L, T)

    def DT(self, X, e, form="luttinger"):
        """Thermal driving term for a unit field E_T along the 2-vector e."""
        DX = e[0] * self.Dk(X, 0) + e[1] * self.Dk(X, 1)
        out = -0.5 * (self.K @ DX + DX @ self.K)
        if form == "varshney":
            Ve = e[0] * self.V[0] + e[1] * self.V[1]
            Voff = Ve - self.Pd(Ve)
            out = out - 0.5 * (Voff @ X + X @ Voff)
        elif form != "luttinger":
            raise ValueError("form must be 'luttinger' or 'varshney'")
        return out

    def current(self, X, a, kind="heat"):
        """nambu * sum_k Tr[j_a X]  (heat: j=(1/2){K,V},  spin: j=(1/2){Q,V})."""
        if kind == "heat":
            j = 0.5 * (self.K @ self.V[a] + self.V[a] @ self.K)
        elif kind == "spin":
            j = 0.5 * (self.Q @ self.V[a] + self.V[a] @ self.Q)
        else:
            raise ValueError(kind)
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
        """d_T N0 and d_T^2 N0.  Bosons: analytic derivatives of the Bose function (the research code used finite
        differences, h = 1e-4 T, whose round-off is ~1e-8 in the coefficients).  Fermions: finite differences."""
        if self.model.get("stat", "bose") == "bose" and h is None:
            w1, w2 = w_occ_dT(self.L, T)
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
    return (1 + r) * np.log1p(r) - r * np.log(r)


def _c2(r):
    return (1 + r) * np.log((1 + r) / r) ** 2 - np.log(r) ** 2 - 2 * _spence(1 + r)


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
    Om = band_curvature(g)
    s = np.sign(g.L)
    r = bose(np.abs(g.L), T)
    kxy = -T * np.sum(s * _c2(r) * Om) * g.meas * g.nambu
    qn = np.real(np.diagonal(g.to_qp(np.broadcast_to(g.Q, g.K.shape)), axis1=-2, axis2=-1))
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
    drho = -np.exp(x) / np.expm1(x) ** 2 / T          # d w / dL (same for both signs of L)
    Lam = np.array([np.sum(L ** 3 * drho * v[b] * Om) for b in (0, 1)]) * g.meas * g.nambu
    E = np.eye(2)[c]
    Exz = np.array([E[1], -E[0]])
    return float((Lam @ E) * Exz[a])


# ======================================================= sliding bilayer (manuscript Eq. 2.8)

def absorption(g, omega, pol, T, gamma=0.05, split=False):
    """
    Absorbed power P(omega) for light coupling through the velocity vertex,
        delta K(t) = A e^{-i w t} + A^dag e^{+i w t},   A = pol . V  (V = D_k K, eta-Hermitian),
    from the first-order Liouville equation at frequency w with damping gamma = 1/tau:
        (-i w + i[K,.] + gamma) N_-  = -i [A, N0]  ,   (+i w + i[K,.] + gamma) N_+ = -i [A^dag, N0]
        P = Tr[-i w A N_+] + Tr[+i w A^dag N_-]      (time average, nambu weight)
    N0 keeps the VACUUM part of the Bose function (pair creation out of the vacuum).
    split=True also returns the particle-particle / hole-hole / particle-hole channels.
    """
    pol = np.asarray(pol, complex); pol = pol / np.linalg.norm(pol)
    C1 = _light_vertices(g)[0]
    A = pol[0] * C1[0] + pol[1] * C1[1]
    Ad = np.conj(pol[0]) * C1[0] + np.conj(pol[1]) * C1[1]
    W = bose(g.L, T)                                                     # full Bose incl. vacuum
    At, Adt = g.to_qp(A), g.to_qp(Ad)
    dW = W[..., None, :] - W[..., :, None]                              # w_p - w_q  for element (q,p)
    Nm = -1j * At * dW / (1j * (g.Lqp - omega) + gamma)
    Np = -1j * Adt * dW / (1j * (g.Lqp + omega) + gamma)
    # Tr[X N] = sum_qp X~_pq N~_qp
    term = (-1j * omega * np.swapaxes(At, -1, -2) * Np + 1j * omega * np.swapaxes(Adt, -1, -2) * Nm)
    P = np.real(np.sum(term)) * g.meas * g.nambu
    if not split:
        return P
    part = g.L > 0
    pp = part[..., :, None] & part[..., None, :]
    hh = (~part[..., :, None]) & (~part[..., None, :])
    ph = ~(pp | hh)
    return P, {nm: np.real(np.sum(np.where(m, term, 0))) * g.meas * g.nambu
               for nm, m in (("pp", pp), ("hh", hh), ("ph", ph))}


def circular_dichroism(g, omega, T, gamma=0.05, split=False):
    Pp = absorption(g, omega, (1, 1j), T, gamma, split)
    Pm = absorption(g, omega, (1, -1j), T, gamma, split)
    if not split:
        return Pp - Pm, Pp, Pm
    return (Pp[0] - Pm[0], Pp[0], Pm[0], {k: Pp[1][k] - Pm[1][k] for k in Pp[1]})


# ======================================================= optics: photo-induced DC spin/heat currents
def _vertex_derivatives(g):
    """W_bc = D_b D_c K  and  X_abc = D_a W_bc  (covariant, position-including gauge),
    cached on the grid.  They are the 2nd and 3rd Taylor coefficients of K(k + A)."""
    if not hasattr(g, "_Wv"):
        if getattr(g, "_hop", None) is not None:                    # exact, from the Bloch table
            eK = lambda ax: np.einsum("ij,...jk->...ik", g.eta, g.bloch_D(g._hop, ax))
            W = [[eK((b, c)) for c in (0, 1)] for b in (0, 1)]
            X = [[[eK((a, b, c)) for c in (0, 1)] for b in (0, 1)] for a in (0, 1)]
        else:
            W = [[0.5 * (g.Dk(g.V[c], b) + g.Dk(g.V[b], c)) for c in (0, 1)] for b in (0, 1)]
            X = [[[g.Dk(W[b][c], a) for c in (0, 1)] for b in (0, 1)] for a in (0, 1)]
        g._Wv, g._Xv = W, X
    return g._Wv, g._Xv


def _light_vertices(g):
    """Light vertices of K(A) = K + A_b C1_b + (1/2) A_b A_c C2_bc and of the velocity V_a(A) = V_a + A_b D1_ab +
    (1/2) A_b A_c D2_abc (D1_ab = D_a C1_b, D2_abc = D_a C2_bc), cached on the grid.
    Default (minimal coupling K(k + A), collinear models): C1 = V, C2 = W, D1 = W, D2 = X.
    Models with model['light'] (non-collinear, noncollinear.py): Aharonov-Casher (Meier-Loss) vertices
    C1_b = eta dH/dA_b, C2_bc = eta d2H/dA_b dA_c."""
    if not hasattr(g, "_lv"):
        lt = g.model.get("light")
        if lt is None:
            Wv, Xv = _vertex_derivatives(g)
            g._lv = (g.V, Wv, Wv, Xv)
        else:
            e = lambda X: np.einsum("ij,...jk->...ik", g.eta, X)
            C1 = [e(g.bloch_D(lt["H1_hop"][b])) for b in (0, 1)]
            C2 = [[e(g.bloch_D(lt["H2_hop"][b][c])) for c in (0, 1)] for b in (0, 1)]
            D1 = [[e(g.bloch_D(lt["H1_hop"][b], (a,))) for b in (0, 1)] for a in (0, 1)]
            D2 = [[[e(g.bloch_D(lt["H2_hop"][b][c], (a,))) for c in (0, 1)] for b in (0, 1)] for a in (0, 1)]
            g._lv = (C1, C2, D1, D2)
    return g._lv


def _trace(g, j, X):
    return float(np.real(np.sum(np.trace(j @ X, axis1=-2, axis2=-1)))) * g.meas * g.nambu


def photocurrent(g, omega, pol, T, gamma=0.05, kind="spin", split=True, vertices="full", dressed=False):
    """
    DC current at second order in the light field, minimal coupling K(k) -> K(k + A(t)),
    A(t) = A e^{-iwt} + A* e^{+iwt},  A = pol (field amplitude 1):

        K(k+A)   = K + A_b V_b + (1/2) A_b A_c W_bc + ...        W_bc  = D_b D_c K
        V_a(k+A) = V_a + A_b W_ab + (1/2) A_b A_c X_abc + ...     X_abc = D_a W_bc

      N1(-)  : (-i w + i[K,.] + gamma) N1m = -i [pol.V,  N0]
      N1(+)  : (+i w + i[K,.] + gamma) N1p = -i [pol*.V, N0]
      DC source S2 = -i ([pol.V, N1p] + [pol*.V, N1m]) - i [R_bc W_bc, N0],
                     R_bc = 2 Re(pol_b pol_c*) / 2  (two-photon vertex)
      N2~_pp = S2~_pp / gamma            (INJECTION: population pumping, ~ tau = 1/gamma)
      N2~_qp = S2~_qp / (i L_qp + gamma) (coherence, ~ tau^0)
      J_a = Tr[j_a N2] + Tr[j1_a(pol) N1p + j1_a(pol*) N1m] + Tr[j2_a N0]
            (field-dependent current operator, first and second order in A)

    vertices = "full"   : all terms above (fix 2026-10-02).  Required for the SHIFT current:
                          with the A.V vertex alone the velocity gauge misses it entirely
                          (verified: ~1e-13 for a C3v gapped FM, where Sipe-Shkrebtii is
                          finite; the full result -> Sipe-Shkrebtii as gamma -> 0).
               "linear" : previous behaviour (A.V vertex only).  The injection part is the
                          same in both.
    Returns total J_a (a = x, y) and, if split, parts:
        inj    : diagonal N2 (injection, ~ 1/gamma)
        coh    : off-diagonal N2 through the bare current (old 'shift')
        vertex : two-photon source + field-dependent current (zero if vertices="linear")
        shift  : coh + vertex  (the full tau^0 shift-type current)
    N0 includes the vacuum part (pair creation).  Units: field amplitude = 1 (current ~ |A|^2).

    dressed = True (fix 2026-10-06, recommended for kind="heat"):
      (i)  relaxation toward the equilibrium of the time-averaged (ponderomotive) Hamiltonian K + W_e,
           W_e = Re(pol_b pol_c*) W_bc, instead of the bare N0 (adds gamma R0(delta N_eq), reported in 'vertex');
      (ii) heat-current vertex of the averaged Hamiltonian, (1/2){K_eff, d K_eff}: drops the rectified
           quiver term  2 Re(pol_b pol_c*) (1/2){V_b, W_ac}.
      Without it the heat photocurrent has an unphysical frequency-independent tail above the pair band
      (-0.45 at w = 30 for the Neel AFM); with it the tail decays as 1/w^2.  Near resonance the change is ~0.1 %.
    """
    if vertices not in ("full", "linear"):
        raise ValueError("vertices must be 'full' or 'linear'")
    pol = np.asarray(pol, complex); pol = pol / np.linalg.norm(pol)
    C1, C2, D1, D2 = _light_vertices(g)
    A = pol[0] * C1[0] + pol[1] * C1[1]
    Ad = np.conj(pol[0]) * C1[0] + np.conj(pol[1]) * C1[1]
    W = bose(g.L, T)
    At, Adt = g.to_qp(A), g.to_qp(Ad)
    dW = W[..., None, :] - W[..., :, None]
    N1m = -1j * At * dW / (1j * (g.Lqp - omega) + gamma)
    N1p = -1j * Adt * dW / (1j * (g.Lqp + omega) + gamma)
    S2 = -1j * ((At @ N1p - N1p @ At) + (Adt @ N1m - N1m @ Adt))
    full = vertices == "full"
    if full:
        R = np.real(np.outer(pol, np.conj(pol)))                    # Re(pol_b pol_c*)
        W2 = sum(R[b, c] * C2[b][c] for b in (0, 1) for c in (0, 1))
        S2_2ph = -1j * g.to_qp(W2) * dW                                # -i [W2, N0] in qp basis
        S2 = S2 + S2_2ph
    diag = ~g.offmask
    N2_inj = np.where(diag, S2 / gamma, 0.0)
    N2_coh = np.where(diag, 0.0, S2 / (1j * g.Lqp + gamma))
    out = {}
    for nm, N2t in (("inj", N2_inj), ("coh", N2_coh)):
        N2 = g.from_qp(N2t)
        out[nm] = np.array([g.current(N2, a, kind) for a in (0, 1)])
    vert = np.zeros(2)
    if full:
        # the two-photon source already went into 'coh'/'inj'; move it to 'vertex' for clarity
        N2_2ph = g.from_qp(np.where(diag, S2_2ph / gamma, S2_2ph / (1j * g.Lqp + gamma)))
        N1m_o, N1p_o = g.from_qp(N1m), g.from_qp(N1p)
        N0 = g.from_qp(W[..., :, None] * np.eye(g.d))
        anti = lambda X, Y: 0.5 * (X @ Y + Y @ X)
        for a in (0, 1):
            Wa = [D1[a][b] for b in (0, 1)]
            WaP = pol[0] * Wa[0] + pol[1] * Wa[1]
            WaPc = np.conj(pol[0]) * Wa[0] + np.conj(pol[1]) * Wa[1]
            X2 = sum(R[b, c] * D2[a][b][c] for b in (0, 1) for c in (0, 1))
            if kind == "spin":
                Qb = np.broadcast_to(g.Q, g.K.shape)
                j1p, j1m = anti(Qb, WaP), anti(Qb, WaPc)
                j2 = anti(Qb, X2)
            elif kind == "heat":
                Va = g.V[a]
                j1p = anti(A, Va) + anti(g.K, WaP)
                j1m = anti(Ad, Va) + anti(g.K, WaPc)
                j2 = anti(W2, Va) + anti(g.K, X2)
                if not dressed:
                    j2 = j2 + sum(2 * R[b, c] * anti(C1[b], D1[a][c]) for b in (0, 1) for c in (0, 1))
            else:
                raise ValueError(kind)
            vert[a] = (g.current(N2_2ph, a, kind) + _trace(g, j1p, N1p_o)
                       + _trace(g, j1m, N1m_o) + _trace(g, j2, N0))
        out["inj"] = out["inj"] - np.array([g.current(g.from_qp(np.where(diag, S2_2ph / gamma, 0.0)), a, kind)
                                            for a in (0, 1)])
        out["coh"] = out["coh"] - np.array([g.current(g.from_qp(np.where(diag, 0.0, S2_2ph / (1j * g.Lqp + gamma))), a, kind)
                                            for a in (0, 1)])
    if dressed and full:
        h = 1e-5
        dWb = (bose(g.L + h, T) - bose(g.L - h, T)) / (2 * h)
        ok = np.abs(g.Lqp) > g.tol
        dif = np.where(ok, (W[..., :, None] - W[..., None, :]) / np.where(ok, g.Lqp, 1.0),
                       dWb[..., :, None] * np.ones_like(g.Lqp))
        dNeq = g.from_qp(gamma * g.to_qp(W2) * dif / (1j * g.Lqp + gamma))
        vert = vert + np.array([g.current(dNeq, a, kind) for a in (0, 1)])
    out["vertex"] = vert
    out["shift"] = out["coh"] + out["vertex"]
    tot = out["inj"] + out["shift"]
    return (tot, out) if split else tot


def helicity_current(g, omega, T, gamma=0.05, kind="spin"):
    """Helicity-odd (circular) and helicity-even (linear) parts:  J_circ = J(s+) - J(s-)."""
    Jp, pp = photocurrent(g, omega, (1, 1j), T, gamma, kind)
    Jm, pm = photocurrent(g, omega, (1, -1j), T, gamma, kind)
    return dict(circ=Jp - Jm, lin=0.5 * (Jp + Jm),
                circ_inj=pp["inj"] - pm["inj"], circ_shift=pp["shift"] - pm["shift"])
