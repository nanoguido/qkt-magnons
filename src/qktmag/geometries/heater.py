"""
Local heating of finite pieces (flakes, disks): the first-order response to a temperature field on the sites,
collision models, and the self-consistent heat balance of a heated membrane.

Temperature field.  T_i = T0 + v_i on the physical sites.  To first order in v the kinetic equation relaxes the magnon
density matrix towards a local equilibrium F[v] and, in the steady state, the magnons hand energy to the lattice at
every site at a rate q_i[v] (energy per unit time).  This map v -> q is linear and non-local; it contains ordinary
conduction and, without inversion, the part odd in the order (the three-fold heating around a heater).

Local equilibrium F[v] (first order, quasiparticle basis of the Colpa diagonalization):
    'weyl'       : [N0(T(r_ij))]_ij at the midpoint of every pair, with T at the midpoint = (v_i + v_j)/2;
                   the deposited energy is assigned as in realspace.flake_steady (row of H).
    'kubo-mori'  : rho_loc ~ exp(-sum_i h_i / T_i), h_i = (P_i H + H P_i)/2 the energy of site i (each bond split
                   half and half):  F = -(1/T) W o (T^-1 eta H_v T),  (H_v)_ab = H_ab (v_a + v_b)/2,
                   W_nm = (w_n - w_m)/(L_n - L_m)  (w'(L_n) for n = m).  The heat is measured with the same h_i, so
                   drive and probe are conjugate and the response is Onsager-symmetric for any tau(eps).

Collisions.  Each mode relaxes at G_n = 1/tau + 2 alpha |L_n| (or rate(|L_n|)), a pair at (G_n + G_m)/2.
    single channel (default):   rho = A o (G o F[v]),  A = 1/(i (L_n - L_m) + G);   q = E[G o (rho - F[v])].
    with a magnon-magnon channel (mm = dict(tau=..., alpha=..., rate=...)), which conserves the magnon energy at
    every site: it relaxes towards a magnon temperature theta that is NOT imposed but fixed by
    E_j[G_mm o (rho - F[theta])] = 0 for every site j (solved by GMRES);
        rho = A o (G_ph o F[v] + G_mm o F[theta]),  A = 1/(i dL + G_ph + G_mm),  q = E[G_ph o (rho - F[v])].
    The conserving channel needs the Kubo-Mori local equilibrium (energy of a site defined by the same h_i).

Heat balance of a membrane (lattice temperature = v):
    g_ph (L v)_i - q_i[v] = p_i ,
L the nearest-neighbour graph Laplacian (phonon conduction), with the rim tied to a bath at T0 through the bonds it
misses; p the absorbed laser power per site.  Solved by GMRES, each product being a solution of the kinetic equation.
"""
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from ..engines import kinetic as E
from .realspace import colpa, occupations


def _rates(L, tau, alpha=0.0, rate=None):
    if rate is not None:
        return np.asarray(rate(np.abs(L)), float)
    return 1.0 / tau + 2.0 * alpha * np.abs(L)


def _pair(G):
    return 0.5 * (G[:, None] + G[None, :])


def _gmres(op, rhs, M=None, tol=1e-10, restart=60, maxiter=20, x0=None):
    it = [0]
    kw = dict(M=M, restart=restart, maxiter=maxiter, x0=x0,
              callback=lambda pr: it.__setitem__(0, it[0] + 1), callback_type="pr_norm")
    try:
        x, info = spla.gmres(op, rhs, rtol=tol, atol=0.0, **kw)
    except TypeError:                                         # scipy < 1.12
        x, info = spla.gmres(op, rhs, tol=tol, atol=0.0, **kw)
    return x, info, it[0]


class FlakeResponse:
    """
    First-order heating map of a finite piece fl (Flake, RelaxedFlake or any object with H, eta, r, r_sites, site,
    nambu, x0, y0): heat(v) -> q, the energy the magnons hand to the lattice per site and unit time when the
    temperature is T0 + v on the sites.  One Colpa diagonalization; every call costs four products of dense matrices
    (plus the GMRES for the magnon temperature with a magnon-magnon channel).

    T     : background temperature T0
    tau, alpha, rate : relaxation towards the lattice temperature (phonon channel), see the module docstring
    local_eq : 'weyl' (default; equals realspace.flake_steady at order 1) or 'kubo-mori'
    mm    : None or dict(tau=..., alpha=0, rate=None) for an energy-conserving magnon-magnon channel (Kubo-Mori)
    """

    def __init__(self, fl, T, tau, alpha=0.0, rate=None, local_eq="weyl", mm=None):
        if local_eq not in ("weyl", "kubo-mori"):
            raise ValueError("local_eq: 'weyl' or 'kubo-mori'")
        if mm is not None and local_eq != "kubo-mori":
            raise ValueError("a magnon-magnon channel needs local_eq = 'kubo-mori' (site energies h_i)")
        self.fl, self.T, self.tau, self.local_eq = fl, T, tau, local_eq
        L, Tm, Ti = colpa(fl.H, fl.eta)
        self.L, self.Tm, self.Ti = L, Tm, Ti
        dL = L[:, None] - L[None, :]
        self.Gph = _pair(_rates(L, tau, alpha, rate))
        self.Gmm = None if mm is None else _pair(_rates(L, mm.get("tau", np.inf), mm.get("alpha", 0.0),
                                                        mm.get("rate")))
        self.A = 1.0 / (1j * dL + self.Gph + (0.0 if self.Gmm is None else self.Gmm))
        self.ns = len(fl.r_sites)
        if local_eq == "weyl":
            _, X1, _ = occupations(L, T)
            self.A1 = Tm @ (X1[:, None] * Ti)                  # d_T N0 in the site basis
        else:
            w = E.w_occ(L, T)
            h = 1e-6
            wp = (E.w_occ(L + h, T) - E.w_occ(L - h, T)) / (2 * h)
            deg = np.abs(dL) < 1e-9
            self.W = np.where(deg, 0.5 * (wp[:, None] + wp[None, :]), (w[:, None] - w[None, :]) / np.where(deg, 1.0, dL))
            self.etaH = fl.eta[:, None] * fl.H
        self.calls = 0
        self.mm_iters = []

    # -------------------------------------------------------------- pieces
    def F(self, v):
        """First-order local equilibrium for the site temperatures v (quasiparticle basis)."""
        u = np.asarray(v, float)[self.fl.site]
        half = 0.5 * (u[:, None] + u[None, :])
        if self.local_eq == "weyl":
            return self.Ti @ (half * self.A1) @ self.Tm
        return -(1.0 / self.T) * self.W * (self.Ti @ (self.etaH * half) @ self.Tm)

    def energy(self, Y):
        """Energy per physical site of an operator Y given in the quasiparticle basis (nambu Re Tr[h_j X eta])."""
        fl = self.fl
        X = self.Tm @ Y @ self.Ti
        Xe = X * fl.eta[None, :]
        if self.local_eq == "weyl":
            v = fl.nambu * np.real(np.einsum("ij,ji->i", fl.H, Xe))
        else:
            row = np.einsum("ab,ba->a", fl.H, Xe); col = np.einsum("ab,ba->b", fl.H, Xe)
            v = fl.nambu * np.real(0.5 * (row + col))
        return np.bincount(fl.site, weights=v, minlength=self.ns)

    # -------------------------------------------------------------- response
    def heat(self, v, tol=1e-12):
        """Energy handed to the lattice per site and unit time, first order in the site temperatures v."""
        self.calls += 1
        Fv = self.F(v)
        if self.Gmm is None:
            rho = self.A * (self.Gph * Fv)
            return self.energy(self.Gph * (rho - Fv))
        theta = self.magnon_temperature(Fv, tol=tol)
        rho = self.A * (self.Gph * Fv + self.Gmm * self.F(theta))
        return self.energy(self.Gph * (rho - Fv))

    def magnon_temperature(self, Fv, tol=1e-12):
        """Magnon temperature field theta of the conserving channel: E_j[G_mm o (rho - F[theta])] = 0 for all j."""
        rhs = -self.energy(self.Gmm * (self.A * (self.Gph * Fv)))

        def mv(th):
            Ft = self.F(th)
            return self.energy(self.Gmm * (self.A * (self.Gmm * Ft) - Ft))
        op = spla.LinearOperator((self.ns, self.ns), matvec=mv, dtype=float)
        th, info, it = _gmres(op, rhs, tol=tol, restart=200, maxiter=20)
        if info != 0:
            raise RuntimeError(f"magnon temperature: GMRES did not converge (info = {info})")
        self.mm_iters.append(it)
        return th

    def conservation_error(self, v, tol=1e-12):
        """Relative energy non-conservation of the magnon-magnon channel (should be ~ tol)."""
        Fv = self.F(v); theta = self.magnon_temperature(Fv, tol=tol)
        rho = self.A * (self.Gph * Fv + self.Gmm * self.F(theta))
        q = self.energy(self.Gph * (rho - Fv)); c = self.energy(self.Gmm * (rho - self.F(theta)))
        return float(np.abs(c).max() / max(np.abs(q).max(), 1e-300))


# ------------------------------------------------------------------ membrane heat balance
def laplacian(fl, bath="rim"):
    """Nearest-neighbour graph Laplacian of the physical sites of fl (phonon conduction, unit conductance per bond).
    bath = 'rim': every site with fewer neighbours than the most coordinated one is tied to a bath at T0 through the
    bonds it misses (a membrane clamped at its edge); bath = None: free edges (then the Laplacian is singular)."""
    r = fl.r_sites
    d2 = np.sum((r[:, None, :] - r[None, :, :]) ** 2, -1)
    np.fill_diagonal(d2, np.inf)
    nn = np.argwhere(np.abs(d2 - d2.min()) < 1e-6)
    n = len(r)
    z = np.bincount(nn[:, 0], minlength=n).astype(float)
    W = sps.coo_matrix((np.ones(len(nn)), (nn[:, 0], nn[:, 1])), shape=(n, n)).tocsr()
    Lp = sps.diags(z) - W
    if bath == "rim":
        Lp = Lp + sps.diags(z.max() - z)
    return Lp.tocsr()


def heat_balance(resp, p, g_ph=None, ratio=1.0, lap=None, tol=1e-9, x0=None):
    """
    Lattice temperature v of a heated piece:  g_ph (L v)_i - q_i[v] = p_i  (laser power p per site, phonon
    conductance g_ph per bond, L = laplacian(fl) with the rim tied to the bath).  GMRES, preconditioned with the
    Laplacian times g_ph + g_mag, g_mag the magnon conductance per bond estimated by a Rayleigh quotient on p.
    g_ph = None takes g_ph = ratio * g_mag (phonons and magnons in a given proportion).
    Returns dict(v, residual, iterations, g_mag, g_ph, products).
    """
    lap = laplacian(resp.fl) if lap is None else lap
    n = lap.shape[0]
    s = np.asarray(p, float)
    L0 = lap - sps.diags(np.asarray(lap.sum(1)).ravel())        # free Laplacian for the estimate
    g_mag = float(max(s @ resp.heat(s) * -1.0, 0.0) / max(s @ (L0 @ s), 1e-300))
    if g_ph is None:
        g_ph = ratio * g_mag
    pre = spla.splu(((g_ph + g_mag) * lap).tocsc())
    Mpre = spla.LinearOperator((n, n), matvec=pre.solve, dtype=float)
    n0 = resp.calls
    Aop = spla.LinearOperator((n, n), matvec=lambda v: g_ph * (lap @ v) - resp.heat(v), dtype=float)
    v, info, it = _gmres(Aop, s, M=Mpre, tol=tol, x0=x0)
    res = float(np.linalg.norm(g_ph * (lap @ v) - resp.heat(v) - s) / np.linalg.norm(s))
    if info != 0 and res > 10 * tol:
        raise RuntimeError(f"heat balance: GMRES did not converge (residual {res:.2e})")
    return dict(v=v, residual=res, iterations=it, g_mag=g_mag, g_ph=g_ph, products=resp.calls - n0)
