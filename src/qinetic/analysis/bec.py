"""
Magnon Bose-Einstein condensation and magnon Josephson effects.

Units: hbar = k_B = 1, energies in the model's unit, lengths in the lattice unit (densities per unit cell area in 2D,
per unit volume when a periodic stacking direction is added).

1. THERMODYNAMICS OF A PUMPED MAGNON GAS (quasi-equilibrium, chemical potential mu)
----------------------------------------------------------------------------------
A pumped magnon gas thermalizes much faster than it decays (YIG: Demokritov et al., Nature 443, 430 (2006)), so on
intermediate times its occupations are Bose functions with a chemical potential mu conjugate to the magnon number,

    n(mu, T) = sum_bands int d^2k/(2 pi)^2  1 / (e^{(E_n(k) - mu)/T} - 1),       mu < E_min = min_{n,k} E_n(k),
    u(mu, T) = sum_bands int d^2k/(2 pi)^2  E_n(k) / (e^{(E_n(k) - mu)/T} - 1)   (energy density).

E_n(k) are the physical magnon energies of the model (eigenvalues of H for a ferromagnet, |eigenvalues| of K = eta H
in the reduced collinear basis, positive eigenvalues of K in the BdG basis).  For a collinear ferromagnet mu is
conjugate to the magnon number N = S N_sites - S^z_total, exactly; for other orders it is conjugate to the total
number of quasiparticles, which the quadratic Hamiltonian conserves.

Bose-Einstein condensation: as mu -> E_min the thermal density saturates at the critical density
n_c(T) = n(E_min^-, T) when that limit is finite; extra magnons go into the lowest state(s), with condensate density
n_0 = n - n_c(T).  Closed forms for a parabolic minimum E = E_0 + k.M^{-1}.k / 2 (mass tensor M, g degenerate minima,
z = e^{(mu - E_0)/T}):

    2D:  n = - g (m T / 2 pi) ln(1 - z),             m = sqrt(det M)      -> diverges as mu -> E_0: NO BEC at T > 0
         u - E_0 n = g (m T / 2 pi) T Li_2(z)
    3D:  n = g (m T / 2 pi)^{3/2} Li_{3/2}(z),        m^{3/2} -> m3 = sqrt(det M)
         n_c = g zeta(3/2) (m T / 2 pi)^{3/2},  zeta(3/2) = 2.6124,   T_c = (2 pi / m) (n / g zeta(3/2))^{2/3}
         u - E_0 n = (3/2) T g (m T / 2 pi)^{3/2} Li_{5/2}(z)

(Pitaevskii and Stringari, Bose-Einstein Condensation and Superfluidity (OUP 2016), ch. 3; the 2D statement is the
Hohenberg-Mermin-Wagner theorem, Hohenberg, Phys. Rev. 158, 383 (1967).)

Exact lattice reference (linear spin-wave theory of the nearest-neighbour square-lattice ferromagnet, |J| S = JS,
E = Delta + 2 JS (2 - cos kx - cos ky) [+ 2 JzS (1 - cos kz) with a simple-cubic stacking]): expanding the Bose
function, n = sum_{l >= 1} e^{l (mu - Delta)/T} int e^{-l (E - Delta)/T}, and int dk/2pi e^{-a (1 - cos k)} =
e^{-a} I_0(a) (modified Bessel function), so

    n(mu, T) = sum_{l >= 1} e^{-l delta / T} [e^{-a_l} I_0(a_l)]^2 [e^{-b_l} I_0(b_l)],   a_l = 2 JS l / T,
    b_l = 2 JzS l / T, delta = Delta - mu                                    (square_lattice_density).

FINITE GRIDS AND THE CONDENSATE.  On an N x N k grid (a torus of N^2 cells) every k point is one single-particle
state.  The lowest grid state(s) (energy E_0 on the grid; g of them for degenerate minima, e.g. +-k_min in YIG) are
the condensate modes: for a given total density n we solve n = n_0(mu) + n_th(mu) for mu < E_0, with
n_0 = (occupation of the lowest modes) x (density of one state) and n_th the rest.  The finite-grid critical density
is n_c(N) = n_th(mu -> E_0) (lowest modes excluded); it converges as N -> infinity in 3D (to zeta(3/2) (m T/2 pi)^{3/2}
at low T) but grows as (g m T / pi) ln N in 2D: a 2D gas condenses only through its finite size.  A periodic stacking
direction (`perpendicular`) adds a dispersion eps_z(k_z) to every band: a 3D crystal of layers (density per volume).
A finite stack of L layers ([layers] of the input) is a 2D model with L subbands; its lowest subband keeps the 2D
logarithm (weight 1/L per layer), the others approach the 3D gas.

2. JOSEPHSON EFFECTS OF TWO MAGNON CONDENSATES (two-mode Gross-Pitaevskii model)
---------------------------------------------------------------------------------
Two condensates psi_j = sqrt(N_j) e^{i theta_j} coupled through a weak link (Smerzi, Fantoni, Giovanazzi and
Shenoy, PRL 79, 4950 (1997); Raghavan et al., PRA 59, 620 (1999); for magnons: Troncoso and Nunez, Ann. Phys. 346, 182
(2014); Nakata, van Hoogdalem, Simon and Loss, PRB 90, 144419 (2014)):

    i dpsi_1/dt = (E_1 + U_1 |psi_1|^2) psi_1 - K psi_2,       i dpsi_2/dt = (E_2 + U_2 |psi_2|^2) psi_2 - K psi_1.

With z = (N_1 - N_2)/N_T, phi = theta_2 - theta_1 and the time t' = 2 K t:

    dz/dt'   = - sqrt(1 - z^2) sin phi
    dphi/dt' = Delta_E + Lambda z + z cos phi / sqrt(1 - z^2),
    Lambda = U N_T / 2K  (U = (U_1 + U_2)/2),     Delta_E = (E_1 - E_2)/2K + (U_1 - U_2) N_T / 4K,

with the conserved energy H = Lambda z^2 / 2 - sqrt(1 - z^2) cos phi + Delta_E z.  Closed forms (Delta_E = 0):
  * dc Josephson effect: magnon current from 1 to 2, I = -dN_1/dt = I_c sqrt(1 - z^2) sin phi, I_c = K N_T
    (= 2 K sqrt(N_1 N_2) at z = 0); each magnon carries spin hbar, so the spin current is hbar I;
  * plasma (small) oscillations of z and phi at omega_p = 2 K sqrt(1 + Lambda);
  * macroscopic quantum self-trapping (<z> != 0) for H(z_0, phi_0) > 1, i.e.
    Lambda > Lambda_c = [1 + sqrt(1 - z_0^2) cos phi_0] / (z_0^2 / 2);
  * ac Josephson effect: a chemical-potential difference Delta mu = mu_1 - mu_2, mu_j = E_j + U_j N_j, winds the phase,
    dphi/dt = Delta mu (for |Delta mu| >> K) and the current oscillates at omega_J = |Delta mu| / hbar; for magnons a
    field step Delta B between the condensates gives omega_J = g mu_B Delta B / hbar (Nakata et al. 2014).  Lambda = 0
    is a Rabi problem with the exact frequency sqrt(Delta_mu^2 + 4 K^2).

Two-mode parameters from a lattice model (the two-mode construction of Milburn et al., PRA 55, 4318 (1997) and
Raghavan et al. 1999, on the lattice): the weak-link geometry is cut from the model's Bloch table (weak_link_chain);
its two lowest single-magnon states phi_+ (even) and phi_- (odd) give the localized modes
phi_{1,2} = (phi_+ +- phi_-)/sqrt 2 and

    E_j = <phi_j|H|phi_j>,   K = -<phi_1|H|phi_2> = (E_- - E_+)/2,   U_j = U sum_i |phi_j(i)|^4,

with U the on-site Hartree interaction of the magnons.  For spins along z with single-ion anisotropy K_a (S^z)^2,
S^z = S - n exactly, so K_a (S^z)^2 = const - K_a (2S - 1) n + K_a a^dag a^dag a a: the quadratic part is the package's
LSWT term and the quartic one is (U/2) a^dag a^dag a a with U = 2 K_a (hartree_U_from_anisotropy).  The isotropic
exchange gives no interaction between magnons of a uniform condensate (uniform precession of an isotropic
ferromagnet is exact); its quartic terms are of order |grad psi|^2 |psi|^2 and are neglected (dilute condensate,
|psi_i|^2 << 2S).  lattice_gp integrates the discrete Gross-Pitaevskii equation on the whole lattice,
i dpsi_i/dt = sum_j H_ij psi_j + U |psi_i|^2 psi_i, to test the two-mode reduction.
"""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize
from scipy.special import gamma, ive, spence, zeta

# =====================================================================================================================
# 1. Thermodynamics
# =====================================================================================================================


def physical_energies(model, k):
    """Physical magnon energies at the k points k (shape (..., 2)), sorted, shape (..., n_modes).
    Ferromagnet (metric = identity): eigenvalues of H.  Reduced collinear basis (nambu = 1, metric diag(+-1)): the
    |eigenvalues| of K = eta H (a negative one is the magnon of opposite spin at -k; the grids used here are symmetric
    under k -> -k, so it can be counted at k).  BdG basis (nambu = 1/2): the positive eigenvalues of K."""
    if model.species.statistics != "bose":
        raise ValueError("magnon condensation needs a bosonic model")
    H = model.H(np.asarray(k, float))
    eta = np.asarray(model.species.metric, float)
    if np.allclose(eta, np.eye(eta.shape[0])):
        return np.linalg.eigvalsh(H)
    L = np.linalg.eigvals(np.einsum("ij,...jk->...ik", eta, H)).real
    if model.species.nambu == 1.0:
        return np.sort(np.abs(L), axis=-1)
    L = np.sort(L, axis=-1)
    return L[..., L.shape[-1] // 2:]                                  # the positive half of the +-E pairs


def ferromagnetic_stacking(JzS, c=1.0):
    """Perpendicular dispersion of a periodic stacking with ferromagnetic exchange |J_z| S between equivalent sites
    of neighbouring layers (distance c):  eps_z(k_z) = 2 JzS (1 - cos k_z c).  For a collinear ferromagnet this
    shift is the same for every band (exact in LSWT): H(k, k_z) = H(k) + eps_z(k_z) 1."""
    return lambda kz: 2.0 * JzS * (1.0 - np.cos(kz * c))


def bose_occupation(E, mu, T):
    """1 / (e^{(E - mu)/T} - 1) for E > mu (no vacuum term)."""
    with np.errstate(over="ignore"):
        return 1.0 / np.expm1((np.asarray(E, float) - mu) / T)


class MagnonGas:
    """Magnon gas of a model at chemical potential mu on a periodic k grid.

    N       : k points along b1 and b2 (an integer or (N1, N2); shift in units of the grid step, 0 keeps k = 0)
    perpendicular : None (a 2D gas, densities per unit area) or a function eps_z(k_z) added to every band (a periodic
              stacking with interlayer distance c; densities per unit volume), with Nz points along k_z
    degen_tol : modes within this energy of the grid minimum E_0 are the condensate modes
    """

    def __init__(self, model, N=200, shift=0.0, perpendicular=None, Nz=1, c=1.0, degen_tol=1e-9):
        lat = model.lattice
        N1, N2 = (int(N), int(N)) if np.ndim(N) == 0 else (int(N[0]), int(N[1]))
        u1, u2 = (np.arange(N1) + shift) / N1, (np.arange(N2) + shift) / N2
        U, V = np.meshgrid(u1, u2, indexing="ij")
        k = U[..., None] * lat.b1 + V[..., None] * lat.b2
        E = physical_energies(model, k).reshape(N1 * N2, -1)            # (k points, bands)
        weight = abs(lat.b1[0] * lat.b2[1] - lat.b1[1] * lat.b2[0]) / (N1 * N2) / (2 * np.pi) ** 2
        if perpendicular is not None:
            kz = 2 * np.pi * np.arange(int(Nz)) / (int(Nz) * c)
            E = E[:, :, None] + np.asarray(perpendicular(kz), float)[None, None, :]
            weight = weight / (int(Nz) * c)                              # int dk_z / 2 pi over 2 pi / c
        self.model, self.N1, self.N2, self.Nz = model, N1, N2, int(Nz)
        self.dim = 2 if perpendicular is None else 3
        self.E = E.ravel()                                               # every single-particle state once
        self.weight = weight                                             # density carried by one occupied state
        if self.E.min() < -1e-12:
            raise ValueError(f"negative magnon energy {self.E.min():.3e}: the order is unstable")
        self.E0 = float(self.E.min())
        self.lowest = self.E - self.E0 < degen_tol
        self.g = int(np.sum(self.lowest))                                # number of condensate modes on the grid

    # ---------------------------------------------------------------- densities
    def _check_mu(self, mu):
        if mu >= self.E0:
            raise ValueError(f"mu = {mu} must lie below the lowest magnon energy E_0 = {self.E0}")

    def density(self, mu, T, exclude_lowest=False):
        """n(mu, T): magnons per unit area (2D) or volume (3D); exclude_lowest drops the condensate modes."""
        self._check_mu(mu)
        f = bose_occupation(self.E, mu, T)
        if exclude_lowest:
            f = np.where(self.lowest, 0.0, f)
        return float(np.sum(f) * self.weight)

    def energy_density(self, mu, T):
        """u(mu, T) = sum E f(E - mu): magnon energy per unit area (volume)."""
        self._check_mu(mu)
        return float(np.sum(self.E * bose_occupation(self.E, mu, T)) * self.weight)

    def critical_density(self, T):
        """Finite-grid critical density n_c(N) = n_th(mu -> E_0): every state but the condensate modes, at mu = E_0."""
        Ex = self.E[~self.lowest]
        return float(np.sum(bose_occupation(Ex, self.E0, T)) * self.weight)

    def density_below(self, delta, T):
        """n at mu = E_0 - delta (delta > 0), with the energies measured from E_0 (no round-off as delta -> 0)."""
        return float(np.sum(bose_occupation(self.E - self.E0, -delta, T)) * self.weight)

    def solve_mu(self, n, T):
        """Chemical potential at total density n (condensate modes included), mu < E_0.  Returns mu; the distance
        delta = E_0 - mu is self.last_delta (exact, also when it is below the round-off of mu)."""
        def excess(x):                                                   # x = ln[(E_0 - mu)/T]
            return np.log(self.density_below(T * np.exp(x), T)) - np.log(n)
        x_hi = 0.0                                                       # delta = T e^{x_hi}: density below n
        while self.density_below(T * np.exp(x_hi), T) > n:
            x_hi += 1.0
        x = brentq(excess, -500.0, x_hi, xtol=1e-13, rtol=1e-15)
        self.last_delta = T * np.exp(x)
        return self.E0 - self.last_delta

    def condensate(self, n, T):
        """Split a total density n at temperature T: mu, delta = E_0 - mu, condensate density n0 (occupation of the
        lowest grid modes), thermal density n_th = n - n0 and condensate fraction n0 / n."""
        mu = self.solve_mu(n, T)
        delta = self.last_delta
        n0 = float(self.g * bose_occupation(0.0, -delta, T) * self.weight)
        return dict(mu=mu, delta=delta, n0=n0, n_th=n - n0, fraction=n0 / n)

    def critical_temperature(self, n, Tlo=1e-3, Thi=10.0):
        """T at which the finite-grid critical density equals n (3D: converges to T_c as N grows)."""
        return brentq(lambda T: self.critical_density(T) - n, Tlo, Thi, xtol=1e-13)


# ----------------------------------------------------------------- band minimum and effective mass
def lowest_band(model, k):
    """Lowest physical magnon energy at the k points k."""
    return physical_energies(model, k)[..., 0]


def band_minimum(model, N=64, h=1e-4, tol=1e-9):
    """Minima of the lowest magnon band: refined positions, energies, mass tensors.
    The grid local minima within 1e-3 of the global one are refined (Nelder-Mead); minima equal up to a reciprocal
    lattice vector are merged.  Mass tensor M = (d^2 E / dk_a dk_b)^{-1} by central differences (step h; error
    O(h^2)).  Returns dict(E0, minima=[dict(k, E, M, m)], g, m) with m = sqrt(det M) (the 2D density-of-states mass)
    and g the number of degenerate minima."""
    lat = model.lattice
    u = np.arange(N) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    k = U[..., None] * lat.b1 + V[..., None] * lat.b2
    E = lowest_band(model, k)
    nb = [np.roll(np.roll(E, a, 0), b, 1) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    local = np.all([E <= x for x in nb], axis=0) & (E < E.min() + 1e-3)
    f = lambda q: float(lowest_band(model, np.asarray(q)[None])[0])
    B = np.array([lat.b1, lat.b2])
    found = []
    for idx in zip(*np.nonzero(local)):
        r = minimize(f, k[idx], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-15, maxiter=4000))
        q = r.x
        frac = np.linalg.solve(B.T, q) % 1.0                              # reduced to the first cell of b1, b2
        frac[np.isclose(frac, 1.0, atol=1e-6)] = 0.0
        if any(np.allclose(frac, m_["frac"], atol=1e-5) for m_ in found):
            continue
        Hs = np.zeros((2, 2))
        for a in range(2):
            for b in range(2):
                ea, eb = np.eye(2)[a] * h, np.eye(2)[b] * h
                Hs[a, b] = (f(q + ea + eb) - f(q + ea - eb) - f(q - ea + eb) + f(q - ea - eb)) / (4 * h * h)
        M = np.linalg.inv(Hs)
        found.append(dict(k=q, frac=frac, E=float(r.fun), M=M, m=float(np.sqrt(np.linalg.det(M)))))
    E0 = min(m_["E"] for m_ in found)
    minima = [m_ for m_ in found if m_["E"] - E0 < tol]
    return dict(E0=E0, minima=minima, g=len(minima), m=minima[0]["m"])


# ----------------------------------------------------------------- closed forms (parabolic minimum)
def polylog_exp(s, x):
    """Li_s(e^{-x}) for x >= 0 (Bose-Einstein function g_s).  s = 1: -ln(1 - e^{-x}); s = 2: Li_2 (scipy spence);
    other s > 1: the series sum_l e^{-lx} / l^s for x >= 1.5, and for x < 1.5 Robinson's expansion
    Li_s(e^{-x}) = Gamma(1 - s) x^{s-1} + sum_{k>=0} zeta(s - k) (-x)^k / k!  (non-integer s, converges for
    x < 2 pi);  x = 0: zeta(s)."""
    x = float(x)
    if x < 0:
        raise ValueError("polylog_exp: x = (E_0 - mu)/T must be >= 0")
    if s == 1:
        return float(-np.log(-np.expm1(-x))) if x > 0 else np.inf
    if s == 2:
        return float(spence(-np.expm1(-x)))                              # Li_2(z) = spence(1 - z)
    if x == 0:
        return float(zeta(s))
    if x >= 1.5:
        l = np.arange(1, int(40 / x) + 3)
        return float(np.sum(np.exp(-l * x) / l ** s))
    out, term = gamma(1 - s) * x ** (s - 1), 1.0
    for kk in range(60):
        out += zeta(s - kk) * term
        term *= -x / (kk + 1)
    return float(out)


def parabolic_density_2d(mu, T, m, E0=0.0, g=1):
    """n = -g (m T / 2 pi) ln(1 - e^{(mu - E0)/T}): a 2D parabolic minimum (per unit area)."""
    return g * m * T / (2 * np.pi) * polylog_exp(1, (E0 - mu) / T)


def parabolic_energy_2d(mu, T, m, E0=0.0, g=1):
    """u = E0 n + g (m T / 2 pi) T Li_2(e^{(mu - E0)/T}) (2D parabolic minimum)."""
    return E0 * parabolic_density_2d(mu, T, m, E0, g) + g * m * T ** 2 / (2 * np.pi) * polylog_exp(2, (E0 - mu) / T)


def parabolic_density_3d(mu, T, m3, E0=0.0, g=1):
    """n = g m3 (T / 2 pi)^{3/2} Li_{3/2}(e^{(mu - E0)/T}), m3 = sqrt(det M) (= m^{3/2} if isotropic); per volume."""
    return g * m3 * (T / (2 * np.pi)) ** 1.5 * polylog_exp(1.5, (E0 - mu) / T)


def parabolic_energy_3d(mu, T, m3, E0=0.0, g=1):
    """u = E0 n + (3/2) T g m3 (T/2 pi)^{3/2} Li_{5/2}(z)."""
    return (E0 * parabolic_density_3d(mu, T, m3, E0, g)
            + 1.5 * T * g * m3 * (T / (2 * np.pi)) ** 1.5 * polylog_exp(2.5, (E0 - mu) / T))


def critical_density_3d(T, m3, g=1):
    """n_c = g zeta(3/2) m3 (T / 2 pi)^{3/2}."""
    return float(g * zeta(1.5) * m3 * (T / (2 * np.pi)) ** 1.5)


def critical_temperature_3d(n, m3, g=1):
    """T_c = 2 pi (n / (g zeta(3/2) m3))^{2/3}  (isotropic: (2 pi / m) (n / g zeta(3/2))^{2/3})."""
    return float(2 * np.pi * (n / (g * zeta(1.5) * m3)) ** (2.0 / 3.0))


def square_lattice_density(delta, T, JS, JzS=None, L0=100000):
    """Exact LSWT magnon density of the nearest-neighbour square-lattice ferromagnet (per unit area), or of its
    simple-cubic stacking with interlayer JzS (per unit volume), at delta = E_min - mu >= 0:

        n = sum_{l>=1} e^{-l delta/T} F(a l)^2 [F(b l)],   F(a) = e^{-a} I_0(a),  a = 2 JS / T,  b = 2 JzS / T.

    Terms l <= L0 are summed exactly.  2D (delta > 0): the tail uses F(a)^2 = (2 pi a)^{-1} [1 + 1/(4a) + 5/(32 a^2)
    + O(a^-3)] (Hankel expansion of I_0) with the tail sums of Li_1 and Li_2 (the a^-2 term bounded by its l^-3 sum).
    3D: delta > 0 needs e^{-L0 delta/T} negligible; at delta = 0 the tail uses F(a)^2 F(b) = (2 pi)^{-3/2}
    (a^2 b)^{-1/2} [1 + (1/(4a) + 1/(8b)) + O(a^-2)] with Hurwitz zeta sums."""
    a = 2.0 * JS / T
    x = delta / T
    l = np.arange(1, L0 + 1, dtype=float)
    ex = np.exp(-l * x)
    if JzS is None:
        if x <= 0:
            raise ValueError("2D: the density diverges at mu = E_min (no BEC); give delta > 0")
        head = np.sum(ex * ive(0, a * l) ** 2)
        tail1 = polylog_exp(1, x) - np.sum(ex / l)                       # sum_{l > L0} e^{-lx} / l
        tail2 = polylog_exp(2, x) - np.sum(ex / l ** 2)
        tail3 = 0.5 / L0 ** 2 * np.exp(-L0 * x)                           # ~ sum_{l > L0} e^{-lx} / l^3
        return float(head + (tail1 + tail2 / (4 * a) + 5.0 / 32.0 * tail3 / a ** 2) / (2 * np.pi * a))
    b = 2.0 * JzS / T
    head = np.sum(ex * ive(0, a * l) ** 2 * ive(0, b * l))
    if x > 0:
        if np.exp(-L0 * x) > 1e-18:
            raise ValueError("3D with delta > 0: raise L0 (series not converged)")
        return float(head)
    pref = (2 * np.pi) ** -1.5 / np.sqrt(a * a * b)
    tail = pref * (zeta(1.5, L0 + 1) + (1 / (4 * a) + 1 / (8 * b)) * zeta(2.5, L0 + 1))
    return float(head + tail)


# =====================================================================================================================
# 2. Josephson effects: two-mode model and lattice Gross-Pitaevskii
# =====================================================================================================================


def hartree_U_from_anisotropy(K_a):
    """On-site magnon-magnon interaction U of the Gross-Pitaevskii energy (U/2) sum_i |psi_i|^4 from the single-ion
    anisotropy K_a (S^z)^2 of spins along z:  K_a n^2 = K_a (a^dag a^dag a a + n)  ->  U = 2 K_a
    (K_a > 0: hard axis along the magnetization, which the field stabilizes; repulsive magnons)."""
    return 2.0 * K_a


@dataclass
class TwoMode:
    """Two weakly coupled condensates (Smerzi et al. 1997):  H = sum_j (E_j N_j + U_j N_j^2 / 2) - K (psi_1^* psi_2
    + c.c.).  hbar = 1."""
    E1: float
    E2: float
    U1: float
    U2: float
    K: float

    # -------------------------------------------------- Smerzi's parameters and closed forms
    def Lambda(self, NT):
        """Lambda = U N_T / 2K with U = (U_1 + U_2)/2."""
        return 0.5 * (self.U1 + self.U2) * NT / (2 * self.K)

    def DeltaE(self, NT):
        """Delta_E = (E_1 - E_2)/2K + (U_1 - U_2) N_T / 4K."""
        return (self.E1 - self.E2) / (2 * self.K) + (self.U1 - self.U2) * NT / (4 * self.K)

    def plasma_frequency(self, NT):
        """omega_p = 2 K sqrt(1 + Lambda) (small oscillations about z = phi = 0, Delta_E = 0)."""
        return 2 * self.K * np.sqrt(1 + self.Lambda(NT))

    def critical_current(self, NT):
        """I_c = K N_T: I = I_c sqrt(1 - z^2) sin phi (magnons per unit time, from 1 to 2)."""
        return self.K * NT

    def NT_for_Lambda(self, Lam):
        """Total magnon number with a given Lambda."""
        return 2 * self.K * Lam / (0.5 * (self.U1 + self.U2))

    @staticmethod
    def energy(z, phi, Lam, dE=0.0):
        """Conserved H = Lambda z^2/2 - sqrt(1 - z^2) cos phi + Delta_E z (units of 2K)."""
        return 0.5 * Lam * z ** 2 - np.sqrt(1 - z ** 2) * np.cos(phi) + dE * z

    @staticmethod
    def lambda_c(z0, phi0=0.0):
        """Self-trapping threshold Lambda_c = [1 + sqrt(1 - z0^2) cos phi0] / (z0^2 / 2) (Smerzi et al. 1997)."""
        return (1 + np.sqrt(1 - z0 ** 2) * np.cos(phi0)) / (0.5 * z0 ** 2)

    # -------------------------------------------------- dynamics
    def initial(self, NT, z0, phi0):
        """psi_1 = sqrt(N_1), psi_2 = sqrt(N_2) e^{i phi0}."""
        return np.array([np.sqrt(0.5 * NT * (1 + z0)), np.sqrt(0.5 * NT * (1 - z0)) * np.exp(1j * phi0)])

    def rhs(self, t, y):
        p1, p2 = y[0] + 1j * y[1], y[2] + 1j * y[3]
        d1 = -1j * ((self.E1 + self.U1 * abs(p1) ** 2) * p1 - self.K * p2)
        d2 = -1j * ((self.E2 + self.U2 * abs(p2) ** 2) * p2 - self.K * p1)
        return [d1.real, d1.imag, d2.real, d2.imag]

    def evolve(self, NT, z0, phi0, t, rtol=1e-11, atol=1e-12):
        """Integrate the two-mode GP equations (complex amplitudes, physical time t, DOP853).  Returns dict
        t, z, phi (unwrapped), N1, N2, I (current from 1 to 2, -dN_1/dt = 2 K Im(psi_1^* psi_2))."""
        p = self.initial(NT, z0, phi0)
        sol = solve_ivp(self.rhs, (t[0], t[-1]), [p[0].real, p[0].imag, p[1].real, p[1].imag], t_eval=t,
                        method="DOP853", rtol=rtol, atol=atol)
        p1, p2 = sol.y[0] + 1j * sol.y[1], sol.y[2] + 1j * sol.y[3]
        N1, N2 = abs(p1) ** 2, abs(p2) ** 2
        phi = np.unwrap(np.angle(p2) - np.angle(p1))
        I = 2 * self.K * np.imag(np.conj(p1) * p2)
        return dict(t=sol.t, z=(N1 - N2) / (N1 + N2), phi=phi, N1=N1, N2=N2, I=I)


def oscillation_frequency(t, x):
    """Angular frequency of a periodic signal from its upward crossings of the mid level (linear interpolation
    between samples); needs several periods."""
    y = x - 0.5 * (x.max() + x.min())
    i = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]
    tc = t[i] - y[i] * (t[i + 1] - t[i]) / (y[i + 1] - y[i])
    if len(tc) < 2:
        return 0.0
    return 2 * np.pi * (len(tc) - 1) / (tc[-1] - tc[0])


def self_trapping_threshold(z0, phi0=0.0, t_max=200.0, lo=None, hi=None, iters=40):
    """Lambda above which the (z, phi) dynamics (time in units of 1/2K, Delta_E = 0) no longer crosses z = 0 within
    t_max: bisection with our own ODE integration (to compare with TwoMode.lambda_c).  Near the separatrix the period
    grows logarithmically, so the bracket shrinks exponentially with t_max."""
    def trapped(Lam):
        def f(t, y):
            z, ph = y
            r = np.sqrt(max(1 - z * z, 1e-300))
            return [-r * np.sin(ph), Lam * z + z * np.cos(ph) / r]
        ev = lambda t, y: y[0]
        ev.terminal = True
        s = solve_ivp(f, (0, t_max), [z0, phi0], events=ev, method="DOP853", rtol=1e-12, atol=1e-13)
        return len(s.t_events[0]) == 0
    lc = TwoMode.lambda_c(z0, phi0)
    lo = 0.5 * lc if lo is None else lo
    hi = 2.0 * lc if hi is None else hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if trapped(mid) else (mid, hi)
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------- the weak link, cut from the lattice model
def weak_link_chain(model, n_left, n_right, link=0.1, offset_right=0.0):
    """Real-space single-magnon Hamiltonian of a weak link along a1:

        left block (n_left cells) | link (bonds across scaled by `link`) | right block (n_right cells)

    built from the Bloch table at k_2 = 0 (a condensate uniform along a2: the junction per row of cells).  Free
    surfaces of a collinear ferromagnet: every bond present contributes its exchange field -Re t_ij to the on-site
    energy, so the outer ends and the scaled link bonds lose exactly what they miss (the uniform state of an isolated
    block keeps the bulk k = 0 energy; exact for Heisenberg exchange plus out-of-plane DMI, whose hopping is
    imaginary).  offset_right: extra on-site energy on the right block (a field step Delta B between the blocks gives
    E_2 - E_1 = Delta B for spins along +z).  Returns dict(H, left (bool mask), cells, d)."""
    eta = np.asarray(model.species.metric, float)
    if not np.allclose(eta, np.eye(eta.shape[0])) or model.bdg:
        raise ValueError("weak_link_chain: a collinear ferromagnet (magnon number conserved, metric = 1) is needed")
    d = model.dim
    table = {}                                                            # 1D table at k_2 = 0
    for (n1, n2), M in model.hoppings.items():
        table[n1] = table.get(n1, np.zeros((d, d), complex)) + M

    def offdiag(n1):
        M = table[n1].copy()
        if n1 == 0:
            np.fill_diagonal(M, 0.0)
        return M
    # on-site part from field and anisotropy: H(0)_ii + sum of the real parts of all hoppings of site i
    eps = np.real(np.diag(table[0])) + sum(np.real(offdiag(n1)).sum(axis=1) for n1 in table)
    nc = n_left + n_right
    H = np.zeros((nc * d, nc * d), complex)
    for c in range(nc):
        for n1 in table:
            c2 = c + n1
            if 0 <= c2 < nc:
                f = link if (c < n_left) != (c2 < n_left) else 1.0
                H[c * d:(c + 1) * d, c2 * d:(c2 + 1) * d] += f * offdiag(n1)
    onsite = np.tile(eps, nc) - np.real(H).sum(axis=1)
    onsite[n_left * d:] += offset_right
    H[np.diag_indices_from(H)] += onsite
    if not np.allclose(H, H.conj().T, atol=1e-12):
        raise ValueError("weak_link_chain: the real-space Hamiltonian is not Hermitian")
    left = np.zeros(nc * d, bool)
    left[:n_left * d] = True
    return dict(H=H, left=left, cells=nc, d=d)


def two_mode_from_lattice(H, left, U, H_modes=None):
    """Two-mode parameters of a weak-link Hamiltonian H (real space, Hermitian) with on-site interaction U
    (Milburn et al. 1997; Raghavan et al. 1999): from the two lowest states phi_+ (even), phi_- (odd) of the
    symmetric junction H_modes (default H), phi_{1,2} = (phi_+ +- phi_-)/sqrt 2 (1: mostly on the left), and

        E_j = <phi_j|H|phi_j>,   K = -Re <phi_1|H|phi_2>,   U_j = U sum_i |phi_j(i)|^4.

    For an asymmetric junction (e.g. a field step, H = H_modes + V) the modes stay those of the symmetric one and V
    enters through E_j (the eigenstates of H itself are already localized when |V| >> K).  Returns
    (TwoMode, dict(phi1, phi2, levels, gap)), gap = E_3 - E_2 of H_modes: the spacing to the next single-magnon state,
    which must exceed K and the interaction energy U_j N_j for the two-mode reduction to hold."""
    Hm = H if H_modes is None else H_modes
    w, v = np.linalg.eigh(Hm)
    pp, pm = v[:, 0], v[:, 1]
    pp = pp * np.exp(-1j * np.angle(pp[np.argmax(abs(pp))]))           # real, nodeless ground state
    pm = pm * np.exp(-1j * np.angle(pm[np.argmax(abs(pm))]))
    p1, p2 = (pp + pm) / np.sqrt(2), (pp - pm) / np.sqrt(2)
    if np.sum(abs(p1[left]) ** 2) < 0.5:
        p1, p2 = p2, p1
    E1 = float(np.real(np.conj(p1) @ H @ p1))
    E2 = float(np.real(np.conj(p2) @ H @ p2))
    K = float(-np.real(np.conj(p1) @ H @ p2))
    tm = TwoMode(E1=E1, E2=E2, U1=float(U * np.sum(abs(p1) ** 4)), U2=float(U * np.sum(abs(p2) ** 4)), K=K)
    return tm, dict(phi1=p1, phi2=p2, levels=w[:4], gap=float(w[2] - w[1]))


def lattice_initial(info, NT, z0, phi0):
    """Lattice amplitudes sqrt(N_1) phi_1 + sqrt(N_2) e^{i phi0} phi_2 (the two-mode initial state on the lattice)."""
    return (np.sqrt(0.5 * NT * (1 + z0)) * info["phi1"]
            + np.sqrt(0.5 * NT * (1 - z0)) * np.exp(1j * phi0) * info["phi2"])


def lattice_gp(H, U, psi0, t, rtol=1e-10, atol=1e-12):
    """Discrete Gross-Pitaevskii equation on the lattice, i dpsi_i/dt = sum_j H_ij psi_j + U |psi_i|^2 psi_i
    (DOP853).  Returns the amplitudes psi(t), shape (len(t), n_sites)."""
    n = len(psi0)

    def f(_, y):
        p = y[:n] + 1j * y[n:]
        dp = -1j * (H @ p + U * abs(p) ** 2 * p)
        return np.concatenate([dp.real, dp.imag])
    s = solve_ivp(f, (t[0], t[-1]), np.concatenate([psi0.real, psi0.imag]), t_eval=t, method="DOP853",
                  rtol=rtol, atol=atol)
    return (s.y[:n] + 1j * s.y[n:]).T


def link_current(H, left, psi):
    """Magnon current from the left to the right block, I = -dN_left/dt = -2 sum_{i in L, j in R} Im(psi_i^* H_ij
    psi_j) (continuity; the on-site interaction carries no current).  psi: (..., n_sites)."""
    HLR = H[np.ix_(left, ~left)]
    return -2 * np.imag(np.einsum("...i,ij,...j->...", np.conj(psi[..., left]), HLR, psi[..., ~left]))


def imbalance(left, psi):
    """z = (N_left - N_right) / N_T of lattice amplitudes psi (..., n_sites)."""
    n = abs(psi) ** 2
    NL, NR = n[..., left].sum(-1), n[..., ~left].sum(-1)
    return (NL - NR) / (NL + NR)
