"""
Edge spin accumulation from the magnon spin Nernst effect, and its detection by the inverse spin Hall effect (ISHE)
in heavy-metal contacts at the edges.

Set-up.  A bar of a collinear magnet (spins along z) of width w (y in [-w/2, w/2]), long along x, with a uniform
longitudinal temperature gradient d_xT.  The spin Nernst effect drives a transverse spin current; it piles up spin
at the edges, where it relaxes and diffuses back (Zhang and Cheng, Phys. Rev. Applied 16, 034035 (2021); the
chemical-potential formulation of Cornelissen et al., Phys. Rev. B 94, 014412 (2016)).

Magnon spin transport (all spin currents counted in units of hbar, i.e. number currents of spin 1; spin along the
package convention -hbar z, see engines/responses.py):
    s      = chi mu                                   spin density (1/m^3), mu the magnon spin chemical potential (J):
                                                      a magnon of spin charge q is occupied as n_B(eps - q mu)
    j_y    = -sigma_m d_y mu + alpha_xy d_x T         spin current density (1/(m^2 s)); alpha_xy the transport spin
                                                      Nernst coefficient (j_c = -alpha_cb d_bT, alpha_yx = -alpha_xy)
    d_y j_y = -s / tau_s                              steady state, tau_s the magnon spin lifetime (non-conserving
                                                      processes, not the momentum relaxation time tau of the engine)
  ->  mu'' = mu / lambda^2,   lambda = sqrt(D tau_s),   D = sigma_m / chi      (magnon spin diffusion length)
General solution mu(y) = A cosh(y/lambda) + B sinh(y/lambda).

Boundary conditions at each edge (outward normal n = +-y):  n j_y = G_eff mu  (spin current leaving the magnet).
    open edge        : G_eff = 0                       (no spin current through the edge)
    metal contact    : an interface spin conductance G_s (1/(J m^2 s)), j = G_s (mu - mu_e), in series with the
                       spin-diffusion impedance of the metal (thickness d, spin diffusion length lambda_e, spin
                       conductivity sigma_e = sigma_c / (4 e^2) for the spin accumulation mu_e = mu_up - mu_down,
                       outer face without spin current):
                           mu_e(0) = Z_e j,   Z_e = lambda_e coth(d / lambda_e) / sigma_e,
                           G_eff = G_s / (1 + G_s Z_e).
    The mean spin current density in the metal, over its thickness, is
                           <j_e> = j (lambda_e / d) tanh(d / (2 lambda_e)),
    and the ISHE in a metal strip of length l along x, open circuit, gives the voltage
                           V = (2 e theta_SH / sigma_c) l <j_e>   (sign: + for spin z flowing along +y),
    i.e. E = theta_SH (2e/hbar) J_s x s with J_s = hbar j along y and spin s = z: E along x.

Closed forms (tests and benchmark):
    open edges         mu(y) = (alpha_xy d_xT / sigma_m) lambda sinh(y/lambda) / cosh(w / (2 lambda)),
                       s(+-w/2) = +-(alpha_xy d_xT lambda / D) tanh(w / (2 lambda));
    identical contacts j(w/2) = alpha_xy d_xT eta_m / [eta_m + coth(w/2lambda) (1 + eta_e coth(d/lambda_e))],
                       eta_m = G_s lambda / sigma_m,  eta_e = G_s lambda_e / sigma_e
                       (Zhang and Cheng, Eq. 5, with their eta_e = our eta_e / 2: they split up and down magnons).

The magnon coefficients come from the engine (`coefficients_from_engine`): alpha_xy (linear, spin, gradient drive,
transport Hall coefficient), sigma_m (linear, spin, 'zeeman' drive: the response to a gradient of the spin
chemical potential, Drude part times tau) and chi (band sum of q^2 (-dn_B/d eps)).  The metal and interface
parameters (G_s, lambda_e, sigma_c, theta_SH, d) and the spin lifetime tau_s are inputs.
Units: SI at the interface.

Not included: the longitudinal spin Seebeck current (zero for a compensated collinear antiferromagnet at zero
field; with a field it accumulates spin at the ends x = 0, L, not at the side edges), the ends of a finite bar
(the solution is that of a bar long compared with lambda), and spin currents normal to the film (a contact on the
top surface collects a spin current along z with spin z, which gives no ISHE voltage).
"""
from dataclasses import dataclass
import numpy as np

from ..analysis.tools import MEV, HBAR, KB

from ..units import E_CHARGE      # noqa: E402  C


# ------------------------------------------------------------------ inputs
@dataclass
class MagnonSpinTransport:
    """
    Magnon spin transport coefficients (3D, SI):
      alpha_xy : transport spin Nernst coefficient, 1/(m s K)   (j_y = alpha_xy d_xT, spin in units of hbar)
      sigma_m  : spin conductivity for a gradient of mu, 1/(J m s)
      chi      : spin susceptibility d s / d mu, 1/(J m^3)
      tau_s    : magnon spin lifetime, s
    """
    alpha_xy: float
    sigma_m: float
    chi: float
    tau_s: float

    @property
    def D(self):
        """Spin diffusion constant sigma_m / chi (m^2/s)."""
        return self.sigma_m / self.chi

    @property
    def length(self):
        """Magnon spin diffusion length sqrt(D tau_s) (m)."""
        return np.sqrt(self.D * self.tau_s)

    @classmethod
    def from_length(cls, alpha_xy, sigma_m, chi, length):
        """Fix tau_s from a given spin diffusion length (m)."""
        return cls(alpha_xy, sigma_m, chi, length ** 2 * chi / sigma_m)


@dataclass
class MetalContact:
    """
    Heavy-metal contact on one edge (side contact, spin current flowing along y into the metal):
      G_s        : interface spin conductance, 1/(J m^2 s)   (j = G_s (mu - mu_e))
      thickness  : extent d of the metal along y, m
      lambda_e   : spin diffusion length of the metal, m
      sigma_c    : charge conductivity of the metal, S/m
      theta_SH   : spin Hall angle
      length     : length l of the strip along x (for the voltage), m
    """
    G_s: float
    thickness: float = 5e-9
    lambda_e: float = 1.5e-9
    sigma_c: float = 2.0e6
    theta_SH: float = 0.1
    length: float = 1e-3

    @classmethod
    def from_spin_conductance(cls, g_s, **kw):
        """From an interface spin conductance g_s in S/m^2 (charge units, j_s^charge = g_s mu / e, as in the
        chemical-potential models of Cornelissen et al.): G_s = g_s / e^2."""
        return cls(G_s=g_s / E_CHARGE ** 2, **kw)

    @property
    def sigma_e(self):
        """Spin conductivity of the metal for mu_e = mu_up - mu_down, spin current in units of hbar: sigma_c/(4 e^2)."""
        return self.sigma_c / (4 * E_CHARGE ** 2)

    @property
    def Z_e(self):
        """Spin impedance of the metal, mu_e(interface) / j:  lambda_e coth(d/lambda_e) / sigma_e."""
        return self.lambda_e / np.tanh(self.thickness / self.lambda_e) / self.sigma_e

    @property
    def G_eff(self):
        """Effective edge conductance, interface in series with the metal: G_s / (1 + G_s Z_e)."""
        return self.G_s / (1.0 + self.G_s * self.Z_e)

    def mean_current_factor(self):
        """<j_e> / j  =  (lambda_e / d) tanh(d / (2 lambda_e))."""
        return self.lambda_e / self.thickness * np.tanh(self.thickness / (2 * self.lambda_e))

    def voltage(self, j):
        """ISHE voltage along the strip for the spin current density j (1/(m^2 s)) entering it:
        V = (2 e theta_SH / sigma_c) l <j_e>."""
        return 2 * E_CHARGE * self.theta_SH / self.sigma_c * self.length * self.mean_current_factor() * j


# ------------------------------------------------------------------ solution
@dataclass
class EdgeResult:
    """Profile mu(y) = A cosh(y/lambda) + B sinh(y/lambda) and the edge quantities."""
    A: float
    B: float
    lam: float
    width: float
    mag: MagnonSpinTransport
    source: float                      # alpha_xy d_xT (1/(m^2 s))
    j_top: float                       # spin current leaving at y = +w/2 (along +y)
    j_bottom: float                    # spin current leaving at y = -w/2 (along -y)
    V_top: float
    V_bottom: float

    def mu(self, y):
        return self.A * np.cosh(y / self.lam) + self.B * np.sinh(y / self.lam)

    def spin_density(self, y):
        """s(y) = chi mu(y), 1/m^3 (units of hbar)."""
        return self.mag.chi * self.mu(y)

    def current(self, y):
        """j_y(y) = -sigma_m mu' + alpha_xy d_xT."""
        dmu = (self.A * np.sinh(y / self.lam) + self.B * np.cosh(y / self.lam)) / self.lam
        return -self.mag.sigma_m * dmu + self.source


def solve(mag, width, dxT, top=None, bottom=None):
    """
    Spin accumulation across a bar of width w (m) with a longitudinal gradient d_xT (K/m).
    top, bottom: MetalContact or None (open edge) at y = +w/2 and y = -w/2.
    Boundary conditions:  j_y(+w/2) = G_top mu(+w/2),   -j_y(-w/2) = G_bot mu(-w/2).
    Returns EdgeResult.  j_top, j_bottom: spin currents leaving through each edge (outward positive).  V_top,
    V_bottom: ISHE voltages of the two strips read with the same orientation (along +x); the ISHE sees the spin
    current along +y, j_y(-w/2) = -j_bottom at the bottom strip.  The accumulation is odd in y but the spin current
    is even: it flows along +y through both edges, so identical strips give the SAME voltage (opposite
    accumulations, same E = theta j_s x s); V_top - V_bottom cancels and a series connection doubles the signal.
    """
    lam = mag.length; sig = mag.sigma_m; S = mag.alpha_xy * dxT; h = 0.5 * width / lam
    Gt = 0.0 if top is None else top.G_eff
    Gb = 0.0 if bottom is None else bottom.G_eff
    c, s = np.cosh(h), np.sinh(h)
    # j(y) = -sig/lam [A sinh(y/lam) + B cosh(y/lam)] + S
    # top   : -sig/lam (A s + B c) + S = Gt (A c + B s)
    # bottom: -[-sig/lam (-A s + B c) + S] = Gb (A c - B s)
    M = np.array([[Gt * c + sig / lam * s, Gt * s + sig / lam * c],
                  [Gb * c + sig / lam * s, -Gb * s - sig / lam * c]])
    rhs = np.array([S, -S])
    A, B = np.linalg.solve(M, rhs)
    res = EdgeResult(A, B, lam, width, mag, S, 0.0, 0.0, 0.0, 0.0)
    res.j_top = float(res.current(0.5 * width)); res.j_bottom = float(-res.current(-0.5 * width))
    res.V_top = top.voltage(res.j_top) if top is not None else 0.0
    res.V_bottom = bottom.voltage(-res.j_bottom) if bottom is not None else 0.0
    return res


def open_edge_profile(mag, width, dxT, y):
    """Closed form, open edges: s(y) = chi (alpha_xy d_xT / sigma_m) lambda sinh(y/lambda) / cosh(w/(2 lambda))."""
    lam = mag.length
    return mag.chi * mag.alpha_xy * dxT / mag.sigma_m * lam * np.sinh(y / lam) / np.cosh(0.5 * width / lam)


def symmetric_contact_current(mag, width, dxT, contact):
    """Closed form, identical contacts on both edges: the spin current into each,
    j = alpha_xy d_xT eta_m / [eta_m + coth(w/2lambda)(1 + eta_e coth(d/lambda_e))]."""
    lam = mag.length
    eta_m = contact.G_s * lam / mag.sigma_m
    eta_e = contact.G_s * contact.lambda_e / contact.sigma_e
    return mag.alpha_xy * dxT * eta_m / (eta_m + (1 + eta_e / np.tanh(contact.thickness / contact.lambda_e))
                                         / np.tanh(0.5 * width / lam))


# ------------------------------------------------------------------ engine -> SI
def spin_susceptibility(g, T):
    """chi per cell (code units: 1/energy): sum over the bands of q_n^2 (-d n_B/d eps) = q^2 n(1+n)/T at |L_n|,
    with the band spin charges q_n = -(T^-1 Q T)_nn (collinear order: S^z conserved)."""
    Qt = g.to_qp(np.broadcast_to(g.Q, g.K.shape).astype(complex))
    q = -np.real(np.diagonal(Qt, axis1=-2, axis2=-1))
    e = np.abs(g.L); x = e / T
    n = 1.0 / np.expm1(x)
    return float(np.sum(q ** 2 * n * (1 + n) / T)) * g.meas * g.cell_area * g.nambu


def spin_conductivity_boltzmann(g, T, tau):
    """Independent Boltzmann estimate of sigma_m per cell: tau sum_n q_n^2 v_x^2 (-d n_B/d eps) (intraband;
    a check of the engine's 'zeeman' Drude coefficient)."""
    Qt = g.to_qp(np.broadcast_to(g.Q, g.K.shape).astype(complex))
    q = -np.real(np.diagonal(Qt, axis1=-2, axis2=-1))
    v = np.real(np.diagonal(g.to_qp(g.V[0]), axis1=-2, axis2=-1))
    e = np.abs(g.L); n = 1.0 / np.expm1(e / T)
    return tau * float(np.sum(q ** 2 * v ** 2 * n * (1 + n) / T)) * g.meas * g.cell_area * g.nambu


def coefficients_from_engine(g, T, tau, energy_meV, length_A, layer_spacing_A, tau_s=None, length=None):
    """
    Magnon spin transport coefficients (3D SI) of a layered crystal from the engine:
      g, T, tau        : QKTGrid, temperature and momentum relaxation time (code units)
      energy_meV, length_A : the code units;  layer_spacing_A: interlayer distance c (Angstrom)
      tau_s or length  : the spin lifetime (s) or the spin diffusion length (m)
    Conversions (per cell -> per area: / A (code); E0 the energy unit, a the length unit, c the layer spacing):
      alpha_xy = (alpha_hall / A) k_B / (hbar c)          1/(m s K)
      sigma_m  = (drude_zeeman tau / A) / (hbar c)        1/(J m s)
      chi      = (chi_cell / A) / (E0 a^2 c)              1/(J m^3)
    The sign of alpha_xy is that of the engine (spin in units of -hbar z); sigma_m and chi are positive.
    """
    from ..engines import responses as R
    E0 = energy_meV * MEV; a = length_A * 1e-10; c = layer_spacing_A * 1e-10; A = g.cell_area
    lin = R.linear(g, T, "spin", "gradient")
    zee = R.linear(g, T, "spin", "zeeman")
    alpha = lin["hall"] / A * KB / (HBAR * c)
    sigma = abs(zee["drude_xx"]) * tau / A / (HBAR * c)
    chi = spin_susceptibility(g, T) / A / (E0 * a ** 2 * c)
    if (tau_s is None) == (length is None):
        raise ValueError("give exactly one of tau_s (s) or length (m)")
    if tau_s is None:
        return MagnonSpinTransport.from_length(alpha, sigma, chi, length)
    return MagnonSpinTransport(alpha, sigma, chi, tau_s)
