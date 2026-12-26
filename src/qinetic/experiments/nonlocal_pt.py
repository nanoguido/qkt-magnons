"""
Nonlocal magnon spin transport between Pt strips on a magnetic insulator (virtual experiment 2 of
docs/experiments_roadmap.md): electrical injection by the spin Hall effect (first harmonic, 1 omega) and thermal
injection by Joule heating (second harmonic, 2 omega), detection by the inverse spin Hall effect.

Model: the magnon diffusion theory of L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and
B. J. van Wees, PRB 94, 014412 (2016) (CPBDW below), with T_m = T_phonon (magnon-phonon energy relaxation length
much shorter than every other length), so that only the magnon chemical potential mu_m diffuses.

Units (SI at the interface of every function; charge units of CPBDW):
  mu_m, mu_s          volts (chemical potential / e)
  J = (2e/hbar) j_s   spin current density in A/m^2 (j_s in J/m^2)
  sigma_m             magnon spin conductivity, S/m:      J = -sigma_m grad mu_m - (L/T) grad T
  L                   bulk spin Seebeck coefficient, A/m
  g_s                 effective magnon spin conductance of the interface, S/m^2:  J_int = g_s (mu_s - mu_m)
  lambda_m            magnon relaxation length (CPBDW: l_m):  div J = -sigma_m mu_m / lambda_m^2

Bulk equations (CPBDW Eqs. 5-7 with T_m = T_p):
  J = -sigma_m grad mu_m - (L/T) grad T,     sigma_m lap mu_m = sigma_m mu_m / lambda_m^2 - (L/T) lap T .
In a film whose temperature is harmonic (lap T = 0, no heat source inside) the spin Seebeck term acts only through
the boundaries: the normal spin current vanishes at a free surface, -sigma_m d_n mu_m = (L/T) d_n T.

Pt contact (CPBDW Eq. 1, 1D across the strip, thickness t, spin relaxation length lambda_s):
  J = -sigma_SH E - f sigma_e d_x mu_z,    f = 1/2 (CPBDW Eq. 1; `spin_factor`),  theta = sigma_SH / sigma_e.
  Injector (charge current density j_c, vacuum on the far side): Norton source
      J_src = theta j_c (1 - 1/cosh(t/lambda_s)),   G_N = (f sigma_e / lambda_s) tanh(t / lambda_s),
  i.e. open-surface spin accumulation mu_s = J_src / G_N = (theta j_c lambda_s / (f sigma_e)) tanh(t / 2 lambda_s)
  (CPBDW Eq. 20 for f = 1/2).  In series with the interface: G_c = (1/G_N + 1/g_s)^-1.
  Detector (open circuit): a spin current J_in entering the strip gives the mean spin current
      <J> = J_in (lambda_s / t) tanh(t / 2 lambda_s)
  and the inverse spin Hall field E = theta <J> / sigma_e (CPBDW Eqs. 21-22); V = E * length.
  Corrections of order theta^2 (spin Hall magnetoresistance of the injector) are dropped.

Angle: the spin Hall accumulation is polarized in plane perpendicular to the current; with p = projection of that
axis on the magnetization (or Neel vector) the electrical signal scales as p^2 (even in M) and the thermal signal
as p (odd in M).

Bulk coefficients from the engine (bulk_from_engine): Boltzmann (Drude) parts of the linear responses of the 2D
layer, per relaxation time tau,
  sigma_N = number conductivity = drude_xx('spin', 'zeeman') tau / cell_area
            (a magnon of spin q feels -q grad B, the same force as -q grad mu: sum_k q^2 v_x^2 (-dn/de) tau),
  zeta_N  = drude_xx('spin', 'gradient') tau / cell_area  (j_N = -zeta_N grad T),
  kappa_m = drude_xx('heat', 'gradient') tau / cell_area,
stacked with an interlayer distance c (isotropic medium assumed: the in-plane coefficient is used in every
direction), and converted:  sigma_m = 2 e^2 sigma_N,  L = 2 e T zeta_N.  The magnon relaxation length follows from
the continuity equation d_t n + div j_N = -sum_k q^2 (-dn/de) Gamma_k mu, Gamma_k = 1/tau_mr or 2 alpha_G eps_k / hbar:
  lambda_m^2 = sigma_N / R,   R = sum_k q^2 (-dn/de) Gamma_k  (per volume).
"""
from dataclasses import dataclass, field, replace
import math

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla
from scipy.constants import e as E_CHARGE, hbar as HBAR, k as K_B
from scipy.special import zeta as _zeta

__all__ = ["PtContact", "MagnonChannel", "BulkMagnonCoefficients", "bulk_from_engine", "band_boltzmann",
           "parabolic_coefficients", "cpbdw_spin_conductance", "fm_spin_conductance_from_engine",
           "nonlocal_1d", "eta_1d_closed_form", "nat_phys_2015_form", "lateral_nonlocal", "LateralResult"]


# ====================================================================== Pt contact
@dataclass(frozen=True)
class PtContact:
    """
    A Pt strip on the magnet.  SI units.
      width      lateral size across the strip (x), m
      thickness  t, m
      length     along the charge current (y), m; voltages are E * length
      sigma_e    electrical conductivity, S/m             (CPBDW Table II: 2.0e6)
      theta      spin Hall angle                          (0.11)
      lambda_s   spin relaxation length of Pt, m          (1.5e-9)
      g_s        effective magnon spin conductance of the interface, S/m^2 (CPBDW: 0.06 g_mix = 9.6e12)
      spin_factor  f in J = -f sigma_e d mu_z (CPBDW Eq. 1: 1/2; their closed nonlocal formulas use f = 1)
    """
    width: float = 300e-9
    thickness: float = 10e-9
    length: float = 1.0
    sigma_e: float = 2.0e6
    theta: float = 0.11
    lambda_s: float = 1.5e-9
    g_s: float = 9.6e12
    spin_factor: float = 0.5

    def spin_conductance(self):
        """G_N = (f sigma_e / lambda_s) tanh(t / lambda_s), S/m^2 (strip with a free far surface)."""
        return self.spin_factor * self.sigma_e / self.lambda_s * math.tanh(self.thickness / self.lambda_s)

    def contact_conductance(self):
        """Pt spin conductance in series with the interface: G_c = (1/G_N + 1/g_s)^-1, S/m^2."""
        if self.g_s == 0.0:
            return 0.0
        return 1.0 / (1.0 / self.spin_conductance() + 1.0 / self.g_s)

    def accumulation(self, j_c):
        """Open-surface spin accumulation (V) under a charge current density j_c (A/m^2):
        mu_s = theta j_c lambda_s tanh(t / 2 lambda_s) / (f sigma_e)   (CPBDW Eq. 20 with f = 1/2).
        It is also the Thevenin source of the injector, whose internal conductance is G_N."""
        return self.theta * j_c * self.lambda_s * math.tanh(self.thickness / (2 * self.lambda_s)) / (
            self.spin_factor * self.sigma_e)

    def current_density(self, current):
        return current / (self.width * self.thickness)

    def detection_field(self, J_in):
        """Inverse spin Hall field (V/m) in an open-circuit strip into which the spin current J_in (A/m^2) flows:
        E = theta <J> / sigma_e,  <J> = J_in (lambda_s / t) tanh(t / 2 lambda_s)."""
        mean = J_in * self.lambda_s / self.thickness * math.tanh(self.thickness / (2 * self.lambda_s))
        return self.theta * mean / self.sigma_e

    def resistance(self):
        return self.length / (self.sigma_e * self.width * self.thickness)

    def joule_power_per_length(self, current):
        """Joule power per unit strip length, W/m: I^2 / (sigma_e w t)."""
        return current ** 2 / (self.sigma_e * self.width * self.thickness)


# ====================================================================== magnon channel (bulk parameters)
@dataclass(frozen=True)
class MagnonChannel:
    """
    Bulk magnon transport of the magnet (SI, charge units of CPBDW).
      sigma_m   magnon spin conductivity, S/m      (YIG, 300 K: 5e5, CPBDW fit)
      lambda_m  magnon relaxation length, m        (YIG, 300 K: 9.4e-6, Cornelissen et al. 2015)
      L         bulk spin Seebeck coefficient, A/m (signed: spin along the fixed quantization axis)
      T         temperature, K
      kappa     total thermal conductivity of film and substrate (heat spreading of the heater), W/(m K)
    """
    sigma_m: float
    lambda_m: float
    L: float = 0.0
    T: float = 300.0
    kappa: float = 7.0

    def two_port(self, d):
        """Diffusive 1D channel of length d (per unit area):  J_0 = a mu_0 - b mu_d,  J_d = b mu_0 - a mu_d,
        a = (sigma_m/lambda_m) coth(d/lambda_m), b = (sigma_m/lambda_m) / sinh(d/lambda_m)."""
        Gm = self.sigma_m / self.lambda_m
        x = d / self.lambda_m
        return Gm / math.tanh(x), Gm * 2.0 * math.exp(-x) / (1.0 - math.exp(-2.0 * x))   # 1/sinh, overflow-free


# ====================================================================== bulk coefficients from the engine
@dataclass(frozen=True)
class BulkMagnonCoefficients:
    """Bulk coefficients of the magnet in SI units (see bulk_from_engine)."""
    T: float                  # K
    tau: float                # s, transport relaxation time
    sigma_N: float            # number conductivity, 1/(J s m)
    zeta_N: float             # number current per temperature gradient, 1/(K s m)
    sigma_m: float            # 2 e^2 sigma_N, S/m
    L: float                  # 2 e T zeta_N, A/m
    kappa_m: float            # magnon heat conductivity, W/(m K)
    chi: float                # d n / d mu = sum q^2 (-dn/de) per volume, 1/(J m^3)
    relaxation: float         # R = sum q^2 (-dn/de) Gamma per volume, 1/(J m^3 s); nan without tau_mr / alpha_G
    lambda_m: float           # sqrt(sigma_N / R), m
    spin_conserved: bool = True
    extra: dict = field(default_factory=dict)

    def channel(self, kappa=7.0, lambda_m=None):
        """MagnonChannel with these coefficients (lambda_m may be overridden by an input value)."""
        lam = self.lambda_m if lambda_m is None else lambda_m
        return MagnonChannel(sigma_m=self.sigma_m, lambda_m=lam, L=self.L, T=self.T, kappa=kappa)


def _spin_charges(g):
    """Spin charge q_n of every band (units of the engine: -hbar z) and whether S^z is conserved (Q diagonal)."""
    Qt = g.to_qp(np.broadcast_to(g.Q, g.K.shape).astype(complex))
    diag = np.diagonal(Qt, axis1=-2, axis2=-1)
    off = np.max(np.abs(Qt - np.where(g.offmask, 0.0, Qt)))
    conserved = off <= 1e-8 * max(1.0, float(np.max(np.abs(Qt))))
    return -np.real(diag), bool(conserved)


def band_boltzmann(g, T):
    """
    Band-diagonal Boltzmann coefficients of the engine grid g at temperature T (engine energy units), per cell and per
    tau (the convention of responses.linear(...)['drude_xx']):
        sigma = sum_k q^2 v_x^2 (-dn/de),   zeta = sum_k s q v_x^2 (-dn/de) |e| / T,
        kappa = sum_k v_x^2 (-dn/de) e^2 / T,
        chi   = sum_k q^2 (-dn/de),          W = sum_k |e| (-dn/de)
    (s = sign of the BdG energy; the BdG sum over all 2N bands carries the factor nambu = 1/2).  Used as a
    transparent cross-check of the engine and for chi and the interface weight W.
    """
    L = g.L
    e = np.abs(L)
    n = 1.0 / np.expm1(e / T)
    mdn = n * (1 + n) / T                                                     # -dn/de
    v = np.real(np.diagonal(g.to_qp(g.V[0]), axis1=-2, axis2=-1))
    q, conserved = _spin_charges(g)
    S = lambda X: float(np.sum(X)) * g.meas * g.cell_area * g.nambu
    return dict(sigma=S(q ** 2 * v ** 2 * mdn), zeta=S(np.sign(L) * q * e * v ** 2 * mdn) / T,
                kappa=S(e ** 2 * v ** 2 * mdn) / T, chi=S(q ** 2 * mdn), W=S(e * mdn),
                spin_conserved=conserved, q=q, mdn=mdn, e=e)


def bulk_from_engine(g, T, tau, *, energy_unit, length_unit, layer_spacing, tau_mr=None, alpha_G=None):
    """
    Bulk magnon coefficients (SI) of the 2D layer described by the engine grid g (QKTGrid), stacked with an
    interlayer distance layer_spacing.

      T            temperature, K
      tau          transport relaxation time, s (constant)
      energy_unit  J per engine energy unit (1 meV = 1.602176634e-22 J)
      length_unit  m per engine length unit (the unit of the lattice vectors of the input file)
      layer_spacing  m
      tau_mr       magnon-number relaxation time, s (constant), or
      alpha_G      Gilbert damping: Gamma_k = 2 alpha_G eps_k / hbar (the rate of collisions.mode_rates)

    Conversions (tau_e = tau E0 / hbar the relaxation time in engine units, A the cell area):
      sigma_N = (drude^spin_zeeman / A) tau_e / (hbar c)       zeta_N = (drude^spin_gradient / A) tau_e k_B / (hbar c)
      kappa_m = (drude^heat_gradient / A) tau_e k_B E0 / (hbar c)
      chi = sum q^2 (-dn/de) / (A E0 l^2 c) per cell sum,      sigma_m = 2 e^2 sigma_N,   L = 2 e T zeta_N.
    For a non-collinear order (S^z not conserved) the spin coefficients are nan.
    """
    from ..engines import responses as R

    E0 = float(energy_unit)
    Tn = K_B * T / E0                                     # temperature in engine units
    tau_e = tau * E0 / HBAR
    A = g.cell_area
    c = float(layer_spacing)
    bb = band_boltzmann(g, Tn)
    conserved = bb["spin_conserved"]
    kap = R.linear(g, Tn, "heat", "gradient")["drude_xx"] / A
    if conserved:
        sig = R.linear(g, Tn, "spin", "zeeman")["drude_xx"] / A
        zet = R.linear(g, Tn, "spin", "gradient")["drude_xx"] / A
    else:
        sig = zet = float("nan")
    sigma_N = sig * tau_e / (HBAR * c)
    zeta_N = zet * tau_e * K_B / (HBAR * c)
    kappa_m = kap * tau_e * K_B * E0 / (HBAR * c)
    vol = A * length_unit ** 2 * c
    chi = bb["chi"] / (E0 * vol) if conserved else float("nan")      # bb sums are per cell
    if tau_mr is not None or alpha_G is not None:
        rate_e = (np.zeros_like(bb["e"]) if tau_mr is None else 1.0 / (tau_mr * E0 / HBAR)) \
            + (0.0 if alpha_G is None else 2.0 * alpha_G * bb["e"])       # engine units
        Rsum = float(np.sum(bb["q"] ** 2 * bb["mdn"] * rate_e)) * g.meas * A * g.nambu
        relaxation = Rsum / (E0 * vol) * (E0 / HBAR) if conserved else float("nan")
        lam = math.sqrt(sigma_N / relaxation) if conserved and relaxation > 0 else float("nan")
    else:
        relaxation = lam = float("nan")
    return BulkMagnonCoefficients(T=T, tau=tau, sigma_N=sigma_N, zeta_N=zeta_N, sigma_m=2 * E_CHARGE ** 2 * sigma_N,
                                  L=2 * E_CHARGE * T * zeta_N, kappa_m=kappa_m, chi=chi, relaxation=relaxation,
                                  lambda_m=lam, spin_conserved=conserved,
                                  extra=dict(W=bb["W"] / vol, engine=dict(sigma=sig, zeta=zet, kappa=kap),
                                             bands=dict(sigma=bb["sigma"] / A, zeta=bb["zeta"] / A)))


def fm_spin_conductance_from_engine(g_mix, bulk_W, spin_density):
    """
    Effective magnon spin conductance of a ferromagnet|Pt interface (the linearized CPBDW Eq. 8, generalized to any
    band structure):
        g_s = g_mix / (pi s) * sum_k eps_k (-dn/de) / V
    (for the parabolic band this is 3 zeta(3/2) g_mix / (2 pi s Lambda^3), CPBDW Eq. 10).
      g_mix        real part of the spin-mixing conductance, S/m^2
      bulk_W       BulkMagnonCoefficients.extra['W'] (sum eps (-dn/de) per volume, 1/m^3 in engine-energy ratios)
      spin_density s = S / (volume per spin), 1/m^3
    Antiferromagnetic interfaces depend on the termination: give g_s as an input instead.
    """
    return g_mix * bulk_W / (math.pi * spin_density)


# ---------------------------------------------------------------------- 3D parabolic band (CPBDW Table I)
def parabolic_coefficients(J_s, T, tau):
    """
    Boltzmann coefficients of a 3D magnon band hbar omega = J_s k^2 (gap neglected), constant tau (CPBDW Table I):
        Lambda = sqrt(4 pi J_s / k_B T)
        sigma_m = 4 zeta(3/2) e^2 J_s tau / (hbar^2 Lambda^3)        (Table I prints zeta(3/2)^2; see below)
        L       = 10 zeta(5/2) e J_s k_B T tau / (hbar^2 Lambda^3)
        kappa_m = (35/2) zeta(7/2) J_s k_B^2 T tau / (hbar^2 Lambda^3)
        alpha_mu = e L / (k_B sigma_m T) = (5/2) zeta(5/2) / zeta(3/2)   (Table I).
    The direct integration sum_k q^2 v_x^2 (-dn/de) tau gives zeta(3/2) to the first power, which is also the
    only form consistent with the alpha_mu of Table I; the square printed in Table I is read as a misprint.
    """
    Lam = math.sqrt(4 * math.pi * J_s / (K_B * T))
    base = J_s * tau / (HBAR ** 2 * Lam ** 3)
    return dict(Lambda=Lam, sigma_m=4 * _zeta(1.5) * E_CHARGE ** 2 * base,
                sigma_m_table=4 * _zeta(1.5) ** 2 * E_CHARGE ** 2 * base,
                L=10 * _zeta(2.5) * E_CHARGE * K_B * T * base, kappa_m=17.5 * _zeta(3.5) * K_B ** 2 * T * base,
                alpha_mu=2.5 * _zeta(2.5) / _zeta(1.5), v_th=2 * math.sqrt(J_s * K_B * T) / HBAR)


def cpbdw_spin_conductance(g_mix, S, a, J_s, T):
    """CPBDW Eq. 10: g_s = 3 zeta(3/2) g_mix / (2 pi s Lambda^3), s = S / a^3 (YIG: S = 10, a = 12.376 A)."""
    Lam = math.sqrt(4 * math.pi * J_s / (K_B * T))
    return 3 * _zeta(1.5) * g_mix / (2 * math.pi * (S / a ** 3) * Lam ** 3)


# ====================================================================== one-dimensional model (CPBDW Sec. III A)
def nonlocal_1d(injector, detector, channel, d, j_c=1.0, area_width=1.0, projection=1.0):
    """
    Pt | magnet | Pt stack (CPBDW Fig. 1): injector, magnetic layer of thickness d, detector; spin transport along x,
    charge current along y.  All layers share the extent area_width along z.  Exact within the model of the module.

    Network: Thevenin source mu_src = injector.accumulation(j_c) behind G_i = injector.contact_conductance(),
    the two-port of the channel, the load G_d = detector.contact_conductance():
        J_0 = G_i (mu_src - mu_0) = a mu_0 - b mu_d,    J_d = b mu_0 - a mu_d = G_d mu_d
      => mu_d = b G_i mu_src / D,   D = (G_i + a)(G_d + a) - b^2.
    Returns dict: eta (current transfer efficiency |theta_d <J>| / j_c, CPBDW Fig. 3), E (V/m),
    V = E * detector.length, R_nl = V / I with I = j_c t_inj area_width, and mu_0, mu_d, J_d.
    """
    a, b = channel.two_port(d)
    Gi, Gd = injector.contact_conductance(), detector.contact_conductance()
    mu_src = projection * injector.accumulation(j_c)
    D = (Gi + a) * (Gd + a) - b ** 2
    mu_d = b * Gi * mu_src / D
    mu_0 = ((Gd + a) * Gi * mu_src) / D
    J_d = Gd * mu_d
    E = projection * detector.detection_field(J_d)
    I = j_c * injector.thickness * area_width
    eta = abs(detector.sigma_e * E / j_c)
    return dict(eta=eta, E=E, V=E * detector.length, R_nl=E * detector.length / I, mu_0=mu_0, mu_d=mu_d, J_d=J_d)


def eta_1d_closed_form(pt, channel, d, limit):
    """
    Closed forms of CPBDW Sec. III A 3 (Eqs. 15, 16 and 17) for identical contacts, t >> lambda_s, written with their
    Pt spin conductance sigma_e / lambda_s (i.e. spin_factor f = 1):
      'transparent' (sigma_m/l_m, sigma_e/l_s << g_s):
            eta = theta^2 l_m sigma_e sigma_m / (t [sigma_m^2 + (l_m/l_s)^2 sigma_e^2]) / sinh(d/l_m)
      'transparent_metal' (additionally sigma_m/l_m << sigma_e/l_s):
            eta = theta^2 l_s^2 sigma_m / (l_m t sigma_e) / sinh(d/l_m)
      'opaque' (sigma_m/l_m, sigma_e/l_s >> g_s):  eta = theta^2 g_s^2 l_s^2 l_m / (t sigma_e sigma_m) / sinh(d/l_m)
    """
    th, t, ls, se, gs = pt.theta, pt.thickness, pt.lambda_s, pt.sigma_e, pt.g_s
    sm, lm = channel.sigma_m, channel.lambda_m
    sh = math.sinh(d / lm)
    if limit == "transparent":
        return th ** 2 * lm * se * sm / (t * (sm ** 2 + (lm / ls) ** 2 * se ** 2)) / sh
    if limit == "transparent_metal":
        return th ** 2 * ls ** 2 * sm / (lm * t * se) / sh
    if limit == "opaque":
        return th ** 2 * gs ** 2 * ls ** 2 * lm / (t * se * sm) / sh
    raise ValueError("limit: 'transparent', 'transparent_metal' or 'opaque'")


def nat_phys_2015_form(d, C, lam):
    """Fit function of Cornelissen et al., Nat. Phys. 11, 1022 (2015):  R_nl = (C/lam) exp(d/lam) / (1 - exp(2d/lam))
    = -(C / 2 lam) / sinh(d / lam)  (1D diffusion between ideal contacts; lam = 9.4 um for 200 nm YIG at 300 K)."""
    x = np.asarray(d, float) / lam
    return -(C / (2 * lam)) / np.sinh(x)


# ====================================================================== lateral geometry (CPBDW Sec. III B)
@dataclass
class LateralResult:
    d: float
    V: float              # detector voltage, V
    R: float              # V / I (electrical) or V / I^2 (thermal)
    R_per_length: float   # R / detector.length
    J_det: float          # mean spin current entering the detector, A/m^2
    mu: np.ndarray = None # mu_m on the cells (nx, nz), V
    x: np.ndarray = None  # cell centres
    z: np.ndarray = None
    extra: dict = field(default_factory=dict)


def _graded_segment(a, b, hmin, hmax, ratio):
    """Cell edges on [a, b], fine (hmin) at both ends, growing geometrically by ratio up to hmax."""
    L = b - a
    steps = []
    h = hmin
    while sum(steps) * 2 < L and h < hmax:
        steps.append(h); h *= ratio
    left = []
    s = 0.0
    for h in steps:
        if s + h > L / 2:
            break
        left.append(h); s += h
    rest = L - 2 * s
    nmid = max(1, int(math.ceil(rest / hmax))) if rest > 1e-15 * L else 0
    mid = [rest / nmid] * nmid if nmid else []
    widths = left + mid + left[::-1]
    edges = a + np.concatenate([[0.0], np.cumsum(widths)])
    edges[-1] = b
    return edges


def _x_grid(breaks, hmin, hmax, ratio):
    edges = [np.array([breaks[0]])]
    for a, b in zip(breaks[:-1], breaks[1:]):
        edges.append(_graded_segment(a, b, hmin, hmax, ratio)[1:])
    return np.concatenate(edges)


def strip_heater_dTdz(x, z, w, q, kappa):
    """d_z T (K/m) at depth z > 0 below a strip heater of width w centred at x = 0, uniform heat flux q (W/m^2), on a
    half-space of conductivity kappa (film and substrate with similar kappa, as for YIG on GGG; CPBDW Sec. III B):
        T = (q / (pi kappa)) int_{-w/2}^{w/2} -ln r dx'
    =>  d_z T = -(q / (pi kappa)) [atan((x + w/2)/z) - atan((x - w/2)/z)]."""
    return -(q / (math.pi * kappa)) * (np.arctan((x + w / 2) / z) - np.arctan((x - w / 2) / z))


def lateral_nonlocal(injector, detector, channel, d, film_thickness, mode="electrical", current=100e-6,
                     projection=1.0, nz=16, hmin=None, hmax=None, ratio=1.15, margin=None, grad_T=None,
                     keep_field=False, full_cover=False):
    """
    Two Pt strips on top of a magnetic film of thickness film_thickness (cross-section x-z, translation invariant
    along the strips, CPBDW Sec. III B), centre-to-centre distance d.  Finite volumes on a graded grid.

    mode 'electrical' (1 omega): the injector is a Thevenin source mu_src = injector.accumulation(I / (w t)) behind
        G_c, the detector a sink G_c; returns R = V / I (ohm), V = E l the open-circuit ISHE voltage, times p^2.
    mode 'thermal' (2 omega): the injector carries a heat flux q = I^2 / (sigma_e w^2 t) into the half-space
        (strip_heater_dTdz); both contacts are sinks (mu_s = 0); the bulk spin Seebeck current -(L/T) grad T enters at
        the boundaries (bottom YIG|substrate and the heated contact), see the module docstring; returns R = V / I^2
        (V/A^2) for a DC current I, times p.  (Lock-in: for I = I0 sin wt the 2 omega amplitude is V(I0) / 2.)
    grad_T: optional callable (x, z) -> d_z T at the top (z = 0) and bottom (z = film_thickness) faces, replacing the
        heater model (used by the tests).  full_cover: the injector covers the whole top surface (1D tests).

    Discretization: diffusive flux between cells sigma_m (mu_i - mu_j) / distance; boundary faces:
      free face: diffusive outward flux = (L/T) d_n T;
      contact face (conductance G per area, contact potential mu_c, half cell h/2, s' = 2 sigma_m / h):
        total outward flux J = G s' (mu - mu_c) / (s' + G) + G s_T / (s' + G),  s_T = -(L/T) d_n T,
        diffusive outward flux = J - s_T.
    The matrix is symmetric (Onsager reciprocity of the electrical signal holds exactly on the grid).
    """
    tF = film_thickness
    lam = channel.lambda_m
    wi, wd = injector.width, detector.width
    hmin = hmin or min(wi, wd, tF) / 6
    hmax = hmax or max(min(lam / 4, 4 * tF), hmin)
    margin = margin or 6 * lam
    xi, xd = 0.0, d
    if not full_cover and d < (wi + wd) / 2:
        raise ValueError("the strips overlap: d must exceed (w_inj + w_det) / 2")
    if full_cover:
        breaks = [-wi / 2, wi / 2]
    else:
        breaks = sorted([xi - wi / 2 - margin, xi - wi / 2, xi + wi / 2, xd - wd / 2, xd + wd / 2,
                         xd + wd / 2 + margin])
    xe = _x_grid(breaks, hmin, hmax, ratio)
    ze = np.linspace(0.0, tF, nz + 1)
    xc, zc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ze[1:] + ze[:-1])
    hx, hz = np.diff(xe), np.diff(ze)
    nx = len(xc)
    idx = lambda ix, iz: ix * nz + iz
    sm = channel.sigma_m
    rows, cols, vals = [], [], []
    rhs = np.zeros(nx * nz)
    diag = np.zeros(nx * nz)

    # bulk relaxation
    for ix in range(nx):
        for iz in range(nz):
            diag[idx(ix, iz)] += sm * hx[ix] * hz[iz] / lam ** 2
    # x faces
    for ix in range(nx - 1):
        dist = xc[ix + 1] - xc[ix]
        for iz in range(nz):
            G = sm * hz[iz] / dist
            i, j = idx(ix, iz), idx(ix + 1, iz)
            diag[i] += G; diag[j] += G
            rows += [i, j]; cols += [j, i]; vals += [-G, -G]
    # z faces
    for iz in range(nz - 1):
        dist = zc[iz + 1] - zc[iz]
        for ix in range(nx):
            G = sm * hx[ix] / dist
            i, j = idx(ix, iz), idx(ix, iz + 1)
            diag[i] += G; diag[j] += G
            rows += [i, j]; cols += [j, i]; vals += [-G, -G]

    # contacts on the top surface
    I = current
    thermal = mode == "thermal"
    if mode not in ("electrical", "thermal"):
        raise ValueError("mode: 'electrical' or 'thermal'")
    q_heat = injector.joule_power_per_length(I) / wi if thermal else 0.0
    LT = channel.L / channel.T
    if grad_T is None and thermal:
        grad_T = lambda x, z: strip_heater_dTdz(x - xi, np.maximum(z, 1e-30), wi, q_heat, channel.kappa) \
            if z > 0 else np.where(np.abs(x - xi) < wi / 2, -q_heat / channel.kappa, 0.0)
    mu_src = projection * injector.accumulation(injector.current_density(I)) if not thermal else 0.0

    def contact_of(x):
        """(contact, contact potential, role) of the top face at x."""
        if full_cover or abs(x - xi) < wi / 2:
            return injector, mu_src, "inj"
        if abs(x - xd) < wd / 2:
            return detector, 0.0, "det"
        return None, 0.0, None

    sprime = 2 * sm / hz[0]
    det_flux = 0.0
    det_faces = []
    top_dTdz = grad_T(xc, 0.0) if grad_T is not None else np.zeros(nx)
    bot_dTdz = grad_T(xc, tF) if grad_T is not None else np.zeros(nx)
    for ix in range(nx):
        i = idx(ix, 0)
        s_T = -LT * (-top_dTdz[ix])                    # outward normal at the top is -z
        pt, mu_c, role = contact_of(xc[ix])
        if pt is None:                                 # free top face: diffusive outward flux = -s_T
            rhs[i] += s_T * hx[ix]
            continue
        G = pt.contact_conductance()
        Geff = G * sprime / (sprime + G)
        diag[i] += Geff * hx[ix]
        rhs[i] += Geff * mu_c * hx[ix]
        rhs[i] += (sprime / (sprime + G)) * s_T * hx[ix]   # diffusive out = Geff (mu - mu_c) - s' s_T / (s' + G)
        if role == "det":
            det_faces.append((ix, Geff, G / (sprime + G) * s_T))
    for ix in range(nx):                               # bottom: free face, outward normal +z
        i = idx(ix, nz - 1)
        s_T = -LT * bot_dTdz[ix]
        rhs[i] += s_T * hx[ix]

    rows += list(range(nx * nz)); cols += list(range(nx * nz)); vals += list(diag)
    A = sps.csr_matrix((vals, (rows, cols)), shape=(nx * nz, nx * nz))
    mu = spla.spsolve(A.tocsc(), rhs)
    MU = mu.reshape(nx, nz)

    if full_cover:
        # mean total outward flux through the top face (from the film into the Pt), A/m^2
        G = injector.contact_conductance(); Geff = G * sprime / (sprime + G)
        s_T = -LT * (-top_dTdz)
        Jtop = Geff * (MU[:, 0] - mu_src) + G / (sprime + G) * s_T
        J_in = float(np.sum(Jtop * hx) / np.sum(hx))
        E = projection * injector.detection_field(J_in)
        return LateralResult(d=d, V=E * injector.length, R=float("nan"), R_per_length=float("nan"), J_det=J_in,
                             mu=MU if keep_field else None, x=xc, z=zc, extra=dict(E=E))
    flux = sum((Geff * MU[ix, 0] + c0) * hx[ix] for ix, Geff, c0 in det_faces)
    J_in = flux / wd
    E = projection * detector.detection_field(J_in)
    V = E * detector.length
    R = V / I if not thermal else V / I ** 2
    return LateralResult(d=d, V=V, R=R, R_per_length=R / detector.length, J_det=J_in,
                         mu=MU if keep_field else None, x=xc, z=zc,
                         extra=dict(mu_src=mu_src, q_heat=q_heat, nx=nx, nz=nz))


def with_(obj, **kw):
    """dataclasses.replace shortcut (e.g. with_(pt, g_s=1e13))."""
    return replace(obj, **kw)
