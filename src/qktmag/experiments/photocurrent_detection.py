"""
Detection of light-driven magnon currents (set-up 6 of docs/experiments_roadmap.md).

Chain (each step is one function below, SI in and SI out):

    laser intensity I (W/m^2) or field amplitude
        -> complex field amplitude a_E of E(t) = a_E e e^{-i w t} + c.c.            (field_amplitude)
        -> dimensionless engine amplitude of the light vertex                        (Coupling.code_amplitude)
    optics engine (optics.photocurrent, optics.absorption), per unit engine amplitude
        -> bulk dc spin current density, absorbed power                             (bulk_photocurrent, ...)
        -> SI: j_s (J/m^2 = hbar x magnons / (s m^2)), absorbed power (W/m^2)        (spin_current_SI, ...)
    magnon diffusion to a Pt contact (chemical potential, relaxation length)          (edge_injection, ...)
    Pt: spin back-flow, inverse spin Hall effect -> open-circuit voltage              (PtDetector)
    pulses: quasi-static current j(t) -> THz field radiated by the Pt sheet current
            or by the magnetization current itself                                    (pulse_current, emitted_field_*)

Conventions
-----------
* Light field.  E(t) = a_E e e^{-iwt} + c.c. with |e| = 1, so <E^2> = 2 a_E^2 for every polarization and the
  intensity in a medium of refractive index n is I = 2 n c eps0 a_E^2.  A linearly polarized wave has the peak
  field E0 = 2 a_E;  B = n E / c.  This is the amplitude convention of optics.photocurrent ("field amplitude 1"
  means A(t) = e e^{-iwt} + c.c.), so a dc current from the engine scales as (engine amplitude)^2.
* Couplings (Coupling):
    'ac'      Aharonov-Casher phase of the moving moments (the package default for spin models, Meier and Loss 2003):
              theta_ij = (g mu_B / (hbar c^2)) int_i^j (E x z) . dr, i.e. minimal coupling K(k + A) with
                  A = lambda E x z,   lambda = g mu_B / (hbar c^2) = 1.95e-6 m^-1 per V/m  (g = 2).
              Engine amplitude: lambda a_E L_u (L_u: code length unit in m); engine polarization: e x z
              = (e_y, -e_x) (a 90 degree rotation: a linear angle theta_E -> theta_E - 90 deg, helicity kept).
    'zeeman'  a magnetic-dipole vertex passed in model.light (e.g. the staggered Zeeman vertex of Ishizuka and
              Sato): engine amplitude g mu_B (n a_E / c) / E_u; engine polarization = field components as given.
    'dipole'  an electric-dipole vertex in model.light with strength p (C m) per unit vertex (e.g. the
              exchange-striction polarization Pi of Fujiwara, Kitamura and Morimoto): engine amplitude
              p a_E / E_u; engine polarization = field components as given.
  The AC phase is relativistically small: its vertex is (J a / hbar c) ~ 1e-6 of a Zeeman vertex of the same light
  (ac_to_zeeman_ratio), so electric-field-driven magnon photocurrents need a magnetoelectric (dipole) vertex to be
  measurable; see benchmarks/wang2024_ac_spin_photogalvanic.
* Spin current: in units of hbar (each magnon carries hbar).  optics.photocurrent returns a current DENSITY in
  code units (it integrates int d^2k / (2 pi)^2, no cell-area factor), so per layer
      j_2D = J_code a^2 E_u / L_u        (J/m = hbar x magnons / (s m)),
  and for a film of thickness t (layers of spacing t / n_layers) j_3D = j_2D / (layer spacing)  (J/m^2).
  Charge-equivalent density (2e/hbar) j_3D in A/m^2.
* Detector (Pt), following Mosendz et al. PRB 82, 214403 (2010), Ando et al. JAP 109, 103913 (2011), and the
  back-flow form of Vaidya et al. Science 368, 160 (2020), Eq. (4):
      <j_c> = theta_SH (2e/hbar) j_s0 (lambda_N / d_N) tanh(d_N / 2 lambda_N)  (n x s . e_bar),
      V = <j_c> L / sigma_N    (open circuit, bar of length L along e_bar),
  j_s0 the net spin current density crossing the interface (normal n, spin polarization s) after back-flow:
      j_s0^e = G_eff dmu/e,  G_eff = G_s / (1 + G_s r_N),  r_N = 2 lambda_N coth(d_N / 2 lambda_N) / sigma_N,
  with G_s = e^2 g_r / h the interface spin conductance (S/m^2) and g_r the spin-mixing conductance (1/m^2).
  The ISHE vanishes when the spin current flows along its polarization (n || s): a magnet ordered along z needs a
  side (edge) contact; a top contact needs an in-plane order.
* Magnon transport to the contact (Cornelissen et al. PRB 94, 014412 (2016) in its simplest form): magnon
  chemical potential mu (written as V = mu / e), charge-equivalent current j = j_ph - sigma_m dV/dx, relaxation
  d j / dx = - sigma_m V / lambda_m^2 (plus the drain into a top contact).

All formulas are written for clarity; nothing here is performance critical.
"""
from dataclasses import dataclass, field
import warnings

import numpy as np

# ------------------------------------------------------------------ constants (SI, CODATA 2018)
HBAR = 1.054571817e-34          # J s
H_PLANCK = 2 * np.pi * HBAR     # J s
E_CHARGE = 1.602176634e-19      # C
C_LIGHT = 2.99792458e8          # m/s
EPS0 = 8.8541878128e-12         # F/m
MU0 = 1.25663706212e-6          # H/m
Z0 = MU0 * C_LIGHT              # vacuum impedance, Ohm (376.73)
MU_B = 9.2740100783e-24         # J/T
MEV = 1.602176634e-22           # J
KB = 1.380649e-23               # J/K


# ================================================================== 1. the light field
def field_amplitude(intensity, n=1.0):
    """Complex amplitude a_E (V/m) of E(t) = a_E e e^{-iwt} + c.c. from the intensity I (W/m^2) in a medium of
    index n:  I = 2 n c eps0 a_E^2  (any polarization; a linear wave has peak field E0 = 2 a_E)."""
    return np.sqrt(np.asarray(intensity, float) / (2 * n * C_LIGHT * EPS0))


def intensity_from_amplitude(a_E, n=1.0):
    """Inverse of field_amplitude:  I = 2 n c eps0 a_E^2  (W/m^2)."""
    return 2 * n * C_LIGHT * EPS0 * np.asarray(a_E, float) ** 2


def magnetic_amplitude(a_E, n=1.0):
    """Complex amplitude of the magnetic field (T) of the same wave:  a_B = n a_E / c."""
    return n * np.asarray(a_E, float) / C_LIGHT


def peak_intensity(fluence, fwhm, shape="gaussian"):
    """Peak intensity (W/m^2) of a pulse of fluence F (J/m^2) and intensity FWHM (s).
    gaussian: I(t) = I_p exp(-4 ln2 t^2 / fwhm^2), F = I_p fwhm sqrt(pi / (4 ln 2));  'flat': F = I_p fwhm."""
    if shape == "gaussian":
        return fluence / (fwhm * np.sqrt(np.pi / (4 * np.log(2))))
    if shape == "flat":
        return fluence / fwhm
    raise ValueError("shape must be 'gaussian' or 'flat'")


def photon_energy_to_code(freq_Hz, energy_meV):
    """Light frequency f (Hz) -> engine frequency hbar w / E_u."""
    return H_PLANCK * np.asarray(freq_Hz, float) / (energy_meV * MEV)


def code_to_frequency(omega, energy_meV):
    """Engine frequency (units of E_u) -> f in Hz."""
    return np.asarray(omega, float) * energy_meV * MEV / H_PLANCK


def temperature_to_code(T_K, energy_meV):
    return np.asarray(T_K, float) * KB / (energy_meV * MEV)


# ================================================================== 2. polarizations
def linear(theta):
    """Unit polarization at angle theta (rad) from x."""
    return np.array([np.cos(theta), np.sin(theta)], complex)


def circular(h):
    """Circular polarization of helicity h = +1 (sigma+) or -1 (sigma-):  (1, i h) / sqrt 2."""
    return np.array([1.0, 1j * h], complex) / np.sqrt(2)


def e_cross_z(pol):
    """(e x z) for an in-plane e:  (e_y, -e_x).  Polarization of the Aharonov-Casher vector potential A = lambda E x z."""
    pol = np.asarray(pol, complex)
    return np.array([pol[1], -pol[0]], complex)


# ================================================================== 3. couplings: SI field -> engine amplitude
LAMBDA_AC_PER_G = MU_B / (HBAR * C_LIGHT ** 2)       # m^-1 per (V/m), per unit g


@dataclass
class Coupling:
    """
    How the light enters the engine and how to convert a field amplitude to the engine amplitude.
      kind   : 'ac' (default coupling of the package), 'zeeman' or 'dipole' (vertices in model.light)
      g      : g factor (ac, zeeman)
      dipole : C m per unit vertex (dipole), e.g. Pi_1 of the exchange striction
    """
    kind: str = "ac"
    g: float = 2.0
    dipole: float = 0.0

    def code_amplitude(self, a_E, energy_meV, length_A, n=1.0):
        """Engine amplitude (dimensionless) for a complex field amplitude a_E (V/m)."""
        a_E = np.asarray(a_E, float)
        if self.kind == "ac":
            return self.g * LAMBDA_AC_PER_G * a_E * length_A * 1e-10
        if self.kind == "zeeman":
            return self.g * MU_B * magnetic_amplitude(a_E, n) / (energy_meV * MEV)
        if self.kind == "dipole":
            return self.dipole * a_E / (energy_meV * MEV)
        raise ValueError("kind must be 'ac', 'zeeman' or 'dipole'")

    def engine_pol(self, pol_E):
        """Polarization passed to the engine for a field polarization pol_E (E x z for the AC phase)."""
        pol_E = np.asarray(pol_E, complex)
        return e_cross_z(pol_E) if self.kind == "ac" else pol_E


def ac_to_zeeman_ratio(energy_meV, length_A):
    """Ratio of the AC vertex to a Zeeman vertex of the same light wave (n = 1, same g):
        (E_u * lambda a_E L_u) / (g mu_B a_E / c) = E_u L_u / (hbar c)
    (the vertex K(k + A) - K ~ E_u (A L_u), the Zeeman one g mu_B B).  ~ v_magnon / c ~ 1e-6."""
    return energy_meV * MEV * length_A * 1e-10 / (HBAR * C_LIGHT)


# ================================================================== 4. bulk response from the engine
def bulk_photocurrent(g, omega, pol_E, T, gamma=0.05, coupling=None, kind="spin", **kw):
    """
    DC photocurrent density of the engine (code units, per unit engine amplitude) for a FIELD polarization pol_E:
    returns dict(total, inj, shift, coh, vertex), each an array (J_x, J_y).  Calls optics.photocurrent with
    the engine polarization of the coupling (E x z for 'ac').
    """
    from ..engines import optics
    cp = coupling or Coupling()
    with warnings.catch_warnings(), np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        tot, parts = optics.photocurrent(g, omega, cp.engine_pol(pol_E), T, gamma=gamma, kind=kind, **kw)
    out = {k: np.asarray(v, float) for k, v in parts.items()}
    out["total"] = np.asarray(tot, float)
    return out


def bulk_absorption(g, omega, pol_E, T, gamma=0.05, coupling=None):
    """Absorbed power density (code units, per unit engine amplitude) for a field polarization pol_E."""
    from ..engines import optics
    cp = coupling or Coupling()
    with warnings.catch_warnings(), np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(optics.absorption(g, omega, cp.engine_pol(pol_E), T, gamma=gamma))


def polarization_response(g, omega, T, gamma=0.05, coupling=None, kind="spin", **kw):
    """
    The whole polarization dependence of the dc current from four engine calls.  The current is a quadratic form
    J_a = chi_abc e_b e_c^*, so for a linear field at angle theta and for circular light of helicity h:
        J_a(theta) = L0_a + L2c_a cos 2 theta + L2s_a sin 2 theta,
        J_a(h)     = L0_a + h C_a,
    with L0 = (J[x] + J[y]) / 2, L2c = (J[x] - J[y]) / 2, L2s = J[d] - L0 (d = (x + y)/sqrt 2) and
    C = J[sigma+] - L0 = (J[sigma+] - J[sigma-]) / 2.  Angles and helicity refer to the FIELD (the AC rotation
    E -> E x z is applied inside bulk_photocurrent).  Returns dict of arrays (a = x, y) plus the injection parts.
    """
    run = lambda p: bulk_photocurrent(g, omega, p, T, gamma, coupling, kind, **kw)
    rx, ry, rd, rp = run(linear(0.0)), run(linear(np.pi / 2)), run(linear(np.pi / 4)), run(circular(+1))
    out = {}
    for part in ("total", "inj", "shift"):
        L0 = 0.5 * (rx[part] + ry[part])
        out[part] = dict(L0=L0, L2c=0.5 * (rx[part] - ry[part]), L2s=rd[part] - L0, C=rp[part] - L0)
    return out


def current_vs_angle(resp, theta):
    """J_a(theta) from polarization_response()['total'] (or a part)."""
    th = np.asarray(theta, float)[..., None]
    return resp["L0"] + resp["L2c"] * np.cos(2 * th) + resp["L2s"] * np.sin(2 * th)


# ================================================================== 5. SI conversion
def spin_current_SI(J_code, amplitude, energy_meV, length_A, layer_spacing=None):
    """
    Engine current density (per unit amplitude) -> SI.
      j_2D = J_code amplitude^2 E_u / L_u            (J/m: hbar x magnons per second and metre, per layer)
      j_3D = j_2D / layer_spacing                    (J/m^2), charge-equivalent (2e/hbar) j_3D (A/m^2)
    """
    j2 = np.asarray(J_code, float) * np.asarray(amplitude, float) ** 2 * energy_meV * MEV / (length_A * 1e-10)
    out = dict(j2D=j2)
    if layer_spacing is not None:
        out["j3D"] = j2 / layer_spacing
        out["j3D_charge_equiv"] = 2 * E_CHARGE / HBAR * out["j3D"]
    return out


def absorbed_power_SI(P_code, amplitude, energy_meV, length_A):
    """Absorbed power per layer (W/m^2):  P = P_code amplitude^2 E_u^2 / (hbar L_u^2)."""
    E0 = energy_meV * MEV
    return float(P_code) * float(amplitude) ** 2 * E0 ** 2 / (HBAR * (length_A * 1e-10) ** 2)


def dichroism(P_plus, P_minus):
    """Circular dichroism (P+ - P-) / (P+ + P-) of two absorbed powers."""
    return (P_plus - P_minus) / (P_plus + P_minus)


# ================================================================== 6. magnon transport to the contact
def edge_injection(j_ph, L, lambda_m, sigma_m, G_eff):
    """
    Net spin current (charge-equivalent, A/m^2) through a SIDE contact at x = 0 of a magnet 0 < x < L with a free
    edge at x = L, for a uniform bulk photocurrent j_ph (charge-equivalent, along +x; j_ph < 0 flows into the
    contact).  Magnon chemical potential V = mu / e:
        j = j_ph - sigma_m V',   j' = - sigma_m V / lambda_m^2,   j(L) = 0,   -j(0) = G_eff V(0)
    =>  j_inj = - j_ph G_eff (1 - sech(L / lambda)) / (G_eff + (sigma_m / lambda) tanh(L / lambda)),
    counted positive into the contact.  Limits: G_eff -> 0 gives 0; G_eff -> inf and L >> lambda give -j_ph;
    L << lambda gives -j_ph (L / lambda)^2 / 2 (a uniform photocurrent has no divergence: without relaxation no
    net spin leaves the magnet).
    """
    x = L / lambda_m
    G = np.asarray(G_eff, float)
    with np.errstate(over="ignore"):
        sech = 1.0 / np.cosh(x) if x < 700 else 0.0
    if np.isinf(G).all():
        return -j_ph * (1 - sech)
    return -j_ph * G * (1 - sech) / (G + sigma_m / lambda_m * np.tanh(x))


def accumulation_1d(x, j_ph, sigma_m, lambda_m, G_top=0.0, t_m=1.0, contact=None, G_side=(0.0, 0.0)):
    """
    Finite-difference solution of the magnon chemical potential V(x) (= mu/e) in a strip 0 <= x <= x[-1]:
        d/dx [ j_ph(x) - sigma_m V' ] = - sigma_m V / lambda_m^2 - (G_top / t_m) V  on the contact,
    with boundary currents -j(0) = G_side[0] V(0), j(L) = G_side[1] V(L) (0: free edges).  x uniform grid (m),
    j_ph scalar or array (A/m^2, charge-equivalent), contact boolean mask of the top contact.
    Returns dict(V, j, I_top (A/m per unit length along the strip edge, into the top contact),
                 I_side (into the side contacts), j_top_mean (mean injected density under the top contact)).
    Second-order conservative scheme (fluxes at half points); used to cross-check edge_injection and for top
    contacts (strip on top of the flake near its edge).
    """
    x = np.asarray(x, float); n = len(x); h = x[1] - x[0]
    jp = np.broadcast_to(np.asarray(j_ph, float), (n,)).astype(float)
    mask = np.zeros(n, bool) if contact is None else np.asarray(contact, bool)
    jp_half = 0.5 * (jp[1:] + jp[:-1])
    # control volumes: interior width h, boundary width h/2
    w = np.full(n, h); w[0] = w[-1] = h / 2
    A = np.zeros((n, n)); b = np.zeros(n)
    s = sigma_m / h
    for i in range(n):
        # net outflow of the cell = - source:  flux_right - flux_left + (sigma/lam^2 + G/t) V w = 0
        if i < n - 1:                     # flux_right = jp_half[i] - s (V[i+1] - V[i])
            A[i, i] += s; A[i, i + 1] -= s; b[i] -= jp_half[i]
        else:                             # right edge: outflow j(L) = G_side[1] V(L)
            A[i, i] += G_side[1]
        if i > 0:                         # - flux_left
            A[i, i] += s; A[i, i - 1] -= s; b[i] += jp_half[i - 1]
        else:                             # left edge: inflow j(0) = -G_side[0] V(0)  -> outflow G_side[0] V(0)
            A[i, i] += G_side[0]
        A[i, i] += w[i] * (sigma_m / lambda_m ** 2 + (G_top / t_m if mask[i] else 0.0))
    V = np.linalg.solve(A, b)
    j = np.empty(n)
    j[1:-1] = 0.5 * (jp_half[1:] + jp_half[:-1]) - sigma_m * (V[2:] - V[:-2]) / (2 * h)
    j[0], j[-1] = -G_side[0] * V[0], G_side[1] * V[-1]
    I_top = float(np.sum(w * mask * G_top * V))
    return dict(V=V, j=j, I_top=I_top, I_side=(float(G_side[0] * V[0]), float(G_side[1] * V[-1])),
                j_top_mean=I_top / max(float(np.sum(w * mask)), 1e-300))


# ================================================================== 7. the Pt detector
@dataclass
class PtDetector:
    """
    Heavy-metal detector.  Defaults: Pt of Vaidya et al. Science 368, 160 (2020): d_N = 4 nm, theta_SH = 0.08,
    lambda_N = 1.4 nm, sigma_N = 4e6 S/m; interface spin-mixing conductance g_r = 2.86e18 m^-2 (their MnF2/Pt
    estimate).  length: distance between the voltage leads (m).  normal, spin, bar: unit vectors of the
    interface normal (direction of the spin flow into Pt), the spin polarization and the voltage bar (None: along
    n x s).
    """
    theta_SH: float = 0.08
    lambda_N: float = 1.4e-9
    sigma_N: float = 4e6
    d_N: float = 4e-9
    g_r: float = 2.86e18
    length: float = 1e-3
    normal: tuple = (1.0, 0.0, 0.0)
    spin: tuple = (0.0, 0.0, 1.0)
    bar: tuple = None

    @property
    def G_s(self):
        """Interface spin conductance G_s = e^2 g_r / h (S/m^2)."""
        return E_CHARGE ** 2 * self.g_r / H_PLANCK

    @property
    def r_N(self):
        """Spin resistance of the Pt layer, r_N = 2 lambda_N coth(d_N / 2 lambda_N) / sigma_N (Ohm m^2), the
        back-flow factor of Vaidya et al. Eq. (4): 1 + G_s r_N."""
        return 2 * self.lambda_N / np.tanh(self.d_N / (2 * self.lambda_N)) / self.sigma_N

    @property
    def G_eff(self):
        """Interface conductance with back-flow, G_s / (1 + G_s r_N) (S/m^2)."""
        return self.G_s / (1 + self.G_s * self.r_N)

    @property
    def geometry(self):
        """(n x s) . e_bar: the ISHE needs the spin flow perpendicular to its polarization.  bar = None: the bar
        along n x s (the largest signal, factor |n x s|)."""
        c = np.cross(self.normal, self.spin)
        if self.bar is None:
            return float(np.linalg.norm(c))
        return float(np.dot(c, self.bar))

    def charge_current(self, j_s0):
        """Mean charge current density in Pt (A/m^2) for a spin current density j_s0 (J/m^2) entering it:
            <j_c> = theta_SH (2e/hbar) j_s0 (lambda_N / d_N) tanh(d_N / 2 lambda_N) (n x s . e_bar)."""
        x = self.d_N / (2 * self.lambda_N)
        return (self.theta_SH * 2 * E_CHARGE / HBAR * np.asarray(j_s0, float) * (self.lambda_N / self.d_N)
                * np.tanh(x) * self.geometry)

    def voltage(self, j_s0):
        """Open-circuit ISHE voltage V = <j_c> L / sigma_N (V)."""
        return self.charge_current(j_s0) * self.length / self.sigma_N

    def sheet_conductance(self):
        return self.sigma_N * self.d_N

    def pumping_voltage(self, P):
        """Coherent spin pumping with back-flow, Vaidya et al. Eq. (4), for the precession factor
        P = (H_A/H_E) (gamma B_perp)^2 / (alpha^2 omega_R) (1/s):  bare pumped spin current (hbar / 4 pi) g_r P,
        reduced by 1 / (1 + G_s r_N), then charge_current and voltage.  Equals
            V = L theta (lambda/d) hbar e P g_r tanh(d/2 lambda) / (h sigma + 2 lambda e^2 g_r coth(d/2 lambda))."""
        j_s0 = HBAR / (4 * np.pi) * self.g_r * P / (1 + self.G_s * self.r_N)
        return self.voltage(j_s0)


def j_charge_to_spin(j_e):
    """Charge-equivalent spin current (A/m^2) -> angular-momentum current density (J/m^2): j_s = hbar j_e / 2e."""
    return HBAR * np.asarray(j_e, float) / (2 * E_CHARGE)


# ================================================================== 8. pulses and THz emission
def pulse_current(t, intensity_t, j_shift_per_I, j_inj_per_I=0.0, tau=None):
    """
    Quasi-static current under a pulse of intensity I(t) (W/m^2), for a carrier frequency fixed and an envelope
    slow compared with 1/omega and with the coherence time (multi-cycle THz pulses):
        shift-type part (tau^0): instantaneous,   j_sh(t) = s I(t),
        injection part (~ tau):   dj_inj/dt = (r / tau) I(t) - j_inj / tau,  r = j_inj_per_I (steady value per I).
    j_shift_per_I, j_inj_per_I: steady currents per unit intensity (any unit); tau in s.  Returns j(t).
    """
    t = np.asarray(t, float); I = np.asarray(intensity_t, float)
    j = j_shift_per_I * I
    if j_inj_per_I and tau:
        ji = np.zeros_like(t)
        for n in range(1, len(t)):                      # exact exponential integrator, piecewise-linear source
            dt = t[n] - t[n - 1]; e = np.exp(-dt / tau)
            src0, src1 = j_inj_per_I * I[n - 1], j_inj_per_I * I[n]
            ji[n] = ji[n - 1] * e + src1 * (1 - e) + (src0 - src1) * (tau / dt * (1 - e) - e) if dt > 0 else ji[n - 1]
        j = j + ji
    elif j_inj_per_I:
        j = j + j_inj_per_I * I
    return j


def emitted_field_pt(j_s0_t, detector, n_sub=1.0):
    """
    THz field radiated (transmitted side) by the ISHE sheet current of a thin Pt film (spintronic emitter, Seifert
    et al. Nat. Photon. 10, 483 (2016)):  E(t) = Z J_c(t),  J_c = <j_c> d_N (A/m),  Z = Z0 / (1 + n_sub + Z0 sigma_N d_N).
    j_s0_t: spin current density entering Pt (J/m^2), any shape.
    """
    Jc = detector.charge_current(j_s0_t) * detector.d_N
    return Z0 / (1 + n_sub + Z0 * detector.sheet_conductance()) * Jc


def emitted_field_magnetization_current(t, j2D_t, g=2.0, n_sub=1.0, sheet_conductance=0.0):
    """
    THz field radiated directly by a time-dependent magnon current (no Pt), in the quasi-static, thin-film limit.
    A flow of magnetic moments m = g mu_B per magnon (along the order) at velocity v carries the electric dipole
    p = v x m / c^2 (the Aharonov-Casher dual), so a sheet current j_2D (J/m = hbar x magnons/(s m)) is a sheet
    polarization  P_s = (g mu_B / (hbar c^2)) j_2D  (C/m, direction z x j up to the sign of the moment), and the
    radiated field is that of the sheet current dP_s/dt:
        E(t) = Z0 / (1 + n_sub + Z0 G_sheet) * dP_s/dt.
    Relativistically small (compare emitted_field_pt).  t (s), j2D_t (J/m) -> E (V/m).
    """
    Ps = g * MU_B / (HBAR * C_LIGHT ** 2) * np.asarray(j2D_t, float)
    return Z0 / (1 + n_sub + Z0 * sheet_conductance) * np.gradient(Ps, np.asarray(t, float))


# ================================================================== 9. the whole chain
@dataclass
class Sample:
    """
    Unit conversion and geometry of the magnet.
      energy_meV, length_A : code units of the model;  layer_spacing (m): thickness per layer (van der Waals
      spacing; for a single layer the thickness assigned to it);  n_layers;  n (refractive index at the frequency)
      sigma_m (S/m), lambda_m (m): magnon spin conductivity and relaxation length (charge-equivalent);
      L (m): illuminated length from the contact to the far free edge.
    Defaults for sigma_m and lambda_m: YIG at room temperature (Cornelissen et al. 2016), order of magnitude only.
    """
    energy_meV: float = 1.0
    length_A: float = 3.5
    layer_spacing: float = 0.7e-9
    n_layers: int = 1
    n: float = 1.0
    sigma_m: float = 3.7e5
    lambda_m: float = 9.4e-6
    L: float = 20e-6

    @property
    def thickness(self):
        return self.layer_spacing * self.n_layers


def detect(J_code, intensity, sample, coupling, detector, P_code=None, side_contact=True):
    """
    Laboratory numbers for a bulk engine current J_code (code units per unit engine amplitude) at intensity I
    (W/m^2).  J_code is the component along +x with the side contact at the x = 0 edge, so a negative J_code flows
    into the contact and gives a positive injected current.  Returns a dict with the field amplitudes, the
    engine amplitude, the
    spin currents (per layer and 3D), the injected spin current, the ISHE voltage and (if P_code is given) the
    absorbed power per layer and the absorbance.
    """
    aE = field_amplitude(intensity, sample.n)
    amp = coupling.code_amplitude(aE, sample.energy_meV, sample.length_A, sample.n)
    js = spin_current_SI(J_code, amp, sample.energy_meV, sample.length_A, sample.layer_spacing)
    j_ph_e = js["j3D_charge_equiv"]
    if side_contact:
        j_inj_e = edge_injection(j_ph_e, sample.L, sample.lambda_m, sample.sigma_m, detector.G_eff)
    else:
        raise NotImplementedError("top contacts: use accumulation_1d with the strip geometry")
    j_inj = j_charge_to_spin(j_inj_e)
    out = dict(a_E=float(aE), E0_linear=float(2 * aE), a_B=float(magnetic_amplitude(aE, sample.n)), amplitude=float(amp),
               j2D=float(js["j2D"]), j3D=float(js["j3D"]), j3D_charge_equiv=float(j_ph_e),
               j_injected=float(j_inj), j_injected_charge_equiv=float(j_inj_e),
               efficiency=float(-j_inj_e / j_ph_e) if j_ph_e else 0.0,      # fraction delivered, >= 0
               V_ISHE=float(detector.voltage(j_inj)))
    if P_code is not None:
        P = absorbed_power_SI(P_code, amp, sample.energy_meV, sample.length_A) * sample.n_layers
        out.update(P_abs=P, absorbance=P / intensity)
    return out
