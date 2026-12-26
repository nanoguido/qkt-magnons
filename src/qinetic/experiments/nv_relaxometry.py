"""
NV-centre T1 relaxometry: relaxation rate of a spin-1 NV centre at height h above a 2D magnet, from the transverse
spin correlations of the magnet at the NV frequency (one-magnon LSWT, or any spectral function supplied).

SI units at the interface: h in m, frequencies in Hz (or rad/s where stated), T in K, rates in 1/s.  The magnet model
keeps its own units: give the length unit (m) and the energy unit (J) of the model.

1. Field of a 2D sheet of moments (Fourier convention f(q) = int d^2 rho e^{-i q.rho} f(rho)).  A moment density
   m(rho) in the plane z = 0 produces at height h > 0 (magnetostatics, no retardation, omega/c << q)

       B(q, h) = -(mu_0 / 2) e^{-q h} K(q) m(q),
       K(q) = [[qx^2/q, qx qy/q, i qx], [qx qy/q, qy^2/q, i qy], [i qx, i qy, -q]],       K(-q) = conj K(q).

   (Same kernel as Chatterjee, Rodriguez-Nieva, Demler, PRB 99, 104425 (2019), App. A, with lambda -> q.)  Checked in
   the tests against the field of a point dipole, (mu_0/4 pi)(3 r(r.m) - m)/r^3.

2. Field noise.  With m_i = -g_s mu_B S_i on the lattice (n_s spins per area) and the structure factor of
   neutron.py, S^{ab}(q, omega) = (1/(2 pi N_s)) int dt e^{i omega t} <(S^a_q)^dag(t) S^b_q(0)>,

       N_ab(omega) = int dt e^{i omega t} <B_a(t) B_b(0)>
                   = 2 pi n_s (mu_0 g_s mu_B / 2)^2 int d^2q/(2 pi)^2 e^{-2 q h} [K(q) S(q, omega) K(q)^dag]_ab ,

   with S per spin and per unit of angular frequency (S_omega = S_E hbar / E_unit).  Umklapp terms
   (q' = -q - G) are dropped: they carry e^{-(q + |q + G|) h}, negligible for h >> a.

3. Golden rule for the NV (S = 1, axis n, transverse unit vectors x', y'), V = hbar gamma_NV B.S_NV and
   e_sigma = x' + i sigma y':

       Gamma_abs(sigma)  (0 -> m_s = sigma, NV takes hbar omega from the magnet) = (gamma^2 / 2) e_sigma^T N(-omega) e_sigma^*
       Gamma_em(sigma)   (m_s = sigma -> 0, NV gives hbar omega to the magnet)   = (gamma^2 / 2) e_sigma^dag N(+omega) e_sigma

   Gamma_abs = exp(-hbar omega / k_B T) Gamma_em (detailed balance, mu = 0).  'gamma' = (Gamma_abs + Gamma_em)/2 is
   the relaxation rate in the convention of Chatterjee et al. (1/T1 = [1/T_abs + 1/T_em]/2), proportional to
   coth(hbar omega / 2 k_B T) at mu = 0, and to n_B(hbar omega - mu) in the high-temperature (Rayleigh-Jeans) regime
   of Du et al., Science 357, 195 (2017).  sigma labels the circular component for a positive gyromagnetic ratio;
   for the NV electron (gamma < 0) the m_s = +-1 labels are exchanged.

Thermal factor: the magnon spectral function is broadened by a Lorentzian of full width `linewidth` (the magnon
damping) and multiplied by 1 + n_B(omega - mu sgn omega) (neutron.structure_factor(thermal='omega')), so detailed
balance is exact.  A magnon chemical potential mu (all bands, below the band bottom) models a driven magnon gas.
"""
import numpy as np

from ..models.spins.noncollinear import local_frame
from . import neutron as NE

MU0 = 1.25663706212e-6          # T m / A
MU_B = 9.2740100783e-24         # J / T
HBAR = 1.054571817e-34          # J s
K_B = 1.380649e-23              # J / K
E_CHARGE = 1.602176634e-19      # J / eV
MEV = 1e-3 * E_CHARGE           # J
G_NV = 2.0028                   # NV electron g factor
GAMMA_NV = G_NV * MU_B / HBAR   # rad / (s T)
D_NV = 2.870e9                  # zero-field splitting, Hz
ANGSTROM = 1e-10


def nv_frequencies(B_parallel, D=D_NV, g=G_NV):
    """ESR frequencies f_-+ = D -+ g mu_B B / h (Hz) for a field B_parallel (T) along the NV axis."""
    s = g * MU_B * np.asarray(B_parallel, float) / (2 * np.pi * HBAR)
    return D - s, D + s


def dipolar_kernel(q):
    """K(q) (M, 3, 3) of B(q, h) = -(mu_0/2) e^{-qh} K(q) m(q), q (M, 2) in-plane (q = 0 gives K = 0)."""
    q = np.atleast_2d(np.asarray(q, float))
    qx, qy = q[:, 0], q[:, 1]
    qn = np.hypot(qx, qy)
    inv = np.where(qn > 0, 1.0 / np.where(qn > 0, qn, 1.0), 0.0)
    K = np.zeros((len(q), 3, 3), complex)
    K[:, 0, 0] = qx * qx * inv; K[:, 0, 1] = K[:, 1, 0] = qx * qy * inv; K[:, 1, 1] = qy * qy * inv
    K[:, 0, 2] = K[:, 2, 0] = 1j * qx
    K[:, 1, 2] = K[:, 2, 1] = 1j * qy
    K[:, 2, 2] = -qn
    return K


def radial_edges(q_max, nq=600, focus=()):
    """Cell edges of a radial grid on [0, q_max]: nq uniform cells, refined on the focus segments
    [(lo, hi, n), ...] (n cells each), e.g. around the radius where a magnon band crosses the NV energy."""
    edges = np.linspace(0.0, q_max, nq + 1)
    for lo, hi, n in focus:
        lo, hi = max(0.0, lo), min(q_max, hi)
        if hi <= lo:
            continue
        edges = np.concatenate([edges[(edges < lo) | (edges > hi)], np.linspace(lo, hi, int(n) + 1)])
    return np.unique(edges)


def polar_grid(q_max, nq=600, ntheta=48, focus=()):
    """Midpoint polar grid on the disc q < q_max (radial cells from radial_edges): points (M, 2), magnitudes (M,) and
    weights d^2q/(2 pi)^2 (M,)."""
    e = radial_edges(q_max, nq, focus)
    qr, dq = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    th = (np.arange(ntheta) + 0.5) * 2 * np.pi / ntheta
    Q, TH = np.meshgrid(qr, th, indexing="ij")
    DQ = np.broadcast_to(dq[:, None], Q.shape)
    pts = np.stack([Q * np.cos(TH), Q * np.sin(TH)], -1).reshape(-1, 2)
    w = (Q * DQ * (2 * np.pi / ntheta)).ravel() / (2 * np.pi) ** 2
    return pts, Q.ravel(), w


def resonant_segments(model, E, fwhm, q_max, length_unit=ANGSTROM, nscan=4000, nangle=8, width=30.0, n=1500):
    """Radial segments (lo, hi, n) in 1/m around every radius where a magnon band of the LSWT model crosses the energy
    E (model units), scanned along nangle directions; half width = width * fwhm / |d eps/dq| (at least 2 scan steps)."""
    r = (np.arange(nscan) + 0.5) * q_max / nscan                     # 1/m
    segs = []
    for th in (np.arange(nangle) + 0.5) * np.pi / nangle:
        q = np.stack([r * np.cos(th), r * np.sin(th)], 1) * length_unit
        L = NE.lswt_modes(model, q).energies
        n_b = L.shape[1] // 2
        for b in range(n_b):
            d = L[:, b] - E
            idx = np.nonzero(np.sign(d[1:]) != np.sign(d[:-1]))[0]
            for i in idx:
                slope = abs(L[i + 1, b] - L[i, b]) / (r[i + 1] - r[i])
                hw = max(width * fwhm / max(slope, 1e-300), 2 * (r[1] - r[0]))
                segs.append((r[i] - hw, r[i] + hw, n))
    return segs


def field_noise(spectral, h, omega, spin_density, g_s=2.0, q_max=None, nq=600, ntheta=48, focus=()):
    """N_ab(omega) = int dt e^{i omega t} <B_a(t) B_b(0)>  (3, 3) in T^2 s, at height h (m), angular frequency omega
    (rad/s, either sign).  spectral(q, omega) -> S^{ab}(q, omega) (M, 3, 3) per spin and per (rad/s), q (M, 2) in 1/m.
    spin_density: spins per m^2.  q_max: default 16/h (e^{-32} cut-off).  focus: refined radial segments (radial_edges)."""
    q_max = 16.0 / h if q_max is None else q_max
    pts, qn, w = polar_grid(q_max, nq, ntheta, focus)
    K = dipolar_kernel(pts)
    Sab = spectral(pts, omega)
    KSK = np.einsum("mac,mcd,mbd->mab", K, Sab, np.conj(K))
    pref = 2 * np.pi * spin_density * (MU0 * g_s * MU_B / 2) ** 2
    return pref * np.einsum("m,mab->ab", w * np.exp(-2 * qn * h), KSK)


def transverse_vectors(axis):
    """e_sigma = x' + i sigma y' (sigma = +1, -1) for the NV axis (3-vector)."""
    e1, e2, _ = local_frame(np.asarray(axis, float))
    return {+1: e1 + 1j * e2, -1: e1 - 1j * e2}


def rates_from_noise(N_pos, N_neg, axis=(0.0, 0.0, 1.0), gamma=GAMMA_NV):
    """Golden-rule rates (1/s) from the field noise at +omega (N_pos) and -omega (N_neg):
    {sigma: dict(absorption, emission, gamma = (absorption + emission)/2)} for sigma = +1, -1."""
    out = {}
    for s, e in transverse_vectors(axis).items():
        ab = 0.5 * gamma ** 2 * np.real(e @ N_neg @ np.conj(e))
        em = 0.5 * gamma ** 2 * np.real(np.conj(e) @ N_pos @ e)
        out[s] = dict(absorption=float(ab), emission=float(em), gamma=float(0.5 * (ab + em)))
    return out


def lswt_spectral(model, length_unit=ANGSTROM, energy_unit=MEV, T=0.0, linewidth=None, mu=0.0):
    """spectral(q, omega) for field_noise from the LSWT structure factor of a BdG spin model (neutron.py).
    length_unit (m) and energy_unit (J) of the model; T in K; linewidth (full width, model energy units; default 1% of
    the frequency, at least 1e-4); mu: magnon chemical potential (model energy units)."""
    T_model = K_B * T / energy_unit

    def spectral(q, omega):
        E = HBAR * omega / energy_unit                                # model energy units
        fw = linewidth if linewidth is not None else max(1e-2 * abs(E), 1e-4)
        S = NE.structure_factor(model, np.asarray(q) * length_unit, [E], T=T_model, fwhm=fw, shape="lorentzian",
                                mu=mu, thermal="omega")[:, 0]
        return S * HBAR / energy_unit                                 # per energy unit -> per (rad/s)
    return spectral


def relaxation_rate(model, h, f, T, axis=(0.0, 0.0, 1.0), length_unit=ANGSTROM, energy_unit=MEV, linewidth=None,
                    mu=0.0, g_s=2.0, q_max=None, nq=600, ntheta=48, refine=True):
    """NV relaxation rates (1/s) at height h (m), NV frequency f (Hz), temperature T (K), NV axis `axis`, above the
    LSWT magnet `model` (any field B is part of the model; the NV frequency for a field along its axis is given by
    nv_frequencies).  Returns {sigma: dict(absorption, emission, gamma)} (see rates_from_noise).
    refine: refine the radial grid around the radii where a band crosses h f (resonant magnons)."""
    lat = model["lattice"]
    n_s = len(lat.sites) / (lat.cell_area * length_unit ** 2)
    sp = lswt_spectral(model, length_unit, energy_unit, T, linewidth, mu)
    w = 2 * np.pi * f
    q_max = 16.0 / h if q_max is None else q_max
    focus = ()
    if refine:
        E = HBAR * w / energy_unit
        fw = linewidth if linewidth is not None else max(1e-2 * abs(E), 1e-4)
        focus = resonant_segments(model, E, fw, q_max, length_unit)
    Np = field_noise(sp, h, w, n_s, g_s, q_max, nq, ntheta, focus)
    Nm = field_noise(sp, h, -w, n_s, g_s, q_max, nq, ntheta, focus)
    return rates_from_noise(Np, Nm, axis)
