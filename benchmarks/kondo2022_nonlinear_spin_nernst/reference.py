"""
Reference of Kondo and Akagi, Phys. Rev. Research 4, 013186 (2022) (arXiv:2109.09464): their closed formulas,
implemented independently of the package, in their own frame (lattice constant 1, nearest neighbour 1/sqrt(3),
vertical bonds along y), hbar = k_B = 1, energies in units with S = 1.

  Eq. (12)  H(k) = [[d, 0, 0, g], [0, d, g*, 0], [0, g, d, 0], [g*, 0, 0, d]],
            psi^dag(k) = [b_up^dag(k), b_dn^dag(k), b_up(-k), b_dn(-k)],
            d = 2 J1 S + J2 S + 2 kappa S,   g(k) = 2 J1 S e^{i k_y / 2sqrt3} cos(k_x/2) + J2 S e^{-i k_y/sqrt3}.
            It splits into the blocks (b_up(k), b_dn^dag(-k)) with [[d, g], [g*, d]] and (b_dn(k), b_up^dag(-k)) with
            [[d, g*], [g, d]]:  E_up(k) = E_dn(k) = sqrt(d^2 - |g|^2).
  Below Eq. (10)  Omega_{n,up}(k) = -2 Im[(d_kx psi_up)^dag Sigma_z (d_ky psi_up)],  psi_up the particle eigenvector of
            Sigma_z H normalised as psi^dag Sigma_z psi = 1.  Closed form (derived below and checked against the
            definition in quick_test.py):
                Omega_up = -(d / 2E^3) [d_x Re g d_y Im g - d_y Re g d_x Im g],   Omega_dn = -Omega_up.
  Eq. (10)  J^S_y = ... + tau (grad T)^2 / (hbar V T0) sum_n int_BZ d^2k c1(rho0(E_n)) d_kx[E_n (Omega_{n,up} - Omega_{n,dn})],
            c1(rho) = (1 + rho) ln(1 + rho) - rho ln rho,  rho0(E) = 1/(e^{E/T0} - 1),
            T(x) = T0 - x grad T (gradient along x, current along y),  J^S = hbar (J_up - J_dn).
  Fig. 3    plots J^S_y/(grad T)^2 with tau/(hbar V T0) = 1, i.e. the integral
                C(T0) = sum_n int_BZ d^2k c1 d_kx[E (Omega_up - Omega_dn)]    (no 1/(2 pi)^2, their k units),
            for J2 S = 1, kappa S = 0.01, T0 = 0.1, J1 S in [0, 1.5].
  Eq. (18)  I2 = C / T0.

Per unit area (sum_k -> V int d^2k/(2pi)^2):  J^S_y / hbar = tau (grad T)^2 K,  K = C / ((2 pi)^2 T0).

Derivation of the closed form: with g = |g| e^{i phi}, tanh(theta) = |g|/d, the particle eigenvector of block "up"
is psi_up = (cosh(theta/2), -e^{-i phi} sinh(theta/2)); then -2 Im[(d_x psi)^dag s_z (d_y psi)]
= (1/2) sinh(theta) (phi_x theta_y - theta_x phi_y), and sinh(theta) = |g|/E, d theta = d d|g| / E^2 give the
formula above.
"""
import numpy as np

S3 = np.sqrt(3.0)
A1 = np.array([1.0, 0.0])                         # their primitive vectors (lattice constant 1)
A2 = np.array([0.5, S3 / 2])
B1 = 2 * np.pi * np.array([1.0, -1 / S3])         # reciprocal vectors
B2 = 2 * np.pi * np.array([0.0, 2 / S3])
BZ_AREA = abs(B1[0] * B2[1] - B1[1] * B2[0])      # 8 pi^2 / sqrt(3)
CELL_AREA = S3 / 2                                # their unit cell (lattice constant 1)


def d_of(J1, J2, kap):
    return 2 * J1 + J2 + 2 * kap


def gamma(kx, ky, J1, J2):
    return 2 * J1 * np.exp(1j * ky / (2 * S3)) * np.cos(kx / 2) + J2 * np.exp(-1j * ky / S3)


def dgamma(kx, ky, J1, J2):
    """(d gamma / d kx, d gamma / d ky)."""
    gx = -J1 * np.exp(1j * ky / (2 * S3)) * np.sin(kx / 2)
    gy = 2 * J1 * (1j / (2 * S3)) * np.exp(1j * ky / (2 * S3)) * np.cos(kx / 2) + J2 * (-1j / S3) * np.exp(-1j * ky / S3)
    return gx, gy


def energy(kx, ky, J1, J2, kap):
    """E_up(k) = E_dn(k) (Eq. 12)."""
    return np.sqrt(d_of(J1, J2, kap) ** 2 - np.abs(gamma(kx, ky, J1, J2)) ** 2)


def velocity_x(kx, ky, J1, J2, kap):
    """d E / d kx = -Re(g* d_x g) / E."""
    g = gamma(kx, ky, J1, J2); gx, _ = dgamma(kx, ky, J1, J2)
    return -np.real(np.conj(g) * gx) / energy(kx, ky, J1, J2, kap)


def omega_up(kx, ky, J1, J2, kap):
    """Berry curvature of the up magnon (closed form of the definition below Eq. 10)."""
    gx, gy = dgamma(kx, ky, J1, J2)
    E = energy(kx, ky, J1, J2, kap)
    return -d_of(J1, J2, kap) / (2 * E ** 3) * (gx.real * gy.imag - gy.real * gx.imag)


def omega_up_definition(kx, ky, J1, J2, kap, h=1e-5):
    """Omega_up = -2 Im[(d_kx psi)^dag Sigma_z (d_ky psi)] straight from the definition: numerical eigenvector of
    Sigma_z H for block (b_up(k), b_dn^dag(-k)), normalised psi^dag s_z psi = 1, gauge psi_1 real > 0, and central
    differences of step h.  For scalar kx, ky (used as a check)."""
    sz = np.diag([1.0, -1.0])

    def psi(qx, qy):
        g = gamma(qx, qy, J1, J2)
        H = np.array([[d_of(J1, J2, kap), g], [np.conj(g), d_of(J1, J2, kap)]])
        w, v = np.linalg.eig(sz @ H)
        p = v[:, np.argmax(w.real)]
        p = p / np.sqrt(np.real(np.conj(p) @ sz @ p))
        return p * np.exp(-1j * np.angle(p[0]))

    dx = (psi(kx + h, ky) - psi(kx - h, ky)) / (2 * h)
    dy = (psi(kx, ky + h) - psi(kx, ky - h)) / (2 * h)
    return -2 * np.imag(np.conj(dx) @ sz @ dy)


def bose(E, T):
    return 1.0 / np.expm1(E / T)


def c1(rho):
    return (1 + rho) * np.log1p(rho) - rho * np.log(rho)


def grid(N, shift=0.5):
    """N x N Monkhorst-Pack grid of their Brillouin zone; returns kx, ky and the weight d^2k of each point."""
    u = (np.arange(N) + shift) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    k = U[..., None] * B1 + V[..., None] * B2
    return k[..., 0], k[..., 1], BZ_AREA / N ** 2


def ebcd_up(kx, ky, J1, J2, kap, h=1e-5):
    """Extended Berry-curvature dipole d_kx [E_up Omega_up] (central difference in kx)."""
    f = lambda q: energy(q, ky, J1, J2, kap) * omega_up(q, ky, J1, J2, kap)
    return (f(kx + h) - f(kx - h)) / (2 * h)


def C_fig3(T0, J1, J2=1.0, kap=0.01, N=600, form="literal"):
    """C(T0) = sum_n int_BZ d^2k c1(rho0(E_n)) d_kx[E_n (Omega_up - Omega_dn)] = 2 int d^2k c1 d_kx[E Omega_up],
    the quantity of Fig. 3 (tau/(hbar V T0) = 1).
    form = 'literal': the extended dipole by a central difference (Eq. 10 as written);
    form = 'parts'  : integrated by parts, -2 int d^2k E Omega_up d_kx c1, with d_kx c1 = (E/T0) rho0' v_x
                      (c1'(rho) = ln((1 + rho)/rho) = E/T0), exact derivatives only."""
    kx, ky, w = grid(N)
    E = energy(kx, ky, J1, J2, kap)
    rho = bose(E, T0)
    if form == "literal":
        val = 2 * np.sum(c1(rho) * ebcd_up(kx, ky, J1, J2, kap)) * w
    elif form == "parts":
        drho = -rho * (1 + rho) / T0
        dc1 = (E / T0) * drho * velocity_x(kx, ky, J1, J2, kap)
        val = -2 * np.sum(E * omega_up(kx, ky, J1, J2, kap) * dc1) * w
    else:
        raise ValueError(form)
    return float(val)


def K_per_area(T0, J1, J2=1.0, kap=0.01, N=600, form="literal"):
    """J^S_y / (hbar tau (grad T)^2) per unit area, their length unit: C / ((2 pi)^2 T0)."""
    return C_fig3(T0, J1, J2, kap, N, form) / ((2 * np.pi) ** 2 * T0)


# Values read off Fig. 3 (by eye from the published figure; only used for qualitative checks):
#   zero at J1 S = 0 and at J1 S = J2 S = 1, minimum about -0.18 near J1 S ~ 0.1, about +0.03 at J1 S = 1.5;
#   negative for J1 < J2 and positive for J1 > J2 (their text states the opposite flow direction, see README).
FIG3_MIN = (0.1, -0.18)
FIG3_END = (1.5, 0.03)
