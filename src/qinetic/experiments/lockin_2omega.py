"""
Hall bar with an AC heater and lock-in detection: the transverse temperature difference at the harmonics of the
heating frequency, from the linear (kappa_ab) and second-order (kappa^(n)_{c;ab}) thermal conductivities.

Set-up (bar frame x' along the bar, y' = z x x' across it; the bar axis makes the angle `angle` with the crystal x
axis, counter-clockwise).  A rectangle [0, L] x [0, W] of thickness t, treated as a thin plate (temperature uniform
across the thickness), with:
    * heaters: rectangular regions that absorb a total power P_h(t) (W) each (Joule heater on the sample, laser
      spot, ...); several heaters can be driven with different waveforms (two-heater scheme of Hirata et al.);
    * a heat sink: the edge x = 0 (sink = 'x0') or both ends (sink = 'both') held at the bath temperature T0,
      and/or a coupling to a substrate
      at T0 with a heat-transfer coefficient g_sub (W/m^2/K) over the whole area;
    * all other edges adiabatic: the normal component of the TOTAL heat current vanishes (this is the condition that
      turns a transverse heat current into a transverse temperature difference).

Heat equation (sheet quantities: K = t kappa in W/K, K2 = t kappa2 in W m/K^2, c = t C in J/m^2/K):
    c d_t v + div j + g_sub v = p(r, t),         v = T - T0,
    j_c = -K_cb d_b v  -  K2_{c;ab} d_a v d_b v  -  (dK_cb/dT) v d_b v ,
with K2 = sum_n tau^n kappa^(n) t (the convention of engines/responses.py: j_c = -sum_n tau^n kappa^(n)_{c;ab}
d_aT d_bT) and the last term the ordinary non-linearity from the temperature dependence of the linear tensor
(a background: it is not a gradient squared, it depends on the local heating v).

Expansion in the heating power:  v = v1 + v2 + ...,  v1 linear in P, v2 quadratic:
    c d_t v1 - div(K grad v1) + g_sub v1 = p,
    c d_t v2 - div(K grad v2) + g_sub v2 = -div j2[v1],     j2 = -K2 : grad v1 grad v1 - (dK/dT) v1 grad v1,
with n.(K grad v2) = n.j2 on the adiabatic edges (zero normal total current), v2 = 0 on the sink.

AC regime.  Every signal is periodic at the heating frequency omega: x(r, t) = Re sum_{m >= 0} X_m(r) e^{i m omega t}.
A power harmonic P_m gives v1_m from  (i m omega c + g_sub - div K grad) v1_m = p_m  (the heat capacity is kept:
no quasi-static assumption is needed for the linear problem; with c = 0 the response is quasi-static, valid when
the thermal diffusion time L^2 C / kappa is short compared with 1/omega, see `diffusion_time`).  The second-order
source is formed in the time domain over one period (products of the harmonics of grad v1) and split again into
harmonics, then solved harmonic by harmonic.  The coefficients kappa, kappa^(n) are taken as instantaneous (static):
this needs omega tau << 1 for the magnon relaxation time tau (always true at lock-in frequencies).

Lock-in convention: X_m is the complex amplitude (peak value; a lock-in reading in rms gives |X_m|/sqrt 2), with
phase referred to the heating waveform  P(t) = Re sum_m P_m e^{i m omega t}.

Drives:
    `joule_heater(I0, I1, R)`: a resistor R with current I(t) = I0 + I1 cos(omega_I t). Referred to the power
        frequency omega = omega_I: P_0 = R(I0^2 + I1^2/2), P_1 = 2 R I0 I1, P_2 = R I1^2/2.
    `modulated(P0, P1)`: P(t) = P0 + P1 cos(omega t) (laser intensity modulation; a pure AC current at omega/2 gives
        P1 = P0, the scheme of Wu and Yu, arXiv:2601.17252).
    With a power harmonic at omega only (plus DC), the linear response appears at 0 and omega, so the 2 omega
    signal is purely second order.  With a Joule current at omega (I0 != 0) the power has a 2 omega part, and the
    linear response also appears at 2 omega: then compare with the 2 omega signal of the AC-only drive (Hirata et
    al. subtract it), which `HallBarResult` provides separately as the linear part of each harmonic.

Discretization: linear (P1) finite elements on a structured triangulation (alternating diagonals).  The weak form
    int grad phi . K grad v2 + (i m omega c + g_sub) phi v2 = int grad phi . j2[v1]
carries the adiabatic condition (total normal current zero) as its natural boundary condition, also for an
antisymmetric (Hall) K, so the transverse temperature difference needs no special treatment of the edges.
The gradients of v1 are constant on each triangle, so j2 is exact per element.

Units: SI at the interface (m, W, K, s).  `tensors_from_engine` converts the per-cell coefficients of the engine.
"""
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from ..analysis.tools import MEV, HBAR, KB


# ------------------------------------------------------------------ geometry, drive, material
@dataclass
class Heater:
    """Rectangular heater [x0, x1] x [y0, y1] (bar frame, m) absorbing a total power P(t) = Re sum_m P_m e^{i m w t}
    (W).  power: dict {m: complex amplitude}, m >= 0 (P_0 real)."""
    x0: float
    x1: float
    y0: float
    y1: float
    power: dict


@dataclass
class HallBar:
    """Rectangular bar [0, length] x [0, width] (m), thickness (m), bar axis at `angle` (degrees) from the crystal x
    axis.  sink = 'x0' holds the edge x = 0 at T0, 'both' the edges x = 0 and x = L (a flake clamped between two
    heat sinks); sink = None leaves every edge adiabatic (then g_sub > 0 is needed).  g_sub: heat-transfer
    coefficient to a substrate at T0 (W/m^2/K).  nx, ny: nodes of the grid."""
    length: float
    width: float
    thickness: float
    heaters: list
    angle: float = 0.0
    sink: str = "x0"
    g_sub: float = 0.0
    nx: int = 121
    ny: int = 31


@dataclass
class ThermalTensors:
    """
    Conductivities in the CRYSTAL frame, as sheet quantities (3D value times the thickness):
      K        : (2, 2) linear conductance, W/K           (j_c = -K_cb d_b T)
      K2       : (2, 2, 2) second-order coefficient, W m/K^2, symmetric in the last two indices
                 (j_c = -K2_{c;ab} d_a T d_b T; K2 = t sum_n tau^n kappa^(n))
      dK_dT    : (2, 2) temperature derivative of K, W/K^2 (background non-linearity; default 0)
      heat_capacity : sheet heat capacity t C, J/m^2/K (0: quasi-static)
    """
    K: np.ndarray
    K2: np.ndarray
    dK_dT: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))
    heat_capacity: float = 0.0

    @classmethod
    def from_bulk(cls, kappa, kappa2, thickness, dkappa_dT=None, C=0.0):
        """3D values (W/m/K, W/K^2, W/m/K^2, J/m^3/K) times the thickness (m)."""
        dk = np.zeros((2, 2)) if dkappa_dT is None else np.asarray(dkappa_dT, float)
        return cls(np.asarray(kappa, float) * thickness, np.asarray(kappa2, float) * thickness,
                   dk * thickness, C * thickness)


def joule_heater(I0, I1, R):
    """Power harmonics of a resistor R (Ohm) with current I(t) = I0 + I1 cos(w t), referred to the frequency w of
    the current: P(t) = R I^2 = R(I0^2 + I1^2/2) + 2 R I0 I1 cos(w t) + (R I1^2/2) cos(2 w t)."""
    return {0: R * (I0 ** 2 + 0.5 * I1 ** 2), 1: 2 * R * I0 * I1, 2: 0.5 * R * I1 ** 2}


def biased_ac_heater(V0, V1, R, phase=0.0):
    """Power harmonics of a resistor R driven by V(t) = V0 + V1 sin(w t + phase) (Hirata et al., arXiv:2507.03249):
    P = [V0^2 + V1^2/2 + 2 V0 V1 sin(w t + phase) - (V1^2/2) cos(2 w t + 2 phase)] / R, written as Re sum P_m e^{imwt}
    (sin x = Re[-i e^{ix}])."""
    return {0: (V0 ** 2 + 0.5 * V1 ** 2) / R, 1: -2j * V0 * V1 * np.exp(1j * phase) / R,
            2: -0.5 * V1 ** 2 * np.exp(2j * phase) / R}


def modulated(P0, P1, phase=0.0):
    """P(t) = P0 + P1 cos(w t + phase)."""
    return {0: P0, 1: P1 * np.exp(1j * phase)}


# ------------------------------------------------------------------ tensors: rotation and symmetry
def rotation(angle_deg):
    """Rows: the bar axes x', y' in crystal components (x' at angle from the crystal x axis)."""
    a = np.radians(angle_deg)
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def rotate2(K, angle_deg):
    """K'_{ij} = M_ip M_jq K_pq."""
    M = rotation(angle_deg)
    return M @ np.asarray(K) @ M.T


def rotate3(K2, angle_deg):
    """K2'_{ijk} = M_ip M_jq M_kr K2_pqr."""
    M = rotation(angle_deg)
    return np.einsum("ip,jq,kr,pqr->ijk", M, M, M, np.asarray(K2))


def angular_harmonics(K2):
    """
    Angular dependence of the second-order coefficient seen along a bar at angle theta (crystal frame tensor K2,
    symmetric in its last two indices).  A 2D third-rank tensor of this kind holds the harmonics 3 theta (the
    trefoil, two numbers) and theta (two vectors, four numbers):
        K2'_{y;xx}(theta) = t3c cos 3theta + t3s sin 3theta + t1c cos theta + t1s sin theta   (transverse),
        K2'_{x;xx}(theta) = l3c cos 3theta + l3s sin 3theta + l1c cos theta + l1s sin theta   (longitudinal).
    With C3 only the 3 theta terms survive, and then l3c = -t3s, l3s = t3c (the longitudinal trefoil is the
    transverse one rotated by 30 degrees).  Returns the eight coefficients (fitted exactly on eight angles).
    """
    th = np.radians(np.arange(8) * 45.0 + 7.0)
    yy = np.array([rotate3(K2, np.degrees(t))[1, 0, 0] for t in th])
    xx = np.array([rotate3(K2, np.degrees(t))[0, 0, 0] for t in th])
    B = np.column_stack([np.cos(3 * th), np.sin(3 * th), np.cos(th), np.sin(th)])
    t = np.linalg.lstsq(B, yy, rcond=None)[0]; l = np.linalg.lstsq(B, xx, rcond=None)[0]
    return dict(t3c=t[0], t3s=t[1], t1c=t[2], t1s=t[3], l3c=l[0], l3s=l[1], l1c=l[2], l1s=l[3])


# ------------------------------------------------------------------ engine -> SI
def tensors_from_engine(g, T, tau, energy_meV, length_A, thickness, layer_spacing_A=None, kappa_phonon=0.0,
                        C=0.0, include=(2, 1, 0), dT_rel=None):
    """
    Thermal tensors of a bar from the engine (statistical drive, transport coefficients), in SI sheet units.
      g, T, tau : QKTGrid, temperature and relaxation time in code units (energy unit energy_meV, length length_A)
      thickness : sample thickness (m); layer_spacing_A: interlayer distance of a layered crystal (Angstrom): the
                  engine gives one layer, the sample has thickness / layer_spacing layers.  None: a monolayer
                  (thickness ignored for the magnon part).
      kappa_phonon : isotropic phonon (and other) background conductivity, W/m/K, added to K (times thickness)
      C         : volumetric heat capacity, J/m^3/K
      include   : the orders n kept in K2 = sum_n tau^n kappa^(n)
      dT_rel    : if given, dK/dT from a centred difference T(1 +- dT_rel) of the magnon K (background term)
    Conversions (per cell -> per area: divide by the cell area A in code units; E0 = energy unit, a = length unit):
      K_sheet  = (kappa/A) k_B E0 / hbar                 (W/K)
      K2_sheet = (tau^n kappa^(n)/A) k_B^2 a / hbar       (W m/K^2), tau^n in code units (tau_code = tau E0/hbar)
    """
    from ..engines import responses as R
    E0 = energy_meV * MEV; a = length_A * 1e-10
    nlayers = 1.0 if layer_spacing_A is None else thickness / (layer_spacing_A * 1e-10)

    def lin_tensor(Tc):
        A = g.cell_area
        Kc = np.zeros((2, 2))
        for i in (0, 1):
            for j in (0, 1):
                d, _ = g.linear_realgrad(Tc, i, j, kind="heat")
                Kc[i, j] = d / Tc * A * tau
        Kc = 0.5 * (Kc + Kc.T)
        hall = R.linear(g, Tc, "heat")["hall"]
        Kc = Kc + np.array([[0.0, hall], [-hall, 0.0]])
        return Kc / A * KB * E0 / HBAR * nlayers

    so = R.second_order(g, T, "heat", "gradient")
    K2 = sum(tau ** n * so[n] for n in include) / g.cell_area * KB ** 2 * a / HBAR * nlayers
    K = lin_tensor(T) + kappa_phonon * thickness * np.eye(2)
    dK = np.zeros((2, 2))
    if dT_rel:
        dK = (lin_tensor(T * (1 + dT_rel)) - lin_tensor(T * (1 - dT_rel))) / (2 * dT_rel * T)
        dK = dK / (E0 / KB)                                  # per code temperature -> per kelvin
    return ThermalTensors(K, K2, dK, C * thickness)


def diffusion_time(bar, tens):
    """Thermal diffusion time along the bar, L^2 c / K_xx (s); the quasi-static regime needs omega times this << 1."""
    Kxx = rotate2(tens.K, bar.angle)[0, 0]
    return bar.length ** 2 * tens.heat_capacity / Kxx


# ------------------------------------------------------------------ finite elements
class _Mesh:
    """Structured P1 triangulation of [0, L] x [0, W]: node (i, j) -> i + nx j; each rectangle split along
    alternating diagonals (no preferred direction on average)."""

    def __init__(self, L, W, nx, ny):
        self.x = np.linspace(0.0, L, nx); self.y = np.linspace(0.0, W, ny)
        X, Y = np.meshgrid(self.x, self.y)                     # shape (ny, nx)
        self.p = np.column_stack([X.ravel(), Y.ravel()])
        self.nx, self.ny = nx, ny
        tri = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                a, b, c, d = i + nx * j, i + 1 + nx * j, i + nx * (j + 1), i + 1 + nx * (j + 1)
                if (i + j) % 2 == 0:
                    tri += [(a, b, d), (a, d, c)]
                else:
                    tri += [(a, b, c), (b, d, c)]
        self.t = np.array(tri)
        P = self.p[self.t]                                     # (ne, 3, 2)
        x, y = P[..., 0], P[..., 1]
        self.area = 0.5 * ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
        # gradients of the three basis functions on every element: (ne, 3, 2)
        bx = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)
        by = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
        self.grad = np.stack([bx, by], -1) / (2 * self.area[:, None, None])
        self.centroid = P.mean(1)
        self.n = len(self.p)

    def assemble(self, Kten):
        """Stiffness int grad phi_k . K grad phi_l (K constant, possibly non-symmetric)."""
        G = self.grad
        Ke = np.einsum("e,eka,ab,elb->ekl", self.area, G, Kten, G)
        return self._scatter(Ke)

    def mass(self):
        Me = self.area[:, None, None] * (np.ones((3, 3)) + np.eye(3)) / 12.0
        return self._scatter(Me)

    def _scatter(self, Ae):
        r = np.repeat(self.t, 3, axis=1).ravel(); c = np.tile(self.t, (1, 3)).ravel()
        return sps.coo_matrix((Ae.ravel(), (r, c)), shape=(self.n, self.n)).tocsr()

    def load_density(self, mask, total):
        """int phi_k p with p uniform on the elements of mask and int p = total."""
        A = self.area[mask].sum()
        if A <= 0:
            raise ValueError("heater region contains no element (refine the grid or enlarge the heater)")
        f = np.zeros(self.n, complex)
        np.add.at(f, self.t[mask].ravel(), np.repeat(self.area[mask] / 3.0, 3) * total / A)
        return f

    def load_flux(self, j):
        """int grad phi_k . j  with j constant per element: (ne, 2) complex."""
        f = np.zeros(self.n, complex)
        np.add.at(f, self.t.ravel(), (self.area[:, None] * np.einsum("eka,ea->ek", self.grad, j)).ravel())
        return f

    def element_gradient(self, v):
        return np.einsum("eka,ek->ea", self.grad, v[self.t])

    def element_mean(self, v):
        return v[self.t].mean(1)


# ------------------------------------------------------------------ solver
@dataclass
class HallBarResult:
    """Harmonics of the temperature rise: v1[m], v2[m] (node arrays, complex amplitudes), the mesh, and helpers."""
    mesh: object
    v1: dict
    v2: dict
    parts: dict
    bar: HallBar

    def harmonic(self, m, order="total"):
        z = np.zeros(self.mesh.n, complex)
        if order in ("total", 1):
            z = z + self.v1.get(m, 0.0)
        if order in ("total", 2):
            z = z + self.v2.get(m, 0.0)
        return z

    def field(self, m, order="total"):
        """Harmonic m on the grid, shape (ny, nx)."""
        return self.harmonic(m, order).reshape(self.mesh.ny, self.mesh.nx)

    def transverse(self, m, x, order="total"):
        """Delta T_perp = T(x, W) - T(x, 0) at harmonic m (complex amplitude, K)."""
        F = self.field(m, order)
        top = np.interp(x, self.mesh.x, F[-1].real) + 1j * np.interp(x, self.mesh.x, F[-1].imag)
        bot = np.interp(x, self.mesh.x, F[0].real) + 1j * np.interp(x, self.mesh.x, F[0].imag)
        return top - bot

    def longitudinal(self, m, xa, xb, order="total"):
        """Delta T_par = T(xb, W/2) - T(xa, W/2) at harmonic m (complex amplitude, K)."""
        F = self.field(m, order)
        mid = 0.5 * (F[(self.mesh.ny - 1) // 2] + F[self.mesh.ny // 2])
        f = lambda x: np.interp(x, self.mesh.x, mid.real) + 1j * np.interp(x, self.mesh.x, mid.imag)
        return f(xb) - f(xa)


def solve(bar, tens, omega=0.0, nt=None):
    """
    Temperature harmonics of the bar to second order in the heating power.
      bar   : HallBar (heaters with their power harmonics);  tens: ThermalTensors (crystal frame, SI sheet units)
      omega : heating angular frequency (rad/s); enters only through the heat capacity
    Returns HallBarResult with v1 (linear, from K) and v2 (second order: parts 'K2' from the second-order
    coefficients and 'dK' from the temperature dependence of K, separately in result.parts).
    """
    msh = _Mesh(bar.length, bar.width, bar.nx, bar.ny)
    Kb = rotate2(tens.K, bar.angle); K2b = rotate3(tens.K2, bar.angle); dKb = rotate2(tens.dK_dT, bar.angle)
    S = msh.assemble(Kb); M = msh.mass()
    xs = msh.p[:, 0]
    if bar.sink == "x0":
        fixed = np.where(xs < 1e-12 * bar.length)[0]
    elif bar.sink == "both":
        fixed = np.where((xs < 1e-12 * bar.length) | (xs > (1 - 1e-12) * bar.length))[0]
    elif bar.sink is None:
        fixed = np.array([], int)
    else:
        raise ValueError("sink: 'x0', 'both' or None")
    if bar.sink is None and bar.g_sub <= 0:
        raise ValueError("no heat sink: use sink='x0' or g_sub > 0")
    free = np.setdiff1d(np.arange(msh.n), fixed)
    mmax = max(max(h.power) for h in bar.heaters)

    lu = {}

    def solver(m):
        if m not in lu:
            A = (S + (bar.g_sub + 1j * m * omega * tens.heat_capacity) * M).tocsc()
            lu[m] = spla.splu(A[free][:, free].tocsc())
        return lu[m]

    def solve_rhs(m, f):
        v = np.zeros(msh.n, complex)
        v[free] = solver(m).solve(f[free])
        return v if m else v.real.astype(complex)

    masks = [(msh.centroid[:, 0] >= h.x0) & (msh.centroid[:, 0] <= h.x1) &
             (msh.centroid[:, 1] >= h.y0) & (msh.centroid[:, 1] <= h.y1) for h in bar.heaters]
    v1 = {}
    for m in range(mmax + 1):
        f = sum(msh.load_density(mk, h.power.get(m, 0.0)) for h, mk in zip(bar.heaters, masks))
        if np.any(f != 0):
            v1[m] = solve_rhs(m, f)

    # second-order source over one period: grad v1(t) per element, products, back to harmonics
    m2 = 2 * mmax
    nt = nt or 8 * (m2 + 1)
    ph = 2 * np.pi * np.arange(nt) / nt
    Gm = {m: msh.element_gradient(v) for m, v in v1.items()}
    Vm = {m: msh.element_mean(v) for m, v in v1.items()}
    gt = sum(np.real(G[None] * np.exp(1j * m * ph)[:, None, None]) for m, G in Gm.items())   # (nt, ne, 2)
    vt = sum(np.real(V[None] * np.exp(1j * m * ph)[:, None]) for m, V in Vm.items())        # (nt, ne)
    j2 = {"K2": -np.einsum("cab,tea,teb->tec", K2b, gt, gt),
          "dK": -np.einsum("cb,te,teb->tec", dKb, vt, gt)}
    parts = {}
    for key, jt in j2.items():
        Jm = np.fft.fft(jt, axis=0) / nt                       # e^{-i m phi} sums
        parts[key] = {}
        for m in range(m2 + 1):
            Jh = Jm[m] * (1.0 if m == 0 else 2.0)
            if np.max(np.abs(Jh)) == 0:
                continue
            parts[key][m] = solve_rhs(m, msh.load_flux(Jh))
    v2 = {}
    for key in parts:
        for m, v in parts[key].items():
            v2[m] = v2.get(m, 0.0) + v
    return HallBarResult(msh, v1, v2, parts, bar)


# ------------------------------------------------------------------ closed forms (long bar, uniform gradient)
def uniform_gradient_limit(tens, angle, dxT):
    """
    Long bar, far from heater and sink: uniform fields (bar frame), adiabatic side walls.  Longitudinal gradient
    d_x T1 = dxT (K/m; positive when the heater is at x = L and the sink at x = 0).
      first order :  zero transverse current,  K'_yx d_xT1 + K'_yy d_yT1 = 0   ->  d_yT1 = -(K'_yx/K'_yy) d_xT1;
      second order:  the power is carried by the first order, so the second-order total current vanishes in both
                     directions:  -K' grad T2 + j2 = 0,  j2_c = -K2'_{c;ab} g_a g_b,  g = grad T1
                     ->  grad T2 = K'^{-1} j2.
    Delta T_perp = W d_yT.  Returns (grad T1, grad T2), each a 2-vector in K/m (bar frame).
    """
    K = rotate2(tens.K, angle); K2 = rotate3(tens.K2, angle)
    g1 = np.array([dxT, -K[1, 0] / K[1, 1] * dxT])
    j2 = -np.einsum("cab,a,b->c", K2, g1, g1)
    return g1, np.linalg.solve(K, j2)
