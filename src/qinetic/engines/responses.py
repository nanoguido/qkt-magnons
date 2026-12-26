"""
Physical response coefficients in the conventions of G. Saez, A. Qaiumzadeh and R. E. Troncoso, "Zero-field
nonlinear magnon thermal Hall effect in PT-symmetric antiferromagnets" (2026):

  * per unit cell (densities multiplied by the cell area), hbar = k_B = 1;
  * heat current   j^E = -kappa grad T                       (linear),
                   j^E_c = -sum_n tau^n kappa^(n)_cab d_aT d_bT (second order);
  * spin current: the same with alpha; spin counted in units of -hbar z (the spin each magnon removes from the
    order; a magnon on a spin-up site counts +1);
  * "transport" coefficients: the curl of the magnetization is removed (linear: local + d_T M; second order:
    the current of the local equilibrium, the Moyal term, is included).

Drives: 'gradient' (real temperature gradient, statistical drive; reproduces the Boltzmann equation) or
'force' (Luttinger gravitational potential, mechanical drive).
"""
import itertools
import numpy as np
from scipy.special import spence

from . import kinetic as E
from . import statistics as STAT

XY = "xy"


def _sign(observable):
    """Output sign of an observable: spin is counted in units of -hbar z (see above); heat and any other charge as
    they are."""
    return -1.0 if observable == "spin" else 1.0


# ------------------------------------------------------------------ band geometry and magnetization
def _band_charges(g, observable):
    """Charge carried by every band, q_n = sign (T^-1 O T)_nn with O = g.charge(observable) (spin: sign = -1, so
    q = 1 for every band in the reduced collinear basis).  Raises if the charge is not conserved (O does not commute
    with K, e.g. S^z in a non-collinear order)."""
    Qt = g.to_qp(np.broadcast_to(g.charge(observable), g.K.shape).astype(complex))
    if np.max(np.abs(Qt - np.where(g.offmask, 0.0, Qt))) > 1e-8 * max(1.0, np.max(np.abs(Qt))):
        raise ValueError(f"{observable} magnetization: the charge is not conserved (e.g. S^z in a non-collinear "
                         "order); not defined")
    return _sign(observable) * np.real(np.diagonal(Qt, axis1=-2, axis2=-1))


def geometry(g):
    """Signed energies L, interband Berry curvature Omega^xy_{mu nu} and Q^xx (eigenbasis of K)."""
    Vt = [g.to_qp(g.V[a]) for a in (0, 1)]
    r = [np.where(g.offmask, Vt[a] / np.where(g.offmask, 1j * g.Lqp, 1.0), 0) for a in (0, 1)]
    Q = r[0] * np.swapaxes(r[1], -1, -2)
    return g.L, -2 * np.imag(Q), r[0] * np.swapaxes(r[0], -1, -2)


def magnetization(g, T, observable="heat", dT=False):
    """Equilibrium energy (heat) or spin-current magnetization per cell, closed band formula.
    Spin: every band carries the spin charge q_n = -(T^-1 Q T)_nn (q = 1 for all bands in the reduced basis, where
    Q = -1); the formula needs a conserved spin (Q commuting with K), i.e. a collinear order.
    dT=True returns the temperature derivative dM/dT, analytic (x = E/T):
        d rho/dT = rho (1 + rho) x / T,
        I0 = T ln(1 + rho) = int_E^inf rho      ->  dI0/dT = ln(1 + rho) + x rho,
        I1 = T^2 [x ln(1 + rho) + Li2(e^-x)] = int_E^inf eps rho  ->  dI1/dT = 2 I1 / T + T x^2 rho.
    Below the gap the local Hall coefficient and dM/dT cancel to many digits, so dM/dT must be exact: a finite
    difference in T is not accurate enough there."""
    L, Om, _ = geometry(g)
    Lm, Ln = L[..., :, None], L[..., None, :]
    q = 1.0
    if observable != "heat":
        q = _band_charges(g, observable)[..., None, :]                         # charge of band n
    w = 0.25 * (Ln ** 2 - Lm ** 2) if observable == "heat" else 0.5 * q * (Ln - Lm)
    m = np.sum(w * Om, -1); Omu = np.sum(Om, -1)
    s, rho, I0, I1 = STAT.band_integrals(g.stats, L, T, order=1 if dT else 0)
    integ = s * I1 if observable == "heat" else q[..., 0, :] * I0 if np.ndim(q) else q * I0
    return float(np.sum(s * rho * m - Omu * integ)) * g.meas * g.cell_area * g.nambu


def drude_magnetization_dT(g, T, observable="heat"):
    """
    dG_a/dT for a = x, y: G_a is the equilibrium magnetization formula (magnetization()) evaluated on the
    tau-linear Drude distribution of a gradient along a, per unit (-tau d_aT):  rho -> v_a d_T rho, so that
      int_E^inf rho      -> v_a dI0/dT = v_a [ln(1 + rho) + x rho]            (spin; = c1(rho))
      int_E^inf eps rho  -> v_a dI1/dT = v_a [2 I1/T + T x^2 rho]              (heat),
    and one more derivative in T (x = E/T):
      d^2 rho/dT^2 = rho (1 + rho) (x/T^2) [(1 + 2 rho) x - 2],
      d^2 I0/dT^2  = rho (1 + rho) x^2 / T,
      d^2 I1/dT^2  = 2 I1/T^2 + x^2 rho + x^3 rho (1 + rho).
    The curl of this non-equilibrium magnetization is the tau^1 counterpart of the dM/dT term of the linear Hall
    coefficient (Kondo and Akagi, PRR 4, 013186 (2022), Eq. 10, for spin).  Per cell.
    """
    L, Om, _ = geometry(g)
    Lm, Ln = L[..., :, None], L[..., None, :]
    q = 1.0
    if observable != "heat":
        q = _band_charges(g, observable)
    w = 0.25 * (Ln ** 2 - Lm ** 2) if observable == "heat" else 0.5 * (q[..., None, :] if np.ndim(q) else q) * (Ln - Lm)
    m = np.sum(w * Om, -1); Omu = np.sum(Om, -1)
    s, d2rho, d2I0, d2I1 = STAT.band_integrals(g.stats, L, T, order=2)
    integ = s * d2I1 if observable == "heat" else q * d2I0
    out = np.zeros(2)
    for a in (0, 1):
        v = np.real(np.diagonal(g.to_qp(g.V[a]), axis1=-2, axis2=-1))
        out[a] = float(np.sum(s * v * d2rho * m - Omu * v * integ)) * g.meas * g.cell_area * g.nambu
    return out


def tau1_magnetization_tensor(g, T, observable="heat"):
    """Correction to kappa^(1)_{c;ab} from the curl of the Drude magnetization: -(eps_cb G'_a + eps_ca G'_b)/2."""
    dG = drude_magnetization_dT(g, T, observable)
    eps = np.array([[0.0, 1.0], [-1.0, 0.0]])
    out = np.zeros((2, 2, 2))
    for c, a, b in itertools.product((0, 1), repeat=3):
        out[c, a, b] = -0.5 * (eps[c, b] * dG[a] + eps[c, a] * dG[b])
    return out


# ------------------------------------------------------------------ linear response
def linear(g, T, observable="heat", drive="gradient"):
    """
    Linear coefficients per cell (drive 'gradient' or 'force': response to grad T; 'zeeman': response to a field
    gradient, j_c = -sigma_cb d_b B, with sigma^heat_xy = T alpha^spin_xy by Onsager):
      hall       : transport Hall coefficient (kappa_xy or alpha_xy), magnetization current removed
                   (nan for spin when S^z is not conserved, a non-collinear order)
      hall_local : the same before removing it
      drude_xx   : longitudinal coefficient per tau (kappa_xx / tau)
    """
    sg = _sign(observable); A = g.cell_area
    conv = lambda v: (v / T) * sg * A
    if drive == "gradient":
        dxx, _ = g.linear_realgrad(T, 0, 0, kind=observable)
        _, lxy = g.linear_realgrad(T, 0, 1, kind=observable)
        _, lyx = g.linear_realgrad(T, 1, 0, kind=observable)
        hall_local = 0.5 * (conv(lxy) - conv(lyx))
        try:
            corr = magnetization(g, T, observable, dT=True)
        except ValueError:                       # spin not conserved (non-collinear order): no magnetization
            corr = float("nan")
    elif drive == "force":
        dxx, _ = g.linear(T, 0, 0, kind=observable)
        _, lxy = g.linear(T, 0, 1, kind=observable)
        _, lyx = g.linear(T, 1, 0, kind=observable)
        hall_local = 0.5 * (conv(lxy) - conv(lyx))
        if observable != "heat":
            try:
                corr = magnetization(g, T, observable) / T
            except ValueError:
                corr = float("nan")
        else:
            # force correction beyond 2M_E/T: 2 M_Berry + M_self-rotation + sum eps n m  (SM of the paper)
            if g.stats.name != "bose":
                raise NotImplementedError("drive 'force' for the heat current is derived for bosons; use 'gradient'")
            L, Om, _ = geometry(g); s = np.sign(L); e = np.abs(L); rho = E.bose(e, T)
            Lm, Ln = L[..., :, None], L[..., None, :]; Omu = np.sum(Om, -1)
            I1 = T ** 2 * ((e / T) * np.log1p(rho) + spence(1 - rho / (1 + rho)))
            S_ = lambda X: float(np.sum(X)) * g.meas * A * g.nambu
            Mself = S_(s * rho * np.sum(0.25 * (Ln ** 2 - Lm ** 2) * Om, -1))
            Mber = S_(-Omu * s * I1)
            Mmom = S_(s * rho * L * np.sum(0.5 * (Ln - Lm) * Om, -1))
            corr = (2 * Mber + Mself + Mmom) / T
    elif drive in ("zeeman", "electric"):
        # zeeman: field gradient, j_c = -sigma_cb d_b B (a magnon of spin q feels the force -q grad B, K -> K + B Q);
        # electric: potential phi coupled to the charge 'charge', j_c = sigma_cb E_b with E = -grad phi
        src = "spin" if drive == "zeeman" else "charge"
        # the engine field is e = -grad phi: zeeman keeps its sign convention (force -q grad B on a magnon of spin q,
        # Onsager-checked); electric: j = sigma E with E = e, so sigma = +current (Boltzmann-checked)
        conv = (lambda v: -A * sg * v) if drive == "zeeman" else (lambda v: A * sg * v)
        dxx, _ = g.linear(T, 0, 0, kind=observable, form=drive)
        _, lxy = g.linear(T, 0, 1, kind=observable, form=drive)
        _, lyx = g.linear(T, 1, 0, kind=observable, form=drive)
        hall_local = 0.5 * (conv(lxy) - conv(lyx))
        try:   # heat: remove the curl of the energy magnetization shifted by phi(r), i.e. the magnetization of src
            corr = magnetization(g, T, src) if observable == "heat" else 0.0
        except ValueError:
            raise ValueError(f"drive '{drive}' needs a conserved {src} charge")
    else:
        raise ValueError("drive must be 'gradient', 'force', 'zeeman' or 'electric'")
    return dict(hall=hall_local + corr, hall_local=hall_local, drude_xx=conv(dxx))


# ------------------------------------------------------------------ second order
def moyal_tensor(g, T, observable="heat"):
    """Current of the local equilibrium (Moyal term), C_{c;ab} per (dT)^2 in the engine convention J_c = C g_a g_b."""
    _, d2 = g._dT_N0(T)
    O = g.charge(observable)
    C = np.zeros((2, 2, 2))
    for c in (0, 1):
        jc = 0.5 * (O @ g.V[c] + g.V[c] @ O)
        for a, b in itertools.product((0, 1), repeat=2):
            C[c, a, b] = -np.real(np.sum(np.trace(g.Dk(g.Dk(jc, a), b) @ d2, axis1=-2, axis2=-1))) * g.meas * g.nambu / 8
    return C


# tau -> infinity limit of the force-drive correction, emulated by a large finite tau (units of hbar/E).  Paper AFM,
# T = 1: the correction at tau = 200 differs from tau = 800 by 2e-7 (relative).
TAU_INF = 200.0


def _force_tau0_correction(g, T, e, c, tau_inf=TAU_INF, relaxation="same", observable="heat"):
    """Current of order tau^0 that the force drive adds beyond the engine, per E_T^2 (engine convention).
    heat: [dZ + J1]_{tau -> inf} + J2 + Moyal (own current of the local state and the potential in the current
    operator); spin: dZ only, because the Weyl symbol of the spin current, (1/2){Q, V_psi} = (1 + psi) j^S for a
    linear psi, has no correction at the point where psi = 0.  Checked against ribbons driven by psi(y).
    Static intracell rotor excluded."""
    e = np.asarray(e, float); K, V = g.K, g.V
    anti = lambda X, Y: X @ Y + Y @ X
    comm = lambda X, Y: X @ Y - Y @ X
    tr = lambda J, X: float(np.real(np.sum(np.trace(J @ X, axis1=-2, axis2=-1)))) * g.meas * g.nambu
    N0 = g.N0(T)
    j0 = 0.5 * anti(g.charge(observable), V[c])
    rho1 = g.solve_exact(g.DT(N0, e), 1, tau_inf)
    m = E.relaxation_rate(relaxation, 2)
    Y = g.solve_exact(-1j * comm(K, rho1), m, tau_inf)
    dZ = g.solve_exact(0.5 * sum(e[a] * anti(V[a], Y) for a in (0, 1)), m, tau_inf)
    if observable != "heat":
        return tr(j0, dZ)
    J1 = -0.25j * sum(e[a] * (comm(K, g.Dk(V[c], a)) + comm(V[c], V[a])) for a in (0, 1))
    J2 = 0.125 * sum(e[a] * e[b] * anti(V[a], g.Dk(V[c], b)) for a in (0, 1) for b in (0, 1))
    DDN0 = sum(e[a] * e[b] * g.Dk(g.Dk(N0, a), b) for a in (0, 1) for b in (0, 1))
    return tr(j0, dZ) + tr(J1, rho1) + tr(J2, N0) - 0.25 * tr(j0, DDN0)


def second_order(g, T, observable="heat", drive="gradient", transport=True, relaxation="same", ordering="luttinger",
                 tau1_magnetization=None):
    """
    Second-order coefficients per cell, kappa^(n)_{c;ab} (or alpha), n = 2 (Drude), 1 (Berry-curvature dipole),
    0 (intrinsic), as arrays [c, a, b] symmetric in (a, b).  transport=True adds to n = 0 the current of the
    local equilibrium (gradient) or the force's own current (force).
    tau1_magnetization (gradient drive; default: the value of transport) removes from n = 1 the curl of the
    magnetization carried by the tau-linear Drude distribution (tau1_magnetization_tensor), the counterpart of dM/dT
    at linear order: the transport coefficient, as in Kondo and Akagi, PRR 4, 013186 (2022).  False gives the local
    tau^1 current.
    relaxation (force drive only): 'same' (default; every order relaxes at 1/tau, as the gradient, so the two drives
    are compared on equal terms) or 'adiabatic' (order n relaxes at n/tau, as in Varshney et al.; Drude halved).
    The statistical drive always relaxes at 1/tau towards the local equilibrium.
    ordering (force drive only): 'luttinger' (default, K_psi = K + (1/2){K, psi}) or 'varshney' (the source term of
    Varshney et al., PRB 108, 165412 (2023), Eq. 2, with the interband Berry connection).  The force's own current
    (transport=True) is derived for the Luttinger ordering; with 'varshney' use transport=False (state only).
    Returns dict {2: (2,2,2), 1: ..., 0: ...}.
    """
    sg = _sign(observable); A = g.cell_area
    out = {n: np.zeros((2, 2, 2)) for n in (2, 1, 0)}
    key = {2: "tau2", 1: "tau1", 0: "tau0"}
    if drive == "gradient":
        dirs = {"x": (1.0, 0.0), "y": (0.0, 1.0), "s": (1.0, 1.0)}
        ser = {k: g.realgrad_series(T, np.array(v))["nl"] for k, v in dirs.items()}
        for n in (2, 1, 0):
            for c in (0, 1):
                cur = {k: g.current(ser[k][key[n]], c, observable) for k in dirs}
                xx, yy = cur["x"], cur["y"]; xy = 0.5 * (cur["s"] - xx - yy)
                out[n][c] = -A * sg * np.array([[xx, xy], [xy, yy]])
        if transport:
            out[0] += -A * sg * moyal_tensor(g, T, observable)
        if transport if tau1_magnetization is None else tau1_magnetization:
            try:
                out[1] += tau1_magnetization_tensor(g, T, observable)
            except ValueError:                     # charge not conserved (non-collinear order): no magnetization term
                if observable != "heat":
                    out[1][:] = np.nan
    elif drive == "force":
        for n in (2, 1, 0):
            for c, a, b in itertools.product((0, 1), repeat=3):
                if b < a:
                    continue
                X = g.nonlinear(T, c, a, b, kind=observable, form=ordering, relaxation=relaxation)[key[n]]
                out[n][c, a, b] = out[n][c, b, a] = -A * sg * X / T ** 2
        if transport and ordering == "luttinger":
            for c in (0, 1):
                ex, ey = np.array([1.0, 0.0]), np.array([0.0, 1.0])
                fc = lambda e: _force_tau0_correction(g, T, e, c, relaxation=relaxation, observable=observable)
                cx, cy, cs = fc(ex), fc(ey), fc(ex + ey)
                cxy = 0.5 * (cs - cx - cy)
                out[0][c] += -A * sg * np.array([[cx, cxy], [cxy, cy]]) / T ** 2
    elif drive == "electric":
        # uniform electric field (a mechanical drive: no magnetization correction), j_c = sum_n tau^n chi^(n)_cab E_a E_b
        for n in (2, 1, 0):
            for c, a, b in itertools.product((0, 1), repeat=3):
                if b < a:
                    continue
                X = g.nonlinear(T, c, a, b, kind=observable, form="electric", relaxation=relaxation)[key[n]]
                out[n][c, a, b] = out[n][c, b, a] = A * sg * X
    else:
        raise ValueError("drive must be 'gradient', 'force' or 'electric'")
    return out


# ------------------------------------------------------------------ light
def light(g, omega, pol, T, gamma=0.05, observable="spin", gamma2=None):
    """DC photocurrent (shift + injection, engine units, field amplitude 1; densities per unit area) and absorbed
    power.  gamma2: damping of the second-order density matrix (default gamma)."""
    tot, parts = E.photocurrent(g, omega, pol, T, gamma=gamma, kind=observable, dressed=(observable == "heat"),
                                gamma2=gamma2)
    P = E.absorption(g, omega, pol, T, gamma=gamma)
    return dict(current=tot, shift=parts["shift"], injection=parts["inj"], absorption=P)
