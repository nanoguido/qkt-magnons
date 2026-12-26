"""Virtual experiments 1 (Hall bar, AC heater, lock-in at 2 omega) and 3 (edge spin accumulation, spin Nernst):
analytic limits, symmetry and engine glue.  A few seconds."""
import os

import numpy as np
import pytest

from qinetic import config as C, QKTGrid, responses as R
from qinetic.experiments import lockin_2omega as X
from qinetic.experiments import edge_accumulation as E

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")


def trefoil(a=1e-9, vec=0.0):
    """C3-symmetric second-order tensor (x;xx = -a, x;yy = a, y;xy = a) plus an optional vector part on y;xx."""
    K2 = np.zeros((2, 2, 2))
    K2[0, 0, 0], K2[0, 1, 1], K2[1, 0, 1], K2[1, 1, 0] = -a, a, a, a
    K2[1, 0, 0] += vec
    return K2


K_LIN = np.array([[1e-3, 2e-5], [-2e-5, 1e-3]])
L, W = 1e-3, 2e-4


def end_heated_bar(angle=0.0, power=None, **kw):
    power = power or X.modulated(1e-3, 1e-3)
    return X.HallBar(L, W, 1e-6, [X.Heater(0.97 * L, L, 0, W, power)], angle=angle, nx=121, ny=31, **kw)


# ------------------------------------------------------------------ set-up 1: Hall bar
@pytest.mark.parametrize("angle", [0.0, 17.0])
def test_uniform_gradient_limit(angle):
    """Far from heater and sink the FEM fields equal the long-bar closed forms, first order (Hall angle) and second
    order at the harmonics 0, omega, 2 omega of P(t) = P0 (1 + cos wt):  <(1 + cos)^2> -> 3/2, 2, 1/2."""
    tens = X.ThermalTensors(K_LIN, trefoil(vec=3e-10))
    r = X.solve(end_heated_bar(angle), tens)
    Kb = X.rotate2(K_LIN, angle)
    dxT = 1e-3 / W / (Kb[0, 0] - Kb[0, 1] * Kb[1, 0] / Kb[1, 1])
    g1, g2 = X.uniform_gradient_limit(tens, angle, dxT)
    assert r.transverse(0, 0.5 * L, 1).real == pytest.approx(g1[1] * W, rel=2e-3)
    assert r.longitudinal(0, 0.4 * L, 0.6 * L, 1).real == pytest.approx(g1[0] * 0.2 * L, rel=2e-3)
    for m, w in ((0, 1.5), (1, 2.0), (2, 0.5)):
        assert r.transverse(m, 0.5 * L, 2).real == pytest.approx(w * g2[1] * W, rel=3e-3)
    assert 2 not in r.v1                                     # no linear 2 omega signal: 2 omega is purely second order


def test_c3_angular_dependence():
    """With C3 the second-order coefficient seen by the bar is a pure trefoil: K2'_{y;xx} ~ cos 3theta (sin 3theta),
    no theta harmonic; the bar signal repeats after 120 degrees and changes sign after 60 degrees."""
    K2 = trefoil()
    h = X.angular_harmonics(K2)
    assert max(abs(h[k]) for k in ("t1c", "t1s", "l1c", "l1s")) < 1e-20
    assert h["l3c"] == pytest.approx(-h["t3s"], abs=1e-20) and h["l3s"] == pytest.approx(h["t3c"], abs=1e-20)
    th = np.radians(23.0)
    assert X.rotate3(K2, 23.0)[1, 0, 0] == pytest.approx(h["t3c"] * np.cos(3 * th) + h["t3s"] * np.sin(3 * th))
    tens = X.ThermalTensors(np.eye(2) * 1e-3, K2)             # no Hall term: the 2 omega signal is the trefoil alone
    d = {a: X.solve(end_heated_bar(a), tens).transverse(2, 0.5 * L, 2).real for a in (10.0, 130.0, 70.0)}
    assert d[130.0] == pytest.approx(d[10.0], rel=1e-9)
    assert d[70.0] == pytest.approx(-d[10.0], rel=1e-9)


def test_engine_tensor_is_trefoil():
    """The engine's kappa^(n) of the C3 + PT honeycomb antiferromagnet: isotropic K, no Hall term, and a second-order
    tensor with only the 3 theta harmonic (up to the grid error)."""
    m = C.model_from_config(C.load(os.path.join(EX, "afm_honeycomb.toml")))
    g = QKTGrid(m, N=24, shift=0.5)
    t = X.tensors_from_engine(g, 0.6, 5.0, energy_meV=1.0, length_A=3.5, thickness=1e-8, layer_spacing_A=6.5)
    assert t.K[0, 0] == pytest.approx(t.K[1, 1], rel=1e-5) and abs(t.K[0, 1]) < 1e-5 * t.K[0, 0]   # grid error
    h = X.angular_harmonics(t.K2)
    big = max(abs(h["t3c"]), abs(h["t3s"]))
    assert big > 0 and max(abs(h[k]) for k in ("t1c", "t1s", "l1c", "l1s")) < 1e-2 * big


def test_two_heater_phase_law():
    """Two heaters at the ends driven at omega with a relative phase phi (no 2 omega power): the second-order 2 omega
    signal at the centre is proportional to (1 - e^{i phi})^2, whose in-phase part is -4 sin^2(phi/2) cos(phi)
    (Hirata et al., arXiv:2507.03249).  The law is local (gradient at the probe ~ P1 - P2); the gradient varies
    along the bar, so it holds up to (W/L)^2: 0.5 % at L = 20 W."""
    tens = X.ThermalTensors(np.eye(2) * 1e-3, trefoil(vec=4e-10))
    LL = 20 * W
    vals = {}
    for phi in (np.pi / 3, np.pi / 2, np.pi):
        hs = [X.Heater(0.0, 0.03 * LL, 0, W, {0: 1e-3, 1: 1e-3}),
              X.Heater(0.97 * LL, LL, 0, W, {0: 1e-3, 1: 1e-3 * np.exp(1j * phi)})]
        bar = X.HallBar(LL, W, 1e-6, hs, sink=None, g_sub=5.0, nx=481, ny=21)
        vals[phi] = X.solve(bar, tens).transverse(2, 0.5 * LL, 2)
    ref = vals[np.pi] / (1 - np.exp(1j * np.pi)) ** 2
    for phi, v in vals.items():
        assert v == pytest.approx(ref * (1 - np.exp(1j * phi)) ** 2, rel=1e-2)


def test_heat_capacity_lowpass():
    """With the heat capacity, the omega response of a bar with substrate losses only falls as 1/(1 + i w c/g) for a
    uniform heater (exact: the heat equation has no gradient then)."""
    c, gs = 2.0, 50.0
    tens = X.ThermalTensors(np.eye(2) * 1e-3, np.zeros((2, 2, 2)), heat_capacity=c)
    bar = X.HallBar(L, W, 1e-6, [X.Heater(0, L, 0, W, {0: 1e-3, 1: 1e-3})], sink=None, g_sub=gs, nx=21, ny=7)
    w = 30.0
    r = X.solve(bar, tens, omega=w)
    v0, v1 = r.harmonic(0, 1).mean(), r.harmonic(1, 1).mean()
    assert v1 / v0 == pytest.approx(1 / (1 + 1j * w * c / gs), rel=1e-9)


def test_joule_and_biased_drives():
    p = X.joule_heater(2.0, 1.0, 10.0)
    t = np.linspace(0, 2 * np.pi, 7)
    P = sum(np.real(v * np.exp(1j * m * t)) for m, v in p.items())
    assert np.allclose(P, 10.0 * (2.0 + np.cos(t)) ** 2)
    q = X.biased_ac_heater(1.0, 0.5, 4.0, phase=0.3)
    Q = sum(np.real(v * np.exp(1j * m * t)) for m, v in q.items())
    assert np.allclose(Q, (1.0 + 0.5 * np.sin(t + 0.3)) ** 2 / 4.0)


# ------------------------------------------------------------------ set-up 3: edge accumulation
MAG = E.MagnonSpinTransport.from_length(alpha_xy=-7e17, sigma_m=7e42, chi=4e48, length=1e-6)


def test_open_edges_profile():
    """Open edges: s(y) = chi (alpha d_xT / sigma) lambda sinh(y/lambda)/cosh(w/2lambda); no current at the edges;
    edge value saturates as tanh(w/2lambda)."""
    w, dxT = 3e-6, 1e6
    r = E.solve(MAG, w, dxT)
    y = np.linspace(-w / 2, w / 2, 11)
    assert np.allclose(r.spin_density(y), E.open_edge_profile(MAG, w, dxT, y), rtol=1e-12)
    assert abs(r.current(w / 2)) < 1e-9 * abs(r.source) and abs(r.current(-w / 2)) < 1e-9 * abs(r.source)
    s_edge = MAG.alpha_xy * dxT * MAG.length / MAG.D
    assert r.spin_density(w / 2) == pytest.approx(s_edge * np.tanh(w / (2 * MAG.length)), rel=1e-12)


def test_symmetric_contacts_and_voltage():
    """Identical contacts: the closed form of the spin current (Zhang and Cheng, Eq. 5 structure).  The accumulation
    is odd in y, the spin current even: it flows along +y through both edges (opposite spins leave through opposite
    edges), so both strips give the SAME voltage for the same orientation.  The voltage saturates for w >> lambda."""
    ct = E.MetalContact.from_spin_conductance(5e13, thickness=4e-9, lambda_e=1.5e-9)
    r = E.solve(MAG, 4e-6, 1e6, ct, ct)
    j = E.symmetric_contact_current(MAG, 4e-6, 1e6, ct)
    assert r.j_top == pytest.approx(j, rel=1e-10) and r.j_bottom == pytest.approx(-j, rel=1e-10)
    assert r.spin_density(2e-6) == pytest.approx(-r.spin_density(-2e-6), rel=1e-10)
    assert r.V_top == pytest.approx(r.V_bottom, rel=1e-10)
    V = [E.solve(MAG, w, 1e6, ct, ct).V_top for w in (20e-6, 40e-6)]
    assert V[1] == pytest.approx(V[0], rel=1e-6)


def test_one_contact_against_finite_differences():
    """One contact (top) and one open edge (bottom): the exact solution against a finite-difference solution."""
    ct = E.MetalContact.from_spin_conductance(5e13)
    w, dxT, n = 2e-6, 1e6, 2001
    r = E.solve(MAG, w, dxT, top=ct)
    y = np.linspace(-w / 2, w / 2, n); h = y[1] - y[0]; lam = MAG.length; sig = MAG.sigma_m; S = MAG.alpha_xy * dxT
    A = np.zeros((n, n)); b = np.zeros(n)
    for i in range(1, n - 1):
        A[i, i - 1], A[i, i], A[i, i + 1] = 1 / h ** 2, -2 / h ** 2 - 1 / lam ** 2, 1 / h ** 2
    # second-order one-sided edge derivatives: -sig mu' + S = G mu (top), -sig mu' + S = 0 (bottom)
    A[-1, -3:] = sig * np.array([1, -4, 3]) / (2 * h); A[-1, -1] += ct.G_eff; b[-1] = S
    A[0, :3] = -sig * np.array([-3, 4, -1]) / (2 * h); b[0] = -S
    mu = np.linalg.solve(A, b)
    assert np.allclose(mu, r.mu(y), rtol=1e-4, atol=1e-5 * np.abs(mu).max())


def test_engine_spin_coefficients():
    """The engine's spin conductivity (drive 'zeeman') equals the Boltzmann formula tau sum q^2 v^2 (-dn/de); the
    spin Nernst coefficient is the transport Hall coefficient; D = sigma/chi; lambda = sqrt(D tau_s)."""
    m = C.model_from_config(C.load(os.path.join(EX, "afm_honeycomb.toml")))
    g = QKTGrid(m, N=48, shift=0.5); T = 0.6
    z = R.linear(g, T, "spin", "zeeman")["drude_xx"]
    assert z == pytest.approx(E.spin_conductivity_boltzmann(g, T, 1.0), rel=1e-3)
    mag = E.coefficients_from_engine(g, T, 10.0, energy_meV=1.0, length_A=3.5, layer_spacing_A=6.5, length=1e-6)
    assert mag.length == pytest.approx(1e-6, rel=1e-12) and mag.chi > 0 and mag.sigma_m > 0
    assert np.sign(mag.alpha_xy) == np.sign(R.linear(g, T, "spin")["hall"])
