"""Collisions between species (engines/interspecies.py, models/vertices.py): golden-rule rates, the linearized
two-species collision operator and the coupled (drag) response."""
import numpy as np
import pytest

from qinetic.models.lattice import Lattice
from qinetic.models.quadratic import build_quadratic
from qinetic.models.phonons import build_phonons, spring_block
from qinetic.models import vertices as V
from qinetic.engines import interspecies as IS

SZ = np.diag([0.5, -0.5])


def _lat(n):
    return Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((n, 2)))


def _magnet(J=0.2, S=1.0, gap=0.02):
    """Square ferromagnet, w = 2 J S (2 - cos qx - cos qy) + gap, magnon spin -1."""
    return build_quadratic(_lat(1), onsite=[(0, 4 * J * S + gap)], hoppings=[(0, 0, 1, 0, -J * S), (0, 0, 0, 1, -J * S)],
                           charges={"spin": [-1]}, statistics="bose")


def _electrons(D_sd=0.05, mu=-3.0, t=1.0):
    return build_quadratic(_lat(2), onsite=[(0, -D_sd / 2), (1, D_sd / 2)],
                           hoppings=[(o, o, a, b, -t) for o in (0, 1) for a, b in ((1, 0), (0, 1))],
                           charges={"charge": [-1, -1], "sz": [0.5, -0.5]}, statistics="fermi", mu=mu)


def _phonons(lat, kL=0.04, kT=0.01, m=1.0):
    return build_phonons(lat, [m], [(0, 0, a, b, spring_block([a, b], kL=kL, kT=kT))
                                    for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))], directions="xy")


@pytest.fixture(scope="module")
def em():
    el, mag = _electrons(), _magnet()
    A, B = IS.Bands(el, 20, shift=0.5, resolve=SZ), IS.Bands(mag, 20)
    v = V.sd_exchange(el, mag, 0.05, 1.0)
    return el, mag, A, B, v, IS.Interspecies(A, B, v, sigma=0.05, adaptive=0.5, normal_only=True)


# ------------------------------------------------------------------ statistics and vertices
def test_detailed_balance_on_shell():
    for s, Ei in ((1, np.linspace(0.01, 0.5, 9)), (-1, np.linspace(-0.1, 0.1, 9))):
        assert np.abs(IS.flux_imbalance(Ei, 0.07, Ei + 0.07, 0.04, s)).max() < 1e-13
        assert np.abs(IS.flux_imbalance(Ei, 0.07, Ei + 0.09, 0.04, s)).min() > 1e-3     # off shell it does not


def test_phonon_amplitudes_are_para_unitary():
    """|coefficient of beta_q in e.u_q|^2 summed over polarizations = 1/(2 m w) per mode."""
    ph = _phonons(_lat(1), kL=0.09, kT=0.04, m=1.7)
    E, amp, v, ok = IS.diagonalize(ph, np.array([[0.3, 0.1], [-1.0, 2.0]]))
    u = (amp[:, :2, :] + amp[:, 2:, :]) / np.sqrt(2 * 1.0 * 1.7)
    assert np.allclose(np.sum(np.abs(u) ** 2, 1) * 2 * 1.7 * E, 1.0, atol=1e-12)
    assert np.all(ok)
    E0, _, _, ok0 = IS.diagonalize(ph, np.zeros((1, 2)))                   # acoustic zero modes are left out
    assert not np.any(ok0)


def test_exchange_striction_closed_form():
    mag, S, dJ = _magnet(J=0.5), 1.0, 0.7
    ph = _phonons(mag.lattice, kL=0.09, kT=0.04)
    vx = V.exchange_striction(mag, ph, dJ, S, [(0, 0, 1, 0), (0, 0, 0, 1)])
    rng = np.random.default_rng(1)
    k, q = rng.uniform(-np.pi, np.pi, (6, 2)), rng.uniform(-np.pi, np.pi, (6, 2))
    _, Ui, _, _ = IS.diagonalize(mag, k); _, Uf, _, _ = IS.diagonalize(mag, k + q)
    w, T, _, _ = IS.diagonalize(ph, q)
    g = vx(k, Ui, q, T, Uf)[:, 0, :, 0]
    u = (T[:, :2, :] + T[:, 2:, :]) / np.sqrt(2.0)                         # e.u for e = x, y (m = w0 = 1)
    ref = sum(-S * dJ * (np.exp(1j * q @ d) - 1) * (1 - np.exp(1j * k @ d)) * (1 - np.exp(-1j * (k + q) @ d))
              * u[:, i, :].T for i, d in enumerate(np.eye(2))).T
    assert np.allclose(g, ref, atol=1e-13)


def test_sd_vertex_flips_up_to_down(em):
    el, mag, A, B, v, _ = em
    k, q = A.k[:5], B.k[7:12]
    _, Ui, _, _ = IS.diagonalize(el, k, SZ); _, Uf, _, _ = IS.diagonalize(el, k + q, SZ)
    g = v(k, Ui, q, B.amp[7:12], Uf)
    assert np.allclose(np.abs(g[:, 1, 0, 0]) ** 2, 0.05 ** 2 * 1.0 / 2)    # up absorbs, ends down: J^2 S / 2
    assert np.allclose(g[:, 0, 0, 1], 0) and np.allclose(g[:, 0, 0, 0], 0) and np.allclose(g[:, 1, 0, 1], 0)


# ------------------------------------------------------------------ the collision operator
def test_operator_symmetric_psd_conserving(em):
    el, mag, A, B, v, c = em
    Cop = c.operator(0.1).toarray()
    sc = np.abs(Cop).max()
    assert np.abs(Cop - Cop.T).max() == 0.0
    assert np.linalg.eigvalsh(Cop).min() > -1e-12 * sc
    p = c.momenta()
    for x in (c.stack(1.0, None), c.stack(A.charge(SZ), B.charge(mag.species.charges["spin"])), p[:, 0], p[:, 1]):
        assert np.abs(Cop @ x).max() < 1e-13 * sc * np.abs(x).max()


def test_energy_conservation_improves_with_the_width():
    el, mag = _electrons(), _magnet()
    v = V.sd_exchange(el, mag, 0.05, 1.0)
    res = []
    for N in (24, 48):                                  # adaptive width ~ grid step: halved with the step
        c = IS.Interspecies(IS.Bands(el, N, shift=0.5, resolve=SZ), IS.Bands(mag, N), v, sigma=1e-3, adaptive=0.5,
                            normal_only=True)
        Cx, E = c.operator(0.2), c.energies()
        res.append(np.linalg.norm(Cx @ E) / (np.sqrt(Cx.multiply(Cx).sum()) * np.linalg.norm(E)))
    assert res[1] < 0.4 * res[0]                        # ~ width^2


def test_rates_are_the_diagonal(em):
    """1/tau_i = C_ii / w_i exactly for modes that only start processes (up electrons) and for the bosons."""
    el, mag, A, B, v, c = em
    T = 0.1
    GA, GB = c.rates(T)
    w, d = c.weights(T), c.operator(T).diagonal()
    assert np.allclose(d[:c.nA].reshape(-1, 2)[:, 0], (GA * A.weight(T))[:, 0], rtol=1e-12, atol=1e-14 * d.max())
    assert np.allclose(d[c.nA:], GB.ravel() * w[c.nA:], rtol=1e-12, atol=1e-14 * d.max())


def test_single_mode_rate_matches_grid(em):
    """carrier_rate_at on a grid point (fixed width) reproduces the up-electron rate of the grid operator."""
    el, mag, A, B, v, _ = em
    c = IS.Interspecies(A, B, v, sigma=0.05)
    GA, _ = c.rates(0.1)
    for ik in (3, 57, 211):
        r = IS.carrier_rate_at(el, A.k[ik], 0, B, v, 0.1, sigma=0.05, resolve=SZ)
        assert r["emission"] == 0.0
        assert np.isclose(r["absorption"], GA[ik, 0], rtol=1e-10)


def test_electron_magnon_rate_closed_form():
    """Up electron on the Fermi surface, T << gap: quasi-elastic closed form
    1/tau = (J^2 S/(2 pi v_F)) sqrt(pi T/D) sum_j e^{-(2j+1) gap/T}/sqrt(2j+1) (lattice and inelastic corrections
    of a few 1e-3 at these parameters, 1.7e-2 at T = 0.004 where q_T ~ q_min)."""
    el, mag = _electrons(), _magnet()
    J_sd, S, D, gap, T = 0.05, 1.0, 0.2, 0.02, 0.01
    kF = np.arccos((3.0 - 0.025 - 2.0) / 2.0); vF = 2 * np.sin(kF)
    B = IS.Bands(mag, 500)
    r = IS.carrier_rate_at(el, [kF, 0.0], 0, B, V.sd_exchange(el, mag, J_sd, S), T, sigma=1e-4, resolve=SZ,
                           adaptive=0.5)
    j = np.arange(200)
    ref = J_sd ** 2 * S / (2 * np.pi * vF) * np.sqrt(np.pi * T / D) * np.sum(np.exp(-(2 * j + 1) * gap / T)
                                                                             / np.sqrt(2 * j + 1))
    assert abs(r["total"] / ref - 1) < 0.02


def test_no_cherenkov_emission_below_sound_velocity():
    mag = _magnet()
    ph = _phonons(mag.lattice)
    v = V.exchange_striction(mag, ph, 0.5, 1.0, [(0, 0, 1, 0), (0, 0, 0, 1)])
    B = IS.Bands(ph, 300)
    fast = IS.carrier_rate_at(mag, (0.8, 0.0), 0, B, v, 1e-4, sigma=1e-4, adaptive=0.5)["total"]
    slow = IS.carrier_rate_at(mag, (0.2, 0.0), 0, B, v, 1e-4, sigma=1e-4, adaptive=0.5)["total"]
    assert fast > 0.01 and slow < 1e-4 * fast                               # 2 D k = 0.08 < c_T = 0.1


# ------------------------------------------------------------------ drag
def test_magnon_drag_onsager_and_limits(em):
    el, mag, A, B, v, c = em
    T = 0.1
    ch = {"charge": c.stack(-1.0, None), "heat_e": c.stack(A.E, None), "heat_m": c.stack(None, B.E)}
    names, L = IS.coupled_response(c, T, 10.0, 5.0, ch)
    M = L.reshape(6, 6)
    assert np.abs(M - M.T).max() < 1e-12 * np.abs(M).max()                  # Onsager
    i, m = names.index("charge"), names.index("heat_m")
    assert L[i, 0, m, 0] != 0.0
    lo = IS.drag_leading_order(c, T, 10.0, 5.0, -np.ones_like(A.E), B.E)
    assert abs(L[i, 0, m, 0] / lo - 1) < 0.01                               # weak coupling J_sd = 0.05
    _, L0 = IS.coupled_response(c, T, 10.0, 0.0, ch)
    assert L0[i, 0, m, 0] == 0.0                                            # magnons kept in equilibrium
    _, Lu = IS.coupled_response(c, T, 10.0, 5.0, ch, use_coupling=False)
    assert Lu[i, 0, m, 0] == 0.0                                            # no coupling, no drag


def test_drag_scales_with_coupling_squared():
    el, mag = _electrons(), _magnet()
    A, B = IS.Bands(el, 16, shift=0.5, resolve=SZ), IS.Bands(mag, 16)
    out = []
    for J in (0.01, 0.02):
        c = IS.Interspecies(A, B, V.sd_exchange(el, mag, J, 1.0), sigma=0.08)
        ch = {"charge": c.stack(-1.0, None), "heat_m": c.stack(None, B.E)}
        _, L = IS.coupled_response(c, 0.15, 10.0, 5.0, ch)
        out.append(L[0, 0, 1, 0])
    assert abs(out[1] / out[0] / 4 - 1) < 2e-3


def test_phonon_drag_on_magnons_onsager():
    mag = _magnet()
    ph = _phonons(mag.lattice, kL=0.09, kT=0.04)
    A, B = IS.Bands(mag, 16, shift=0.5), IS.Bands(ph, 16)
    c = IS.Interspecies(A, B, V.exchange_striction(mag, ph, 0.5, 1.0, [(0, 0, 1, 0), (0, 0, 0, 1)]), sigma=0.05,
                        adaptive=0.5)
    Cop = c.operator(0.2).toarray()
    assert np.linalg.eigvalsh(Cop).min() > -1e-12 * np.abs(Cop).max()
    assert np.abs(Cop @ c.stack(1.0, None)).max() < 1e-13 * np.abs(Cop).max()      # magnon number conserved
    ch = {"spin_m": c.stack(1.0, None), "heat_m": c.stack(A.E, None), "heat_ph": c.stack(None, B.E)}
    names, L = IS.coupled_response(c, 0.2, 5.0, 2.0, ch)
    M = L.reshape(6, 6)
    assert np.abs(M - M.T).max() < 1e-12 * np.abs(M).max()
    assert abs(L[0, 0, 2, 0]) > 0


def test_unsupported_bases_raise():
    from qinetic.models.quadratic import build_quadratic as bq
    afm = bq(_lat(1), onsite=[(0, 1.0)], pairings=[(0, 0, 1, 0, 0.3)], statistics="bose")
    el = _electrons()
    with pytest.raises(NotImplementedError):
        V.sd_exchange(el, afm, 0.1, 1.0)
