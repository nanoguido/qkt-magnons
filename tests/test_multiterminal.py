"""Multi-terminal Landauer-Buttiker transport (geometries/multiterminal.py): sum rules, the quantized Hall bar of a
Chern insulator (Buttiker, PRB 38, 9375 (1988)), Onsager-Buttiker reciprocity, consistency with the two-terminal
code, the Buttiker solver against ideal chiral edges, and the geometry errors."""
import warnings

import numpy as np
import pytest

from qinetic.geometries import multiterminal as MT
from qinetic.geometries import transport as TR
from qinetic.inputs import config as C

warnings.simplefilter("ignore")
ETA = 1e-10


def _qwz(m=-1.0):
    """Qi-Wu-Zhang: H(k) = sin kx s_x + sin ky s_y + (m + cos kx + cos ky) s_z; filled band C = +1 at m = -1."""
    return C.model_from_config({
        "model": {"hamiltonian": "quadratic", "statistics": "fermi"},
        "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0], [0, 0]]},
        "onsite": [{"site": 0, "eps": m}, {"site": 1, "eps": -m}],
        "hopping": [{"bonds": [[0, 0, 1, 0, 0.5], [1, 1, 1, 0, -0.5], [0, 1, 1, 0, 0, -0.5], [1, 0, 1, 0, 0, -0.5],
                               [0, 0, 0, 1, 0.5], [1, 1, 0, 1, -0.5], [0, 1, 0, 1, -0.5], [1, 0, 0, 1, 0.5]]}]})


def _square(statistics="fermi", eps=0.0):
    return C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": statistics},
                                "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]]},
                                "onsite": [{"site": 0, "eps": eps}],
                                "hopping": [{"bonds": [[0, 0, 1, 0, -1.0], [0, 0, 0, 1, -1.0]]}]})


@pytest.fixture(scope="module")
def qwz_bar():
    Nx, Ny = 24, 10
    return MT.MultiTerminal(_qwz(), Nx, Ny, MT.hall_bar_leads(Nx, Ny, width=6))


def test_quantized_hall_bar_chern_insulator(qwz_bar):
    r = qwz_bar.transmission([0.1, -0.4], eta=ETA)
    assert np.max(r["sum_rule"]) < 1e-8
    assert np.allclose(r["N"], 1, atol=1e-8)                    # one edge channel per lead, N = |C|
    P = np.roll(np.eye(6), 1, axis=1)                          # T_{p, p+1} = 1 (C = +1: lead p+1 feeds lead p)
    assert np.max(np.abs(r["T"] - P)) < 1e-3                    # narrow side leads: e^{-w/xi} leakage
    for T in r["T"]:
        hb = MT.hall_bar_resistances(T)
        assert abs(hb["Rxx"]) < 1e-6 and abs(hb["Rxy"] + 1) < 1e-6 and abs(hb["R2t"] - 1) < 1e-6


def test_disorder_keeps_quantization_and_time_reversal_flips_hall(qwz_bar):
    m = _qwz()
    leads = MT.hall_bar_leads(24, 10, width=6)
    T = MT.MultiTerminal(m, 24, 10, leads, disorder=2.0, seed=4).transmission([0.1], eta=ETA)["T"][0]
    hb = MT.hall_bar_resistances(T)
    assert abs(hb["Rxx"]) < 1e-6 and abs(hb["Rxy"] + 1) < 1e-6
    Tr = MT.MultiTerminal(m, 24, 10, leads, conjugate=True).transmission([0.1], eta=ETA)["T"][0]
    assert abs(MT.hall_bar_resistances(Tr)["Rxy"] - 1) < 1e-6


def test_onsager_buttiker_reciprocity():
    """T_pq(H) = T_qp(H^*) with the same (real) disorder, in a metal (Buttiker, PRL 57, 1761 (1986))."""
    m = _qwz()
    leads = MT.hall_bar_leads(18, 8, width=4)
    a = MT.MultiTerminal(m, 18, 8, leads, disorder=2.0, seed=1).transmission([1.6], eta=ETA)["T"][0]
    b = MT.MultiTerminal(m, 18, 8, leads, disorder=2.0, seed=1, conjugate=True).transmission([1.6], eta=ETA)["T"][0]
    assert np.max(np.abs(a - b.T)) < 1e-8
    s = MT.MultiTerminal(_square(), 18, 8, leads, disorder=2.0, seed=2).transmission([-0.7], eta=ETA)
    assert np.max(np.abs(s["T"][0] - s["T"][0].T)) < 1e-8 and s["sum_rule"][0] < 1e-6
    clean = MT.MultiTerminal(_square(), 18, 8, leads).transmission([-0.7], eta=ETA)["T"][0]
    assert abs(MT.hall_bar_resistances(clean)["Rxy"]) < 1e-8      # mirror symmetric bar, no field


def test_two_leads_reproduce_the_two_terminal_code():
    """Left and right leads only: T_RL equals the recursive-Green-function result of transport.py."""
    m = _qwz(-1.0)
    E = [-1.7, 0.3, 2.2]
    two = MT.MultiTerminal(m, 7, 6, [dict(edge="left"), dict(edge="right")]).transmission(E, eta=ETA)
    ref = TR.transmission(m, 6, E, Nx=7, eta=ETA)["T"]
    assert np.allclose(two["T"][:, 1, 0], ref, atol=1e-7) and np.allclose(two["T"][:, 0, 1], ref, atol=1e-7)


def test_buttiker_solver_on_ideal_chiral_edges():
    """Ideal chiral 6-terminal bar, nu channels, lead p feeding p+1: R_xx = 0, R_xy = 1/nu; a floating probe takes
    the potential of the lead upstream (Buttiker 1988)."""
    nu = 2
    T = np.zeros((6, 6))
    for p in range(6):
        T[(p + 1) % 6, p] = nu                                  # T_{p+1, p} = nu: from p into p+1
    G = MT.conductance_matrix(T)
    assert np.allclose(G.sum(0), 0) and np.allclose(G.sum(1), 0)
    hb = MT.hall_bar_resistances(T)
    assert abs(hb["Rxx"]) < 1e-12 and abs(abs(hb["Rxy"]) - 1 / nu) < 1e-12 and abs(hb["R2t"] - 1 / nu) < 1e-12
    V = MT.voltages(G, [1, 0, 0, -1, 0, 0], ground=3)
    assert np.allclose(V, [1 / nu, 1 / nu, 1 / nu, 0, 0, 0])      # L feeds B1, B2 feeds R (drain)
    R = MT.resistances(G)
    assert np.allclose(R[0, 3, 1, 2], 0) and np.allclose(R[0, 3, 2, 4], 1 / nu)
    assert np.allclose(R[1, 2, 4, 5], 0) and np.allclose(R[1, 2, 1, 0], 1 / nu)     # nonlocal: B1 -> B2


def test_thermal_matrices_match_two_terminal_landauer():
    """Bosons (gapless square-lattice band, eps = 4) and fermions: K of a two-lead device equals the two-terminal
    kappa of transport.landauer (same T(E))."""
    mb = _square("bose", eps=4.0)
    E = np.linspace(0, 0.6, 601)[1:]
    dev = MT.MultiTerminal(mb, 4, 3, [dict(edge="left"), dict(edge="right")])
    Tm = dev.transmission(E, eta=ETA)["T"]
    K = MT.thermal_matrices(E, Tm, 0.02, statistics="bose")["K"]
    ref = TR.landauer(E, Tm[:, 1, 0], 0.02, statistics="bose")["kappa"]
    assert abs(K[0, 0] - ref) < 1e-10 * max(1, ref) and abs(K[0, 1] + ref) < 1e-10 * max(1, ref)
    mf = _square()
    E = np.linspace(-0.5, 0.5, 201) - 1.3
    Tm = MT.MultiTerminal(mf, 4, 3, [dict(edge="left"), dict(edge="right")]).transmission(E, eta=ETA)["T"]
    th = MT.thermal_matrices(E, Tm, 0.02, mu=-1.3)
    lr = TR.landauer(E, Tm[:, 1, 0], 0.02, mu=-1.3)
    assert abs(th["L0"][0, 0] - lr["G"]) < 1e-10 and abs(th["K"][0, 0] - lr["kappa"]) < 1e-8


def test_geometry_errors():
    m = _qwz()
    with pytest.raises(ValueError, match="corners"):
        MT.MultiTerminal(m, 10, 6, [dict(edge="left"), dict(edge="top", start=0, width=3)])
    with pytest.raises(ValueError, match="touch"):
        MT.MultiTerminal(m, 12, 6, [dict(edge="top", start=1, width=4), dict(edge="top", start=5, width=3)])
    chain = C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi"},
                                 "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]]},
                                 "hopping": [{"bonds": [[0, 0, 1, 0, -1.0]]}]})
    with pytest.raises(ValueError, match="no hopping along a2"):
        MT.MultiTerminal(chain, 8, 1, [dict(edge="left"), dict(edge="bottom", start=2, width=2)])
    with pytest.raises(ValueError, match="too short"):
        MT.hall_bar_leads(6, 4, width=3)
