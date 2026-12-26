"""Majorana nanowire (Lutchyn-Sau-Das Sarma / Oreg-Refael-von Oppen) and Josephson junctions
(geometries.josephson): topological transition, end modes, Andreev conductance, junction Hamiltonian, Andreev levels
and current against the short-junction closed forms, 4 pi periodic level of a topological junction."""
import warnings

import numpy as np
import pytest

from qinetic import analysis as AN
from qinetic.geometries import finite as FN, transport as TR, josephson as JJ
from qinetic.inputs import config as C

warnings.simplefilter("ignore")
SQ = {"a1": [1.0, 0.0], "a2": [0.0, 1.0]}


def wire(Vz=0.6, mu=0.3, D=0.2, t=1.0, alpha=0.4):
    """Rashba nanowire; mu measured from the k = 0 normal-state energy -2t."""
    return C.model_from_config({
        "model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": mu - 2 * t},
        "lattice": {**SQ, "sites": [[0, 0], [0, 0]]},
        "onsite": [{"site": 0, "eps": Vz}, {"site": 1, "eps": -Vz}],
        "hopping": [{"bonds": [[0, 0, 1, 0, -t], [1, 1, 1, 0, -t], [0, 1, 1, 0, alpha], [1, 0, 1, 0, -alpha]]}],
        "pairing": [{"bonds": [[0, 1, 0, 0, D]]}]})


def kitaev(mu, D, t=1.0):
    return C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": mu},
                                "lattice": {**SQ, "sites": [[0, 0]]}, "hopping": [{"bonds": [[0, 0, 1, 0, -t]]}],
                                "pairing": [{"bonds": [[0, 0, 1, 0, D]]}]})


# ------------------------------------------------------------------ nanowire
def test_nanowire_bands_and_transition():
    D, mu = 0.2, 0.3
    Vc = np.hypot(D, mu)
    lo, hi = 0.0, 1.0
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if AN.majorana_number(wire(Vz=mid))["M"] == -1 else (mid, hi)
    assert abs(0.5 * (lo + hi) - Vc) < 1e-7
    # k = 0: no spin-orbit field, E = +-V_z +- sqrt(mu^2 + Delta^2)
    E = np.sort(np.abs(np.linalg.eigvalsh(wire(Vz=0.6).H(np.zeros(2)))))
    assert np.allclose(E[::2], sorted([abs(0.6 - Vc), 0.6 + Vc]), atol=1e-12)
    # normal state h(k) = -2t cos k - mu0 - 2 alpha sin k sigma_y + V_z sigma_z
    m = wire(Vz=0.6, D=1e-30)
    k = 0.7
    e = np.linalg.eigvalsh(m.H(np.array([k, 0.0])))
    xi = -2 * np.cos(k) - (0.3 - 2)
    r = np.hypot(2 * 0.4 * np.sin(k), 0.6)
    assert np.allclose(np.sort(np.abs(e))[::2], np.sort(np.abs([xi + r, xi - r])), atol=1e-10)


def test_nanowire_majoranas_and_andreev():
    mj = FN.majorana_modes(wire(), 120)
    assert mj["E0"] < 1e-5 and sorted(np.round(mj["left"], 3)) == [0.0, 1.0]
    assert FN.majorana_modes(wire(Vz=0.2), 120)["E0"] > 0.1
    for U in (0.0, 2.0):
        assert abs(TR.andreev_conductance(wire(), 1, [1e-9], Nx=5, barrier=U, eta=1e-11)["G"][0] - 2) < 1e-5
    assert TR.andreev_conductance(wire(Vz=0.2), 1, [1e-9], Nx=60, barrier=3.0)["G"][0] < 0.05


# ------------------------------------------------------------------ junction Hamiltonian
def test_junction_hamiltonian_symmetries():
    J = JJ.junction(wire(), 6, 5, n_normal=2, barrier=0.7)
    n = J.d // 2
    tx = np.kron(np.eye(J.M // J.d), np.block([[np.zeros((n, n)), np.eye(n)], [np.eye(n), np.zeros((n, n))]]))
    for p in (0.0, 1.3, np.pi):
        H = J.H(p)
        assert np.allclose(H, H.conj().T)
        assert np.allclose(tx @ H.conj() @ tx, -H)                          # particle-hole
        assert np.allclose(J.dH(p), (J.H(p + 1e-6) - J.H(p - 1e-6)) / 2e-6, atol=1e-8)
    assert np.allclose(J.H(2 * np.pi), J.H(0.0))
    e, h = J.electron, ~J.electron
    N = J.region == 0
    assert np.all(J.H(0.4)[np.ix_(e & N, h)] == 0) and np.all(J.H(0.4)[np.ix_(h, e & N)] == 0)
    assert np.allclose(np.diag(J.H0)[N & e] - np.diag(J.H0)[(J.region == -1) & e][:N.sum() // 2], 0.7)
    with pytest.raises(ValueError, match="superconductor"):
        JJ.junction(C.model_from_config(C.load("tutorials/18_electrons_haldane/input.toml")), 3, 3)


def test_current_is_twice_dF_dphi():
    J = JJ.junction(wire(Vz=0.0, mu=1.5), 30, 30, barrier=1.0)
    for T in (0.0, 0.05):
        F = J.free_energy([0.9 - 1e-4, 0.9 + 1e-4], T)
        assert np.isclose(J.current([0.9], T)[0], 2 * (F[1] - F[0]) / 2e-4, rtol=1e-6)


def test_closed_forms():
    ph = np.linspace(0.1, 3.0, 7)
    assert np.allclose(JJ.beenakker_current(ph, 1.0, 1.0), np.sin(ph / 2))               # Kulik-Omelyanchuk
    tau = 1e-6
    Ic = JJ.beenakker_current(np.pi / 2, 1.0, tau, T=0.3)
    assert np.isclose(2 * Ic / tau, np.tanh(1 / 0.6), rtol=1e-5)                          # Ambegaokar-Baratoff


# ------------------------------------------------------------------ short junctions
def test_normal_transmission_delta_barrier():
    # Rashba is a gauge in 1D at B = 0: a chain with t' = sqrt(t^2 + alpha^2)
    J = JJ.junction(wire(Vz=0.0, mu=1.5), 4, 4, barrier=1.0)
    tp = np.hypot(1.0, 0.4)
    v = 2 * tp * np.sqrt(1 - ((1.5 - 2) / (2 * tp)) ** 2)
    assert np.isclose(J.normal_transmission(0.0)[0] / 2, v ** 2 / (v ** 2 + 1), rtol=1e-6)
    assert np.isclose(JJ.junction(wire(Vz=0.0, mu=1.5), 4, 4).normal_transmission(0.0)[0], 2.0, rtol=1e-6)


def test_swave_andreev_levels_and_current():
    D = 0.2
    J = JJ.junction(wire(Vz=0.0, mu=1.5, D=D), 60, 60, barrier=1.0)
    tau = J.normal_transmission(0.0)[0] / 2
    ph = np.array([np.pi / 2, np.pi])
    lv = J.andreev_levels(ph, 2)
    assert np.allclose(lv[:, 0], lv[:, 1], atol=1e-10)                                   # Kramers pair
    # Delta / E_F = 0.13: Beenakker's levels within O(Delta / E_F)
    assert np.allclose(lv[:, 0], JJ.beenakker_levels(ph, D, tau), rtol=0.05)
    assert np.isclose(J.current([np.pi / 2], 0.5 * D)[0], JJ.beenakker_current(np.pi / 2, D, tau, 0.5 * D),
                      rtol=0.2)


def test_topological_junction_is_4pi_periodic():
    J = JJ.junction(kitaev(0.5, 0.2), 60, 60, barrier=1.0)
    phis = np.unique(np.r_[0.0, (np.arange(40) + 0.5) * np.pi / 10, 2 * np.pi, 4 * np.pi])
    br = J.follow(phis)
    i2 = int(np.argmin(np.abs(phis - 2 * np.pi)))
    assert np.isclose(br["E"][i2], -br["E"][0], atol=1e-10) and np.isclose(br["E"][-1], br["E"][0], atol=1e-10)
    assert br["junction"].min() > 0.3
    # Kwon-Sengupta-Yakovenko: E(0) = Delta_0 sqrt(tau), Delta_0 = 2 Delta sin k_F, within O(Delta/E_F)
    tau = J.normal_transmission(0.0)[0]
    assert np.isclose(br["E"][0], 2 * 0.2 * np.sin(np.arccos(-0.25)) * np.sqrt(tau), rtol=0.15)
    # s-wave with a barrier: gapped, 2 pi periodic
    Js = JJ.junction(wire(Vz=0.0, mu=1.5), 50, 50, barrier=1.0)
    bs = Js.follow(np.linspace(np.pi, 3 * np.pi, 21))
    assert bs["E"].min() > 0 and abs(bs["E"][-1] - bs["E"][0]) < 1e-12
