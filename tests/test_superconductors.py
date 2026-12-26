"""Fermionic Bogoliubov-de Gennes models: particle-hole symmetry, Kitaev chain (Majorana number, end modes, Andreev
conductance), s-wave charges, chiral p-wave thermal Hall."""
import warnings

import numpy as np
import pytest

from qinetic import QKTGrid, analysis as AN
from qinetic.engines import responses as R
from qinetic.geometries import finite as FN, transport as TR
from qinetic.inputs import config as C

warnings.simplefilter("ignore")
SQ = {"a1": [1.0, 0.0], "a2": [0.0, 1.0]}


def kitaev(mu, D=0.6, t=1.0):
    return C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": mu},
                                "lattice": {**SQ, "sites": [[0, 0]]}, "hopping": [{"bonds": [[0, 0, 1, 0, -t]]}],
                                "pairing": [{"bonds": [[0, 0, 1, 0, D]]}]})


def swave(mu=0.5, D=0.1):
    return C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": mu},
                                "lattice": {**SQ, "sites": [[0, 0], [0, 0]]},
                                "hopping": [{"bonds": [[0, 0, 1, 0, -1.0], [1, 1, 1, 0, -1.0]]}],
                                "pairing": [{"bonds": [[0, 1, 0, 0, D]]}], "charges": {"sz": [0.5, -0.5]}})


def test_particle_hole_symmetry_and_spectrum():
    m = kitaev(0.7)
    n = m.dim // 2
    tx = np.block([[np.zeros((n, n)), np.eye(n)], [np.eye(n), np.zeros((n, n))]])
    for k in ([0.3, 0.0], [1.7, 0.0]):
        k = np.array(k)
        assert np.allclose(tx @ m.H(k).conj() @ tx, -m.H(-k))
        E = np.linalg.eigvalsh(m.H(k))
        assert np.isclose(E[1], np.sqrt((2 * np.cos(k[0]) + 0.7) ** 2 + 4 * 0.36 * np.sin(k[0]) ** 2))


def test_swave_gap_and_conserved_spin():
    m = swave()
    k = np.array([0.7, 0.0])
    E = np.linalg.eigvalsh(m.H(k))
    assert np.allclose(np.abs(E), np.sqrt((2 * np.cos(0.7) + 0.5) ** 2 + 0.01))
    Q = m.species.charges["sz"]
    assert np.allclose(np.diag(Q), [0.5, -0.5, -0.5, 0.5]) and np.abs(m.H(k) @ Q - Q @ m.H(k)).max() < 1e-12


def test_pfaffian_and_majorana_number():
    A = np.random.default_rng(3).normal(size=(8, 8)); A = A - A.T
    assert np.isclose(AN.pfaffian(A) ** 2, np.linalg.det(A))
    assert [AN.majorana_number(kitaev(mu))["M"] for mu in (-3, -1, 0.5, 1.9, 2.2)] == [1, -1, -1, -1, 1]
    with pytest.raises(ValueError, match="superconductor"):
        AN.majorana_number(C.model_from_config(C.load("tutorials/18_electrons_haldane/input.toml")))


def test_majorana_end_modes_and_splitting():
    mj = FN.majorana_modes(kitaev(1.0), 30)
    assert mj["E0"] < 1e-8 and sorted(np.round(mj["left"], 3)) == [0.0, 1.0]
    r = FN.majorana_modes(kitaev(0.0), 20)["E0"] / FN.majorana_modes(kitaev(0.0), 10)["E0"]
    assert abs(r / 0.25 ** 5 - 1) < 1e-3
    assert FN.majorana_modes(kitaev(2.5), 30)["E0"] > 0.3            # trivial: no zero mode


def test_andreev_majorana_and_btk():
    for U in (0.0, 2.0):
        assert abs(TR.andreev_conductance(kitaev(1.0), 1, [1e-6], Nx=4, barrier=U)["G"][0] - 2) < 1e-6
    assert TR.andreev_conductance(kitaev(2.5), 1, [1e-6], Nx=4, barrier=1.0, lead_mu=1.0)["G"][0] < 1e-6
    g = TR.andreev_conductance(swave(), 1, [1e-4, 0.6], Nx=40)["G"]
    assert abs(g[0] - 4) < 0.02 and abs(g[1] - 2) < 0.02


def test_chiral_p_wave_half_quantized_thermal_hall():
    m = C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": -1.0},
                             "lattice": {**SQ, "sites": [[0, 0]]},
                             "hopping": [{"bonds": [[0, 0, 1, 0, -1.0], [0, 0, 0, 1, -1.0]]}],
                             "pairing": [{"bonds": [[0, 0, 1, 0, 0.5], [0, 0, 0, 1, 0.0, 0.5]]}]})
    T = 0.02
    k = R.linear(QKTGrid(m, N=96, shift=0.37), T, "heat", "gradient")["hall"]
    assert abs(abs(k / (np.pi * T / 6)) - 0.5) < 1e-3
