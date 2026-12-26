"""Landauer-Buttiker transport (geometries/transport.py): channel counting, chiral edge channels of fermions and
magnons, the bosonic thermal conductance quantum, Wiedemann-Franz."""
import warnings

import numpy as np
import pytest

from qinetic.geometries import transport as TR
from qinetic.inputs import config as C

warnings.simplefilter("ignore")


def _chain(statistics="fermi", eps=0.0):
    return C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": statistics},
                                "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]]},
                                "onsite": [{"site": 0, "eps": eps}], "hopping": [{"bonds": [[0, 0, 1, 0, -1.0]]}]})


def test_chain_one_channel_in_band():
    r = TR.transmission(_chain(), 1, [-2.5, -1.0, 0.3, 1.9, 2.5])
    assert np.allclose(r["T"], [0, 1, 1, 1, 0], atol=1e-6)


def test_square_ribbon_counts_transverse_modes():
    m = C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi"},
                             "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]]},
                             "hopping": [{"bonds": [[0, 0, 1, 0, -1.0], [0, 0, 0, 1, -1.0]]}]})
    Ny, E = 6, 0.37
    ey = -2 * np.cos(np.pi * np.arange(1, Ny + 1) / (Ny + 1))            # transverse modes of an open chain
    assert abs(TR.transmission(m, Ny, [E])["T"][0] - np.sum(np.abs(E - ey) < 2)) < 1e-6


def test_disorder_reduces_transmission_and_wiedemann_franz():
    m = _chain()
    clean = TR.transmission(m, 1, [0.5])["T"][0]
    dirty = np.mean([TR.transmission(m, 1, [0.5], Nx=40, disorder=2.0, seed=s)["T"][0] for s in range(4)])
    assert clean > 0.999 and dirty < 0.5                                  # 1D: Anderson localization
    E = np.linspace(-0.3, 0.3, 601)
    lr = TR.landauer(E, TR.transmission(m, 1, E)["T"], 0.01)
    assert abs(lr["G"] - 1) < 1e-6 and abs(lr["lorenz"] - np.pi ** 2 / 3) < 1e-3


def test_bosonic_thermal_conductance_quantum():
    """Gapless 1D boson band: kappa -> pi^2 k_B^2 T / (3h) at low T (Rego and Kirczenow, PRL 81, 232 (1998))."""
    E = np.linspace(0, 0.5, 5001)[1:]
    T = TR.transmission(_chain("bose", eps=2.0), 1, E)["T"]
    assert abs(TR.landauer(E, T, 0.01, statistics="bose")["kappa_over_kappa0"] - 1) < 3e-3


def test_chiral_edge_magnons_survive_disorder():
    m = C.model_from_config(C.load("tutorials/02_thermal_hall/input.toml"))    # magnon Chern insulator (DMI)
    assert abs(TR.transmission(m, 16, [2.1])["T"][0] - 1) < 1e-6
    Td = np.mean([TR.transmission(m, 16, [2.1], Nx=20, disorder=0.3, seed=s)["T"][0] for s in range(3)])
    assert abs(Td - 1) < 1e-3


def test_spin_resolved_transmission_and_errors():
    m = C.model_from_config(C.load("tutorials/26_corner_states/input.toml"))
    r = TR.transmission(m, 4, [-3.0, 0.7], charge="sz")
    assert np.allclose(sum(r["T_by_charge"].values()), r["T"], atol=1e-8)
    with pytest.raises(ValueError, match="no hopping"):
        TR.principal_layer([np.zeros((2, 2))])
