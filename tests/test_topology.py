"""Berry phases of band groups: Wilson loops, Zak phase, polarization (hybrid Wannier centres), checked against
exact positions (atomic limit, SSH bonds) and Chern numbers."""
import os

import numpy as np
import pytest

from qinetic import QKTGrid, analysis as AN
from qinetic.inputs import config as C

HERE = os.path.dirname(os.path.abspath(__file__))


def chain(eA, v, w, xB=0.3):
    """Rice-Mele chain: sites A (0) and B (xB), onsite +-eA, hoppings v (intracell) and w (A of the next cell)."""
    return C.model_from_config({
        "model": {"hamiltonian": "quadratic", "statistics": "fermi"},
        "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0.0, 0.0], [xB, 0.0]]},
        "onsite": [{"site": 0, "eps": eA}, {"site": 1, "eps": -eA}],
        "hopping": [{"bonds": [[0, 1, 0, 0, -v], [1, 0, 1, 0, -w]]}]})


@pytest.mark.parametrize("eA, v, w, centre", [(-1.0, 1e-3, 1e-3, 0.0),     # atomic limit: on the occupied site
                                              (1.0, 1e-3, 1e-3, 0.3),
                                              (0.0, 1.0, 0.2, 0.15),       # SSH: middle of the strong bond
                                              (0.0, 0.2, 1.0, 0.65)])
def test_wannier_centre_of_a_chain(eA, v, w, centre):
    g = QKTGrid(chain(eA, v, w), N=(60, 1))
    occ = AN.occupied_bands(g)
    x = AN.wilson_loop(g, occ)["centres"][0, 0]
    assert min(abs(x - centre), 1 - abs(x - centre)) < 1e-6


def test_zak_phase_of_ssh_is_quantized_with_symmetric_sites():
    """Inversion-symmetric SSH (sites at -1/4, +1/4): Zak phase 0 (trivial) or pi (topological)."""
    for v, w, zak in ((1.0, 0.4, 0.0), (0.4, 1.0, np.pi)):
        m = C.model_from_config({
            "model": {"hamiltonian": "quadratic", "statistics": "fermi"},
            "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[-0.25, 0.0], [0.25, 0.0]]},
            "hopping": [{"bonds": [[0, 1, 0, 0, -v], [1, 0, 1, 0, -w]]}]})
        g = QKTGrid(m, N=(80, 1), shift=0.37)
        assert abs(abs(AN.zak_phase(g, [0])[0]) - zak) < 1e-8


def test_two_dimensional_ssh_polarization():
    """Liu and Wakabayashi, PRL 118, 076803 (2017): the lowest band has zero Chern number and its polarization jumps by
    (1/2, 1/2) between the trivial (v > w) and topological (v < w) phases."""
    def model(v, w):
        return C.model_from_config({
            "model": {"hamiltonian": "quadratic", "statistics": "fermi"},
            "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0],
                        "sites": [[-0.25, -0.25], [0.25, -0.25], [-0.25, 0.25], [0.25, 0.25]]},
            "hopping": [{"bonds": [[0, 1, 0, 0, -v], [0, 2, 0, 0, -v], [1, 3, 0, 0, -v], [2, 3, 0, 0, -v]]},
                        {"bonds": [[1, 0, 1, 0, -w], [3, 2, 1, 0, -w], [2, 0, 0, 1, -w], [3, 1, 0, 1, -w]]}]})
    for (v, w), P in (((1.0, 0.3), 0.0), ((0.3, 1.0), 0.5)):
        g = QKTGrid(model(v, w), N=40, shift=0.37)
        assert abs(AN.chern_numbers_fhs(g)[0]) < 1e-9
        for d in (0, 1):
            p = AN.polarization(g, [0], d)
            assert p["winding"] == 0 and abs(abs(p["P"]) - P) < 1e-8


def test_zak_winding_equals_the_chern_number():
    """Haldane model (fermions) and the kagome ferromagnet (magnons, para-unitary eigenvectors)."""
    g = QKTGrid(C.model_from_config(C.load(os.path.join(HERE, "..", "tutorials", "18_electrons_haldane",
                                                        "input.toml"))), N=48)
    assert abs(AN.polarization(g, [0], 0)["winding"]) == 1
    m = C.model_from_config(C.load(os.path.join(HERE, "..", "examples", "kagome_fm.toml")))
    g = QKTGrid(m, N=48, shift=C.grid_shift(m) or 0.37)
    ch = np.round(AN.chern_numbers_fhs(g)).astype(int)
    assert [abs(AN.polarization(g, [n], 0)["winding"]) for n in range(3)] == [abs(c) for c in ch]


def test_metal_has_no_occupied_group():
    g = QKTGrid(chain(0.0, 1.0, 1.0), N=(40, 1))
    m = chain(0.0, 1.0, 1.0); m.hoppings[(0, 0)] = m.hoppings[(0, 0)] + 0.5 * np.eye(2); m._refresh()
    with pytest.raises(ValueError, match="metal"):
        AN.occupied_bands(QKTGrid(m, N=(40, 1)))
    assert AN.occupied_bands(g) == [0]
