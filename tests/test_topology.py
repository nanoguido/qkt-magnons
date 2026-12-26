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


def _rice_mele_cycle(sense=1, M=32, d=0.5, v0=1.0, w0=1.0):
    phis = 2 * np.pi * np.arange(M) / M
    return [QKTGrid(chain(d * np.sin(sense * p), v0 + 0.5 * np.cos(p), w0 - 0.5 * np.cos(p), xB=0.5), N=(40, 1))
            for p in phis]


def test_thouless_pump_is_quantized_and_follows_the_loop():
    assert abs(AN.thouless_pump(_rice_mele_cycle(+1))["Q"] - 1) < 1e-9
    assert abs(AN.thouless_pump(_rice_mele_cycle(-1))["Q"] + 1) < 1e-9
    # a loop that does not encircle the gapless point v = w, Delta = 0 pumps nothing
    assert abs(AN.thouless_pump(_rice_mele_cycle(+1, v0=1.6, w0=0.4))["Q"]) < 1e-9


def test_pump_table(tmp_path):
    from qinetic.cli.main import main
    import json
    inp = os.path.join(HERE, "..", "tutorials", "22_thouless_pump", "input.toml")
    assert main(["run", inp, "-o", str(tmp_path)]) == 0
    assert abs(json.load(open(tmp_path / "pump.json"))["Q"] - 1) < 1e-9


def test_pump_rejects_unknown_paths():
    from qinetic.cli.runners import _set_path
    with pytest.raises(C.ConfigError, match="does not exist"):
        _set_path({"onsite": [{"eps": 0.0}]}, "onsite.0.epsilon", 1.0)


def _afm_rice_mele(D, V, v=1.3, w=0.7, mu=0.0):
    """Saez et al., PRL 131, 226801 (2023), Eq. (4): orbitals A up, A down, B up, B down."""
    return C.model_from_config({
        "model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": mu},
        "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[-0.2, 0.0]] * 2 + [[0.2, 0.0]] * 2},
        "onsite": [{"site": i, "eps": e} for i, e in enumerate((D + V, -D + V, -D - V, D - V))],
        "hopping": [{"bonds": [[0, 2, 0, 0, -v], [1, 3, 0, 0, -v], [2, 0, 1, 0, -w], [3, 1, 1, 0, -w]]}],
        "charges": {"sz": [0.5, -0.5, 0.5, -0.5]}})


def test_spin_resolved_polarization_of_the_afm_rice_mele_chain():
    def P(D, V):
        r = AN.polarization_by_charge(QKTGrid(_afm_rice_mele(D, V), N=(60, 1)), "sz")
        return r["sectors"][0.5], r["sectors"][-0.5]
    u0, d0 = P(0.5, 0.0)
    assert abs(u0 + d0) < 1e-10 and abs(u0 - d0) > 0.05            # V = 0: spin dipole, no charge dipole
    u1, d1 = P(0.5, 0.2)
    u2, d2 = P(0.5, -0.2)
    assert abs(u1 + d1) > 0.01 and abs((u1 + d1) + (u2 + d2)) < 1e-8   # charge dipole odd in V
    # per-sector selection agrees with the filled bands when each spin fills its lower band
    r = AN.polarization_by_charge(QKTGrid(_afm_rice_mele(0.5, 0.2), N=(60, 1)), "sz", per_sector=1)
    assert abs(r["sectors"][0.5] - u1) < 1e-10 and abs(r["sectors"][-0.5] - d1) < 1e-10


def test_polarization_by_charge_refuses_a_mixing_charge():
    m = _afm_rice_mele(0.5, 0.2)
    m.species.charges["sx"] = np.kron(np.eye(2), np.array([[0.0, 0.5], [0.5, 0.0]]))
    with pytest.raises(ValueError, match="diagonal"):
        AN.polarization_by_charge(QKTGrid(m, N=(40, 1)), "sx", per_sector=1)
    # a diagonal charge that H does not conserve: staggered "spin" that mixes with a spin-flip hopping
    m = _afm_rice_mele(0.5, 0.2)
    m.hoppings[(0, 0)] = m.hoppings[(0, 0)] + 0.1 * np.kron(np.eye(2), np.array([[0, 1], [1, 0]]))
    m._refresh()
    with pytest.raises(ValueError, match="not conserved"):
        AN.polarization_by_charge(QKTGrid(m, N=(40, 1)), "sz", per_sector=1)


def test_valley_and_orbital_hall_under_sublattice_swap():
    """Honeycomb ferromagnet with sublattice-dependent second neighbours (Du et al., APL 128, 152901 (2026)):
    kappa_xy = 0 (time reversal); swapping J21 <-> J22 reverses the valley Hall and keeps the orbital Hall."""
    def g(j21, j22):
        m = C.model_from_config({
            "model": {"S": 1.0}, "lattice": {"type": "honeycomb", "spins": [1, 1]},
            "interaction": [{"type": "heisenberg", "J": -3.0, "shell": 1},
                            {"type": "heisenberg", "J": j21, "shell": 2, "sites": [0]},
                            {"type": "heisenberg", "J": j22, "shell": 2, "sites": [1]}]})
        return QKTGrid(m, N=48, shift=0.37), (2 * m.lattice.b1 + m.lattice.b2) / 3
    (a, K), (b, _) = g(-1.0, -0.5), g(-0.5, -1.0)
    va, vb = AN.valley_hall(a, 2.0, K), AN.valley_hall(b, 2.0, K)
    assert abs(va["total"]) < 1e-12 and abs(va["valley"]) > 1e-3 and abs(va["valley"] + vb["valley"]) < 1e-12
    oa, ob = AN.valley_hall(a, 2.0, K, orbital=True), AN.valley_hall(b, 2.0, K, orbital=True)
    assert abs(oa["total"]) > 1e-3 and abs(oa["total"] - ob["total"]) < 1e-10


def test_fhs_chern_numbers_of_the_hofstadter_bands():
    """Square lattice, flux 1/5 per plaquette (Landau gauge, 5-site magnetic cell): TKNN Chern numbers
    (1, 1, -4, 1, 1).  Regression: the lattice method must not add intracell-position phases at the zone boundary."""
    q = 5
    bonds = [[x, x + 1, 0, 0, -1.0] for x in range(q - 1)] + [[q - 1, 0, 1, 0, -1.0]]
    bonds += [[x, x, 0, 1, -np.cos(2 * np.pi * x / q), -np.sin(2 * np.pi * x / q)] for x in range(q)]
    m = C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi"},
                             "lattice": {"a1": [float(q), 0.0], "a2": [0.0, 1.0],
                                         "sites": [[float(x), 0.0] for x in range(q)]},
                             "hopping": [{"bonds": bonds}]})
    assert np.allclose(AN.chern_numbers_fhs(QKTGrid(m, N=24, shift=0.37)), [1, 1, -4, 1, 1], atol=1e-8)
