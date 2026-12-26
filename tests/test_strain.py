"""Uniform strain: deformed lattice, couplings rescaled with the bond lengths, symmetry lowered accordingly."""
import copy
import numpy as np
import pytest

from qinetic import config, symmetry as S, QKTGrid, responses as R, analysis as AN
from qinetic.models.strain import strain_tensor, deform


def _afm(eps=None):
    c = config.load("examples/afm_honeycomb.toml"); c["model"]["bdg"] = True
    for it in c["interaction"]:
        it["strain_exponent"] = 3.0 if it["type"] == "heisenberg" else 4.0
    if eps is not None:
        c["strain"] = {"uniaxial": eps, "angle": 90, "poisson": 0.16}
    return c


def test_strain_tensor_forms():
    assert np.allclose(strain_tensor({"uniaxial": 0.01, "angle": 90, "poisson": 0.2}), [[-0.002, 0], [0, 0.01]])
    assert np.allclose(strain_tensor({"biaxial": 0.01, "shear": 0.003}), [[0.01, 0.003], [0.003, 0.01]])
    with pytest.raises(ValueError):
        strain_tensor({"tensor": [[0, 1], [0, 0]]})


def test_zero_strain_changes_nothing():
    a = config.model_from_config(_afm()); b = config.model_from_config(_afm(0.0))
    k = np.array([[0.3, 0.2], [1.1, -0.7]])
    assert np.allclose(a.H(k), b.H(k), atol=1e-12)


def test_bond_lengths_and_couplings():
    lat0 = config.lattice_from_config({"type": "honeycomb"})
    lat = deform(lat0, strain_tensor({"uniaxial": 0.02, "angle": 90}))
    assert np.isclose(np.linalg.norm(lat.bond_vector(0, 1, 0, 0)), 1.02)          # the vertical bond
    m0 = config.model_from_config(_afm(0.0)); m = config.model_from_config(_afm(0.02))
    J = lambda mod: [b.Jt[0, 0] for b in mod["classical"]["bonds"] if (b.i, b.j, b.R) == (0, 1, (0, 0))][0]
    assert np.isclose(J(m) / J(m0), 1.02 ** -3)


def test_uniaxial_strain_lowers_symmetry_and_opens_the_dipole():
    names = lambda c: {o.name for o in S.magnetic_point_group(config.model_from_config(c))}
    assert "C3z" in names(_afm(0.0))
    n = names(_afm(0.01))
    assert "C3z" not in n and {"My", "P'"} <= n
    h = {e: AN.heat_harmonics(R.second_order(QKTGrid(config.model_from_config(_afm(e)), N=48), 1.0, "heat",
                                             "gradient")[2]) for e in (0.01, -0.01)}
    assert h[0.01]["c1"] * h[-0.01]["c1"] < 0 and abs(h[0.01]["c1"]) > 1e-3          # dipole odd in the strain
    assert max(abs(h[e]["s3"]) + abs(h[e]["s1"]) for e in h) < 1e-10                   # M_y kept


def test_phonon_frequencies_follow_gruneisen():
    """Biaxial strain on a square lattice: w'(k / (1 + e)) = (1 + e)^(-g) w(k) for every branch."""
    def model(e):
        c = {"model": {"hamiltonian": "phonons"}, "lattice": {"a1": [1, 0], "a2": [0, 1], "sites": [[0, 0]]},
             "phonons": {"masses": [1.0]},
             "force": [{"shell": 1, "longitudinal": 1.0, "transverse": 0.3, "out_of_plane": 0.2, "gruneisen": 1.5}]}
        if e:
            c["strain"] = {"biaxial": e}
        return config.model_from_config(c)
    e = 0.02; k = np.array([0.7, 1.3])
    w = lambda m, q: np.sort(np.linalg.eigvals(m.species.metric @ m.H(q)).real)[3:]
    assert np.allclose(w(model(e), k / (1 + e)), (1 + e) ** -1.5 * w(model(0), k), atol=1e-12)


def test_quadratic_hopping_decay():
    def model(e):
        c = {"model": {"hamiltonian": "quadratic"}, "lattice": {"type": "honeycomb"},
             "onsite": [{"site": 0, "eps": 4.0}, {"site": 1, "eps": 4.0}],
             "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]],
                          "strain_decay": 3.37}]}
        if e:
            c["strain"] = {"biaxial": e}
        return config.model_from_config(c)
    e = 0.01
    t = lambda m: m.hoppings[(0, 0)][0, 1].real
    assert np.isclose(t(model(e)), -np.exp(-3.37 * e))
