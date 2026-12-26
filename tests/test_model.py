"""The QuadraticModel contract: builders return it, the engines read it, earlier dict-style access still works."""
import numpy as np

from qinetic import config, QuadraticModel, Species, QKTGrid, responses


AFM = {"model": {"S": 1.0}, "lattice": {"type": "honeycomb", "spins": [1, -1]},
       "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": 0.3, "shell": 2}],
       "anisotropy": {"K": -0.1}}


def test_builders_return_quadratic_models():
    m = config.model_from_config(AFM)
    mb = config.model_from_config({**AFM, "model": {"S": 1.0, "bdg": True}})
    for x, nambu, bdg in ((m, 1.0, False), (mb, 0.5, True)):
        assert isinstance(x, QuadraticModel) and isinstance(x.species, Species)
        assert x.species.statistics == "bose" and x.species.nambu == nambu and x.bdg == bdg
        assert "spin" in x.species.charges


def test_dict_style_access_matches_attributes():
    m = config.model_from_config(AFM)
    assert m["metric"] is m.species.metric and m["Sz"] is m.species.charges["spin"]
    assert m["nambu"] == 1.0 and m["stat"] == "bose" and m.get("bdg", True) is False
    assert "classical" not in m and m.get("light") is None
    k = np.array([[0.3, 0.1], [1.0, -0.4]])
    H0 = m.H(k)
    assert np.allclose(m["H"](k), H0)
    m["H"] = lambda q: 2 * H0[:len(q)]                 # override, as research scripts do
    assert np.allclose(m.H(k), 2 * H0)


def test_summary_and_engine_unchanged():
    m = config.model_from_config(AFM)
    s = m.summary()
    assert "bose" in s and "bands" in s
    k = responses.second_order(QKTGrid(m, N=48), 1.0, "heat", "gradient")
    assert abs(k[2][0, 1, 1] - 0.2026) < 5e-3


def test_H_override_drives_the_velocities():
    """model["H"] = f: energies and velocities both come from f (no stale Bloch table).  Scaling H -> 2H, T -> 2T
    doubles kappa_xy and multiplies the Drude coefficient by 4 (finite-difference velocities: 1e-3)."""
    import os
    f = os.path.join(os.path.dirname(__file__), "..", "examples", "fm_honeycomb.toml")
    m = config.model_from_config(config.load(f))
    m2 = config.model_from_config(config.load(f))
    H0 = m.H
    m2["H"] = lambda k: 2 * H0(k)
    assert m2.bloch_table is None
    a = responses.linear(QKTGrid(m, N=36), 1.0, "heat", "gradient")
    b = responses.linear(QKTGrid(m2, N=36), 2.0, "heat", "gradient")
    assert abs(b["hall"] / a["hall"] - 2) < 1e-3 and abs(b["drude_xx"] / a["drude_xx"] - 4) < 1e-3
