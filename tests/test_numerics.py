"""Numerical robustness: Bose-derivative weights stay finite deep below the gap (no inf/inf -> nan)."""
import os

import numpy as np

from conftest import afm_model, EX
from qinetic import QKTGrid, config
from qinetic.engines import kinetic as K
from qinetic.analysis import literature as Lit


def test_bcd_finite_deep_below_the_gap(afm_cfg):
    g = QKTGrid(afm_model(afm_cfg, Bz=0.05, u=0.05), N=24)
    assert np.isfinite(K.semiclassical_bcd(g, 0.5, 0, 1))
    cold = K.semiclassical_bcd(g, 1e-3, 0, 1)          # E/T ~ 10^3: used to give nan
    assert np.isfinite(cold) and abs(cold) < 1e-100


def test_kuwabara_nasu_finite_at_low_T():
    g = QKTGrid(config.model_from_config(config.load(os.path.join(EX, "fm_honeycomb.toml"))), N=24)
    for T in (0.5, 1e-3):
        assert all(np.isfinite(v).all() for v in Lit.kuwabara_nasu(g, T).values())


def test_spin_observable_of_phonons_raises():
    import pytest
    from qinetic import responses as R
    g = QKTGrid(config.model_from_config(config.load(os.path.join(EX, "phonons_hbn.toml"))), N=12, shift=0.5)
    R.linear(g, 0.5, "heat")                            # heat is fine
    with pytest.raises(ValueError, match="no spin charge"):
        R.linear(g, 0.5, "spin")


def test_light_vertices_follow_the_model(afm_cfg):
    """Changing the light coupling after the grid is built must not reuse the old (cached) vertices."""
    from qinetic import responses as R
    from qinetic.engines import optics as O
    m = afm_model(afm_cfg, Bz=0.05)
    g = QKTGrid(m, N=16)
    R.light(g, 1.5, [1.0, 0.0], 0.5, gamma=0.1)                     # caches the minimal-coupling vertices
    O.set_zeeman_light(m, [1.0, 0.5])
    late = R.light(g, 1.5, [1.0, 0.0], 0.5, gamma=0.1)["current"]
    fresh = R.light(QKTGrid(m, N=16), 1.5, [1.0, 0.0], 0.5, gamma=0.1)["current"]
    assert np.allclose(late, fresh)


def test_chern_lattice_method_is_integer_on_coarse_grids():
    """Go, Kim and Lee (2019) magnon polarons with a weak coupling (kappa = 0.6): the curvature integral wanders
    (1.85 at N = 60, 2.7 at N = 48); the Fukui-Hatsugai-Suzuki method gives |C| = 2 on every grid."""
    import numpy as np
    from qinetic import QKTGrid, analysis as AN
    from qinetic.inputs import config as C
    f = os.path.join(os.path.dirname(__file__), "..", "tutorials", "08_phonons_and_polarons", "input.toml")
    cfg = C.load(f)
    for t in cfg["magnetoelastic"]:
        t["bonds"] = [b[:4] + [x * 0.6 / 2.5 for x in b[4:]] for b in t["bonds"]]
    m = C.model_from_config(cfg)
    for N in (24, 48, 60):
        ch = AN.chern_numbers_fhs(QKTGrid(m, N=N, shift=0.5))
        assert np.allclose(ch, np.round(ch), atol=1e-9) and np.allclose(np.abs(ch), 2)


def test_any_charge_is_an_observable():
    """In a ferromagnet every magnon carries one unit of spin (counted in -hbar z), so the current of the charge
    'number' (identity) equals the spin current, magnetization corrections included; unknown charges raise."""
    import numpy as np
    import pytest
    from qinetic import QKTGrid, responses as R
    from qinetic.inputs import config as C
    m = C.model_from_config(C.load(os.path.join(os.path.dirname(__file__), "..", "examples", "fm_honeycomb.toml")))
    m.species.charges["number"] = np.eye(m.dim)
    g = QKTGrid(m, N=36)
    a, b = R.linear(g, 1.0, "spin", "gradient"), R.linear(g, 1.0, "number", "gradient")
    assert all(np.isclose(a[k], b[k], rtol=1e-12, atol=1e-14) for k in a)
    s, n = R.second_order(g, 1.0, "spin", "gradient"), R.second_order(g, 1.0, "number", "gradient")
    assert all(np.allclose(s[i], n[i], rtol=1e-10, atol=1e-14) for i in range(3))
    with pytest.raises(ValueError, match="no such charge"):
        R.linear(g, 1.0, "charge", "gradient")


def test_fermions_quantum_hall_and_wiedemann_franz():
    """Haldane model (tutorial 18) on a coarse grid: sigma_xy = (e^2/h) (|C| = 1), Lorenz ratio pi^2/3, sigma_xx > 0
    in a metal (Boltzmann sign)."""
    import numpy as np
    from qinetic import QKTGrid, responses as R
    from qinetic.inputs import config as C
    f = os.path.join(os.path.dirname(__file__), "..", "tutorials", "18_electrons_haldane", "input.toml")
    g = QKTGrid(C.model_from_config(C.load(f)), N=60)
    s, k = R.linear(g, 0.01, "charge", "electric"), R.linear(g, 0.01, "heat", "gradient")
    assert abs(s["hall"] / g.cell_area * 2 * np.pi - 1) < 1e-3
    assert abs(k["hall"] / (0.01 * s["hall"]) - np.pi ** 2 / 3) < 1e-3
    c = C.load(f); c["model"]["mu"] = -1.5
    assert R.linear(QKTGrid(C.model_from_config(c), N=60), 0.05, "charge", "electric")["drude_xx"] > 0
