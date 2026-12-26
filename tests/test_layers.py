"""Commensurate multilayers: stacking, sliding, interlayer couplings by distance, and their symmetry."""
import copy
import numpy as np
import pytest

from qinetic import config, symmetry as S, QKTGrid, responses as R, analysis as AN

MONO = {"model": {"S": 1.0}, "lattice": {"type": "honeycomb", "spins": [1, -1]},
        "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": 0.3, "shell": 2}],
        "anisotropy": {"K": -0.1}}
INTER = {"type": "heisenberg", "layers": [0, 1], "cutoff": 4.5, "J": 0.05, "decay_length": 0.33}   # weight at the cutoff 0.06 %


def _bilayer(stacking="AB", spins=None, sliding=(0.0, 0.0), inter=True):
    c = copy.deepcopy(MONO)
    c["layers"] = {"number": 2, "stacking": stacking, "interlayer_distance": 2.0, "sliding": list(sliding)}
    if spins:
        c["layers"]["spins"] = spins
    if inter:
        c["interaction"].append(dict(INTER))
    return c


def _names(c):
    return {o.name for o in S.magnetic_point_group(config.model_from_config(c))}


def test_stacking_geometry():
    lat = config.model_from_config(_bilayer()).lattice
    assert lat.n == 4 and np.allclose(lat.z, [-1, -1, 1, 1]) and list(lat.layer) == [0, 0, 1, 1]
    assert np.allclose(lat.sites[2], lat.sites[0] + (lat.sites[1] - lat.sites[0]))   # Bernal: A2 above B1


def test_one_layer_is_the_monolayer():
    c = copy.deepcopy(MONO); c["layers"] = {"number": 1}
    a = config.model_from_config({**MONO, "model": {"S": 1.0, "bdg": True}}); b = config.model_from_config(c)
    k = np.array([[0.3, 0.2], [1.1, -0.7]])
    assert np.allclose(a.H(k), b.H(k), atol=1e-12)


def test_decoupled_layers_add_up():
    m1 = config.model_from_config({**MONO, "model": {"S": 1.0, "bdg": True}})
    m2 = config.model_from_config(_bilayer(inter=False))
    k1 = R.second_order(QKTGrid(m1, N=48), 1.0, "heat", "gradient")[2]
    k2 = R.second_order(QKTGrid(m2, N=48), 1.0, "heat", "gradient")[2]
    assert np.allclose(k2, 2 * k1, atol=1e-9)


def test_interlayer_order_decides_the_symmetry():
    same, opp = _names(_bilayer()), _names(_bilayer(spins=[[1, -1], [-1, 1]]))
    assert "C3z" in same and "P" not in same
    assert "C3z" in opp and "P" in opp                         # antiparallel layers: inversion, no trefoil
    m = config.model_from_config(_bilayer(spins=[[1, -1], [-1, 1]]))
    k = R.second_order(QKTGrid(m, N=48), 1.0, "heat", "gradient")
    assert np.abs(k[2]).max() < 1e-12


def test_sliding_breaks_c3_and_changes_couplings():
    assert "C3z" not in _names(_bilayer(sliding=(0.0, 0.3)))
    J = lambda c: sum(abs(b.Jt[0, 0]) for b in config.model_from_config(c)["classical"]["bonds"]
                      if b.i < 2 <= b.j)                       # interlayer bonds from layer 0
    assert abs(J(_bilayer(sliding=(0.0, 0.3))) - J(_bilayer())) > 1e-4


def test_zero_field_thermal_hall_of_the_compensated_bilayer():
    """AB bilayer with antiparallel Neel layers: no net moment, PT broken, a magnon thermal Hall effect at zero field
    allowed by symmetry and present; the symmetry zeros hold."""
    c = _bilayer(spins=[[1, -1], [-1, 1]])
    m = config.model_from_config(c)
    ops = S.magnetic_point_group(m)
    assert S.table(ops, "heat", order=1, powers=(0,))[0][0] == 1
    g = QKTGrid(m, N=48, shift=config.grid_shift(m))
    assert abs(R.linear(g, 1.0, "heat", "gradient")["hall"]) > 1e-3
    k = R.second_order(g, 1.0, "heat", "gradient")
    for n in (2, 1, 0):
        B, _ = S.allowed(ops, 2, "heat", n); v = k[n].ravel()
        assert np.abs(v - (B.T @ (B @ v) if len(B) else 0)).max() < 1e-4 * np.abs(v).max() + 1e-9


def test_phonon_and_quadratic_bilayers():
    ph = {"model": {"hamiltonian": "phonons"}, "lattice": {"type": "honeycomb"}, "phonons": {"masses": [1.0, 1.0]},
          "layers": {"number": 2, "stacking": "AA", "interlayer_distance": 2.0},
          "force": [{"shell": 1, "longitudinal": 1.0, "transverse": 0.3, "out_of_plane": 0.2},
                    {"layers": [0, 1], "cutoff": 2.3, "longitudinal": 0.05}]}   # slanted bonds: shear stiffness
    m = config.model_from_config(ph)
    w = np.sort(np.linalg.eigvals(m.species.metric @ m.H(np.array([1e-9, 0.0]))).real)[m.dim // 2:]
    assert np.allclose(w[:3], 0.0, atol=1e-6) and w[3] > 1e-3          # 3 acoustic; interlayer shear and breathing gapped
    assert {"C3z", "Mz", "P"} <= {o.name for o in S.magnetic_point_group(m)}
    q = {"model": {"hamiltonian": "quadratic"}, "lattice": {"type": "honeycomb"},
         "layers": {"number": 2, "stacking": "AB", "interlayer_distance": 2.0},
         "onsite": [{"site": 0, "eps": 4.0}, {"site": 1, "eps": 4.0}],
         "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]},
                     {"layers": [0, 1], "cutoff": 2.1, "t": -0.3}]}
    mq = config.model_from_config(q)
    assert mq.lattice.n == 4 and abs(mq.hoppings[(0, 0)][1, 2]) > 0.29            # B1 - A2 dimer
