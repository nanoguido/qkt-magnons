"""Magnetic and spin point groups, and Neumann's principle order by order in tau, against the numerical zeros."""
import copy
import os
import numpy as np
import pytest

from qinetic import config, symmetry as S, QKTGrid, responses as R

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples")


def _afm(**changes):
    c = config.load(os.path.join(EX, "afm_honeycomb.toml")); c["model"]["bdg"] = True
    for k, v in changes.items():
        c[k] = v
    return c


def _names(ops):
    return {o.name for o in ops}


def test_neel_group_and_trefoil():
    ops = S.magnetic_point_group(config.model_from_config(_afm()))
    assert len(ops) == 24 and {"C3z", "My", "P'", "Mz"} <= _names(ops)
    t = S.table(ops, "heat", order=2)
    assert t[2][0] == 1 and t[1][0] == 0 and t[0][0] == 1          # PT: tau^1 off; C3 + M_y: the trefoil only
    assert "x;yy = - x;xx" in t[2][1] and "y;xy = - x;xx" in t[2][1]
    assert S.table(ops, "heat", order=1, powers=(0,))[0][0] == 0      # no thermal Hall


def test_field_breaks_pt_and_opens_hall():
    ops = S.magnetic_point_group(config.model_from_config(_afm(field={"Bz": 0.2})))
    assert "P'" not in _names(ops) and "C3z" in _names(ops)
    assert S.table(ops, "heat", order=1, powers=(0,))[0][0] == 1
    assert S.table(ops, "spin", order=2, powers=(2,))[2][0] == 1


def test_strain_breaks_c3():
    c = _afm(); c["interaction"].append({"type": "heisenberg", "J": 0.1, "shell": 1, "direction": [0.0, 1.0]})
    ops = S.magnetic_point_group(config.model_from_config(c))
    assert "C3z" not in _names(ops) and {"P'", "My"} <= _names(ops)
    assert S.table(ops, "heat", order=2)[2][0] == 3


def test_effective_time_reversal_without_dmi():
    c = _afm(); c["interaction"] = [x for x in c["interaction"] if x["type"] != "dmi"]
    m = config.model_from_config(c)
    sops = S.spin_point_group(m)
    assert any(o.theta == -1 and o.name.startswith("E'") and "C2x(s)" in o.name for o in sops)   # Theta = T C2x(s)
    t = S.table(sops, "heat", order=2)
    assert t[2][0] == 0 and t[0][0] == 0                             # no Drude, no intrinsic term


def test_phonons_time_reversal():
    ops = S.magnetic_point_group(config.model_from_config(config.load(os.path.join(EX, "phonons_hbn.toml"))))
    assert "E'" in _names(ops)
    t = S.table(ops, "heat", order=2)
    assert t[2][0] == 0 and t[0][0] == 0


@pytest.mark.parametrize("case", ["afm", "afm_field", "afm_strain", "fm"])
def test_symmetry_zeros_are_numerical_zeros(case):
    """Every component Neumann's principle forbids vanishes in the computed tensors (up to the k-grid error)."""
    if case == "fm":
        c = config.load(os.path.join(EX, "fm_honeycomb.toml")); c["model"]["bdg"] = True
    else:
        c = _afm(**({"field": {"Bz": 0.2}} if case == "afm_field" else {}))
        if case == "afm_strain":
            c["interaction"].append({"type": "heisenberg", "J": 0.1, "shell": 1, "direction": [0.0, 1.0]})
    m = config.model_from_config(c)
    ops = S.magnetic_point_group(m)
    g = QKTGrid(m, N=48, shift=config.grid_shift(m))
    for obs in ("heat", "spin"):
        k = R.second_order(g, 1.0, obs, "gradient")
        for n in (2, 1, 0):
            B, _ = S.allowed(ops, 2, obs, n)
            v = k[n].ravel()
            resid = v - (B.T @ (B @ v) if len(B) else 0)               # part outside the allowed subspace
            assert np.abs(resid).max() < 1e-4 * np.abs(v).max() + 1e-9            # k-grid error ~ N^-4


def test_magnon_phonon_hybrid_sees_the_lattice_coupling():
    """A magnetoelastic coupling only on the x bonds breaks C4z: the hybrid's group must lose it (the spin part
    alone keeps it).  The full coupling of the example keeps C4z."""
    c = config.load(os.path.join(EX, "square_fm_magnon_polarons.toml"))
    names = lambda cc: {o.name for o in S.magnetic_point_group(config.model_from_config(cc))}
    assert "C4z" in names(c)
    cx = copy.deepcopy(c)
    cx["magnetoelastic"][0]["bonds"] = cx["magnetoelastic"][0]["bonds"][:2]
    g = names(cx)
    assert "C4z" not in g and "C2z" in g
