"""General exchange tensors (XXZ, components, Kitaev-Gamma, explicit) and quadratic models given directly."""
import numpy as np
import pytest

from qinetic import config, responses as R, QKTGrid
from qinetic.inputs.config import kitaev_axes, ConfigError

HC = {"type": "honeycomb", "spins": [1, -1]}


def _afm(interactions, bdg=True, **extra):
    return {"model": {"S": 1.0, "bdg": bdg}, "lattice": dict(HC), "interaction": interactions,
            "anisotropy": {"K": -0.1}, **extra}


def _bands(m, N=24):
    lat = m.lattice
    u = np.arange(N) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    k = U[..., None] * lat.b1 + V[..., None] * lat.b2
    K = np.diag(m.species.metric)[:, None] * m.H(k)
    return np.sort(np.linalg.eigvals(K).real, -1)


DMI = {"type": "dmi", "D": 0.3, "shell": 2}


def test_exchange_J_equals_heisenberg():
    a = config.model_from_config(_afm([{"type": "heisenberg", "J": 1.0, "shell": 1}, DMI]))
    b = config.model_from_config(_afm([{"type": "exchange", "J": 1.0, "shell": 1}, DMI]))
    c = config.model_from_config(_afm([{"type": "exchange", "J": 1.0, "Jz": 1.0, "shell": 1}, DMI]))
    d = config.model_from_config(_afm([{"type": "exchange", "frame": "kitaev", "J": 1.0, "shell": 1}, DMI]))
    k = np.array([[0.3, 0.2], [1.1, -0.7]])
    for x in (b, c, d):
        assert np.allclose(x.H(k), a.H(k), atol=1e-12)


def test_xxz_and_components():
    a = config.model_from_config(_afm([{"type": "exchange", "J": 1.0, "Jz": 1.2, "shell": 1}, DMI]))
    b = config.model_from_config(_afm([{"type": "exchange", "Jxx": 1.0, "Jyy": 1.0, "Jzz": 1.2, "shell": 1}, DMI]))
    assert np.allclose(_bands(a), _bands(b), atol=1e-12)
    h = config.model_from_config(_afm([{"type": "heisenberg", "J": 1.0, "shell": 1}, DMI]))
    assert np.abs(_bands(a) - _bands(h)).max() > 1e-3                    # Jz changes the magnons


def test_explicit_tensor_reproduces_dmi():
    """The antisymmetric part of an explicit tensor is the DMI: D.(S_i x S_j) = S_i^T [D]_x S_j."""
    from qinetic.models.spins.noncollinear import dmi_matrix
    lat = config.lattice_from_config(HC)
    rows = []
    for (i, j, n1, n2, d) in lat.shell(2):
        if d[0] > 1e-9 or (abs(d[0]) < 1e-9 and d[1] > 0):
            nu = config.kane_mele_nu(lat, i, j, n1, n2)
            rows.append([i, j, n1, n2] + list(dmi_matrix([0, 0, 0.3 * nu]).ravel()))
    a = config.model_from_config(_afm([{"type": "heisenberg", "J": 1.0, "shell": 1}, DMI]))
    b = config.model_from_config(_afm([{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "exchange", "bonds": rows}]))
    k = np.array([[0.3, 0.2], [1.1, -0.7]])
    assert np.allclose(a.H(k), b.H(k), atol=1e-12)


def test_kitaev_axes_and_bond_types():
    ax = kitaev_axes()
    E = np.array([ax["x"], ax["y"], ax["z"]])
    assert np.allclose(E @ E.T, np.eye(3)) and np.linalg.det(E) > 0
    assert np.allclose(E.sum(0) / np.sqrt(3), [0, 0, 1])                # c = [111]
    with pytest.raises(ConfigError):                                     # second neighbours are not Kitaev bonds
        config.model_from_config(_afm([{"type": "heisenberg", "J": 1.0, "shell": 1},
                                       {"type": "exchange", "frame": "kitaev", "K": 0.1, "shell": 2}]))


def test_kitaev_ferromagnet_in_111_field_is_topological():
    """Polarized Kitaev magnet with the field along c = [111]: C3-symmetric bands and magnon Chern numbers -+1
    (P. A. McClarty et al., Phys. Rev. B 98, 060404 (2018)); a Gamma term drives a topological transition
    (Chern numbers 0 at Gamma = 0.5 K)."""
    from qinetic import analysis as AN

    def model(G):
        return config.model_from_config(
            {"model": {"S": 0.5, "quantum_anisotropy": False},
             "lattice": {"type": "honeycomb", "directions": [[0, 0, 1], [0, 0, 1]]},
             "interaction": [{"type": "exchange", "frame": "kitaev", "K": -1.0, "Gamma": G, "shell": 1}],
             "field": {"Bz": 2.0}})
    m = model(0.0)
    k = np.array([0.37, 0.21]); c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    Rk = np.array([[c, -s], [s, c]]) @ k
    e = lambda q: np.sort(np.linalg.eigvals(m.species.metric @ m.H(q)).real)
    assert np.allclose(e(k), e(Rk), atol=1e-10)
    ch = np.asarray(AN.chern_numbers(QKTGrid(m, N=48)), float)[:2]
    assert np.allclose(np.abs(ch), 1.0, atol=5e-3) and abs(ch.sum()) < 1e-8
    ch = np.asarray(AN.chern_numbers(QKTGrid(model(0.5), N=48)), float)[:2]
    assert np.allclose(ch, 0.0, atol=1e-6)


# ------------------------------------------------------------------ quadratic models
def _as_quadratic(m, charge_spin=True):
    """Write a spin model's magnon Hamiltonian as [[hopping]] / [[pairing]] tables (every entry, halved)."""
    n = m.lattice.n
    hop, pair = [], []
    for R, X in m.hoppings.items():
        Mb = X[:n, :n] if m.bdg else X
        for i in range(n):
            for j in range(n):
                if abs(Mb[i, j]) > 0:
                    hop.append([i, j, R[0], R[1], 0.5 * Mb[i, j].real, 0.5 * Mb[i, j].imag])
                if m.bdg and abs(X[i, n + j]) > 0:
                    pair.append([i, j, R[0], R[1], 0.5 * X[i, n + j].real, 0.5 * X[i, n + j].imag])
    cfg = {"model": {"hamiltonian": "quadratic", "name": "from spins"},
           "lattice": {"type": "honeycomb"}, "hopping": [{"bonds": hop}]}
    if pair:
        cfg["pairing"] = [{"bonds": pair}]
    if charge_spin:
        sz = np.real(np.diag(m.species.charges["spin"]))[:n]
        cfg["charges"] = {"spin": sz.tolist()}
    return cfg


def test_quadratic_reproduces_ferromagnet_thermal_hall():
    fm = config.model_from_config(config.load("examples/fm_honeycomb.toml"))
    q = config.model_from_config(_as_quadratic(fm))
    assert not q.bdg and np.allclose(_bands(fm), _bands(q), atol=1e-12)
    a = R.linear(QKTGrid(fm, N=48), 1.0, "heat", "gradient")
    b = R.linear(QKTGrid(q, N=48), 1.0, "heat", "gradient")
    assert abs(a["hall"]) > 1e-4 and abs(a["hall"] - b["hall"]) < 1e-10


def test_quadratic_bdg_reproduces_antiferromagnet():
    """Bogoliubov pairing: the BdG magnons of the Neel AFM written by hand give the same second-order response."""
    afm = config.model_from_config(_afm([{"type": "heisenberg", "J": 1.0, "shell": 1}, DMI]))
    q = config.model_from_config(_as_quadratic(afm))
    assert q.bdg and np.allclose(_bands(afm), _bands(q), atol=1e-10)
    ka = R.second_order(QKTGrid(afm, N=48), 1.0, "heat", "gradient")
    kq = R.second_order(QKTGrid(q, N=48), 1.0, "heat", "gradient")
    for n in (2, 0):
        assert np.allclose(ka[n], kq[n], atol=1e-9)
    sa = R.second_order(QKTGrid(afm, N=48), 1.0, "spin", "gradient")
    sq = R.second_order(QKTGrid(q, N=48), 1.0, "spin", "gradient")
    assert np.allclose(sa[2], sq[2], atol=1e-9)


def test_quadratic_without_spin_charge_runs_heat():
    cfg = {"model": {"hamiltonian": "quadratic"}, "lattice": {"type": "honeycomb"},
           "onsite": [{"site": 0, "eps": 4.0}, {"site": 1, "eps": 4.2}],
           "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]}],
           "pairing": [{"bonds": [[0, 1, 0, 0, 0.3, 0.1]]}]}
    m = config.model_from_config(cfg)
    assert m.bdg and "spin" not in m.species.charges
    k = R.linear(QKTGrid(m, N=24), 1.0, "heat", "gradient")
    assert np.isfinite(k["drude_xx"]) and k["drude_xx"] > 0


def test_fermions_build_and_fermionic_pairing_builds_a_superconductor():
    m = config.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": 0.5},
                                  "lattice": {"type": "honeycomb"}, "onsite": [{"site": 0, "eps": 1.0}]})
    assert m.species.statistics == "fermi" and m.species.mu == 0.5
    assert np.allclose(np.diag(m.hoppings[(0, 0)]).real, [0.5, -0.5])          # energies measured from mu
    sc = config.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi"},
                                   "lattice": {"type": "honeycomb"}, "onsite": [{"site": 0, "eps": 1.0}],
                                   "pairing": [{"bonds": [[0, 1, 0, 0, 0.1]]}]})
    assert sc.bdg and sc.extra["superconductor"] and sc.dim == 4 and sc.species.nambu == 0.5
