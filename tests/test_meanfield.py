"""Self-consistent Hubbard mean field (models/meanfield.py): every converged solution satisfies the textbook gap
equation evaluated on the same k grid, Omega is stationary there, and the converged model is an ordinary model."""
import numpy as np
import pytest

from qinetic import QKTGrid
from qinetic.inputs import config as C
from qinetic.models import meanfield as MF

SQUARE = {"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": -1.0},
          "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0], [0, 0]]},
          "hopping": [{"bonds": [[0, 0, 1, 0, -1.0], [0, 0, 0, 1, -1.0], [1, 1, 1, 0, -1.0], [1, 1, 0, 1, -1.0]]}],
          "charges": {"charge": [1, 1], "sz": [0.5, -0.5]}}
AB = [(0, 0), (-1, -1), (0, -1), (-1, 0)]
NEEL = {"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": 0.0},
        "lattice": {"a1": [1.0, 1.0], "a2": [1.0, -1.0], "sites": [[0, 0], [0, 0], [1, 0], [1, 0]]},
        "hopping": [{"bonds": [[0, 2, a, b, -1.0] for a, b in AB] + [[1, 3, a, b, -1.0] for a, b in AB]}]}


def xi_square(k, mu):
    return -2 * (np.cos(k[:, 0]) + np.cos(k[:, 1])) - mu


def test_bcs_gap_equation_on_the_grid():
    kin = C.model_from_config(SQUARE)
    U, N, T = -2.0, 60, 0.03
    res = MF.solve(kin, U, T, "bcs", N=N, hartree=False, mixing=1.0, tol=1e-12)
    assert res.converged and res.model.bdg and res.model.extra["superconductor"]
    D = res.delta[0]
    xi = xi_square(MF.k_grid(kin.lattice, N), -1.0)
    E = np.sqrt(xi ** 2 + D ** 2)
    assert abs(U) * np.mean(np.tanh(E / (2 * T)) / (2 * E)) == pytest.approx(1.0, abs=1e-10)
    # sign convention: the pairing bond of the model is U <c_dn c_up> = -Delta (Tinkham)
    assert res.model.extra["quadratic"]["pairings"][-1][4] == pytest.approx(U * res.F[0])
    assert np.isclose(abs(U * res.F[0]), D)
    assert np.allclose(res.m, 0.0, atol=1e-12)                 # singlet: no magnetization


def test_bcs_omega_is_a_minimum_at_the_solution():
    kin = C.model_from_config(SQUARE)
    U, N = -2.0, 40
    res = MF.solve(kin, U, 0.0, "bcs", N=N, hartree=False, mixing=1.0, tol=1e-12)
    om = lambda s: MF.omega_of(kin, U, 0.0, res.n_up, res.n_down, s * res.F, N=N, hartree=False)
    o0, op, omn = om(1.0), om(1.01), om(0.99)
    assert o0 == pytest.approx(res.omega, abs=1e-12)
    assert op > o0 and omn > o0                                  # minimum
    # stationary: the odd part is O(delta^3), i.e. delta = 0.01 times the curvature term (a nonzero first
    # derivative would make it 1/delta = 100 times larger)
    assert abs(op - omn) < 0.01 * (op + omn - 2 * o0)
    nor = MF.solve(kin, U, 0.0, "para", N=N, hartree=False)
    assert not nor.model.bdg and res.omega < nor.omega          # the superconductor wins at T = 0


def test_neel_gap_equation_on_the_grid_and_gap():
    kin = C.model_from_config(NEEL)
    U, N = 3.0, 40
    res = MF.solve(kin, U, 0.0, "neel", N=N, filling=2.0, mixing=0.5, tol=1e-12)
    assert res.converged and not res.model.bdg
    m = res.m_staggered
    assert np.allclose(res.m, [m, -m], atol=1e-10) and abs(res.mu - U / 2) < 1e-9   # half filling: mu = U/2
    eps = np.linalg.eigvalsh(kin.H(MF.k_grid(kin.lattice, N)))[:, -1]   # |eps_k| (spin degenerate)
    D = U * m / 2
    assert U * np.mean(1 / (2 * np.sqrt(eps ** 2 + D ** 2))) == pytest.approx(1.0, abs=1e-9)
    E = np.linalg.eigvalsh(res.model.H(np.array([np.pi / 2, np.pi / 2])))
    assert E.max() - E.min() == pytest.approx(U * m, rel=1e-10)


def test_hartree_paramagnet_and_fixed_filling():
    """Paramagnetic Hartree at fixed mu: n = 2 <f(xi_k + U n/2)>; fixed filling returns the requested density."""
    kin = C.model_from_config(SQUARE)
    U, N, T = 2.0, 40, 0.1
    res = MF.solve(kin, U, T, "para", N=N, mixing=0.5, tol=1e-12)
    n = res.n_up[0] + res.n_down[0]
    xi = xi_square(MF.k_grid(kin.lattice, N), -1.0)
    assert n == pytest.approx(2 * np.mean(MF.fermi_occupation(xi + U * n / 2, T)), abs=1e-11)
    fix = MF.solve(kin, -1.5, T, "bcs", N=N, filling=0.8, mixing=1.0, tol=1e-10)
    assert fix.model.bdg and fix.filling == pytest.approx(0.8, abs=1e-9)


def test_stoner_criterion_on_the_grid():
    """Ferro instability: U_c chi_0 = 1, chi_0 = -<f'(xi_k)> per spin on the same grid (fixed filling)."""
    kin = C.model_from_config({**SQUARE, "model": {**SQUARE["model"], "mu": 0.0}})
    N, T, n = 40, 0.2, 0.7
    Uc = MF.critical_coupling(kin, T, "ferro", 1.0, 20.0, N=N, filling=n)
    xi = xi_square(MF.k_grid(kin.lattice, N), 0.0)
    mu0 = __import__("scipy.optimize", fromlist=["brentq"]).brentq(
        lambda m: 2 * np.mean(MF.fermi_occupation(xi - m, T)) - n, -5, 5, xtol=1e-14)
    f = MF.fermi_occupation(xi - mu0, T)
    assert Uc * np.mean(f * (1 - f) / T) == pytest.approx(1.0, abs=1e-8)
    fm = MF.solve(kin, 1.2 * Uc, T, "ferro", N=N, filling=n, tol=1e-10)
    assert fm.m_uniform > 0.1 and fm.filling == pytest.approx(n, abs=1e-9)


def test_converged_model_runs_in_the_engine():
    res = MF.solve(C.model_from_config(SQUARE), -2.0, 0.05, "bcs", N=30, hartree=False, mixing=1.0, tol=1e-9)
    g = QKTGrid(res.model, N=20, shift=0.37)
    assert np.min(np.abs(g.L)) >= res.delta[0] - 1e-12
    assert res.model.extra["meanfield"]["converged"]


def test_errors_and_occupations():
    kin = C.model_from_config(SQUARE)
    with pytest.raises(ValueError):
        MF.solve(kin, 1.0, 0.1, "spiral")
    with pytest.raises(ValueError):
        MF.solve(kin, 1.0, 0.1, "para", mixing=0.0)
    with pytest.raises(ValueError):
        MF.default_spins(3)
    assert np.allclose(MF.fermi_occupation(np.array([-1.0, 0.0, 1.0]), 0.0), [1.0, 0.5, 0.0])
