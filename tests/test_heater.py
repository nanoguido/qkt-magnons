"""Site-by-site relaxed orders, energy-dependent relaxation, Kubo-Mori local equilibrium, energy-conserving
collisions, the self-consistent heater and the heater harmonics."""
import numpy as np
import pytest

from qinetic import config, noncollinear as NC, realspace as RS, heater as HT, analysis as AN, responses as R
from qinetic.engine import QKTGrid
from qinetic.lattice import preset


def _cfg(Bz=0.0, aniso=None, relax="global"):
    return {"model": {"S": 1.0, "quantum_anisotropy": False, "bdg": True},
            "lattice": {"type": "honeycomb", "spins": [1, -1], "relax": relax},
            "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": 0.3, "shell": 2}],
            "anisotropy": aniso if aniso is not None else {"K": -0.05}, "field": {"Bz": Bz}}


DISK = lambda R: (lambda rc: np.hypot(rc[:, 0], rc[:, 1]) < R)


def test_anisotropy_terms_interface():
    assert len(NC.anisotropy_terms(-0.1, [0, 0, 1], 2)) == 1
    assert len(NC.anisotropy_terms([-0.1, -0.2], [[0, 0, 1], [0, 0, 1]], 2)) == 1      # one K per site
    assert len(NC.anisotropy_terms([[-0.05], [-0.03]], [[0, 0, 1], [1, 0, 0]], 2)) == 2
    assert NC.anisotropy_terms(None, None, 2) == []


def test_spin_flop_matches_two_sublattice_theory():
    """Easy axis z and weaker easy axis x: B_sf = S sqrt(2 dK (6J - 2 dK)), cos(theta) = B / (S (6J - 2 dK))."""
    J, Kz, Kx, S = 1.0, -0.05, -0.03, 1.0
    dK = Kx - Kz; Bsf = S * np.sqrt(2 * dK * (6 * J - 2 * dK)); Bsat = S * (6 * J - 2 * dK)
    lat = preset("honeycomb")
    bonds = [NC.Bond(i, j, (n1, n2), J * np.eye(3)) for i, j, n1, n2, d, dist in lat.all_bonds(nmax=1)
             if abs(dist - 1) < 1e-6]
    for Bz in (0.9 * Bsf, 1.1 * Bsf, 3.0, 7.0):
        d, _ = NC.ground_state(lat, bonds, S, K=[[Kz], [Kx]], axes=[[0, 0, 1], [1, 0, 0]], B=[0, 0, Bz],
                               seeds=[[[0, 0, 1], [0, 0, -1]]])
        if Bz < Bsf:
            assert abs(abs(d[0, 2]) - 1) < 1e-8 and d[0, 2] * d[1, 2] < 0
        else:
            assert np.allclose(d[:, 2], min(Bz / Bsat, 1.0), atol=1e-7)


def test_config_multiple_anisotropies_and_global_relax():
    m = config.model_from_config(_cfg(3.0, [{"K": -0.05, "axis": [0, 0, 1]}, {"K": -0.03, "axis": [1, 0, 0]}]))
    assert np.allclose(m["directions"][:, 2], 3.0 / 5.96, atol=1e-7)
    assert np.allclose(np.abs(m["directions"][:, 0]), np.sqrt(1 - (3.0 / 5.96) ** 2), atol=1e-7)


def test_relaxed_flake_equals_flake_for_collinear_order():
    m = config.model_from_config(_cfg(0.0, relax=False))
    a = RS.Flake(m, 5, 5); b = RS.RelaxedFlake(m, 5, 5)
    assert b.torque < 1e-9 and np.allclose(a.r_sites, b.r_sites)
    # same components in another order: Flake goes cell by cell, RelaxedFlake has all particles, then all holes
    key = {(int(si), int(e)): k for k, (si, e) in enumerate(zip(a.site, a.eta))}
    perm = np.array([key[(int(si), int(e))] for si, e in zip(b.site, b.eta)])
    D = a.H[np.ix_(perm, perm)] - b.H
    assert np.abs(D[~np.eye(b.M, dtype=bool)]).max() < 1e-12                       # same bonds
    # on-site: Flake keeps the bulk coordination on edge sites, RelaxedFlake has the physical free edge
    # (J S per missing nearest-neighbour bond, the bonds the Laplacian ties to the bath)
    missing = np.tile(np.asarray(HT.laplacian(b).sum(1)).ravel(), 2)
    assert np.allclose(np.diag(D).real, missing, atol=1e-12)


def test_relaxed_disk_canted_interior_follows_bulk():
    aniso = [{"K": -0.05, "axis": [0, 0, 1]}, {"K": -0.03, "axis": [1, 0, 0]}]
    m = config.model_from_config(_cfg(3.0, aniso))
    fl = RS.RelaxedFlake(m, 14, 16, keep=DISK(8.0), dirs0=lambda rc, sub: m["directions"][sub])
    rr = np.hypot(*(fl.r_sites - [fl.x0, fl.y0]).T)
    assert fl.torque < 1e-9
    assert np.allclose(fl.dirs[rr < 3, 2], m["directions"][0, 2], atol=2e-3)       # interior = bulk canting
    assert np.abs(fl.dirs[rr > 6.5, 2] - m["directions"][0, 2]).max() > 1e-3        # the free edge cants differently


@pytest.fixture(scope="module")
def disk():
    m = config.model_from_config(_cfg(0.0, relax=False))
    mr = config.model_from_config({**_cfg(0.0, relax=False), "lattice": {"type": "honeycomb", "spins": [-1, 1]}})
    return RS.RelaxedFlake(m, 10, 12, keep=DISK(6.0)), RS.RelaxedFlake(mr, 10, 12, keep=DISK(6.0))


def test_rates_constant_and_gilbert_continuity(disk):
    fl = disk[0]
    prof = lambda r: np.exp(-(r[..., 0] ** 2 + r[..., 1] ** 2) / 6)
    a = RS.flake_steady(fl, 1.0, 2.0, profile=prof)
    b = RS.flake_steady(fl, 1.0, 2.0, profile=prof, rate=lambda e: np.full(e.shape, 0.5))
    assert np.abs(a["de"][1] - b["de"][1]).max() < 1e-14
    c = RS.flake_steady(fl, 1.0, 2.0, profile=prof, alpha=0.05)
    assert max(c["cont_err_energy"]) < 1e-12
    assert np.abs(c["de"][1] - a["de"][1]).max() > 1e-4 * np.abs(a["de"][1]).max()


def test_response_weyl_equals_flake_steady_for_linear_profile(disk):
    fl = disk[0]; rs = fl.r_sites - [fl.x0, fl.y0]
    q = HT.FlakeResponse(fl, 1.0, 2.0).heat(rs[:, 1])
    ref = RS.flake_steady(fl, 1.0, 2.0, profile=lambda r: r[..., 1])["de"][1] / 2.0
    assert np.abs(q - ref).max() < 1e-12 * np.abs(ref).max()


def test_kubo_mori_onsager_with_gilbert(disk):
    """Kubo-Mori drive and probe are conjugate: <u, q_{+L}[w]> = <w, q_{-L}[u]> for any tau(eps)."""
    fp, fm = disk; rs = fp.r_sites - [fp.x0, fp.y0]
    u = np.exp(-((rs[:, 0] - 1.5) ** 2 + rs[:, 1] ** 2) / 4); w = np.exp(-((rs[:, 0] + 1) ** 2 + (rs[:, 1] - 2) ** 2) / 4)
    Rp = HT.FlakeResponse(fp, 1.0, 2.0, alpha=0.05, local_eq="kubo-mori")
    Rm = HT.FlakeResponse(fm, 1.0, 2.0, alpha=0.05, local_eq="kubo-mori")
    a, b = u @ Rp.heat(w), w @ Rm.heat(u)
    assert abs(a - b) < 1e-12 * abs(a)
    assert abs(a - w @ Rp.heat(u)) > 1e-3 * abs(a)                 # the odd (magnon) part is there


def test_magnon_magnon_channel_conserves_energy(disk):
    fl = disk[0]; rs = fl.r_sites - [fl.x0, fl.y0]
    s = np.exp(-(rs[:, 0] ** 2 + rs[:, 1] ** 2) / 6)
    Rc = HT.FlakeResponse(fl, 1.0, 2.0, local_eq="kubo-mori", mm=dict(tau=0.5))
    assert Rc.conservation_error(s) < 1e-9
    q = Rc.heat(s)
    assert abs(q.sum()) < 1e-9 * np.abs(q).max()                     # first order: no net heat to the lattice


def test_self_consistent_heater_is_three_fold(disk):
    fp, fm = disk; rs = fp.r_sites - [fp.x0, fp.y0]
    p = np.exp(-(rs[:, 0] ** 2 + rs[:, 1] ** 2) / (2 * 2.0 ** 2)); p /= p.sum()
    lap = HT.laplacian(fp)
    op = HT.heat_balance(HT.FlakeResponse(fp, 1.0, 1.0), p, ratio=1.0, lap=lap)
    om = HT.heat_balance(HT.FlakeResponse(fm, 1.0, 1.0), p, g_ph=op["g_ph"], lap=lap)
    assert op["residual"] < 1e-8 and om["residual"] < 1e-8
    odd = 0.5 * (op["v"] - om["v"]); ph = np.arctan2(rs[:, 1], rs[:, 0])
    c3, s3 = np.mean(odd * np.cos(3 * ph)), np.mean(odd * np.sin(3 * ph))
    assert abs(c3) > 1e-3 * np.abs(op["v"]).max() / 10 and abs(s3) < 1e-10 * abs(c3)


def test_heat_harmonics_symmetries():
    cfg = {"model": {"S": 1.0}, "lattice": {"type": "honeycomb", "spins": [1, -1]},
           "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": 0.3, "shell": 2}],
           "anisotropy": {"K": -0.1}}
    g = QKTGrid(config.model_from_config(cfg), N=60)
    h = AN.heat_harmonics(R.second_order(g, 1.0, "heat", "gradient")[2])
    assert abs(h["c3"] + 0.2026) < 2e-3 and max(abs(h["s3"]), abs(h["c1"]), abs(h["s1"])) < 1e-8
    cfg["interaction"].append({"type": "heisenberg", "J": 0.1, "shell": 1, "direction": [0.0, 1.0]})
    g = QKTGrid(config.model_from_config(cfg), N=60)
    h = AN.heat_harmonics(R.second_order(g, 1.0, "heat", "gradient")[2])
    assert abs(h["c1"]) > 1e-3 and max(abs(h["s3"]), abs(h["s1"])) < 1e-8      # strain opens the dipole, M_y kept


def test_heater_radial_boundary_and_linearity():
    a = AN.heater_radial(1.0, 2.0, 0.2, 2.0, P=1.0, mprime=0.5, N=40001)
    b = AN.heater_radial(2.0, 2.0, 0.2, 2.0, P=1.0, N=40001)
    assert abs(a["dT3"][-1]) < 1e-12 and np.allclose(b["dT3"], 2 * a["dT3"])
    i = np.argmax(np.abs(a["dT3"])); assert 0.2 < a["r"][i] < 2.0
