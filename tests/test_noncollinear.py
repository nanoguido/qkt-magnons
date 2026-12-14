"""Non-collinear orders: rotated local frames and bosonic BdG (noncollinear.py).

  (a) collinear limit: the BdG builder must reproduce the reduced (lswt.py) model exactly;
  (b) triangular 120-degree antiferromagnet against the analytic LSWT dispersion;
  (c) kagome q = 0: zero-energy flat band (Harris, Kallin, Berlinsky 1992) lifted by D_z to a flat band at
      S sqrt(6 sqrt3 D (J + sqrt3 D)); umbrella canting by the in-plane DMI (Elhajal, Canals, Lacroix 2002).
"""
import os
import numpy as np
import pytest
from qktmag import config as C, noncollinear as NC, realspace as RS, responses as R
from qktmag.engine import QKTGrid
from conftest import EX

S3 = np.sqrt(3.0)
Q0 = [[90, 0], [90, 120], [90, 240]]                     # coplanar 120-degree order, angles in degrees


def forced_bdg(cfg):
    cfg = dict(cfg)
    cfg["model"] = dict(cfg.get("model", {}), bdg=True)
    return C.model_from_config(cfg)


def test_local_frames():
    for n in ([0, 0, 1], [0, 0, -1], [1, 0, 0], [0.3, -0.4, 0.5]):
        e1, e2, e3 = NC.local_frame(n)
        assert np.allclose(np.cross(e1, e2), e3) and np.allclose(e3, np.asarray(n) / np.linalg.norm(n))
    assert np.allclose(np.array(NC.local_frame([0, 0, -1])), np.diag([1, -1, -1]))   # (x, -y, -z)
    nv = NC.spherical([0.3, -0.4, 0.5])
    # S = n^a S~^a with n^1 = e^-/sqrt2, n^2 = e^+/sqrt2: n^1 (x) n^2 + n^2 (x) n^1 + n^3 (x) n^3 = identity
    assert np.allclose(np.outer(nv[0], nv[1]) + np.outer(nv[1], nv[0]) + np.outer(nv[2], nv[2]).real, np.eye(3))


@pytest.mark.parametrize("name,Bz", [("afm_honeycomb.toml", None), ("afm_honeycomb.toml", 0.05),
                                     ("fm_honeycomb.toml", None), ("kagome_breathing_fm.toml", None)])
def test_collinear_limit_is_exact(name, Bz):
    cfg = C.load(os.path.join(EX, name))
    if Bz is not None:
        cfg["field"] = {"Bz": Bz}
    g1 = QKTGrid(C.model_from_config(cfg), N=48)
    g2 = QKTGrid(forced_bdg(cfg), N=48)
    assert g2.model["bdg"] and g2.nambu == 0.5
    for obs in ("heat", "spin"):
        l1, l2 = R.linear(g1, 1.0, obs), R.linear(g2, 1.0, obs)
        for k in l1:
            assert abs(l1[k] - l2[k]) < 1e-10, (obs, k)
        assert abs(R.magnetization(g1, 1.0, obs) - R.magnetization(g2, 1.0, obs)) < 1e-12
        s1, s2 = R.second_order(g1, 1.0, obs), R.second_order(g2, 1.0, obs)
        for n in (2, 1, 0):
            assert np.max(np.abs(s1[n] - s2[n])) < 1e-12, (obs, n)


def test_triangular_120_dispersion():
    cfg = {"model": {"S": 1.0},
           "lattice": {"a1": [1.5, S3 / 2], "a2": [0.0, S3], "sites": [[0, 0], [1, 0], [0.5, S3 / 2]], "angles": Q0},
           "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}]}
    m = C.model_from_config(cfg)
    assert m["bdg"]
    k = np.random.default_rng(0).uniform(-4, 4, (200, 2))
    ev = np.sort(np.linalg.eigvals(np.einsum("ij,...jk->...ik", m["metric"], m["H"](k))).real, -1)[:, 3:]

    def w(k):
        g = (np.cos(k[..., 0]) + 2 * np.cos(k[..., 0] / 2) * np.cos(S3 * k[..., 1] / 2)) / 3
        return 3 * np.sqrt(np.clip((1 - g) * (1 + 2 * g), 0, None))
    Q = np.array([4 * np.pi / 3, 0.0])                    # the sqrt3 x sqrt3 cell folds k, k + Q, k - Q
    ana = np.sort(np.stack([w(k), w(k + Q), w(k - Q)], -1), -1)
    assert np.max(np.abs(ev - ana)) < 1e-10


def kagome_afm(J=1.0, D=0.0, Dp=0.0, S=1.0, relax=False):
    ints = [{"type": "heisenberg", "J": J, "shell": 1}]
    if D or Dp:
        ints.append({"type": "dmi", "D": D, "Dp": Dp, "shell": 1})
    return {"model": {"S": S}, "lattice": {"type": "kagome", "angles": Q0, "relax": relax}, "interaction": ints}


def kagome_bands(cfg, n=150):
    m = C.model_from_config(cfg)
    k = np.random.default_rng(1).uniform(-4, 4, (n, 2))
    return m, np.sort(np.linalg.eigvals(np.einsum("ij,...jk->...ik", m["metric"], m["H"](k))).real, -1)[:, 3:]


def test_kagome_q0_flat_bands():
    m, ev = kagome_bands(kagome_afm())
    assert np.max(np.abs(ev[:, 0])) < 1e-6                                   # zero-energy flat band (sqrt of round-off)
    assert np.allclose(ev[:, 1], ev[:, 2], atol=1e-8)                        # two degenerate dispersive bands
    assert C.grid_shift(m) == 0.5                                            # zero modes at k = 0
    for J, D, S in ((1.0, 0.1, 1.0), (1.3, 0.2, 1.5)):
        _, ev = kagome_bands(kagome_afm(J, D, S=S))
        flat = S * np.sqrt(6 * S3 * D * (J + S3 * D))
        assert np.all(np.min(np.abs(ev - flat), -1) < 1e-8)                  # one band exactly at the formula


def test_kagome_wrong_chirality_unstable():
    m = C.model_from_config(kagome_afm(D=-0.1))
    with pytest.raises(C.ConfigError):
        C.check_stability(m)


def test_not_stationary_is_rejected():
    cfg = kagome_afm()
    cfg["lattice"]["angles"] = [[90, 0], [90, 100], [90, 240]]
    with pytest.raises(C.ConfigError):
        C.model_from_config(cfg)
    cfg["lattice"]["relax"] = True                                           # relaxation fixes it
    d = C.model_from_config(cfg)["directions"]
    assert all(abs(d[i] @ d[(i + 1) % 3] + 0.5) < 1e-8 for i in range(3))   # 120 degrees between neighbours


def test_jarosite_umbrella_canting_and_hall():
    """In-plane DMI cants the 120-degree order into an umbrella, tan 2 eta = 2 Dp / (sqrt3 J + Dz) (Elhajal et al.),
    gaps the Goldstone mode and gives a thermal Hall effect odd in Dp; the lattice keeps inversion, so the
    second-order responses vanish."""
    out = {}
    for Dp in (0.05, -0.05):
        m = C.model_from_config(kagome_afm(1.0, 0.06, Dp, S=2.5, relax=True))
        eta = np.arcsin(m["directions"][:, 2])
        assert np.allclose(eta, 0.5 * np.arctan(2 * Dp / (S3 + 0.06)), atol=1e-7)
        assert C.grid_shift(m) == 0.0
        g = QKTGrid(m, N=40)
        out[Dp] = R.linear(g, 1.0, "heat")["hall_local"]
        if Dp > 0:
            assert np.abs(g.L).min() > 0.4
            so = R.second_order(g, 1.0)
            assert max(np.max(np.abs(so[n])) for n in (2, 1)) < 1e-12 and np.max(np.abs(so[0])) < 1e-4
    assert abs(out[0.05]) > 1e-2 and abs(out[0.05] + out[-0.05]) < 1e-10


def test_finite_geometries_collinear_limit_is_exact(afm_cfg):
    """Ribbons, tori and flakes built from the BdG model of a collinear order equal the reduced ones."""
    cfg = dict(afm_cfg); cfg["field"] = {"Bz": 0.05}
    m1, m2 = C.model_from_config(cfg), forced_bdg(cfg)
    T, tau = 1.0, 2.0
    for kind in ("heat", "spin"):
        r1, r2 = (RS.ribbon_profile(RS.Ribbon(m, 12), T, tau, Nkx=30, kind=kind)[1] for m in (m1, m2))
        assert np.max(np.abs(r1 - r2)) < 1e-12
        t1, t2 = (RS.torus_profile(m, 12, T, tau, Nkx=30, kind=kind)[1] for m in (m1, m2))
        assert np.max(np.abs(t1 - t2)) < 1e-12
    s1, s2 = (RS.flake_steady(RS.Flake(m, 5, 5), T, tau, cut_axis=0) for m in (m1, m2))
    for k in ("ds", "de", "cut_spin", "cut_heat"):
        assert np.max(np.abs(np.asarray(s1[k]) - np.asarray(s2[k]))) < 1e-12, k


def test_noncollinear_ribbon_and_flake():
    """Jarosite kagome: the cut leaves the edge spins off their classical stationary point (warning); energy is
    conserved exactly in the flake, the spin outputs are nan (S^z not conserved); in the ribbon the second-order
    profile has the slope d(first-order coefficient)/dT of the local temperature (linear Hall effect)."""
    m = C.model_from_config(kagome_afm(1.0, 0.06, 0.05, S=2.5, relax=True))
    with pytest.warns(UserWarning, match="stationary point at the edges"):
        fl = RS.Flake(m, 4, 4)
    st = RS.flake_steady(fl, 1.0, 2.0, cut_axis=0)
    assert max(st["cont_err_energy"]) < 1e-10 and np.all(np.isnan(st["cut_spin"]))
    with pytest.warns(UserWarning):
        rib = RS.Ribbon(m, 40)
    A, T, tau, h = m["lattice"].cell_area, 1.0, 2.0, 0.01
    y, rows, _ = RS.ribbon_profile(rib, T, tau, Nkx=60)
    sel = np.abs(y) < 0.25 * y.max()
    slope = np.polyfit(y[sel], -A * rows[2][sel], 1)[0]
    first = lambda TT: (-A * RS.ribbon_profile(rib, TT, tau, Nkx=60)[1][1])[np.abs(y) < 2].mean()
    assert abs(slope / ((first(T + h) - first(T - h)) / (2 * h)) - 1) < 2e-2


def breathing_afm(d1=0.9, J2=0.7, Dp=0.05):
    ints = [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "heisenberg", "J": J2, "shell": 2}]
    ints += [{"type": "dmi", "D": 0.06, "Dp": Dp, "shell": s} for s in (1, 2)]
    lat = {"a1": [2.0, 0.0], "a2": [1.0, S3], "sites": [[0, 0], [d1, 0], [d1 / 2, d1 * S3 / 2]], "angles": Q0,
           "relax": True}
    return C.model_from_config({"model": {"S": 2.5}, "lattice": lat, "interaction": ints})


def test_breathing_afm_equal_couplings_same_spectrum():
    """With J1 = J2 the spin Hamiltonian is that of the regular kagome lattice: same magnon energies (the breathing
    only moves the sites, which enters the current operators)."""
    m1 = breathing_afm(J2=1.0)
    m0 = C.model_from_config(kagome_afm(1.0, 0.06, 0.05, S=2.5, relax=True))
    k = np.random.default_rng(2).uniform(-4, 4, (100, 2))
    ev = lambda m: np.sort(np.linalg.eigvals(np.einsum("ij,...jk->...ik", m["metric"], m["H"](k))).real, -1)
    assert np.allclose(ev(m1), ev(m0), atol=1e-9)


def test_breathing_afm_nonreciprocal_finite_tau():
    """J1 != J2: nonreciprocal magnons and a second-order heat current.  The finite-tau response converges in N
    (the tau^0 series coefficient does not, because of tiny avoided crossings), has the trigonal pattern and is odd
    in the in-plane DMI and in the breathing."""
    m = breathing_afm()
    k = np.random.default_rng(0).uniform(-4, 4, (200, 2))
    from qktmag.engine import _colpa
    e = lambda q: _colpa(m["H"](q), np.diag(m["metric"]))[0][:, :3]
    assert np.max(np.abs(e(k) - e(-k))) > 1e-2
    from qktmag import analysis as AN
    k60, k100 = (AN.second_order_exact(QKTGrid(m, N=N), 1.0, 5.0) for N in (60, 100))
    assert abs(k60[0, 0, 0] / k100[0, 0, 0] - 1) < 1e-4
    x = k100[0, 0, 0]
    assert abs(x) > 0.1
    assert np.isclose(k100[0, 1, 1], -x, rtol=1e-6) and np.isclose(k100[1, 0, 1], -x, rtol=1e-6)
    for other in (breathing_afm(Dp=-0.05), breathing_afm(d1=1.1)):
        assert np.isclose(AN.second_order_exact(QKTGrid(other, N=60), 1.0, 5.0)[0, 0, 0], -k60[0, 0, 0], rtol=1e-6)
