"""Fast tests of qinetic.experiments.photocurrent_detection (seconds): field conversion, polarization selection
rules from symmetry, linear scaling with intensity, the Pt detector and its limits, magnon transport to a contact,
THz emission."""
import numpy as np
import pytest

from qinetic import QKTGrid, config as C
from qinetic.experiments import photocurrent_detection as PD

S3 = np.sqrt(3.0)


def _trap(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def breathing_kagome(delta, eta=2.0, J=1.0, D=0.3, Bz=0.2):
    """Breathing kagome FM (Wang, Zhu and Su, arXiv:2307.10882): intracell bonds (1 + delta), J+ = (1 - sqrt3 eta delta) J;
    a field Bz gaps the Goldstone mode so that the unshifted (C3-symmetric) grid can be used."""
    d1 = 1 + delta
    c = {"model": {"name": "breathing kagome FM", "S": 1.0},
         "lattice": {"a1": [2.0, 0.0], "a2": [1.0, S3], "sites": [[0, 0], [d1, 0], [d1 / 2, d1 * S3 / 2]],
                     "spins": [1, 1, 1]},
         "interaction": [], "field": {"Bz": Bz}}
    if abs(delta) < 1e-12:
        c["interaction"] += [dict(type="heisenberg", J=-J, shell=1), dict(type="dmi", D=D, shell=1)]
    else:
        f = S3 * eta * delta
        up, dn = (2, 1) if delta > 0 else (1, 2)
        c["interaction"] += [dict(type="heisenberg", J=-(1 - f) * J, shell=up), dict(type="heisenberg", J=-(1 + f) * J, shell=dn),
                             dict(type="dmi", D=(1 - f) * D, shell=up), dict(type="dmi", D=(1 + f) * D, shell=dn)]
    return C.model_from_config(c)


@pytest.fixture(scope="module")
def grid_breathing():
    return QKTGrid(breathing_kagome(0.03), N=24, shift=0.0)


# ------------------------------------------------------------------ light field
def test_field_amplitude_conventions():
    I = 1e9
    aE = PD.field_amplitude(I)
    assert np.isclose(PD.intensity_from_amplitude(aE), I)
    # a linear wave E0 cos wt has I = c eps0 E0^2 / 2 and E0 = 2 a_E
    E0 = 2 * aE
    assert np.isclose(PD.C_LIGHT * PD.EPS0 * E0 ** 2 / 2, I)
    assert np.isclose(PD.magnetic_amplitude(aE, n=2.0), 2 * aE / PD.C_LIGHT)
    # gaussian pulse: the fluence is the integral of I(t)
    F, fw = 1e-3 * 1e4, 1e-12                                   # 1 mJ/cm^2, 1 ps
    Ip = PD.peak_intensity(F, fw)
    t = np.linspace(-5 * fw, 5 * fw, 20001)
    assert np.isclose(_trap(Ip * np.exp(-4 * np.log(2) * t ** 2 / fw ** 2), t), F, rtol=1e-8)


def test_ac_coupling_constants():
    """lambda = g mu_B / (hbar c^2) = 1.957e-6 m^-1 per V/m (g = 2); the AC vertex is E_u L_u / (hbar c) of a Zeeman
    vertex of the same wave (~ v_magnon / c)."""
    cp = PD.Coupling("ac")
    assert np.isclose(cp.code_amplitude(1.0, 1.0, 1e10) / 1.0, 2 * PD.MU_B / (PD.HBAR * PD.C_LIGHT ** 2))
    r = PD.ac_to_zeeman_ratio(1.0, 3.5)
    aE = 1e6
    ac = cp.code_amplitude(aE, 1.0, 3.5)                         # A L_u, times E_u = 1 meV -> vertex energy / E_u
    ze = PD.Coupling("zeeman").code_amplitude(aE, 1.0, 3.5)      # g mu_B B / E_u
    assert np.isclose(ac / ze, r) and 1e-7 < r < 1e-5
    # the AC polarization is E x z: x -> -y, y -> x, helicity kept up to a phase
    assert np.allclose(cp.engine_pol([1, 0]), [0, -1]) and np.allclose(cp.engine_pol([0, 1]), [1, 0])
    sp = cp.engine_pol(PD.circular(+1))
    assert np.isclose(abs(np.vdot(PD.circular(+1), sp)), 1.0)


# ------------------------------------------------------------------ selection rules
def test_polarization_decomposition_is_exact(grid_breathing):
    """J(theta) and J(h) from four engine calls equal direct calls at any angle / helicity."""
    g, cp = grid_breathing, PD.Coupling("ac")
    r = PD.polarization_response(g, 3.0, 1.0, 0.2, cp)["total"]
    for th in (0.3, 1.1, 2.5):
        d = PD.bulk_photocurrent(g, 3.0, PD.linear(th), 1.0, 0.2, cp)["total"]
        assert np.allclose(d, PD.current_vs_angle(r, th), atol=1e-12)
    d = PD.bulk_photocurrent(g, 3.0, PD.circular(-1), 1.0, 0.2, cp)["total"]
    assert np.allclose(d, r["L0"] - r["C"], atol=1e-12)


def test_selection_rules_c3_and_inversion(grid_breathing):
    """Breathing kagome (C3, no inversion): only the trefoil survives, J(theta) ~ cos/sin 2 theta with zero mean,
    no helicity-odd current, and |J| independent of the angle of the in-plane current (L2c_x = -L2s_y,
    L2s_x = L2c_y).  Undistorted kagome (inversion): everything vanishes."""
    r = PD.polarization_response(grid_breathing, 3.0, 1.0, 0.2, PD.Coupling("ac"))["total"]
    s = np.abs(r["L2c"]).max()
    assert s > 1e-3
    assert np.abs(r["L0"]).max() < 1e-10 * s and np.abs(r["C"]).max() < 1e-10 * s
    assert np.isclose(r["L2c"][0], -r["L2s"][1], atol=1e-10 * s) and np.isclose(r["L2s"][0], r["L2c"][1], atol=1e-10 * s)
    g0 = QKTGrid(breathing_kagome(0.0), N=24, shift=0.0)
    r0 = PD.polarization_response(g0, 3.0, 1.0, 0.2, PD.Coupling("ac"))["total"]
    assert max(np.abs(v).max() for v in r0.values()) < 1e-10 * s


def test_uniaxial_strain_allows_circular():
    """Breaking C3 (one bond family of the down triangles weakened) allows a polarization-independent part and a
    helicity-odd current."""
    c = {"model": {"name": "x", "S": 1.0},
         "lattice": {"a1": [2.0, 0.0], "a2": [1.0, S3], "sites": [[0, 0], [1.03, 0], [0.515, 1.03 * S3 / 2]],
                     "spins": [1, 1, 1]}, "field": {"Bz": 0.2}}
    f = S3 * 2.0 * 0.03
    c["interaction"] = [dict(type="heisenberg", J=-(1 - f), shell=2), dict(type="heisenberg", J=-(1 + f), shell=1),
                        dict(type="dmi", D=0.3 * (1 - f), shell=2), dict(type="dmi", D=0.3 * (1 + f), shell=1),
                        dict(type="heisenberg", J=0.3, shell=1, direction=[1.0, 0.0])]   # weakens the x bonds
    g = QKTGrid(C.model_from_config(c), N=24, shift=0.0)
    r = PD.polarization_response(g, 3.0, 1.0, 0.2, PD.Coupling("ac"))["total"]
    s = np.abs(r["L2c"]).max()
    assert np.abs(r["L0"]).max() > 0.1 * s and np.abs(r["C"]).max() > 0.1 * s


# ------------------------------------------------------------------ scaling and units
def test_linear_in_intensity(grid_breathing):
    """Spin current, injected current and ISHE voltage are linear in the intensity; absorbance independent of it."""
    J = PD.bulk_photocurrent(grid_breathing, 3.0, PD.linear(0.0), 1.0, 0.2)["total"][0]
    P = PD.bulk_absorption(grid_breathing, 3.0, PD.linear(0.0), 1.0, 0.2)
    smp, cp, pt = PD.Sample(), PD.Coupling("ac"), PD.PtDetector()
    a, b = PD.detect(J, 1e8, smp, cp, pt, P_code=P), PD.detect(J, 3e8, smp, cp, pt, P_code=P)
    for k in ("j2D", "j3D", "j_injected", "V_ISHE", "P_abs"):
        assert np.isclose(b[k], 3 * a[k], rtol=1e-12), k
    assert np.isclose(a["absorbance"], b["absorbance"]) and P > 0
    # spin current per layer: J_code a^2 E_u / L_u
    assert np.isclose(a["j2D"], J * a["amplitude"] ** 2 * PD.MEV / 3.5e-10)


# ------------------------------------------------------------------ Pt detector
def test_pt_detector_limits():
    pt = PD.PtDetector(length=1e-3)
    js = 1e-10                                                                     # J/m^2
    jc = PD.PtDetector(d_N=1e-6).charge_current(js)                               # thick film: theta (2e/hbar) j lambda / d
    assert np.isclose(jc, 0.08 * 2 * PD.E_CHARGE / PD.HBAR * js * 1.4e-9 / 1e-6, rtol=1e-12)
    thin = PD.PtDetector(d_N=1e-12).charge_current(js)                            # thin film: theta (2e/hbar) j / 2
    assert np.isclose(thin, 0.08 * 2 * PD.E_CHARGE / PD.HBAR * js / 2, rtol=1e-6)
    assert PD.PtDetector(normal=(0, 0, 1), spin=(0, 0, 1)).voltage(js) == 0        # n || s: no ISHE
    assert np.isclose(PD.PtDetector(normal=(1, 0, 0), spin=(0, 0, 1), bar=(0, 1, 0)).voltage(js), -pt.voltage(js))
    assert np.isclose(pt.voltage(2 * js), 2 * pt.voltage(js))
    # back-flow: G_eff -> G_s for a weak interface, -> 1 / r_N for a strong one
    weak, strong = PD.PtDetector(g_r=1e10), PD.PtDetector(g_r=1e26)
    assert np.isclose(weak.G_eff, weak.G_s, rtol=1e-6) and np.isclose(strong.G_eff, 1 / strong.r_N, rtol=1e-5)


def test_vaidya_eq4():
    """The detector with back-flow reproduces Eq. (4) of Vaidya et al. (2020) for coherent spin pumping."""
    pt = PD.PtDetector(length=1.0)
    P = 0.018 * (1.76085963e11 * 2e-5) ** 2 / (0.5e-3 ** 2 * 2 * np.pi * 240e9)
    d, l, s, th, gr = 4e-9, 1.4e-9, 4e6, 0.08, 2.86e18
    V = th * (l / d) * PD.HBAR * PD.E_CHARGE * P * gr * np.tanh(d / 2 / l) / (
        PD.H_PLANCK * s + 2 * l * PD.E_CHARGE ** 2 * gr / np.tanh(d / 2 / l))
    assert np.isclose(pt.pumping_voltage(P), V, rtol=1e-12)


def test_magnon_transport_limits():
    j, lam, sig, L = -1.0, 9.4e-6, 3.7e5, 200e-6
    assert PD.edge_injection(j, L, lam, sig, 0.0) == 0
    assert np.isclose(PD.edge_injection(j, L, lam, sig, np.inf), 1.0)
    assert np.isclose(PD.edge_injection(j, L, lam, sig, 1e30), 1.0, rtol=1e-9)
    short = PD.edge_injection(j, 1e-3 * lam, lam, sig, np.inf)
    assert np.isclose(short, 0.5e-6, rtol=1e-5)                                    # (L/lambda)^2 / 2
    # finite-difference solver: side contact equals the closed form; a narrow top strip acts as a side contact
    x = np.linspace(0, 20e-6, 2001)
    r = PD.accumulation_1d(x, j, sig, lam, G_side=(1e12, 0.0))
    assert np.isclose(r["I_side"][0], PD.edge_injection(j, 20e-6, lam, sig, 1e12), rtol=1e-5)
    w, tm, G = 0.05e-6, 10e-9, 1e12
    r2 = PD.accumulation_1d(x, j, sig, lam, G_top=G, t_m=tm, contact=x <= w)
    assert np.isclose(r2["I_top"] / tm, PD.edge_injection(j, 20e-6, lam, sig, G * w / tm), rtol=2e-3)
    assert r["j"][-1] == 0                                                          # free far edge


# ------------------------------------------------------------------ pulses and emission
def test_pulse_and_emission():
    t = np.linspace(-5e-12, 15e-12, 4001)
    I = np.exp(-4 * np.log(2) * t ** 2 / 1e-12 ** 2)
    j_fast = PD.pulse_current(t, I, 1.0, 1.0, tau=1e-16)                           # tau -> 0: instantaneous
    assert np.allclose(j_fast, 2 * I, atol=1e-3)
    j_slow = PD.pulse_current(t, I, 0.0, 1.0, tau=3e-12)                           # a delayed, lowered injection current
    assert j_slow.max() < I.max() and t[np.argmax(j_slow)] > 0
    tail = t > 8e-12
    assert np.allclose(np.log(j_slow[tail][1:] / j_slow[tail][:-1]), -(t[1] - t[0]) / 3e-12, rtol=1e-3)
    pt = PD.PtDetector()
    E1, E2 = PD.emitted_field_pt(1e-10 * I, pt), PD.emitted_field_pt(2e-10 * I, pt)
    assert np.allclose(E2, 2 * E1)
    Em = PD.emitted_field_magnetization_current(t, 1e-20 * I)
    assert abs(_trap(Em, t)) < 1e-6 * np.abs(Em).max() * 1e-12                 # a derivative: no dc area
