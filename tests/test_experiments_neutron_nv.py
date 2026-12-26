"""Fast tests of the virtual experiments neutron.py (LSWT dynamical structure factor, neutron intensity) and
nv_relaxometry.py (NV-centre T1 relaxometry): closed forms, sum rules, detailed balance, scaling laws."""
import numpy as np
import pytest

from qinetic import config as C
from qinetic.experiments import neutron as NE
from qinetic.experiments import nv_relaxometry as NV

S3 = np.sqrt(3.0)


# ------------------------------------------------------------------ models
def square_afm(S=0.5):
    return C.model_from_config({"model": {"S": S, "bdg": True},
                                "lattice": {"type": "square_neel", "spins": [1, -1]},
                                "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}]})


def triangular_120(S=0.5):
    """sqrt3 x sqrt3 cell, ordering vector K = (4 pi/3, 0): spin angle K.r at the sites (0, 240, 120 degrees)."""
    return C.model_from_config({"model": {"S": S},
                                "lattice": {"a1": [1.5, S3 / 2], "a2": [0.0, S3],
                                            "sites": [[0, 0], [1, 0], [0.5, S3 / 2]],
                                            "angles": [[90, 0], [90, 240], [90, 120]]},
                                "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}]})


def honeycomb_fm(S=1.0, J=1.0, Bz=0.0, a=1.0):
    return C.model_from_config({"model": {"S": S, "bdg": True},
                                "lattice": {"type": "honeycomb", "a": a, "spins": [1, 1]},
                                "interaction": [{"type": "heisenberg", "J": -J, "shell": 1}],
                                "field": {"Bz": Bz}})


def gamma_tri(q):
    return (np.cos(q[:, 0]) + 2 * np.cos(q[:, 0] / 2) * np.cos(S3 * q[:, 1] / 2)) / 3


def _weight_at(md, i, E, a, b, tol=1e-8):
    sel = np.abs(md.energies[i] - E) < tol
    return md.weights[i][sel][:, a, b].real.sum()


RNG = np.random.default_rng(7)
QS = RNG.uniform(-4, 4, (30, 2))


# ------------------------------------------------------------------ neutron: closed forms
def test_square_afm_lswt_closed_form():
    """eps = 4JS sqrt(1 - g^2), S^xx = S^yy = (S/2) sqrt((1 - g)/(1 + g)), S^zz = 0 (one magnon), g = (cos qx + cos qy)/2."""
    S = 0.5
    md = NE.lswt_modes(square_afm(S), QS)
    g = 0.5 * (np.cos(QS[:, 0]) + np.cos(QS[:, 1]))
    eps = 4 * S * np.sqrt(1 - g ** 2)
    assert np.abs(np.sort(md.energies[:, :2], 1) - eps[:, None]).max() < 1e-12
    ref = 0.5 * S * np.sqrt((1 - g) / (1 + g))
    for a in (0, 1):
        assert np.abs(md.weights[..., a, a].real.sum(1) - ref).max() < 1e-12
    assert np.abs(md.weights[..., 2, 2]).max() < 1e-14


def test_triangular_120_lswt_closed_form():
    """Non-collinear: eps = 3JS sqrt((1 - g)(1 + 2g)); out of plane S^zz = (S/2) sqrt((1 - g)/(1 + 2g)) at q;
    in plane S^xx + S^yy = (1/2)[S_perp(q + K) + S_perp(q - K)], S_perp = (S/2) sqrt((1 + 2g)/(1 - g))."""
    S = 0.5
    md = NE.lswt_modes(triangular_120(S), QS)
    K = np.array([4 * np.pi / 3, 0.0])
    eps = lambda k: 3 * S * np.sqrt((1 - gamma_tri(k)) * (1 + 2 * gamma_tri(k)))
    ref_E = np.sort(np.stack([eps(QS), eps(QS + K), eps(QS - K)], 1), 1)
    assert np.abs(np.sort(md.energies[:, :3], 1) - ref_E).max() < 1e-12
    g = gamma_tri(QS)
    zz = np.array([_weight_at(md, i, eps(QS[i:i + 1])[0], 2, 2) for i in range(len(QS))])
    assert np.abs(zz - 0.5 * S * np.sqrt((1 - g) / (1 + 2 * g))).max() < 1e-12
    sp = lambda k: 0.5 * S * np.sqrt((1 + 2 * gamma_tri(k)) / (1 - gamma_tri(k)))
    ip = (md.weights[..., 0, 0] + md.weights[..., 1, 1]).real.sum(1)
    assert np.abs(ip - 0.5 * (sp(QS + K) + sp(QS - K))).max() < 1e-12


def test_honeycomb_fm_intensities():
    """S^xx + S^yy = (S/2)(1 -+ Re f/|f|) on the acoustic/optical band, f = sum_delta e^{i q.delta}, eps = JS(3 -+ |f|)."""
    S = 1.0
    m = honeycomb_fm(S)
    md = NE.lswt_modes(m, QS)
    r = m["lattice"].sites
    delta = [d[4] for d in m["lattice"].shell(1) if d[0] == 0]
    f = sum(np.exp(1j * QS @ d) for d in delta)
    for sgn, k in ((+1, 1), (-1, 0)):                      # particles ordered by decreasing energy
        E = S * (3 - sgn * np.abs(f))
        assert np.abs(md.energies[:, k] - E).max() < 1e-12
        w = (md.weights[:, k, 0, 0] + md.weights[:, k, 1, 1]).real
        assert np.abs(w - 0.5 * S * (1 + sgn * f.real / np.abs(f))).max() < 1e-12
    assert r.shape == (2, 2)


def test_fm_single_mode_weight_2S():
    """Ferromagnet (one site per cell): S^{-+} = 2S delta(omega - eps_q) at T = 0, S^{+-} = 0 (spins along +z)."""
    S = 1.5
    m = C.model_from_config({"model": {"S": S, "bdg": True}, "lattice": {"type": "triangular", "spins": [1]},
                             "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}], "field": {"Bz": 0.1}})
    md = NE.lswt_modes(m, QS)
    W = md.weights[:, 0]
    sxx, syy, sxy, syx = W[:, 0, 0], W[:, 1, 1], W[:, 0, 1], W[:, 1, 0]
    a = sxx + syy - 1j * (sxy - syx)
    b = sxx + syy + 1j * (sxy - syx)
    assert np.allclose(a, 2 * S, atol=1e-12) and np.allclose(b, 0, atol=1e-12)
    assert np.abs(md.weights[:, 1]).max() < 1e-14                 # no annihilation at T = 0


# ------------------------------------------------------------------ neutron: sum rules, detailed balance
@pytest.mark.parametrize("builder,M", [(square_afm, 2), (triangular_120, 3)])
@pytest.mark.parametrize("T", [0.0, 0.3])
def test_one_magnon_total_moment_sum_rule(builder, M, T):
    """sum_b int d omega S^bb, averaged over an extended zone, = S (1 + 2 <a^dag a>), at T = 0 and T > 0."""
    m = builder()
    q = NE.extended_zone_grid(m["lattice"], N=18, M=M)
    S = m["classical"]["S"]
    assert NE.one_magnon_total_weight(m, q, T) == pytest.approx(S * (1 + 2 * NE.mean_occupation(m, q, T)), abs=1e-12)


def test_moment_reductions_lswt():
    """Zero-point reductions Delta S: square lattice 0.1966 (Anderson 1952), triangular 0.261 (Chubukov et al. 1994)."""
    m = square_afm()
    assert NE.mean_occupation(m, NE.extended_zone_grid(m["lattice"], N=120, M=2)) == pytest.approx(0.1966, abs=3e-3)
    m = triangular_120()
    assert NE.mean_occupation(m, NE.extended_zone_grid(m["lattice"], N=60, M=3)) == pytest.approx(0.261, abs=6e-3)


@pytest.mark.parametrize("builder", [square_afm, triangular_120, honeycomb_fm])
def test_first_moment_identity(builder):
    """int omega [S^aa(q) + S^aa(-q)] d omega = (S/2n) u^dag eta H eta u, for each Cartesian a."""
    m = builder()
    for a in range(3):
        lhs, rhs = NE.first_moment(m, QS, a)
        assert np.abs(lhs - rhs).max() < 1e-12 * max(1.0, np.abs(rhs).max())


def test_detailed_balance():
    """S^aa(-q, -omega) = exp(-omega/T) S^aa(q, omega), mode by mode (non-collinear order)."""
    m, T = triangular_120(), 0.4
    mp, mm = NE.lswt_modes(m, QS, T), NE.lswt_modes(m, -QS, T)
    for i in range(len(QS)):
        for k in range(3):
            E = mp.energies[i, k]
            for a in range(3):
                assert _weight_at(mm, i, -E, a, a) == pytest.approx(np.exp(-E / T) * _weight_at(mp, i, E, a, a),
                                                                     abs=1e-12)


def test_broadened_structure_factor_and_intensity():
    """The broadened S integrates to the mode weights; detailed balance exact with thermal = 'omega';
    polarization factor removes the component along Q; form factor F(0) = A + B + C + D."""
    m = square_afm()
    q = np.array([[0.4, 1.1]])
    om = np.linspace(-6, 6, 24001)
    Sab = NE.structure_factor(m, q, om, T=0.5, fwhm=0.05)
    md = NE.lswt_modes(m, q, 0.5)
    assert np.sum(Sab[0, :, 0, 0].real) * (om[1] - om[0]) == pytest.approx(md.weights[0, :, 0, 0].real.sum(), rel=1e-3)
    Sw = NE.structure_factor(m, q, om, T=0.5, fwhm=0.05, shape="lorentzian", thermal="omega")
    Sm = NE.structure_factor(m, -q, -om, T=0.5, fwhm=0.05, shape="lorentzian", thermal="omega")
    sel = np.abs(om) > 0.1
    assert np.allclose(Sm[0, sel, 0, 0].real, np.exp(-om[sel] / 0.5) * Sw[0, sel, 0, 0].real, rtol=1e-8, atol=1e-14)
    P = NE.polarization_factor([[0.0, 0.0, 2.0], [1.0, 0.0, 0.0]])
    assert np.allclose(P[0], np.diag([1, 1, 0])) and np.allclose(P[1], np.diag([0, 1, 1]))
    assert np.allclose(NE.polarization_factor([[0.0, 1.0]])[0], np.diag([1, 0, 1]))
    A, a, B, b, Cc, c, D = NE.FORM_FACTOR_J0["Mn2+"]
    assert NE.form_factor([0.0], "Mn2+")[0] == pytest.approx(A + B + Cc + D)
    I = NE.intensity(m, [[0.4, 1.1, 0.0]], [2.0], T=0.0, fwhm=0.1, ion="Cu2+")
    assert I.shape == (1, 1) and I[0, 0] > 0


def test_path_and_cut_shapes():
    m = square_afm()
    x, ticks, om, I = NE.spectrum_along_path(m, [[0.1, 0.1], [np.pi, 0.0], [np.pi, np.pi]], np.linspace(0, 3, 7), n=5)
    assert I.shape == (11, 7) and len(ticks) == 3
    cut = NE.constant_energy_cut(m, 1.5, np.linspace(-3, 3, 5) + 0.01, np.linspace(-3, 3, 4) + 0.01, fwhm=0.2)
    assert cut.shape == (5, 4) and np.all(cut >= 0)


def test_requires_bdg_model():
    m = C.model_from_config({"model": {"S": 0.5}, "lattice": {"type": "square_neel", "spins": [1, -1]},
                             "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}]})
    with pytest.raises(ValueError):
        NE.lswt_modes(m, QS)


# ------------------------------------------------------------------ NV relaxometry
def test_dipolar_kernel_point_dipole():
    """-(mu0/2) int d^2q/(2pi)^2 e^{-qh} K(q) m = (mu0/4pi)(3 z (z.m) - m)/h^3 at height h above a dipole."""
    h = 1e-8
    pts, qn, w = NV.polar_grid(40 / h, 4000, 32)
    K = NV.dipolar_kernel(pts)
    for m in (np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])):
        B = -(NV.MU0 / 2) * np.einsum("m,mab,b->a", w * np.exp(-qn * h), K, m).real
        ref = NV.MU0 / (4 * np.pi) * (3 * np.array([0, 0, 1.0]) * m[2] - m) / h ** 3
        assert np.allclose(B, ref, rtol=1e-6, atol=1e-9 * np.abs(ref).max())


def test_nv_h4_law_for_white_spectrum():
    """q-independent spectral density: N_zz = 2 pi n (mu0 g muB/2)^2 s int q^3 e^{-2qh} dq / (2 pi) = ... 3/(8 h^4)."""
    s, n_s = 1e-12, 1e18
    spec = lambda q, w: np.broadcast_to(s * np.eye(3), (len(q), 3, 3)).astype(complex)
    for h in (5e-9, 10e-9, 20e-9):
        N = NV.field_noise(spec, h, 1.0, n_s, nq=3000, ntheta=16)
        # (K K^dag)_zz = q^2 + q^2 (|i qx|^2 + |i qy|^2)/q^2 ... = 2 q^2 ; int d^2q/(2pi)^2 2q^2 e^{-2qh} = 3/(8 pi h^4)
        ref = 2 * np.pi * n_s * (NV.MU0 * 2 * NV.MU_B / 2) ** 2 * s * 3 / (8 * np.pi * h ** 4)
        assert N[2, 2].real == pytest.approx(ref, rel=1e-5)


def test_nv_field_noise_parseval_real_space():
    """Uncorrelated spins (white S): the q-space noise equals the real-space dipole sum n_s int d^2rho |D_z.|^2."""
    from scipy.integrate import quad
    h, s, n_s = 1e-8, 1.0, 1.0
    spec = lambda q, w: np.broadcast_to(s * np.eye(3), (len(q), 3, 3)).astype(complex)
    Nq = NV.field_noise(spec, h, 1.0, n_s, g_s=1.0, nq=3000, ntheta=16)[2, 2].real
    f = lambda p: 2 * np.pi * p * ((3 - (p * p + 1)) ** 2 + 9 * p * p) / (p * p + 1) ** 5     # rho = p h
    real = (NV.MU0 / (4 * np.pi)) ** 2 * NV.MU_B ** 2 * quad(f, 0, np.inf)[0] / h ** 4
    assert Nq == pytest.approx(2 * np.pi * n_s * s * real, rel=1e-5)     # 2 pi: S = c~(omega) / (2 pi)


def _fm_case(h, dE, T, S=1.5, J=1.0, a=4.0, f=3.0e9):
    E = NV.HBAR * 2 * np.pi * f / NV.MEV
    m = honeycomb_fm(S, J, E - dE, a)
    r = NV.relaxation_rate(m, h, f, T, linewidth=dE / 50, nq=400, ntheta=8)
    A = J * S * 0.75 * a ** 2 * NV.MEV / NV.HBAR * 1e-20                 # eps = Delta + A q^2 (rad/s m^2)
    om, omD = 2 * np.pi * f, (E - dE) * NV.MEV / NV.HBAR
    ns = 2 / (m["lattice"].cell_area * 1e-20)
    qw = np.sqrt((om - omD) / A)
    x = NV.HBAR * om / (2 * NV.K_B * T)
    ana = (NV.GAMMA_NV ** 2 * NV.MU0 ** 2 * 4 * NV.MU_B ** 2 * ns * S * (om - omD) / np.tanh(x)
           * np.exp(-2 * qw * h) / (64 * A ** 2))
    return r, ana, qw


def test_nv_ferromagnet_closed_form_and_height_law():
    """Quadratic FM band, NV axis z: Gamma = gamma^2 mu0^2 g^2 muB^2 n S (omega - omega_gap) coth(hw/2kT)
    e^{-2 q_w h} / (64 A^2), i.e. the omega coth(omega/2T) e^{-2 q_w d} form of Chatterjee et al. Eq. (16)."""
    for h in (20e-9, 40e-9):
        r, ana, qw = _fm_case(h, 2e-4, 4.0)
        assert r[1]["gamma"] / ana == pytest.approx(1.0, abs=1e-2)
        assert r[-1]["gamma"] == pytest.approx(r[1]["gamma"], rel=1e-10)          # z axis, U(1) FM: not chiral
    r1, _, qw = _fm_case(20e-9, 2e-4, 4.0)
    r2, _, _ = _fm_case(40e-9, 2e-4, 4.0)
    assert r2[1]["gamma"] / r1[1]["gamma"] == pytest.approx(np.exp(-2 * qw * 20e-9), rel=2e-2)


def test_nv_detailed_balance_and_chemical_potential():
    """Gamma_abs / Gamma_em = exp(-hw/kT); with a magnon chemical potential mu, Du et al. Eq. (2):
    mu = hbar omega (1 - Gamma(0)/Gamma(mu)) in the Rayleigh-Jeans regime (room temperature)."""
    f, dE = 3.0e9, 2e-4
    E = NV.HBAR * 2 * np.pi * f / NV.MEV
    m = honeycomb_fm(1.5, 1.0, E - dE, 4.0)
    kw = dict(linewidth=dE / 50, nq=300, ntheta=8)
    r = NV.relaxation_rate(m, 20e-9, f, 0.1, **kw)[1]
    assert r["absorption"] / r["emission"] == pytest.approx(np.exp(-NV.HBAR * 2 * np.pi * f / (NV.K_B * 0.1)), rel=1e-6)
    g0 = NV.relaxation_rate(m, 20e-9, f, 300.0, **kw)[1]["gamma"]
    for mu in (0.3 * (E - dE), 0.9 * (E - dE)):
        gm = NV.relaxation_rate(m, 20e-9, f, 300.0, mu=mu, **kw)[1]["gamma"]
        assert E * (1 - g0 / gm) == pytest.approx(mu, rel=1e-4)


def test_nv_frequencies():
    fm, fp = NV.nv_frequencies(0.01)
    assert fp - fm == pytest.approx(2 * 2.0028 * NV.MU_B * 0.01 / (2 * np.pi * NV.HBAR))
    assert 0.5 * (fp + fm) == pytest.approx(NV.D_NV)
