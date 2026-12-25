"""
Kondo and Akagi (2022): nonlinear (second order in grad T, linear in tau) magnon spin Nernst effect of the J1-J2
honeycomb Neel antiferromagnet without DMI, qkt-magnons against the closed formulas of the paper (reference.py).

  1. bands and Berry curvature on a grid (J1 S = 0.5 and 1.5, their Fig. 2): k_theirs = sqrt(3) k_ours (same
     orientation), E equal, Omega_ours(band L > 0) = -3 Omega_up;
  2. Fig. 3: the tau^1 spin coefficient alpha^(1)_{y;xx} as a function of J1 (J2 S = 1, kappa S = 0.01, T0 = 0.1):
       raw   : the package coefficient (local current of the kinetic equation, gradient drive);
       trans : raw + d_T G(T), the transport coefficient: G is the package's equilibrium spin-magnetization formula
               evaluated on the tau-linear Drude distribution (per unit -tau d_xT), i.e. the same "local + d_T M"
               correction the package applies at linear order (see transport_correction below);
       ref   : their Eq. (10) (reference.py), converted to our cell and length unit.
     Also the whole tensor (BCD vector structure) and the k-grid convergence (N and 2N/3);
  3. direction of the strain: the strong bond on each of the three bond directions; the BCD vector
     Lambda = (-alpha_{y;xx}, alpha_{x;yy}) must rotate with the bond;
  4. Neel reversal (spins swapped): alpha^(1) must change sign (it is odd under time reversal);
  5. Fig. 5(b): T dependence of I2 for their MnPS3-like parameters (J1 = 2.0 meV, J2 = 1.54 meV, kappa S = 0.0086 meV,
     S = 5/2, D = 0), T0 = 10 ... 100 K.

Conversions (README): their J^S_y/hbar = tau (grad T)^2 K per unit area, with K = C/((2 pi)^2 T0), C the quantity of
Fig. 3; ours j_y = -tau alpha^(1)_{y;xx} (d_xT)^2 per cell, spin in units of -hbar z, so j_ours = -J^S/hbar and
alpha^(1)_{y;xx} / A_cell = sqrt(3) K  (K has the dimension of a length; our length unit is their 1/sqrt(3)).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qktmag import config as C, QKTGrid, responses as R  # noqa: E402
from qktmag.engines.kinetic import band_curvature  # noqa: E402
from qktmag.engines.responses import geometry  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
S3 = np.sqrt(3.0)
KB_MEV = 0.08617333262                       # k_B in meV/K
J2, KAP, T_FIG3 = 1.0, 0.01, 0.1
J1S = np.array([0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1,
                1.2, 1.3, 1.4, 1.5])
N_MAIN, N_CHECK = 300, 200                   # k grids (converged / convergence check)
MNPS3 = dict(S=2.5, J1=2.0, J2=1.54, kapS=0.0086)          # meV (Fig. 5)
TK = np.array([10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
BONDS = {"vertical": [0.0, 1.0], "oblique+": [S3 / 2, 0.5], "oblique-": [-S3 / 2, 0.5]}


def config(J1, J2=J2, kap=KAP, S=1.0, strong="vertical", spins=(-1, 1)):
    """The model of Eq. (11): J2 on the bonds along BONDS[strong], J1 on the two other directions."""
    c = C.load(os.path.join(HERE, "model.toml"))
    c["model"]["S"] = S
    c["lattice"]["spins"] = list(spins)
    weak = [k for k in BONDS if k != strong]
    for it, key, J in zip(c["interaction"], weak + [strong], (J1, J1, J2)):
        it["direction"] = BONDS[key]; it["J"] = J
    c["anisotropy"]["K"] = -kap / S                  # kappa S is the paper's parameter
    return c


def model(*args, **kw):
    c = config(*args, **kw)
    return C.model_from_config(c), c


def transport_correction(g, T):
    """d_T G(T): G is the equilibrium spin-magnetization formula of the package (responses.magnetization:
    sum_n [s rho m_n - Omega_n q_n int_E^inf rho]) with the occupation replaced by the tau-linear Drude distribution
    per unit (-tau d_xT), rho -> v_x d_T rho, so int_E^inf rho -> v_x c1(rho)  (Eq. 6 of the paper).
    Analytic T derivatives:  d_T rho = rho(1+rho) x/T,  d_T^2 rho = rho(1+rho)(x/T^2)[(1+2rho)x - 2],
    d_T c1(rho) = rho(1+rho) x^2 / T,  x = E/T.  Per cell, in the package's spin convention.
    alpha^(1)_trans,y;xx = alpha^(1)_y;xx + d_T G."""
    L, Om, _ = geometry(g)
    s = np.sign(L); e = np.abs(L)
    Lm, Ln = L[..., :, None], L[..., None, :]
    Qt = g.to_qp(np.broadcast_to(g.Q, g.K.shape).astype(complex))
    q = -np.real(np.diagonal(Qt, axis1=-2, axis2=-1))                 # spin charge of each band
    m_self = np.sum(0.5 * q[..., None, :] * (Ln - Lm) * Om, -1)        # self-rotation spin moment
    Om_n = np.sum(Om, -1)
    vx = np.real(np.diagonal(g.to_qp(g.V[0]), axis1=-2, axis2=-1))
    x = e / T
    rho = 1.0 / np.expm1(x)
    d2rho = rho * (1 + rho) * (x / T ** 2) * ((1 + 2 * rho) * x - 2)
    dc1 = rho * (1 + rho) * x ** 2 / T
    w = g.meas * g.cell_area * g.nambu
    d_self = float(np.sum(s * vx * d2rho * m_self)) * w
    d_berry = float(np.sum(-Om_n * q * vx * dc1)) * w
    return d_self + d_berry, d_self, d_berry


def tau1_spin(J1, T, N, **kw):
    """Package tau^1 spin tensor per cell (raw), and the transport correction of alpha_{y;xx}."""
    m, _ = model(J1, **kw)
    g = QKTGrid(m, N=N, shift=0.5)
    a1 = R.second_order(g, T, "spin", "gradient", tau1_magnetization=False)       # local current; corr added below
    corr, d_self, d_berry = transport_correction(g, T)
    return dict(a1=a1[1], a2max=np.abs(a1[2]).max(), a0max=np.abs(a1[0]).max(), corr=corr, d_self=d_self,
                d_berry=d_berry, A=g.cell_area)


def to_C(alpha_per_cell, A, T0):
    """Our alpha_{y;xx} per cell -> the quantity C of their Fig. 3 (their k units): C = (2 pi)^2 T0 K."""
    return alpha_per_cell / A / S3 * (2 * np.pi) ** 2 * T0


def band_check(J1, N=90):
    m, _ = model(J1)
    g = QKTGrid(m, N=N, shift=0.37)
    kt = S3 * g.k.reshape(-1, 2)
    E = REF.energy(kt[:, 0], kt[:, 1], J1, J2, KAP)
    L = g.L.reshape(-1, 2); Om = band_curvature(g).reshape(-1, 2)
    band = max(np.abs(L[:, 0] - E).max(), np.abs(-L[:, 1] - E).max())
    curv = np.abs(Om[:, 0] + 3 * REF.omega_up(kt[:, 0], kt[:, 1], J1, J2, KAP)).max()
    return band, curv, np.abs(Om[:, 0]).max()


def main():
    t0 = time.time(); out = {"J1": J1S, "TK": TK}
    for J1 in (0.5, 1.5):                                             # 1. bands and curvature
        b, c, cm = band_check(J1)
        out[f"band_err_J{J1}"] = b; out[f"curv_err_J{J1}"] = c; out[f"curv_max_J{J1}"] = cm
        print(f"J1={J1}: band error {b:.1e}, curvature error {c:.1e} (max {cm:.2f})", flush=True)

    raw, trans, ref, ref_lit, conv, tens, other = [], [], [], [], [], [], []      # 2. Fig. 3
    for J1 in J1S:
        r = tau1_spin(J1, T_FIG3, N_MAIN)
        rc = tau1_spin(J1, T_FIG3, N_CHECK)
        a = r["a1"]
        raw.append(to_C(a[1, 0, 0], r["A"], T_FIG3))
        trans.append(to_C(a[1, 0, 0] + r["corr"], r["A"], T_FIG3))
        conv.append(to_C(rc["a1"][1, 0, 0] + rc["corr"], rc["A"], T_FIG3))
        ref.append(REF.C_fig3(T_FIG3, J1, J2, KAP, N=N_MAIN, form="parts"))
        ref_lit.append(REF.C_fig3(T_FIG3, J1, J2, KAP, N=600, form="literal"))
        tens.append(a / r["A"]); other.append(max(r["a2max"], r["a0max"]) / r["A"])
        print(f"J1={J1:.2f}: C raw {raw[-1]:+.6e}  trans {trans[-1]:+.6e}  ref {ref[-1]:+.6e}  ref(literal, N=600)"
              f" {ref_lit[-1]:+.6e}  ratio {trans[-1]/ref[-1] if ref[-1] else np.nan:.8f}  |a2|,|a0| "
              f"{r['a2max']:.1e},{r['a0max']:.1e}  ({time.time()-t0:.0f} s)", flush=True)
    out.update(C_raw=np.array(raw), C_trans=np.array(trans), C_ref=np.array(ref), C_ref_literal=np.array(ref_lit),
               C_trans_Ncheck=np.array(conv), tensor=np.array(tens),
               tau2_tau0_max=np.array(other))

    lam = {}                                                          # 3. strain direction
    for key in BONDS:
        r = tau1_spin(0.5, 0.3, N_CHECK, strong=key)
        a = r["a1"] / r["A"]
        lam[key] = a
        out[f"tensor_strong_{key}"] = a
        print(f"strong bond {key}: Lambda = ({-a[1,0,0]:+.6e}, {a[0,1,1]:+.6e})", flush=True)

    r_up = tau1_spin(0.5, 0.3, N_CHECK)                               # 4. Neel reversal
    r_dn = tau1_spin(0.5, 0.3, N_CHECK, spins=(1, -1))
    out["neel_a1"] = r_up["a1"] / r_up["A"]; out["neel_a1_reversed"] = r_dn["a1"] / r_dn["A"]
    out["neel_corr"] = np.array([r_up["corr"], r_dn["corr"]])

    I2o, I2r = [], []                                                 # 5. Fig. 5(b)
    p = MNPS3
    for T in TK:
        T0 = KB_MEV * T
        r = tau1_spin(p["J1"], T0, N_MAIN, J2=p["J2"], kap=p["kapS"], S=p["S"])
        I2o.append(to_C(r["a1"][1, 0, 0] + r["corr"], r["A"], T0) / T)
        I2r.append(REF.C_fig3(T0, p["J1"] * p["S"], p["J2"] * p["S"], p["kapS"], N=N_MAIN, form="parts") / T)
        print(f"T0={T:.0f} K: I2 ours {I2o[-1]:.6e}  ref {I2r[-1]:.6e}  ({time.time()-t0:.0f} s)", flush=True)
    out.update(I2_ours=np.array(I2o), I2_ref=np.array(I2r))

    common.save(__file__, out, dict(model=config(0.5), J1=J1S, T_fig3=T_FIG3, J2=J2, kappa=KAP, N=N_MAIN,
                                     N_check=N_CHECK, mnps3=MNPS3, TK=TK, k_map="k_theirs = sqrt(3) k_ours",
                                     coefficient="C = (2 pi)^2 T0 alpha_{y;xx} / (A_cell sqrt3), transport = raw + d_T G"))
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
