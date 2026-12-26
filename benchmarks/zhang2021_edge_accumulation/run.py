"""
Virtual edge-accumulation experiment (set-up 3, qinetic.experiments.edge_accumulation) against Zhang and Cheng,
Phys. Rev. Applied 16, 034035 (2021), and a prediction for MnPS3 with the coefficients of the engine.

  1. ISHE voltage with identical metal contacts on both edges, vs w/lambda_m and d/lambda_e (their Fig. 2, eta_m =
     eta_e = 16 and a grid of other values), against Eq. (5); the ballistic limit and Eq. (6);
  2. open-edge profile for w = 5 lambda_m (their Fig. 3) against Eq. (8);
  3. the edge spin density with the numbers of their text (order of magnitude 1e13 ... 1e14 hbar/m^2);
  4. MnPS3 (Cheng et al. parameters, D2 = 0.21 and 0.3 meV): alpha^s_xy(T), sigma_m, chi from the engine; edge spin
     density and ISHE voltage of side Pt contacts for a gradient of 1 K/mm, T = 3 ... 75 K; the temperature of the
     sign change, to be set against the low-temperature sign change of the Pt voltage of Shiomi et al. (PRB 96,
     134425 (2017)), which they relate to D2 ~ 0.3 meV through Cheng et al.

Mapping to Zhang and Cheng (README): they split up and down magnons, each with the same G and D; for the total spin
rho_s = rho_up - rho_dn the source is 2 sigma d_xT and the lead enters with 2 eta_e.  Here a single spin chemical
potential mu (s = chi mu), source alpha_xy d_xT, and the contact impedance with eta_e(here) = G_s lambda_e /
sigma_e.  So eta_m(here) = eta_m, eta_e(here) = 2 eta_e(theirs), alpha_xy d_xT = -2 sigma d_xT, and
    V(here) = V_Eq5 x  S theta l / (e G_s lambda_e),     S = alpha_xy d_xT.
"""
import copy
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qinetic import config as C, QKTGrid  # noqa: E402
from qinetic.analysis.tools import MEV, KB, HBAR  # noqa: E402
from qinetic.experiments import edge_accumulation as E  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = C.load(os.path.join(HERE, "model.toml"))
ETA = [(16.0, 16.0), (1.0, 1.0), (16.0, 0.5), (0.3, 8.0)]
WL = np.geomspace(1e-2, 1e2, 41)
DL = np.geomspace(5e-2, 20.0, 41)
ENERGY_MEV, LENGTH_A, LAYER_A = 1.0, 3.5, 6.5
TAU_PS = 5.0                       # momentum relaxation time of the magnons (ps): sets D
LAMBDA_M = 1e-6                    # magnon spin diffusion length (m), Zhang and Cheng
G_ZC = 1000.0                      # interface conductance in their units (m/s): G_s = G_ZC chi
PT = dict(thickness=55e-9, lambda_e=1.5e-9, sigma_c=5e6, theta_SH=0.1, length=4e-3)   # Shiomi et al.: 55 nm, 4 mm
WIDTH, DXT = 1e-3, 1e3             # bar width (m), gradient 1 K/mm
TK = np.geomspace(3.0, 75.0, 25)
D2S = (0.21, 0.3)
N_MAIN = 150


# ------------------------------------------------------------------ dimensionless set-up of Zhang and Cheng
def zc_setup(eta_m, eta_e, d_le, lam_e=1e-3):
    """lambda_m = sigma_m = chi = 1 (so D = tau_s = 1), source S = alpha d_xT = 1, theta = l = 1;
    contact with G_s = eta_m and sigma_e = G_s lambda_e / (2 eta_e)  (eta_e(here) = 2 eta_e(theirs))."""
    mag = E.MagnonSpinTransport(alpha_xy=1.0, sigma_m=1.0, chi=1.0, tau_s=1.0)
    sig_e = eta_m * lam_e / (2 * eta_e)
    ct = E.MetalContact(G_s=eta_m, thickness=d_le * lam_e, lambda_e=lam_e, sigma_c=4 * E.E_CHARGE ** 2 * sig_e,
                        theta_SH=1.0, length=1.0)
    return mag, ct


def V_here_in_zc_units(w_l, d_le, eta_m, eta_e):
    """Our voltage divided by S theta l/(e G_s lambda_e): equals V_Eq5 (in the unit of their Fig. 2)."""
    mag, ct = zc_setup(eta_m, eta_e, d_le)
    r = E.solve(mag, w_l * mag.length, 1.0, ct, ct)
    return r.V_top / (1.0 * ct.theta_SH * ct.length / (E.E_CHARGE * ct.G_s * ct.lambda_e))


def profile_here(w_l, y_l):
    """Open-edge profile in the unit S lambda_m / D (= -2 d_xT sigma lambda_m/D_m)."""
    mag = E.MagnonSpinTransport(alpha_xy=1.0, sigma_m=1.0, chi=1.0, tau_s=1.0)
    return E.solve(mag, w_l, 1.0).spin_density(np.asarray(y_l))


def edge_density_here(dxT, sigma_kB_hbar=2.5e-2, lam=1e-6, tau=10e-9):
    """Edge spin density per layer (hbar/m^2) from the module, with sheet coefficients: alpha = 2 sigma (both
    species), D = lambda^2/tau, w >> lambda."""
    D = lam ** 2 / tau
    mag = E.MagnonSpinTransport.from_length(alpha_xy=2 * sigma_kB_hbar * KB / HBAR, sigma_m=D, chi=1.0, length=lam)
    return abs(E.solve(mag, 50 * lam, dxT).spin_density(25 * lam))


# ------------------------------------------------------------------ MnPS3 with the engine
def config(D2):
    c = copy.deepcopy(BASE)
    c["interaction"][1]["D"] = float(D2)
    return c


def mnps3_point(D2, TK_, N):
    g = QKTGrid(C.model_from_config(config(D2)), N=N, shift=0.5)
    T = TK_ * KB / (ENERGY_MEV * MEV)
    tau = TAU_PS * 1e-12 * ENERGY_MEV * MEV / HBAR
    mag = E.coefficients_from_engine(g, T, tau, ENERGY_MEV, LENGTH_A, LAYER_A, length=LAMBDA_M)
    ct = E.MetalContact(G_s=G_ZC * mag.chi, **PT)
    r = E.solve(mag, WIDTH, DXT, ct, ct)
    ro = E.solve(mag, WIDTH, DXT)
    return dict(alpha=mag.alpha_xy, sigma=mag.sigma_m, chi=mag.chi, D=mag.D, tau_s=mag.tau_s,
                s_edge_open=ro.spin_density(WIDTH / 2), s_edge_pt=r.spin_density(WIDTH / 2), V=r.V_top,
                j=r.j_top)


def main(N=N_MAIN, quick=False):
    t0 = time.time(); out = {"WL": WL, "DL": DL, "eta": np.array(ETA), "TK": TK, "D2": np.array(D2S)}
    for i, (em, ee) in enumerate(ETA):                                                    # 1. Fig. 2
        out[f"Vw_here_{i}"] = np.array([V_here_in_zc_units(w, 1.0, em, ee) for w in WL])
        out[f"Vw_ref_{i}"] = REF.V_eq5(WL, 1.0, em, ee)
        out[f"Vd_here_{i}"] = np.array([V_here_in_zc_units(5.0, d, em, ee) for d in DL])
        out[f"Vd_ref_{i}"] = REF.V_eq5(5.0, DL, em, ee)
        out[f"Vball_{i}"] = REF.V_ballistic(WL, 1.0, em, ee)
        out[f"Vdiff_here_{i}"] = V_here_in_zc_units(400.0, 40.0, em, ee)
        out[f"Vdiff_ref_{i}"] = REF.V_eq6(40.0, em, ee)
    dd = np.geomspace(0.05, 20.0, 2001)                                                     # maximum in d
    out["d_max_16"] = dd[np.argmax([V_here_in_zc_units(5.0, d, 16.0, 16.0) for d in dd])]
    y = np.linspace(-2.5, 2.5, 51)                                                           # 2. Fig. 3
    out.update(y=y, prof_here=profile_here(5.0, y), prof_ref=REF.rho_eq8(y, 5.0))
    g = np.array([1e5, 1e6])                                                                 # 3. estimate
    out.update(edge_here=np.array([edge_density_here(x) for x in g]),
               edge_ref=np.array([REF.edge_density_estimate(dxT=x) for x in g]))
    print(f"dimensionless part done ({time.time()-t0:.1f} s)", flush=True)

    Ts = TK[::6] if quick else TK                                                            # 4. MnPS3
    for D2 in D2S:
        rows = [mnps3_point(D2, T, N) for T in Ts]
        for k in rows[0]:
            out[f"mnps3_{D2}_{k}"] = np.array([r[k] for r in rows])
        print(f"D2 = {D2}: alpha(T) = {np.array2string(out[f'mnps3_{D2}_alpha'], precision=2)}  "
              f"V(T) = {np.array2string(out[f'mnps3_{D2}_V'], precision=2)}  ({time.time()-t0:.0f} s)", flush=True)
    out["TK_used"] = Ts
    if not quick:
        common.save(__file__, out, dict(model=config(0.21), D2=D2S, N=N, energy_meV=ENERGY_MEV, length_A=LENGTH_A,
                                        layer_A=LAYER_A, tau_ps=TAU_PS, lambda_m=LAMBDA_M, G_ZC=G_ZC, Pt=PT,
                                        width=WIDTH, dxT=DXT, TK=TK, eta=ETA))
    return out


if __name__ == "__main__":
    main()
