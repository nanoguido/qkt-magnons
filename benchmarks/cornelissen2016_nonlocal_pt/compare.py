"""Figure and acceptance checks for the Cornelissen et al. (2016) nonlocal benchmark."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qinetic.experiments import nonlocal_pt as NL  # noqa: E402

d = common.load(__file__)
checks = []

# statements of the text (closed formulas evaluated with Table II)
A, B = (NL.PtContact(width=REF.GEOMETRY[k]["width"], thickness=REF.GEOMETRY[k]["thickness"]) for k in "AB")
muB = B.accumulation(B.current_density(REF.CURRENT)); muA = A.accumulation(A.current_density(REF.CURRENT))
checks.append(("mu_s geometry B at 100 uA (uV)", muB * 1e6, "7.7 uV (Sec. III B 2), within 1 %", abs(muB / REF.MU_S_B - 1) < 0.01))
checks.append(("mu_s geometry A at 100 uA (uV)", muA * 1e6, "9.6 uV quoted; Eq. 20 with Table III gives 8.7 (documented), within 15 %",
               abs(muA / REF.MU_S_A - 1) < 0.15))
gs = REF.g_s_eq17() / REF.G_MIX
checks.append(("g_s / g_mix, Eq. 10 at 300 K", gs, "0.06 (Sec. II C)", abs(gs - REF.GS_OVER_GMIX) < 0.005))
smr = REF.smr(REF.G_MIX)
checks.append(("SMR from Eq. 14 with g_mix = 1.6e14", smr, "2.6e-4 (Fig. 4), within 3 %", abs(smr / REF.SMR - 1) < 0.03))
eta_s0 = REF.eta_s_circuit(0.0, REF.GEOMETRY["A"]["width"], REF.GEOMETRY["A"]["thickness"])
checks.append(("eta_s saturation, Eq. 25 (d -> 0)", eta_s0, "4e-3 (text, one digit), within 15 %",
               abs(eta_s0 / REF.ETA_S_SATURATION - 1) < 0.15))

# 1D model (Fig. 3)
x, e5, e1 = d["d1"], d["eta1d_f0.5"], d["eta1d_f1.0"]
sm = (x > 1e-6) & (x < 3e-6)
slope = np.polyfit(np.log(x[sm]), np.log(e5[sm]), 1)[0]
checks.append(("1D: log-log slope for 1 < d < 3 um", slope, "-1 (diffusive, Fig. 3), within 0.1 (interface: 2 sigma_m / g_s = 0.1 um)", abs(slope + 1) < 0.1))
lg = x > 40e-6
lam = -1 / np.polyfit(x[lg], np.log(e5[lg]), 1)[0]
checks.append(("1D: decay length for d > 40 um (um)", lam * 1e6, "l_m = 9.4 um, within 1 %", abs(lam / REF.LAMBDA_M - 1) < 0.01))
ratio = e1 / e5
checks.append(("1D: eta(f = 1) / eta(f = 1/2), median", np.median(ratio),
               "~ 1/2: mu_s ~ 1/f (factor-2 reading of the Pt spin conductance, README)", abs(np.median(ratio) - 0.5) < 0.05))

# lateral model (Fig. 7)
checks.append(("lateral B: Nat. Phys. fit decay length (um)", d["lambda_fit_B"] * 1e6, "9.4 um input, within 3 %",
               abs(d["lambda_fit_B"] / REF.LAMBDA_M - 1) < 0.03))
sl = np.polyfit(np.log(d["d_A"][3:]), np.log(d["Rnl_A"][3:]), 1)[0]
checks.append(("lateral A: log-log slope d = 1.5 - 5 um", sl, "~ -1 (1/d fit of Fig. 7a), within 0.15", abs(sl + 1) < 0.15))
conv = np.max(np.abs(d["Rnl_A_refined"] / d["Rnl_A"][:4] - 1))
checks.append(("lateral A: grid refinement x2, max change", conv, "< 2 %", conv < 0.02))
ons = abs(d["onsager"][0] / d["onsager"][1] - 1)
checks.append(("Onsager R(A->B) / R(B->A) - 1", ons, "< 1e-9", ons < 1e-9))
d0 = d["sign_d0"]
row = d0[1]                                                    # heater g_s = 1e11 S/m^2
ok = np.all(np.isfinite(row)) and np.all(np.diff(row) > 0)
checks.append(("thermal sign-change distance vs t_YIG (g_heater = 1e11)", row * 1e6,
               "grows with thickness (Shan et al. 2016, trend only)", ok))
checks.append(("thermal sign change with the CPBDW g_s (9.6e12)", d0[-1] * 1e6,
               "reported (none = nan): see README, open question", True))
common.report(__file__, checks)

# figure
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
ax[0].loglog(x * 1e6, e5, color="C0", label="f = 1/2 (Eq. 1)")
ax[0].loglog(x * 1e6, e1, "--", color="C0", label="f = 1 (Eqs. 15-17)")
ax[0].set_xlabel("d (um)"); ax[0].set_ylabel(r"$\eta$"); ax[0].set_title("1D model (Fig. 3)", fontsize=9)
ax[0].legend(fontsize=7)
for k, c in (("A", "C0"), ("B", "C9")):
    ax[1].semilogy(d[f"d_{k}"] * 1e6, d[f"Rnl_{k}"], "o-", color=c, ms=3, label=f"geometry {k}")
dd = np.linspace(2e-6, 42.5e-6, 100)
ax[1].semilogy(dd * 1e6, -np.array([NL.nat_phys_2015_form(v, 1, d["lambda_fit_B"]) for v in dd])
               * d["Rnl_B"][0] / -NL.nat_phys_2015_form(d["d_B"][0], 1, d["lambda_fit_B"]), "k:", lw=0.8,
               label=f"Nat. Phys. form, {d['lambda_fit_B']*1e6:.2f} um")
ax[1].set_xlabel("d (um)"); ax[1].set_ylabel(r"$R_{nl}$ / length ($\Omega$/m)"); ax[1].legend(fontsize=7)
ax[1].set_title("lateral, 1st harmonic (Fig. 7)", fontsize=9)
for i, gi in enumerate(d["sign_gi"]):
    ax[2].plot(d["sign_tF"] * 1e6, d["sign_d0"][i] * 1e6, "o-", color=plt.cm.Oranges(0.4 + 0.15 * i), ms=3,
               label=f"g heater {gi:.0e}")
ax[2].set_xlabel(r"$t_{YIG}$ (um)"); ax[2].set_ylabel(r"sign-change distance $d_0$ (um)")
ax[2].set_title("2nd harmonic (thermal)", fontsize=9); ax[2].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(common.results(__file__), "cornelissen2016_nonlocal.pdf"))
fig.savefig(os.path.join(common.results(__file__), "cornelissen2016_nonlocal.png"), dpi=150)
