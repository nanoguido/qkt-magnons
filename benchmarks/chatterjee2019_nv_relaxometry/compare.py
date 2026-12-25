"""Checks and figure for the Chatterjee et al. (2019) NV-relaxometry benchmark (reads results/data.npz)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402

d = common.load(__file__)
fm, afm = d["fm"], d["afm"]          # columns: f, h, T, q_w h, Gamma(+), Gamma(-), closed, form [, Eq. (16)]
r_cl = fm[:, 4] / fm[:, 6]
r_form = fm[:, 4] / fm[:, 7]; r_form = r_form / np.median(r_form)
r16 = fm[:, 4] * d["fm_qubit_factor"] / fm[:, 8]
conv = 4 * np.pi * d["n_s_a2"]
sel = (afm[:, 3] >= 0.3) & (afm[:, 0] <= 40e9)
a_cl = afm[sel, 4] / afm[sel, 6]
a_form = afm[sel, 4] / afm[sel, 7]; a_form = a_form / np.median(a_form)
checks = [
    ("FM: max |Gamma / closed form - 1|", np.abs(r_cl - 1).max(), "< 0.02", np.abs(r_cl - 1).max() < 0.02),
    ("FM: spread of Gamma / [w coth(w/2T) e^{-2 q_w d}] (Eq. 16 form)", np.ptp(r_form), "< 0.02", np.ptp(r_form) < 0.02),
    ("FM: NV axis z, Gamma(+) = Gamma(-)", np.abs(fm[:, 4] / fm[:, 5] - 1).max(), "< 1e-10",
     np.abs(fm[:, 4] / fm[:, 5] - 1).max() < 1e-10),
    ("FM: qubit rate / Eq. (16) / (4 pi n_s a^2)", np.abs(r16 / conv - 1).max(), "< 0.02 (convention factor, README)",
     np.abs(r16 / conv - 1).max() < 0.02),
    ("AFM (q_w d >= 0.3, f <= 40 GHz): max |Gamma / closed - 1|", np.abs(a_cl - 1).max(), "< 0.03",
     np.abs(a_cl - 1).max() < 0.03),
    ("AFM: spread of Gamma / [w^4 coth(w/2T) e^{-2 q_w d}]", np.ptp(a_form), "< 0.04", np.ptp(a_form) < 0.04),
]
common.report(__file__, checks)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for f in np.unique(fm[:, 0]):
    s = (fm[:, 0] == f) & (fm[:, 2] == 4.0)
    p = ax[0].semilogy(fm[s, 1] * 1e9, fm[s, 4], "o", label=f"{f/1e9:.0f} GHz")
    ax[0].semilogy(fm[s, 1] * 1e9, fm[s, 7] * np.median(fm[:, 4] / fm[:, 7]), "-", color=p[0].get_color())
ax[0].set_xlabel("height d (nm)"); ax[0].set_ylabel(r"$\Gamma$ (1/s)"); ax[0].legend(fontsize=8)
ax[0].set_title("FM, 4 K: points package, lines Eq. (16) form")
for h in np.unique(afm[:, 1]):
    s = (afm[:, 1] == h) & (afm[:, 2] == 4.0)
    p = ax[1].loglog(afm[s, 0] / 1e9, afm[s, 4], "o", label=f"d = {h*1e9:.0f} nm")
    ax[1].loglog(afm[s, 0] / 1e9, afm[s, 6], "-", color=p[0].get_color())
ax[1].set_xlabel("f (GHz)"); ax[1].set_ylabel(r"$\Gamma$ (1/s)"); ax[1].legend(fontsize=8)
ax[1].set_title(r"Néel AFM, 4 K: lines $\omega^4 e^{-2q_\omega d}$ closed form")
fig.tight_layout(); fig.savefig(os.path.join(common.results(__file__), "nv_relaxometry.png"), dpi=150)
