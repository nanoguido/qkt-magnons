"""Checks and figure for the Du et al. (2017) chemical-potential benchmark (reads results/data.npz)."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402

KB_MEV = 8.617333262e-2          # k_B in meV / K
d = common.load(__file__)
T, mu, E, G = d["T"], d["mu"], float(d["E"]), d["G"]
i300 = int(np.argmin(np.abs(T - 300)))
dev300 = np.abs(d["mu_ext"][i300] - mu).max() / E
rj = G[i300, :, 0] * (E - mu); rj_spread = np.ptp(rj) / np.mean(rj)
bose = np.abs(d["mu_ext"] - d["mu_bose"]).max() / E
db = max(np.abs(G[i, :, 1] / G[i, :, 2] / np.exp(-(E - mu) / (KB_MEV * T[i])) - 1).max() for i in range(len(T)))
i01 = int(np.argmin(T))
low = np.abs(d["mu_ext"][i01][1:] / mu[1:] - 1).max()
checks = [
    ("Eq. (2) at 300 K: max |mu_extracted - mu| / hbar omega", dev300, "< 1e-6", dev300 < 1e-6),
    ("Eq. (1) at 300 K: spread of Gamma(mu) (hbar omega - mu)", rj_spread, "< 1e-6", rj_spread < 1e-6),
    ("Eq. (2) with Bose rates = closed Bose expression, all T", bose, "< 1e-10", bose < 1e-10),
    ("Gamma_abs / Gamma_em = exp(-(hbar omega - mu)/kT)", db, "< 1e-6", db < 1e-6),
    ("Eq. (2) at 0.1 K (Rayleigh-Jeans not valid): max |mu_ext/mu - 1|", low, "reported (> 0.01 expected)", low > 0.01),
]
common.report(__file__, checks)

fig, ax = plt.subplots(figsize=(5, 4))
for i, t in enumerate(T):
    ax.plot(mu / E, d["mu_ext"][i] / E, "o", ms=4, label=f"package, {t:g} K")
    ax.plot(mu / E, d["mu_bose"][i] / E, "-", lw=0.8, color="gray")
ax.plot(mu / E, mu / E, "k--", lw=0.8, label=r"$\mu$ (Eq. 2 exact)")
ax.set_xlabel(r"$\mu / \hbar\omega$"); ax.set_ylabel(r"$\hbar\omega\,[1-\Gamma(0)/\Gamma(\mu)] / \hbar\omega$")
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(os.path.join(common.results(__file__), "du2017_mu.png"), dpi=150)
