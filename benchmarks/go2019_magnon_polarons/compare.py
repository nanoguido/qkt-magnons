"""Figure (their Fig. 1(b) axes: H_eff horizontal, J vertical) and checks: the lattice Chern number of the package
against the index of the two-band d-vector model of the paper (their Eqs. 14-19), C = (1/2)[-sgn d_z(Gamma) +
2 sgn d_z(X) - sgn d_z(M)], which places the boundaries on the lines 4JS + H = 2 hbar w0 and 8JS + H = 2 sqrt2 hbar w0."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import common  # noqa: E402

S, W0 = 1.5, 10.0
d = common.load(__file__)
H, J, Cm = d["H"], d["J"], np.abs(np.round(d["C"]))
HH, JJ = np.meshgrid(H, J)
sX = np.sign(4 * JJ * S + HH - 2 * W0); sM = np.sign(8 * JJ * S + HH - 2 * np.sqrt(2) * W0)
Cidx = np.abs(0.5 * (-1 + 2 * sX - sM))
inner = H > 1.0                                             # near H = 0.5 the acoustic branch and the magnon gap meet
agree = np.mean(Cm[:, inner] == Cidx[:, inner])
checks = [("fraction of (H, J) points where |C| (lattice) = two-band index", agree, "> 0.97 (grid points on the lines)",
           agree > 0.97),
          ("values of |C| found", sorted(set(Cm[:, inner].ravel().tolist())), "{0, 1, 2} (their Fig. 1b)",
           set(Cm[:, inner].ravel().tolist()) <= {0.0, 1.0, 2.0})]
fig, ax = plt.subplots(figsize=(3.8, 3.0))
cmap = ListedColormap(["#1b1464", "#2ca58d", "#efe84f"])
ax.pcolormesh(H, J, Cm, cmap=cmap, vmin=-0.5, vmax=2.5, shading="nearest")
h = np.linspace(0.5, 10.5, 200)
ax.plot(h, (2 * W0 - h) / (4 * S), "w--", lw=1, label=r"$4JS+H=2\hbar\omega_0$ (X)")
ax.plot(h, (2 * np.sqrt(2) * W0 - h) / (8 * S), "k:", lw=1.2, label=r"$8JS+H=2\sqrt{2}\hbar\omega_0$ (M)")
ax.plot(h, W0 ** 2 / (4 * S * h), "r-.", lw=1, label=r"$4HJS=(\hbar\omega_0)^2$ (no crossing near $\Gamma$)")
for (x, y, t) in ((7.0, 4.2, "C=0"), (1.0, 2.75, "C=2"), (4.0, 1.0, "C=1")):
    ax.text(x, y, t, color="r", fontsize=9, weight="bold")
ax.set_xlim(0.5, 10.5); ax.set_ylim(0.5, 6.5); ax.set_xlabel(r"$H_{\rm eff}$ (meV)"); ax.set_ylabel(r"$J$ (meV)")
ax.legend(fontsize=5.5, loc="upper right", framealpha=0.9)
ax.set_title("qkt-magnons: |C| of the lower magnon-polaron band", fontsize=8)
fig.tight_layout()
folder = common.results(__file__)
fig.savefig(os.path.join(folder, "go2019_fig1b.pdf")); fig.savefig(os.path.join(folder, "go2019_fig1b.png"), dpi=160)
common.report(__file__, checks)
