"""Tutorial 17: the Python sweep of api.py against Owerre (2016), Eq. (12), at three DMI strengths."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from checks import Report, reference, save_figure, style  # noqa: E402
import numpy as np  # noqa: E402
import api  # noqa: E402

ow = reference("owerre2016_honeycomb_fm")
r = Report("Tutorial 17: Python API, kappa_xy(D) at T = 1")
rows = api.sweep()
for row in rows:
    p = dict(ow.FIG2, D=row["D"])
    r.close(f"kappa_xy, D = {row['D']}", row["kappa_xy"], ow.kappa(1.0, N=60, shift=0.0, **p), rtol=1e-4,
            source="Eq. (12)")
    r.equal(f"|Chern|, D = {row['D']}", [abs(c) for c in row["chern"]], [1, 1], source="Eq. (9)")

# reference figure: kappa_xy(D) from the Python loop against Eq. (12)
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(figsize=(3.6, 2.7))
Ds = np.linspace(0.02, 0.25, 12)
ax.plot(Ds, [ow.kappa(1.0, N=60, shift=0.0, **dict(ow.FIG2, D=D)) for D in Ds], color=MUTED, ls="--",
        label="Owerre (2016), Eq. (12)")
ax.plot([x["D"] for x in rows], [x["kappa_xy"] for x in rows], "o", color=COLOR["heat"], label="Qinetic (api.py)")
ax.axhline(0, color=MUTED, lw=0.6); ax.set_xlabel("DMI  $D/J$"); ax.set_ylabel(r"$\kappa_{xy}$ (per area), $k_BT = 1$")
ax.legend(fontsize=7)
save_figure(fig, "tutorial_17_kappa_vs_D")
r.finish()
