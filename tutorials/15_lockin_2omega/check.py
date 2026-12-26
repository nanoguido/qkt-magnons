"""Tutorial 15: 2-omega lock-in signal of a second-order thermal response: the quadratic law of Hirata et al. (2025),
the W/l^2 law of its Hall-bar analogue and the C3 trefoil of the crystal vs the bar angle."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_15")
hk = reference("hirata2025_lockin_2omega")
ex = inputs(out)["experiment"]


def signals(k):
    d = load(out, f"experiment_{k}_lockin.json")
    perp = np.array(d["dT_perp_2w"]) + 1j * np.array(d["dT_perp_2w_imag"])      # lock-in X + iY
    par = np.array(d["dT_par_w"]) + 1j * np.array(d["dT_par_w_imag"])
    return np.array(d["angles"]), perp, par


r = Report("Tutorial 15: 2-omega lock-in, Hirata et al. (2025) laws")
# 1. quadratic law: Delta T_perp(2w) ~ Delta T_par(w)^2, three heater currents at the same angle
runs = [signals(k) for k in (2, 1, 3)]                   # 10, 20, 40 uA
i30 = int(np.argmin(np.abs(runs[1][0] - 30.0)))
par = np.array([abs(runs[0][2][0]), abs(runs[1][2][i30]), abs(runs[2][2][0])])
perp = np.array([abs(runs[0][1][0]), abs(runs[1][1][i30]), abs(runs[2][1][0])])
r.close("exponent of |dT_perp(2w)| vs |dT_par(w)|", hk.power_law_exponent(par, perp), 2.0, rtol=1e-6,
        source="V_2w ~ (Delta T)^2, Fig. 3b")
# 2. Hall-bar analogue of the 1/l law: dT_perp(2w) / dT_par(w)^2 ~ W / l^2 (fixed W)
l1, l2 = ex[0]["length_um"], ex[3]["length_um"]
_, p2, q2 = signals(4)
ratio1, ratio2 = perp[1] / par[1] ** 2, abs(p2[0]) / abs(q2[0]) ** 2
r.close(f"[dT_perp/dT_par^2](l = {l2:g} um) / (l = {l1:g} um)", ratio2 / ratio1, (l1 / l2) ** 2, rtol=0.01,
        source="W/l^2 (analogue of Fig. 4d)")
# 3. C3 crystal, PT symmetric: the transverse signal is a pure trefoil, ~ sin 3 theta of the bar angle
th, p, q = signals(1)
y = (p / np.abs(q) ** 2).real
B = np.column_stack([np.sin(3 * np.radians(th)), np.cos(3 * np.radians(th))])
cf, *_ = np.linalg.lstsq(B, y, rcond=None)
r.close("trefoil: max |residual of A sin(3 theta)| / |A|", np.max(np.abs(B[:, :1] @ cf[:1] - y)) / abs(cf[0]), 0.0,
        atol=1e-4, source="C3 + PT: K2 ~ sin 3 theta")
r.close("signal at 30 deg / signal at 90 deg", y[np.argmin(np.abs(th - 30))] / y[np.argmin(np.abs(th - 90))], -1.0,
        rtol=1e-4, source="sin 3 theta")
r.finish()
