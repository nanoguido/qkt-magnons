"""Tutorial 07: magnon spin shift current of the alternating Neel chain against Fujiwara, Kitamura and Morimoto
(2023), Eq. (19) (the photocurrent at damping delta), Eq. (33) (its clean limit) and their selection rules."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_07")
fk = reference("fujiwara2023_magnon_spin_shift_current")
spec = {s["polarization"]: s for s in load(out, "light.json")}
gamma = inputs(out)["light"]["gamma"]
x, y = spec["x"], spec["y"]
w = np.array(x["omega"])
J = np.array(x["current"])[:, 0]                 # J^z_x, field amplitude |E| = 1 (J = sigma |E|^2)
eq19 = fk.eq19(w, gamma, delta2=gamma, Nk=20000)  # the paper's Eq. (19), fine k grid; damping gamma in both orders
eq33 = fk.eq33(w)                                 # clean limit

r = Report("Tutorial 07: magnon spin shift current, Fujiwara et al. (2023)")
for wi, a, b in zip(w, J, eq19):
    r.close(f"sigma(w = {wi:g}), gamma = {gamma:g}", a, b, rtol=3e-3, source="Eq. (19)")
r.true("sign of sigma = sign of Eq. (33) (negative for dJ > 0)", np.all(np.sign(J) == np.sign(eq33)),
       source="Eq. (33)")
i = np.argmin(np.abs(w - 1.9))
r.close("sigma near the band edge, w = 1.9", J[i], eq33[i], rtol=0.1, source="Eq. (33), Fig. 3(b): about -0.009")
r.close("injection current (linear light)", np.abs(np.array(x["injection"])).max(), 0.0, atol=1e-10 * abs(J).max(),
        source="shift current only (Sec. III)")
r.close("E perpendicular to the chain", np.abs(np.array(y["current"])).max(), 0.0, atol=1e-14,
        source="no Pi_y bonds")
r.finish()
