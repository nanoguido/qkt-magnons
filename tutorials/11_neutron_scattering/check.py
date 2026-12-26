"""Tutorial 11: LSWT neutron intensity of the square-lattice antiferromagnet against the closed one-magnon
structure factor (Anderson 1952; Harris, Kumar, Halperin, Hohenberg 1971)."""
import os
import sys

import numpy as np
from scipy.integrate import trapezoid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_11")
an = reference("anderson1952_square_afm_neutron")
d = load(out, "experiment_1_neutron.json")
S = inputs(out)["model"]["S"]
path = np.asarray(inputs(out)["experiment"][0]["path"], float)

x, om, I = np.asarray(d["x"]), np.asarray(d["omega"]), np.asarray(d["intensity"])
ticks = np.asarray(d["ticks"])
seg = np.clip(np.searchsorted(ticks, x, side="right") - 1, 0, len(path) - 2)      # momentum q at every x
t = (x - ticks[seg]) / (ticks[seg + 1] - ticks[seg])
q = path[seg] + t[:, None] * (path[seg + 1] - path[seg])

eps = an.eps(q[:, 0], q[:, 1], S)
w0 = trapezoid(I, om, axis=1)                  # zeroth moment: weight of the magnon line
w1 = trapezoid(I * om, om, axis=1)             # first moment
keep = (eps > 0.3) & (eps < om[-1] - 0.3)     # whole line inside the energy window; away from Gamma and M

r = Report("Tutorial 11: neutron scattering, square-lattice antiferromagnet (LSWT)")
for name, xq in (("X = (pi, 0)", ticks[1]), ("(pi/2, 0)", 0.5 * ticks[1]), ("(pi, pi/2)", 0.5 * (ticks[1] + ticks[2]))):
    i = int(np.argmin(np.abs(x - xq)))
    r.close(f"line energy at {name}", w1[i] / w0[i], eps[i], rtol=1e-4, source="4JS sqrt(1 - g^2)")
    r.close(f"line weight at {name}", w0[i], an.weight_xx(q[i, 0], q[i, 1], S), rtol=1e-4,
            source="(S/2) sqrt((1-g)/(1+g))")
err_e = np.max(np.abs(w1[keep] / w0[keep] - eps[keep]))
err_w = np.max(np.abs(w0[keep] / an.weight_xx(q[keep, 0], q[keep, 1], S) - 1))
err_m = np.max(np.abs(w1[keep] - an.first_moment_xx(q[keep, 0], q[keep, 1], S)))
r.close(f"max |energy error|, {keep.sum()} q points", err_e, 0.0, atol=1e-4, source="dispersion")
r.close(f"max relative weight error, {keep.sum()} q points", err_w, 0.0, atol=1e-4, source="structure factor")
r.close(f"max |first-moment error|, {keep.sum()} q points", err_m, 0.0, atol=1e-4, source="2JS^2 (1 - g)")
r.finish()
