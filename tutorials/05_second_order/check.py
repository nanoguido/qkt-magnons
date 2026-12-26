"""Tutorial 05: nonlinear magnon spin Nernst effect of the strained honeycomb antiferromagnet against Kondo and Akagi
(2022): the tau^1 coefficient alpha^(1)_{y;xx} against Eq. (10) and Fig. 3, and the zeros the paper's model implies."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_05")
ka = reference("kondo2022_nonlinear_spin_nernst")
rows = load(out, "bulk.json")
J1 = inputs(out)["interaction"][0]["J"]
area = 3 * np.sqrt(3) / 2                       # our cell (nearest-neighbour distance 1)


def to_fig3(alpha, T):
    """alpha_{y;xx} per cell -> the integral C plotted in Fig. 3: per area, their length unit (sqrt3 x ours)."""
    return alpha / area / np.sqrt(3) * (2 * np.pi) ** 2 * T


r = Report("Tutorial 05: nonlinear spin Nernst effect, Kondo and Akagi (2022)")
for row in rows:
    T, a1 = row["T"], row["second_spin_gradient"]["n=1"]
    r.close(f"C (Fig. 3 quantity) at T0 = {T:g}", to_fig3(a1["y;xx"], T), ka.C_fig3(T, J1, N=600, form="parts"),
            rtol=1e-6, source="Eq. (10)")
    if T == 0.1:
        r.close("C at T0 = 0.1, read off the figure", to_fig3(a1["y;xx"], T), ka.FIG3_MIN[1], atol=0.01,
                source="Fig. 3, J1 S = 0.1")

# the zeros, at every temperature, relative to the tau^1 signal
big = [abs(row["second_spin_gradient"]["n=1"]["y;xx"]) for row in rows]
sec = [row["second_spin_gradient"] for row in rows]
r.close("x;xy / y;xx + 1/2 at tau^1 (every T)", max(abs(s["n=1"]["x;xy"] / s["n=1"]["y;xx"] + 0.5) for s in sec), 0.0,
        atol=1e-8, source="Eq. (10): a dipole vector, -1/2")
r.true("x;xx = x;yy = y;xy = y;yy = 0 at tau^1",
       all(max(abs(s["n=1"][c]) for c in ("x;xx", "x;yy", "y;xy", "y;yy")) < 1e-12 * b for s, b in zip(sec, big)),
       source="Eq. (10): j = (L.gradT)(z x gradT)")
r.true("tau^2 and tau^0 terms = 0",
       all(max(abs(v) for n in ("n=2", "n=0") for v in s[n].values()) < 1e-12 * b for s, b in zip(sec, big)),
       source="Eq. (12): E_up = E_dn")
r.true("linear spin Nernst = 0", all(abs(row["linear_spin_gradient"]["hall"]) < 1e-12 * b for row, b in zip(rows, big)),
       source="no DMI: Omega_up(k) odd in k")
r.finish()
