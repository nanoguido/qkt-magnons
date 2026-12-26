"""Tutorial 20: polarization of the lowest band of the 2D SSH model against Liu and Wakabayashi, PRL 118, 076803
(2017): Chern number 0 and polarization (1/2, 1/2) for v < w (0 for v > w), from the Wilson loops of qkt bands."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load  # noqa: E402

out = results_folder("tutorial_20")
top = load(out, "topology.json")
r = Report("Tutorial 20: 2D SSH model, polarization from Wilson loops")
r.equal("filled bands", top["filled_bands"], [0], source="mu in the lowest gap")
r.equal("Chern number of the filled band", top["chern"][0], 0, source="Liu-Wakabayashi")
r.equal("winding of the Zak phase (x, y)", top["zak_winding"], [0, 0], source="no Chern number")
for d, P in zip("xy", top["polarization"]):
    r.close(f"|P_{d}| (units of e a)", abs(P), 0.5, atol=1e-6, source="Liu-Wakabayashi: (1/2, 1/2)")
r.finish()
