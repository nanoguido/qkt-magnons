"""Tutorial 17: the Python sweep of api.py against Owerre (2016), Eq. (12), at three DMI strengths."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from checks import Report, reference  # noqa: E402
import api  # noqa: E402

ow = reference("owerre2016_honeycomb_fm")
r = Report("Tutorial 17: Python API, kappa_xy(D) at T = 1")
for row in api.sweep():
    p = dict(ow.FIG2, D=row["D"])
    r.close(f"kappa_xy, D = {row['D']}", row["kappa_xy"], ow.kappa(1.0, N=60, shift=0.0, **p), rtol=1e-4,
            source="Eq. (12)")
    r.equal(f"|Chern|, D = {row['D']}", [abs(c) for c in row["chern"]], [1, 1], source="Eq. (9)")
r.finish()
