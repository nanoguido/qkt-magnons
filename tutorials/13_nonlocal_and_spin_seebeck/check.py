"""Tutorial 13: nonlocal magnon transport and the longitudinal spin Seebeck effect against Cornelissen et al. (2016):
the decay of the nonlocal signal (fit function of Nat. Phys. 11, 1022 (2015)) and Eqs. 30-32 of PRB 94, 014412."""
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, reference, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_13")
nl = reference("cornelissen2016_nonlocal_pt")
ss = reference("cornelissen2016_spin_seebeck")
ex = inputs(out)["experiment"]
r = Report("Tutorial 13: nonlocal transport and spin Seebeck effect, Cornelissen et al. (2016)")

# 1. nonlocal signal vs distance: R = (C/lam) e^{d/lam} / (1 - e^{2d/lam}), lam = lambda_m (Nat. Phys. 2015)
d = load(out, "experiment_1_nonlocal.json")
x, R = np.array(d["d_m"]), np.array(d["R_1w"])
form = np.vectorize(nl.nat_phys_form)
(C, lam), _ = curve_fit(lambda x, C, lam: -form(x, C, lam), x, R, p0=(R[0] * 5e-6, 1e-5))
r.close("nonlocal: fitted decay length (um)", lam * 1e6, ex[0]["lambda_m_um"], rtol=0.03,
        source="Nat. Phys. fit; input lambda_m")

# 2. LSSE: exact 1D solution = tanh(t/2 l_s) x Eq. 30 with the engine's sigma_m and L
films = {}
for k, e in enumerate(ex[1:], 2):
    s = load(out, f"experiment_{k}_spin_seebeck.json")
    film, t = e["film_um"] * 1e-6, e["pt"]["thickness_nm"] * 1e-9
    kw = dict(L=s["L"][0], sm=s["sigma_m"][0], lm=s["lambda_m"][0], gs=s["g_s"][0], t=t, T=s["T"][0])
    k_pt = np.tanh(t / (2 * ss.LAMBDA_S))                     # finite Pt thickness (Eq. 30 assumes t >> l_s)
    films[film] = (s["sigma_sse"][0], k_pt, kw)
    r.close(f"sigma_SSE, film {e['film_um']:g} um (nV/K)", s["sigma_sse"][0] * 1e9,
            k_pt * ss.sigma_sse(film, **kw) * 1e9, rtol=1e-6, source="Eq. 30")
thin = sorted(films)[:2]
r.close(f"thin films: sigma_SSE({thin[1] * 1e6:g} um) / sigma_SSE({thin[0] * 1e6:g} um)",
        films[thin[1]][0] / films[thin[0]][0], (thin[1] / thin[0]) ** 2, rtol=0.03, source="~ d^2 for d << l_m")
sat, k_pt, kw = films[max(films)]
r.close("saturation, thick film (nV/K)", sat * 1e9, k_pt * ss.sigma_sse_transparent(L=kw["L"], t=kw["t"], T=kw["T"]) * 1e9,
        rtol=0.02, source="Eq. 32 (g_s l_m >> sigma_m)")
r.finish()
