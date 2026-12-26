"""Tutorial 25: ferroelectric switching of magnon valleys, Du, Lu, Wan, Zhang and Jiang, Appl. Phys. Lett. 128,
152901 (2026), monolayer Ti2F3 (Table I).  Checks:
  * the gap at K, 9 S |J21 - J22| = 45 meV (Eq. (2) at K: gamma_K = 0, f_K = -9; text: "about 45 meV");
  * time reversal: no thermal Hall effect (kappa_xy = 0), but a valley Hall effect; both from the 2x2 magnon
    Hamiltonian of Eq. (2) written here (Berry curvature by the Kubo formula), compared with analysis.valley_hall;
  * ferroelectric switching (J21 <-> J22) reverses the valley Hall effect (Fig. 3c) and leaves the orbital Hall effect
    unchanged (Fig. 3f);
  * the nonlinear (Berry-curvature dipole, tau^1) Hall effect: zero with C3 (qkt run), switched on by uniaxial strain,
    reversed by ferroelectric switching (Fig. 4c) and by compressive vs tensile strain, linear in the strain (Fig. 4d)."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs, save_figure, style  # noqa: E402

out = results_folder("tutorial_25")
cfg = inputs(out)
rows = load(out, "bulk.json")
S = cfg["model"]["S"]
J1, J21, J22 = (it["J"] for it in cfg["interaction"])

# --- Eq. (2), written here: honeycomb, nearest-neighbour vectors delta_i, second neighbours mu_i ------------------
dl = [np.array([0.0, -1.0]), np.array([np.sqrt(3) / 2, 0.5]), np.array([-np.sqrt(3) / 2, 0.5])]
mu = [dl[1] - dl[2], dl[2] - dl[0], dl[0] - dl[1]]


def H(k, j21=J21, j22=J22, paper=False):
    """Eq. (2).  The paper writes gamma_k = sum exp(-i k.delta); with the usual Fourier convention
    a_r = N^-1/2 sum_k exp(ik.r) a_k (Qinetic's), the A-B element is sum exp(+i k.delta).  The two differ by k -> -k:
    the labels K and K' are exchanged, and with them the sign of the valley Hall coefficient (paper=True)."""
    gam = sum(np.exp((-1j if paper else 1j) * k @ d) for d in dl)
    f = sum(2 * np.cos(k @ m) for m in mu) - 6
    return S * np.array([[-3 * J1 + j21 * f, J1 * gam], [J1 * np.conj(gam), -3 * J1 + j22 * f]])


K = np.array([4 * np.pi / (3 * np.sqrt(3)), 0.0])
EK = np.linalg.eigvalsh(H(K))


def kappa_here(T, j21, j22, n=120, h=1e-5, paper=False):
    """-T sum c2(rho) Omega over the zone, and the K minus K' halves (Kubo Berry curvature, RMP 82, 1959, Eq. 1.13)."""
    from scipy.special import spence
    b1, b2 = 2 * np.pi * np.array([1 / np.sqrt(3), -1 / 3]), 2 * np.pi * np.array([0.0, 2 / 3])
    tot = val = 0.0
    for i in range(n):
        for j in range(n):
            k = (i + 0.37) / n * b1 + (j + 0.37) / n * b2
            E, U = np.linalg.eigh(H(k, j21, j22, paper))
            Hx = (H(k + [h, 0], j21, j22, paper) - H(k - [h, 0], j21, j22, paper)) / (2 * h)
            Hy = (H(k + [0, h], j21, j22, paper) - H(k - [0, h], j21, j22, paper)) / (2 * h)
            om = -2 * np.imag((U[:, 0].conj() @ Hx @ U[:, 1]) * (U[:, 1].conj() @ Hy @ U[:, 0])) / (E[0] - E[1]) ** 2
            w = 0.0
            for e, o in zip(E, (om, -om)):
                r = 1 / np.expm1(e / T)
                c2 = (1 + r) * np.log((1 + r) / r) ** 2 - np.log(r) ** 2 - 2 * spence(1 + r)   # Matsumoto-Murakami
                w += -T * c2 * o
            G = [K + a * b1 + b * b2 for a in (-1, 0, 1) for b in (-1, 0, 1)]
            near = min(np.linalg.norm(k - q) for q in G) < min(np.linalg.norm(k + q) for q in G)
            tot += w; val += w if near else -w
    meas = abs(b1[0] * b2[1] - b1[1] * b2[0]) / n ** 2 / (2 * np.pi) ** 2
    return tot * meas, val * meas


from qinetic import QKTGrid, analysis as AN                    # noqa: E402
from qinetic.engines import responses as R                    # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402


def grid(j21, j22, strain=0.0, N=120):
    c = copy.deepcopy(cfg)
    c["interaction"][1]["J"], c["interaction"][2]["J"] = j21, j22
    if strain:
        c["strain"] = {"uniaxial": strain, "angle": 90}
    m = C.model_from_config(c)
    return QKTGrid(m, N=N, shift=0.37), (2 * m.lattice.b1 + m.lattice.b2) / 3


r = Report("Tutorial 25: ferroelectric magnon valleys in Ti2F3 (Du et al., APL 128, 152901)")
r.close("gap at K (meV)", EK[1] - EK[0], 45.0, atol=1e-9, source="text: about 45 meV = 9 S |J21 - J22|")
T = 15.0                                                       # T / J1 = 0.5
up, Kv = grid(J21, J22)
dn, _ = grid(J22, J21)
v_up, v_dn = AN.valley_hall(up, T, Kv), AN.valley_hall(dn, T, Kv)
tot_here, val_here = kappa_here(T, J21, J22)
_, val_paper = kappa_here(T, J21, J22, paper=True)
r.close("kappa_xy (time reversal)", v_up["total"], 0.0, atol=1e-12, source="no thermal Hall effect")
r.close("valley Hall kappa_v, FE-up, T/J1 = 0.5", v_up["valley"], val_here, rtol=1e-3,
        source="Eq. (2) and Kubo curvature, here")
r.close("  the same with the paper's exp(-ik.delta) (K <-> K')", -v_up["valley"], val_paper, rtol=1e-3,
        source="Fig. 3(c): +P negative")
r.close("valley Hall reversed by switching", v_dn["valley"], -v_up["valley"], rtol=1e-9, source="Fig. 3(c)")
o_up, o_dn = AN.valley_hall(up, T, Kv, orbital=True), AN.valley_hall(dn, T, Kv, orbital=True)
r.true("orbital Hall nonzero", abs(o_up["total"]) > 1e-3, f"{o_up['total']:+.4f}", source="Fig. 3(f)")
r.close("orbital Hall unchanged by switching", o_dn["total"], o_up["total"], rtol=1e-9, source="Fig. 3(f)")
bcd0 = max(abs(v) for row in rows for v in row["second_heat_gradient"]["n=1"].values())
r.close("nonlinear Hall without strain (qkt run)", bcd0, 0.0, atol=1e-10, source="C3: zero")
T = 22.5                                                       # T / J1 = 0.75, as in Fig. 4(d)
chi = {(s, e): R.second_order(grid(*s, strain=e, N=90)[0], T, "heat", "gradient")[1][1, 0, 0]
       for s in ((J21, J22), (J22, J21)) for e in (0.03, -0.03, 0.015)}
up3 = chi[((J21, J22), 0.03)]
r.true("3% strain along y: kappa^(1)_{y;xx}", abs(up3) > 1e-2, f"{up3:+.4f}", source="Fig. 4(c): nonzero")
r.close("reversed by ferroelectric switching", chi[((J22, J21), 0.03)], -up3, rtol=1e-6, source="Fig. 4(c)")
r.true("compressive vs tensile: opposite signs", chi[((J21, J22), -0.03)] * up3 < 0,
       f"{chi[((J21, J22), -0.03)]:+.4f}", source="Fig. 4(d)")
r.close("linear in the strain: chi(3%) / chi(1.5%)", up3 / chi[((J21, J22), 0.015)], 2.0, rtol=0.05,
        source="Fig. 4(d)")

# reference figure: (a) valley and orbital Hall vs T for both polarizations (Fig. 3c,f); (b) nonlinear Hall vs strain
plt, COLOR, INK, MUTED = style()
fig, (a, o, b) = plt.subplots(1, 3, figsize=(9.6, 2.7))
Ts = np.linspace(3.0, 30.0, 10)
for gg, ls, lab in ((up, "-", "FE-up"), (dn, "--", "FE-dn")):
    a.plot(Ts / abs(J1), [AN.valley_hall(gg, t, Kv)["valley"] for t in Ts], ls, color=COLOR["heat"], label=lab)
    o.plot(Ts / abs(J1), [AN.valley_hall(gg, t, Kv, orbital=True)["total"] for t in Ts], ls, color=COLOR["spin"],
           label=lab)
a.plot([15.0 / abs(J1)], [val_here], "o", mfc="none", color=MUTED, label="Eq. (2), Kubo here")
a.set_title(r"valley Hall $\kappa_v$ (Fig. 3c)", fontsize=8); o.set_title("orbital Hall (Fig. 3f)", fontsize=8)
for ax in (a, o):
    ax.axhline(0, color=MUTED, lw=0.6); ax.set_xlabel(r"$k_BT/|J_1|$"); ax.legend(fontsize=7)
a.set_ylabel("per cell")
for s_, ls, lab in (((J21, J22), "o-", "FE-up"), ((J22, J21), "s--", "FE-dn")):
    e = [-0.03, 0.0, 0.015, 0.03]
    b.plot([100 * x for x in e], [chi.get((s_, x), 0.0) for x in e], ls, color=COLOR["heat"], label=lab)
b.axhline(0, color=MUTED, lw=0.6); b.set_xlabel("uniaxial strain along y (%)")
b.set_ylabel(r"$\kappa^{(1)}_{y;xx}$ (Berry dipole)"); b.set_title(r"$k_BT/J_1 = 0.75$", fontsize=8); b.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_25_valley_switching", out)
r.finish()
