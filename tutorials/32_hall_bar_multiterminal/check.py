"""Tutorial 32: multi-terminal Landauer-Buttiker transport, six-terminal Hall bars.  Checks:
  * sum rules sum_q T_pq = sum_q T_qp = N_p (unitarity of the scattering matrix);
  * Qi-Wu-Zhang Chern insulator, mu in the gap: N_p = |C| channels in every lead, the transmission matrix is the
    chiral permutation T_{p, p-s} = |C| (s = -sign C), R_xx = 0, R_xy = 1/sigma_xy = -h/(C e^2), R_2t = h/(|C| e^2),
    and every four-terminal resistance equals the closed form of ideal chiral edges (Buttiker, PRB 38, 9375 (1988));
  * the same with Anderson disorder W = 2 in the device (no backscattering of chiral edge channels);
  * time-reversed partner H -> H^*: R_xy -> -R_xy, and Onsager-Buttiker reciprocity T_pq(B) = T_qp(-B),
    R_mn,kl(B) = R_kl,mn(-B) in the disordered metal (Buttiker, PRL 57, 1761 (1986));
  * thermal Hall bar at low T: each chiral channel carries kappa_0 = pi^2 k_B^2 T / 3h, thermal R_xy = -1/(C kappa_0)
    (Kane and Fisher, PRB 55, 15832 (1997));
  * Hofstadter model, flux 1/5 per plaquette: plateaus R_xy = -h/(t_r e^2) in the gaps r = 1..4, with t_r from the
    TKNN Diophantine equation r = 5 s_r + t_r, |t_r| <= 5/2 (Thouless, Kohmoto, Nightingale, den Nijs, PRL 49, 405
    (1982)); R_xx = 0; the flux reversed: R_xy -> -R_xy; Onsager reciprocity with disorder inside a Landau band;
  * trivial metal (square lattice, no field): R_xy = 0 by mirror symmetry, T = T^T with disorder;
  * Haldane model (honeycomb, sheared cell, tilted side leads): R_xy = -h/(C e^2), R_xx = 0.
Sign convention: R_xy = (V_B1 - V_T1) / I with the current I flowing along +x (in at L, out at R) is E_y / j_x =
rho_yx = 1/sigma_xy, and Qinetic's sigma_xy = -(e^2/h) C_filled (tutorial 18)."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, save_figure, style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_32")
cfg = inputs(out if os.path.isfile(os.path.join(out, "input.toml")) else HERE)

from qinetic.geometries import multiterminal as MT            # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from qinetic.cli.main import topology                          # noqa: E402

r = Report("Tutorial 32: multi-terminal Landauer-Buttiker transport, Hall bars")
ETA = 1e-10                                                    # R - R_exact grows like eta: keep it small


def chiral_R(n, s, C, m, k, a, b):
    """Closed form for ideal chiral edges with |C| channels, lead p feeding lead p + s (Buttiker 1988): current I in
    at m, out at k; every floating lead takes the potential of the lead upstream, so V = I/|C| on m, m+s, ...
    (up to k, excluded) and V = 0 on k, k+s, ..., m-s.  R_{mk,ab} = V_a - V_b (units h/e^2, I = 1)."""
    V = np.zeros(n); p = m
    while p != k:
        V[p] = 1 / abs(C); p = (p + s) % n
    return V[a] - V[b]


def resistance_dev(Tm, Tref):
    G = MT.conductance_matrix(Tm)
    R = MT.resistances(G)
    return np.nanmax(np.abs(R - Tref))


# ------------------------------------------------------------------ 1. Qi-Wu-Zhang Hall bar
qwz = C.model_from_config(cfg)
C_qwz = topology(qwz, N=60)["chern"][0]                        # filled (lower) band
Nx, Ny, w = 30, 12, 8
leads = MT.hall_bar_leads(Nx, Ny, width=w)
bar = MT.MultiTerminal(qwz, Nx, Ny, leads)
res = bar.transmission([0.0, 0.3], eta=ETA)                     # E - mu: mid-gap and closer to the band edge
r.close("QWZ: Chern number of the filled band", C_qwz, 1, atol=0, source="Qi-Wu-Zhang, m = -1")
r.close("QWZ: sum rules max |sum_q T_pq - N_p|", np.max(res["sum_rule"]), 0.0, atol=1e-8, source="unitarity")
r.close("QWZ: open channels per lead (all leads)", np.max(np.abs(res["N"] - abs(C_qwz))), 0.0, atol=1e-8,
        source="N_p = |C|")
s = -int(np.sign(C_qwz))                                       # lead p feeds lead p + s
P = np.array([[abs(C_qwz) if p == (q + s) % 6 else 0.0 for q in range(6)] for p in range(6)])
r.close("QWZ: max |T_pq - |C| delta_{p,q+s}|", np.max(np.abs(res["T"] - P)), 0.0, atol=1e-5,
        source="chiral permutation")
for e, Tm in zip(res["E"], res["T"]):
    hb = MT.hall_bar_resistances(Tm)
    r.close(f"QWZ E-mu = {e:g}: R_xx (h/e^2)", hb["Rxx"], 0.0, atol=1e-6, source="Buttiker 1988")
    r.close(f"QWZ E-mu = {e:g}: R_xy (h/e^2)", hb["Rxy"], -1 / C_qwz, atol=1e-6, source="-1/C = 1/sigma_xy")
    r.close(f"QWZ E-mu = {e:g}: two-terminal R (h/e^2)", hb["R2t"], 1 / abs(C_qwz), atol=1e-6, source="h/|C|e^2")
Rref = np.full((6, 6, 6, 6), np.nan)
for m_ in range(6):
    for k_ in range(6):
        if k_ != m_:
            for a in range(6):
                for b in range(6):
                    Rref[m_, k_, a, b] = chiral_R(6, s, C_qwz, m_, k_, a, b)
r.close("QWZ: all 4-terminal R, max |R - R_chiral|", resistance_dev(res["T"][0], Rref), 0.0, atol=1e-5,
        source="ideal chiral edges")

# disorder in the device: the chiral channels cannot backscatter
W = 2.0
dis = [MT.hall_bar_resistances(MT.MultiTerminal(qwz, Nx, Ny, leads, disorder=W, seed=sd)
                               .transmission([0.0], eta=ETA)["T"][0]) for sd in range(3)]
r.close(f"QWZ, W = {W:g} (3 samples): max |R_xx|", max(abs(d["Rxx"]) for d in dis), 0.0, atol=1e-6,
        source="no backscattering")
r.close(f"QWZ, W = {W:g} (3 samples): max |R_xy + 1/C|", max(abs(d["Rxy"] + 1 / C_qwz) for d in dis), 0.0,
        atol=1e-6, source="quantized")

# time reversal H -> H^* (B -> -B): Hall resistance reverses; Onsager reciprocity in the disordered metal
rev = MT.MultiTerminal(qwz, Nx, Ny, leads, conjugate=True).transmission([0.0], eta=ETA)["T"][0]
r.close("QWZ, H -> H^*: R_xy (h/e^2)", MT.hall_bar_resistances(rev)["Rxy"], 1 / C_qwz, atol=1e-6,
        source="C -> -C")
Em = 1.6                                                       # E - mu in the upper band: a metal
Ta = MT.MultiTerminal(qwz, Nx, Ny, leads, disorder=W, seed=7).transmission([Em], eta=ETA)["T"][0]
Tb = MT.MultiTerminal(qwz, Nx, Ny, leads, disorder=W, seed=7, conjugate=True).transmission([Em], eta=ETA)["T"][0]
r.close("QWZ metal, W = 2: max |T_pq(H) - T_qp(H^*)|", np.max(np.abs(Ta - Tb.T)), 0.0, atol=1e-8,
        source="Onsager-Buttiker")
Ra, Rb = MT.resistances(MT.conductance_matrix(Ta)), MT.resistances(MT.conductance_matrix(Tb))
r.close("QWZ metal, W = 2: max |R_mn,kl(H) - R_kl,mn(H^*)|",
        np.nanmax(np.abs(Ra - Rb.transpose(2, 3, 0, 1))), 0.0, atol=1e-8, source="Buttiker 1986 reciprocity")
r.true("QWZ metal, W = 2: R_xy not quantized", abs(MT.hall_bar_resistances(Ta)["Rxy"] + 1) > 1e-2,
       f"R_xy = {MT.hall_bar_resistances(Ta)['Rxy']:.4f}", source="bulk states")

# heat: thermal Hall bar of the same electrons at low temperature
Temp = 0.01
Eg = np.linspace(-20 * Temp, 20 * Temp, 41)                    # the whole window -df/dE lies in the gap
th = MT.thermal_matrices(Eg, bar.transmission(Eg, eta=ETA)["T"], Temp)
Gth = th["K_over_kappa0"]
r.close("QWZ thermal R_xy (1/kappa_0)", MT.resistance(Gth, 0, 3, 1, 5), -1 / C_qwz, atol=1e-5,
        source="Kane-Fisher, kappa_0 per channel")
r.close("QWZ thermal R_xx (1/kappa_0)", MT.resistance(Gth, 0, 3, 1, 2), 0.0, atol=1e-5, source="")
r.close("QWZ Wiedemann-Franz max |K/kappa_0 - G|", np.max(np.abs(Gth - th["L0"])), 0.0, atol=1e-5,
        source="L = pi^2/3 per channel")


# ------------------------------------------------------------------ 2. Hofstadter: square lattice in a field
def hofstadter(q, p=1, sign=1):
    """Square lattice, t = 1, flux p/q per plaquette, Landau gauge A = B x y^: magnetic cell of q sites along x,
    Peierls phase e^{2 pi i sign p j / q} on the y bonds of column j (each plaquette encloses 2 pi p/q)."""
    hop = [[j, j + 1, 0, 0, -1.0] for j in range(q - 1)] + [[q - 1, 0, 1, 0, -1.0]]
    hop += [[j, j, 0, 1, -np.cos(2 * np.pi * sign * p * j / q), -np.sin(2 * np.pi * sign * p * j / q)]
            for j in range(q)]
    return C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi"},
                                "lattice": {"a1": [float(q), 0.0], "a2": [0.0, 1.0],
                                            "sites": [[float(j), 0.0] for j in range(q)]},
                                "hopping": [{"bonds": hop}]})


def band_edges(model, n=40):
    t = model.bloch_table
    k = 2 * np.pi * np.arange(n) / n
    e = np.array([np.linalg.eigvalsh(sum(v * np.exp(1j * (m[0] * k1 + m[1] * k2)) for m, v in t.items()))
                  for k1 in k for k2 in k])
    return e.min(0), e.max(0)


q = 5
hof = hofstadter(q)
lo, hi = band_edges(hof)
gaps = [(hi[g - 1] + lo[g]) / 2 for g in range(1, q)]
craw = np.asarray(topology(hof, N=60)["chern"])                 # lattice (FHS) Chern numbers, (1, 1, -4, 1, 1)
Hx, Hy, Hw = 12, 28, 4                                         # magnetic cells: 60 x 28 sites, side leads 20 sites
hl = MT.hall_bar_leads(Hx, Hy, width=Hw)
hres = MT.MultiTerminal(hof, Hx, Hy, hl).transmission(gaps, eta=ETA)
hrev = MT.MultiTerminal(hofstadter(q, sign=-1), Hx, Hy, hl).transmission(gaps, eta=ETA)
r.close("Hofstadter 1/5: sum rules", np.max(hres["sum_rule"]), 0.0, atol=1e-8, source="unitarity")
for g in range(1, q):
    t_r = next(t for t in range(-(q // 2), q // 2 + 1) if (g - t) % q == 0)        # r = q s + t, |t| <= q/2
    r.equal(f"Hofstadter gap {g}: Chern sum of filled bands = t_r", int(craw[:g].sum()), t_r,
            source="TKNN Diophantine")
    hb = MT.hall_bar_resistances(hres["T"][g - 1])
    r.close(f"Hofstadter gap {g}: R_xy (h/e^2)", hb["Rxy"], -1 / t_r, atol=1e-5, source="TKNN plateau")
    r.close(f"Hofstadter gap {g}: R_xx (h/e^2)", hb["Rxx"], 0.0, atol=1e-5, source="Buttiker 1988")
    r.close(f"Hofstadter gap {g}, flux reversed: R_xy", MT.hall_bar_resistances(hrev["T"][g - 1])["Rxy"], 1 / t_r,
            atol=1e-5, source="B -> -B")
Eb = (lo[1] + hi[1]) / 2                                       # inside the second Landau band
Ta = MT.MultiTerminal(hof, Hx, Hy, hl, disorder=1.0, seed=3).transmission([Eb], eta=ETA)["T"][0]
Tb = MT.MultiTerminal(hofstadter(q, sign=-1), Hx, Hy, hl, disorder=1.0, seed=3).transmission([Eb], eta=ETA)["T"][0]
r.close("Hofstadter band 2, W = 1: max |T_pq(B) - T_qp(-B)|", np.max(np.abs(Ta - Tb.T)), 0.0, atol=1e-8,
        source="Onsager-Buttiker")

# ------------------------------------------------------------------ 3. trivial metal: no field, no Chern number
sq = hofstadter(1, p=0)                                        # plain square lattice, t = 1
Esq = -0.7                                                     # away from the channel thresholds of every lead
Tc = MT.MultiTerminal(sq, Nx, Ny, leads).transmission([Esq], eta=ETA)["T"][0]
r.close("square metal, clean: R_xy", MT.hall_bar_resistances(Tc)["Rxy"], 0.0, atol=1e-8, source="mirror y -> -y")
Td = MT.MultiTerminal(sq, Nx, Ny, leads, disorder=2.0, seed=1).transmission([Esq], eta=ETA)["T"][0]
r.close("square metal, W = 2: max |T - T^T|", np.max(np.abs(Td - Td.T)), 0.0, atol=1e-8,
        source="reciprocity at B = 0")
Rd = MT.resistances(MT.conductance_matrix(Td))
r.close("square metal, W = 2: max |R_mn,kl - R_kl,mn|", np.nanmax(np.abs(Rd - Rd.transpose(2, 3, 0, 1))), 0.0,
        atol=1e-8, source="reciprocity at B = 0")

# ------------------------------------------------------------------ 4. Haldane model: sheared cell, tilted side leads
hal_cfg = {"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": 0.15}, "lattice": {"type": "honeycomb"},
           "onsite": [{"site": 0, "eps": 0.2}, {"site": 1, "eps": -0.2}],
           "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]},
                       {"bonds": [[0, 0, 1, 0, 0.0, 0.1], [0, 0, -1, 1, 0.0, 0.1], [0, 0, 0, -1, 0.0, 0.1],
                                  [1, 1, 1, 0, 0.0, -0.1], [1, 1, -1, 1, 0.0, -0.1], [1, 1, 0, -1, 0.0, -0.1]]}]}
hal = C.model_from_config(hal_cfg)
C_hal = topology(hal, N=60)["chern"][0]
hb = MT.hall_bar_resistances(MT.MultiTerminal(hal, 30, 20, MT.hall_bar_leads(30, 20, width=8))
                             .transmission([0.0], eta=ETA)["T"][0])
r.close("Haldane (C = %+d): R_xy (h/e^2)" % C_hal, hb["Rxy"], -1 / C_hal, atol=1e-5, source="-1/C")
r.close("Haldane: R_xx (h/e^2)", hb["Rxx"], 0.0, atol=1e-5, source="Buttiker 1988")

# reference figure: (a) QWZ six-terminal transmission matrix (chiral edge: lead p feeds p + s); (b) Hofstadter 1/5
#   Hall bar: R_xy and R_xx in every gap against the TKNN plateaus -1/t_r, bands shaded
plt, COLOR, INK, MUTED = style()
fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1, 1.6]))
im = a.imshow(res["T"][0], cmap="Blues", vmin=0, vmax=max(1.0, np.max(res["T"][0])))
a.set_xticks(range(6)); a.set_yticks(range(6)); a.grid(False)
a.set_xlabel("from lead q"); a.set_ylabel("to lead p"); a.set_title(r"QWZ: $T_{pq}$ in the gap", fontsize=8)
fig.colorbar(im, ax=a, fraction=0.046)
for g_lo, g_hi in zip(lo, hi):
    b.axvspan(g_lo, g_hi, color="#e4e2dc", lw=0)
rxy = [MT.hall_bar_resistances(hres["T"][g - 1]) for g in range(1, q)]
tr_ = [next(t for t in range(-(q // 2), q // 2 + 1) if (g - t) % q == 0) for g in range(1, q)]
b.plot(gaps, [-1 / t for t in tr_], "_", ms=22, color=MUTED, label=r"TKNN $-1/t_r$")
b.plot(gaps, [x["Rxy"] for x in rxy], "o", color=COLOR["spin"], label=r"$R_{xy}$ (Qinetic)")
b.plot(gaps, [x["Rxx"] for x in rxy], "s", mfc="none", color=COLOR["heat"], label=r"$R_{xx}$")
b.axhline(0, color=MUTED, lw=0.6); b.set_xlabel("Fermi energy (bands shaded)"); b.set_ylabel(r"$h/e^2$")
b.set_title(r"Hofstadter, flux 1/5", fontsize=8); b.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_32_hall_bar", out)
r.finish()
