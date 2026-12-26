"""Tutorial 35: chiral phonons of hexagonal boron nitride (honeycomb B-N lattice, in-plane modes).  Checks:
  * the phonon frequencies of the package at K against an independent dynamical matrix built here from the springs
    of input.toml (D_ij(k) = sum_R Phi_ij(R) e^{ik.(R + r_j - r_i)} / sqrt(m_i m_j));
  * Zhang and Niu, PRL 115, 115502 (2015), Fig. 1 (their model: nearest-neighbour springs K_L = 1, K_T = 0.25,
    m_A = 1, m_B = 1.2): at K band 2 moves only sublattice B (s_B = -1), band 3 only A (s_A = +1), bands 1 and 4
    both, in opposite senses (|s| < 1); pseudo angular momentum l_ph = 0, 1, -1, 0 (K) and 0, -1, 1, 0 (K');
  * the same for the hBN input (B and N masses, next-nearest-neighbour springs), and the rotation-centre
    dependence of l_ph;
  * time reversal: l_n(K') = -l_n(K), l_n(-k) = -l_n(k) on a grid, and the equilibrium angular momentum J = 0
    (Zhang and Niu, PRL 112, 085503 (2014));
  * the Raman (spin-phonon) term h L^z (tutorial 21) breaks time reversal: J != 0, odd in h;
  * with the flexural modes (directions = "xyz"): they carry no angular momentum along z, the in-plane modes are
    unchanged (the mirror z -> -z decouples them).

Conventions.  Phonon angular momentum of mode n (units of hbar; Zhang and Niu 2014) l_n = eps^dag S^z eps,
S^z = sum_alpha (|R_alpha><R_alpha| - |L_alpha><L_alpha|), |R> = (1, i)/sqrt2 the counter-clockwise circular motion
of one sublattice (time dependence e^{-i w t}), eps the mass-weighted eigenvector, eps^dag eps = 1; per sublattice
s_alpha = 2 Im(x_alpha^* y_alpha).  Pseudo angular momentum (Zhang and Niu 2015): the counter-clockwise rotation by
2 pi/3 about a centre c maps the displacement field onto itself, (C3 u)(r) = R3 u(c + R3^-1 (r - c)), and
C3 u_k = e^{-i (2 pi/3) l_ph} u_k, l_ph in {-1, 0, 1}.  With u_alpha(R) = eps_alpha e^{ik.(R + r_alpha)} this gives
    e^{-i (2 pi/3) l_ph} = sum_alpha eps_alpha^dag R3 eps_alpha e^{iK.(s_alpha - r_alpha)},  s_alpha = c + R3^-1 (r_alpha - c),
the product of the spin part (R3 |R> = e^{-i 2pi/3} |R>: l^s = +1 for R, -1 for L) and the orbital (Bloch) part.
Lattice of the package (honeycomb preset): a1 = (sqrt3, 0), a2 = (sqrt3/2, 3/2), A at (0, 0), B at (0, -1),
K = (4 pi / 3 sqrt3, 0) = (4 pi / 3a, 0) with a = sqrt3 the lattice constant, as in Zhang and Niu (primitive vectors
(a, 0), (a/2, sqrt3 a/2)); rotation centre c = the hexagon centre (sqrt3/2, -1/2): there l^o_A = +tau, l^o_B = -tau
(tau = +1 at K), as in their Fig. 1(b)."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, ROOT  # noqa: E402

from qinetic import QKTGrid, analysis as AN                    # noqa: E402
from qinetic.engines.diagonalize import colpa_grid             # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402

out = results_folder("tutorial_35")
cfg = inputs(out)
Ts = cfg["calculation"]["temperatures"]

S3 = np.sqrt(3)
a1, a2 = np.array([S3, 0.0]), np.array([S3 / 2, 1.5])
rs = np.array([[0.0, 0.0], [0.0, -1.0]])                       # A (boron), B (nitrogen)
K = np.array([4 * np.pi / (3 * S3), 0.0])
KP = -K
HEX = np.array([S3 / 2, -0.5])                                 # centre of a hexagon around A and B
th = 2 * np.pi / 3
R3 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])   # counter-clockwise by 2 pi / 3


def with_(masses=None, springs=None, raman=None, directions=None):
    """The input with other masses, springs [(shell, kL, kT, kZ), ...], Raman term or displacement directions."""
    c = copy.deepcopy(cfg)
    if masses is not None:
        c["phonons"]["masses"] = list(masses)
    if springs is not None:
        c["force"] = [dict(shell=s, longitudinal=kl, transverse=kt, **({"out_of_plane": kz} if kz else {}))
                      for s, kl, kt, kz in springs]
    if raman is not None:
        c["phonons"]["raman"] = raman
    if directions is not None:
        c["phonons"]["directions"] = directions
    return c


# ------------------------------------------------------------------ independent in-plane dynamical matrix
def dynamical(k, c):
    """D(k) in the position gauge, (x_A, y_A, x_B, y_B), from the springs of config c (shells 1 and 2 of the
    honeycomb lattice: |d| = 1 and sqrt3)."""
    m = np.repeat(np.asarray(c["phonons"]["masses"], float), 2)
    sp = {f["shell"]: (f.get("longitudinal", 0.0), f.get("transverse", 0.0)) for f in c["force"]}
    P = np.zeros((4, 4), complex)
    for n1 in range(-2, 3):
        for n2 in range(-2, 3):
            for i in range(2):
                for j in range(2):
                    d = n1 * a1 + n2 * a2 + rs[j] - rs[i]
                    L = np.linalg.norm(d)
                    shell = 1 if abs(L - 1) < 1e-9 else 2 if abs(L - S3) < 1e-9 else None
                    if shell not in sp:
                        continue
                    kL, kT = sp[shell]
                    e = d / L; ep = np.array([-e[1], e[0]])
                    S = kL * np.outer(e, e) + kT * np.outer(ep, ep)
                    P[2 * i:2 * i + 2, 2 * i:2 * i + 2] += S                 # acoustic sum rule
                    P[2 * i:2 * i + 2, 2 * j:2 * j + 2] -= S * np.exp(1j * k @ d)
    return P / np.sqrt(np.outer(m, m))


def modes_independent(k, c):
    """Frequencies (ascending), eigenvectors eps (columns), s_A, s_B of every in-plane mode at k."""
    w2, V = np.linalg.eigh(dynamical(k, c))
    sA = 2 * np.imag(np.conj(V[0]) * V[1]); sB = 2 * np.imag(np.conj(V[2]) * V[3])
    return np.sqrt(np.abs(w2)), V, sA, sB


def pseudo(eps, k, centre):
    """C3 eigenvalue lambda of the mode eps at k about `centre`, and l_ph = -(3 / 2 pi) arg lambda."""
    lam = 0.0
    for i in range(2):
        s = centre + R3.T @ (rs[i] - centre)                   # the atom that the rotation carries onto r_i
        lam += np.vdot(eps[2 * i:2 * i + 2], R3 @ eps[2 * i:2 * i + 2]) * np.exp(1j * k @ (s - rs[i]))
    return lam, -np.angle(lam) / th


# ------------------------------------------------------------------ the package at arbitrary k
def modes_package(model, ks):
    """Phonon frequencies (ascending) and angular momenta at the points ks, from the package's Bloch Hamiltonian
    (Colpa's para-unitary diagonalization) with the normalization of analysis.phonon_angular_momentum
    (|u^dag eta u| = 1, l = u^dag L^z u); also the part of l on each site (L^z restricted to one atom)."""
    ks = np.atleast_2d(ks)
    eta = np.diag(np.asarray(model.species.metric, float))
    L, T, _ = colpa_grid(model.H(ks), eta)
    npart = T.shape[-1] // 2
    u = T[..., :npart]                                         # particle bands, decreasing frequency
    u = u / np.sqrt(np.abs(np.einsum("...in,i,...in->...n", np.conj(u), eta, u)))[..., None, :]
    Lz = model.extra["angular_momentum"]
    nd = len(model.extra["displacements"])
    l = np.real(np.einsum("...in,ij,...jn->...n", np.conj(u), Lz, u))
    site = []
    for a in range(2):
        P = np.zeros(Lz.shape[0]); P[a * nd:(a + 1) * nd] = 1; P[npart + a * nd:npart + (a + 1) * nd] = 1
        site.append(np.real(np.einsum("...in,ij,...jn->...n", np.conj(u), (P[:, None] * Lz * P[None, :]), u)))
    o = np.arange(npart)[::-1]                                 # ascending frequency
    return L[..., :npart][..., o], l[..., o], site[0][..., o], site[1][..., o]


r = Report("Tutorial 35: chiral phonons of hBN (Zhang and Niu 2014, 2015)")

# ------------------------------------------------------------------ 1. Zhang and Niu's model, Fig. 1
zn = with_(masses=[1.0, 1.2], springs=[(1, 1.0, 0.25, 0.0)])
mzn = C.model_from_config(zn)
for kk, name, lref in ((K, "K", [0, 1, -1, 0]), (KP, "K'", [0, -1, 1, 0])):
    w, V, sA, sB = modes_independent(kk, zn)
    wp, lp, pA, pB = (x[0] for x in modes_package(mzn, kk))
    r.close(f"Zhang-Niu model, frequencies at {name}: package vs dynamical matrix, max dev.", np.max(np.abs(wp - w)),
            0.0, atol=1e-10, source=f"w = {', '.join(f'{x:.4f}' for x in w)}")
    r.close(f"Zhang-Niu model, l_A and l_B at {name}: package vs eps^dag S eps, max dev.",
            max(np.max(np.abs(pA - sA)), np.max(np.abs(pB - sB))), 0.0, atol=1e-10, source="same definition")
    lph = [pseudo(V[:, n], kk, HEX)[1] for n in range(4)]
    r.equal(f"Zhang-Niu model, pseudo angular momentum l_ph of bands 1-4 at {name}", [int(round(x)) for x in lph],
            lref, source="their Fig. 1(c)")
w, V, sA, sB = modes_independent(K, zn)
r.equal("Zhang-Niu model at K: (s_A, s_B) of bands 2 and 3",
        [[float(round(v, 10)) + 0.0 for v in (sA[n], sB[n])] for n in (1, 2)], [[0.0, -1.0], [1.0, 0.0]],
        source="s_A = 0, s_B = -1 (band 2); s_A = 1, s_B = 0 (band 3)")
r.true("Zhang-Niu model at K: bands 1 and 4, A left- and B right-handed, |s| < 1",
       all(sA[n] < 0 < sB[n] and max(-sA[n], sB[n]) < 1 for n in (0, 3)),
       f"(s_A, s_B) = ({sA[0]:+.3f}, {sB[0]:+.3f}), ({sA[3]:+.3f}, {sB[3]:+.3f})", source="their text below Eq. (3)")

# ------------------------------------------------------------------ 2. hBN: valleys and time reversal
model = C.model_from_config(cfg)
w, lK, lA, lB = (x[0] for x in modes_package(model, K))
_, lKp, _, _ = (x[0] for x in modes_package(model, KP))
wi, Vh, sA, sB = modes_independent(K, cfg)
r.close("hBN, frequencies at K: package vs dynamical matrix, max dev.", np.max(np.abs(w - wi)), 0.0, atol=1e-10,
        source=f"w = {', '.join(f'{x:.4f}' for x in w)}")
r.close("hBN, l_n(K') + l_n(K), max over the four bands", np.max(np.abs(lKp + lK)), 0.0, atol=1e-10,
        source="time reversal: valley contrast")
r.close("hBN, band 2 at K: l (moves only N, clockwise)", lK[1], -1.0, atol=1e-10,
        source=f"-1; l_B(N) = {lB[1]:+.6f}, l_A(B) = {lA[1]:+.1e}")
r.close("hBN, band 3 at K: l (moves only B, counter-clockwise)", lK[2], 1.0, atol=1e-10,
        source=f"+1; l_A(B) = {lA[2]:+.6f}, l_B(N) = {lB[2]:+.1e}")
r.true("hBN, bands 1 and 4 at K: both atoms, opposite senses, |l| < 1",
       all(lA[n] * lB[n] < 0 and abs(lK[n]) < 1 for n in (0, 3)),
       f"l = {lK[0]:+.4f} ({lA[0]:+.3f} B, {lB[0]:+.3f} N), {lK[3]:+.4f} ({lA[3]:+.3f}, {lB[3]:+.3f})",
       source="mixed: same l_ph for A left and B right")
tab = {}
for kk, name, tau in ((K, "K", 1), (KP, "K'", -1)):
    _, Vv, _, _ = modes_independent(kk, cfg)
    for cn, c0 in (("hexagon centre", HEX), ("B atom (site A)", rs[0]), ("N atom (site B)", rs[1])):
        lam = [pseudo(Vv[:, n], kk, c0) for n in range(4)]
        tab[name, cn] = [int(round(x[1])) for x in lam]
        r.close(f"hBN, C3 about the {cn} at {name}: max |1 - |lambda|| and distance of l_ph to an integer",
                max(max(abs(1 - abs(x[0])), abs(x[1] - round(x[1]))) for x in lam), 0.0, atol=1e-10,
                source=f"l_ph = {tab[name, cn]}")
    r.equal(f"hBN, l_ph about the hexagon centre at {name}", tab[name, "hexagon centre"],
            [0, tau, -tau, 0], source="Zhang-Niu Fig. 1(c)")
    wrap = lambda x: [int((v + 1) % 3) - 1 for v in x]                    # to {-1, 0, 1}
    r.equal(f"hBN, about the B / N atom at {name}: l_ph(hexagon) -+ tau (mod 3)",
            [tab[name, "B atom (site A)"], tab[name, "N atom (site B)"]],
            [wrap(np.array(tab[name, "hexagon centre"]) - tau), wrap(np.array(tab[name, "hexagon centre"]) + tau)],
            source="orbital part shifts with the centre")

# ------------------------------------------------------------------ 3. the whole zone: package function, J
g = QKTGrid(model, N=36, shift=0.5)                            # symmetric under k -> -k (shift 1/2), avoids Gamma
pam = AN.phonon_angular_momentum(g, Ts[0])
_, lgrid, _, _ = modes_package(model, g.k.reshape(-1, 2))
r.close("analysis.phonon_angular_momentum vs the explicit formula on the grid, max dev.",
        np.max(np.abs(pam["l"].reshape(-1, 4)[:, ::-1] - lgrid)), 0.0, atol=1e-9, source="same definition")
lk = pam["l"]
r.close("l_n(-k) + l_n(k), max over the grid", np.max(np.abs(lk + lk[::-1, ::-1])), 0.0, atol=1e-10,
        source="time reversal (Zhang-Niu 2014)")
for T in Ts:
    p = AN.phonon_angular_momentum(g, T)
    scale = np.mean(np.sum(np.abs(lk) * (1 / np.expm1(g.L[..., :4] / T) + 0.5), -1))
    r.close(f"J / sum |l| (n_B + 1/2), T = {T:g}, no Raman term", p["J"] / scale, 0.0, atol=1e-12,
            source="J = 0 with time reversal")
hs = [0.02, -0.02]
J = {h: AN.phonon_angular_momentum(QKTGrid(C.model_from_config(with_(raman=h)), N=36, shift=0.5), Ts[-1]) for h in hs}
r.true(f"Raman term h = 0.02, T = {Ts[-1]:g}: J != 0", abs(J[0.02]["J"]) > 1e-4,
       f"J = {J[0.02]['J']:+.4e} (thermal {J[0.02]['J_thermal']:+.3e}, zero-point {J[0.02]['J_zero_point']:+.3e})",
       source="time reversal broken (tutorial 21)")
r.close("J(-h) / J(h)", J[-0.02]["J"] / J[0.02]["J"], -1.0, rtol=1e-9, source="odd in h")

# ------------------------------------------------------------------ 4. with the flexural modes
xyz = with_(springs=[(f["shell"], f["longitudinal"], f["transverse"], z)
                     for f, z in zip(cfg["force"], (0.1, 0.02))], directions="xyz")
w6, l6, _, _ = (x[0] for x in modes_package(C.model_from_config(xyz), K))
inpl = np.array([np.argmin(np.abs(w6 - x)) for x in w])
flex = np.setdiff1d(np.arange(6), inpl)
r.close("xyz: in-plane frequencies and l at K unchanged, max dev.",
        max(np.max(np.abs(w6[inpl] - w)), np.max(np.abs(l6[inpl] - lK))), 0.0, atol=1e-10,
        source="mirror z -> -z decouples")
r.close("xyz: l of the two flexural modes at K, max |l|", np.max(np.abs(l6[flex])), 0.0, atol=1e-12,
        source="out-of-plane motion: no L^z")

# ------------------------------------------------------------------ reference figure
import matplotlib                                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.colors import LinearSegmentedColormap         # noqa: E402
from qinetic.exporters import figures as FG                    # noqa: E402  (style and colors of qkt's figures)

x = np.linspace(-1, 1, 400)                                    # K' -> Gamma -> K along kx (even count: avoids Gamma)
wp, lp, _, _ = modes_package(model, x[:, None] * K[None, :])
cmap = LinearSegmentedColormap.from_list("l", [FG.COLOR["heat"], "#d9d7d0", FG.COLOR["spin"]])
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3), gridspec_kw=dict(width_ratios=[1.3, 1]))
for n in range(4):
    sc = a.scatter(x, wp[:, n], c=lp[:, n], cmap=cmap, vmin=-1, vmax=1, s=3, lw=0)
a.set_xticks([-1, 0, 1]); a.set_xticklabels(["K'", r"$\Gamma$", "K"])
a.set_ylabel(r"$\omega$ ($\sqrt{k_{L1}/\mathrm{amu}}$)")
for n, (wn, ln) in enumerate(zip(w, lK)):
    a.annotate(f"{ln:+.2f}", (1, wn), xytext=(4, 0), textcoords="offset points", fontsize=6, va="center")
fig.colorbar(sc, ax=a, label=r"phonon angular momentum $l_n$ ($\hbar$)", pad=0.12)
hh = np.linspace(-0.04, 0.04, 9)
Jh = [AN.phonon_angular_momentum(QKTGrid(C.model_from_config(with_(raman=float(h))), N=24, shift=0.5), Ts[-1])
      for h in hh]
b.plot(hh, [j["J"] for j in Jh], "o-", color=FG.COLOR["spin"], ms=3, label="J")
b.plot(hh, [j["J_thermal"] for j in Jh], "--", color=FG.COLOR["heat"], label="thermal")
b.plot(hh, [j["J_zero_point"] for j in Jh], ":", color=FG.INK, label="zero point")
b.axhline(0, color=FG.MUTED, lw=0.6)
b.set_xlabel(r"Raman coupling $h$"); b.set_ylabel(rf"$J$ per cell ($\hbar$), T = {Ts[-1]:g}")
b.legend(fontsize=7)
fig.tight_layout()
for folder in (out, os.path.join(ROOT, "docs", "images")):
    if os.path.isdir(folder):
        fig.savefig(os.path.join(folder, "tutorial_35_chiral_phonons.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
r.finish()
