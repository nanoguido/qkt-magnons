"""Tutorial 30: Majorana nanowire and Josephson junctions.  Checks:
  * Rashba nanowire (Lutchyn, Sau, Das Sarma 2010; Oreg, Refael, von Oppen 2010): the Majorana number flips at
    V_z = sqrt(Delta^2 + mu^2) (mu from the k = 0 band energy), where the gap at k = 0, |V_z - sqrt(Delta^2 + mu^2)|,
    closes; one Majorana at each end of a finite wire above it, none below;
  * normal lead - wire: G(0) = 2 e^2/h for every barrier in the topological phase (Law, Lee and Ng 2009); in the
    trivial phase G(0) -> 0 as tau_N^2 behind a barrier (Andreev reflection is a two-particle process);
  * s-wave S | S junction (the same wire at B = 0), short-junction closed forms, which hold for Delta / E_F -> 0:
    we compute at Delta = 0.2 and 0.1 and extrapolate linearly to Delta -> 0 (the deviations are linear in Delta):
      Andreev levels E = Delta sqrt(1 - tau sin^2(phi/2)) (Beenakker 1991; tau = 1: Kulik-Omelyanchuk),
      current I = (e Delta^2 tau / 2 hbar) sin(phi) tanh(E/2T) / E, tunnel limit I_c R_N = (pi Delta/2e) tanh(Delta/2T)
      (Ambegaokar-Baratoff), with tau the normal-state transmission of the same junction;
  * topological junction (Kitaev chain; the nanowire): E = +-Delta_0 sqrt(tau) cos(phi/2) (Kwon, Sengupta and
    Yakovenko 2004), crossing zero at phi = pi; followed at fixed fermion parity the level is 4 pi periodic, whereas
    the s-wave level is 2 pi periodic and never reaches zero behind a barrier;
  * qkt run [josephson] (the nanowire junction of the input file): levels and currents as the Python API, the
    followed level changes sign under phi -> phi + 2 pi."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, load, inputs  # noqa: E402

out = results_folder("tutorial_30")
cfg = inputs(out)
fin, nsj, jos = load(out, "finite.json"), load(out, "andreev.json"), load(out, "josephson.json")

from qinetic import analysis as AN                                    # noqa: E402
from qinetic.geometries import finite as FN, transport as TR           # noqa: E402
from qinetic.geometries import josephson as JJ                         # noqa: E402
from qinetic.inputs import config as C                                 # noqa: E402

hop = cfg["hopping"][0]["bonds"]
t, alpha = -hop[0][4], hop[2][4]
Vz, D = cfg["onsite"][0]["eps"], cfg["pairing"][0]["bonds"][0][4]
mu = cfg["model"]["mu"] + 2 * t                                        # from the k = 0 band energy -2t


def wire(Vz_=Vz, mu_=mu, D_=D):
    """The input wire with another Zeeman energy, chemical potential (from the k = 0 energy) or pairing."""
    c = copy.deepcopy(cfg)
    c["onsite"][0]["eps"], c["onsite"][1]["eps"] = Vz_, -Vz_
    c["model"]["mu"] = mu_ - 2 * t
    c["pairing"][0]["bonds"][0][4] = D_
    return C.model_from_config(c)


def kitaev(mu_, D_, t_=1.0):
    return C.model_from_config({"model": {"hamiltonian": "quadratic", "statistics": "fermi", "mu": mu_},
                                "lattice": {"a1": [1.0, 0.0], "a2": [0.0, 1.0], "sites": [[0, 0]]},
                                "hopping": [{"bonds": [[0, 0, 1, 0, -t_]]}], "pairing": [{"bonds": [[0, 0, 1, 0, D_]]}]})


def richardson(f, x=(0.2, 0.1)):
    """Linear extrapolation to Delta -> 0 from Delta = x[0] and x[1] = x[0] / 2."""
    return 2 * f(x[1]) - f(x[0])


r = Report("Tutorial 30: Majorana nanowire, Josephson junctions")

# ------------------------------------------------------------------ 1. the nanowire
Vc = np.hypot(D, mu)
lo, hi = 0.0, 1.0                                                      # M(lo) = +1, M(hi) = -1
for _ in range(30):                                                    # bracket 1e-9
    mid = 0.5 * (lo + hi)
    lo, hi = (lo, mid) if AN.majorana_number(wire(Vz_=mid))["M"] == -1 else (mid, hi)
r.close("transition V_z where M flips (bisection)", 0.5 * (lo + hi), Vc, rtol=5e-9,
        source="sqrt(Delta^2 + mu^2), LSD / ORvO")
r.equal("Majorana number for V_z = 0, 0.2, 0.6, 1", [AN.majorana_number(wire(Vz_=v))["M"] for v in (0, 0.2, 0.6, 1)],
        [1, 1, -1, -1], source="M = -1 above the transition")
E0k = np.min(np.abs(np.linalg.eigvalsh(wire().H(np.zeros(2)))))
r.close("gap at k = 0", E0k, abs(Vz - Vc), atol=1e-12, source="|V_z - sqrt(Delta^2 + mu^2)|")
mj = fin["majorana"]
r.true("150 sites, V_z = 0.6: one Majorana at each end", min(max(mj["left"]), 1 - min(mj["left"])) > 0.999,
       f"E0 = {mj['E0']:.1e}, left-half weights {mj['left'][0]:.4f}, {mj['left'][1]:.4f}", source="topological")
triv = wire(Vz_=0.2)
E0 = {(v_, L): FN.majorana_modes(wire(Vz_=v_), L)["E0"] for v_ in (0.6, 0.2) for L in (100, 150)}
r.true("lowest level, 100 -> 150 sites: V_z = 0.6 falls, V_z = 0.2 stays",
       E0[0.6, 150] < 0.1 * E0[0.6, 100] and abs(E0[0.2, 150] / E0[0.2, 100] - 1) < 0.01,
       f"{E0[0.6, 100]:.1e} -> {E0[0.6, 150]:.1e};  {E0[0.2, 100]:.4f} -> {E0[0.2, 150]:.4f}",
       source="Majorana splitting ~ e^(-L/xi); trivial: finite")

i0 = int(np.argmin(np.abs(np.asarray(nsj["E"]))))
r.close("G(0), barrier U = 1 (qkt run)", nsj["G"][i0], 2.0, atol=1e-5, source="Majorana: 2 e^2/h")
m = wire()
for U in (0.0, 3.0):
    g = TR.andreev_conductance(m, 1, [1e-9], Nx=5, barrier=U, eta=1e-11)["G"][0]
    r.close(f"G(0), barrier U = {U:g}", g, 2.0, atol=1e-6, source="any barrier (Law, Lee, Ng)")
Gt = {U: TR.andreev_conductance(triv, 1, [1e-9], Nx=60, barrier=U)["G"][0] for U in (3.0, 6.0, 12.0)}
tauN = {U: JJ.junction(triv, 2, 2, barrier=U).normal_transmission(0.0)[0] for U in Gt}
r.true("trivial wire (V_z = 0.2): G(0), U = 3, 6, 12", Gt[3.0] < 0.05 and Gt[3.0] > Gt[6.0] > Gt[12.0],
       ", ".join(f"{g:.2e}" for g in Gt.values()), source="-> 0 behind a barrier")
r.close("trivial wire: G(0) / tau_N^2, U = 12 vs U = 6", Gt[12.0] / tauN[12.0] ** 2, Gt[6.0] / tauN[6.0] ** 2,
        rtol=0.05, source="tunnel limit G ~ tau_N^2 (O(tau_N) corrections)")

# ------------------------------------------------------------------ 2. s-wave junction: the wire at B = 0
mu_s = 1.5                                                             # E_F = 1.5 above the k = 0 band energy


from functools import lru_cache


@lru_cache(maxsize=None)
def sj(D_, U):
    """Short s-wave junction: two segments of 12 / Delta sites (~6 coherence lengths), delta barrier U at the
    contact."""
    return JJ.junction(wire(Vz_=0.0, mu_=mu_s, D_=D_), int(12 / D_), int(12 / D_), barrier=U)


# normal-state transmission: Rashba coupling is a pure gauge in 1D at B = 0, so the barrier sees a chain with
# hopping t' = sqrt(t^2 + alpha^2): tau = v^2 / (v^2 + U^2), v = 2 t' sin k_F, cos k_F = -mu0 / (2 t')
tp = np.hypot(t, alpha)
v = 2 * tp * np.sqrt(1 - ((mu_s - 2 * t) / (2 * tp)) ** 2)
tau1 = sj(0.1, 1.0).normal_transmission(0.0)[0] / 2                   # one spin-degenerate channel
r.close("tau_N, barrier U = 1 (Caroli, both spins / 2)", tau1, v ** 2 / (v ** 2 + 1.0), rtol=1e-6,
        source="delta barrier on a chain, v^2/(v^2+U^2)")
lv = sj(0.2, 1.0).andreev_levels([np.pi / 2], 2)[0]
r.close("Andreev level, spin (Kramers) degeneracy", lv[1] - lv[0], 0.0, atol=1e-10, source="B = 0")
ph = np.pi / 2
r.close("ABS / Delta, tau = 1, phi = pi/2 (Delta -> 0)",
        richardson(lambda d: sj(d, 0.0).andreev_levels([ph])[0, 0] / d, (0.1, 0.05)), np.cos(ph / 2), rtol=2e-3,
        source="cos(phi/2), Kulik-Omelyanchuk")
for p in (np.pi / 2, np.pi):
    r.close(f"ABS / Delta, U = 1, phi = {p / np.pi:g} pi (Delta -> 0)",
            richardson(lambda d: sj(d, 1.0).andreev_levels([p])[0, 0] / d, (0.1, 0.05)),
            JJ.beenakker_levels(p, 1.0, tau1), rtol=2e-3,
            source="sqrt(1 - tau sin^2(phi/2)), Beenakker")
r.close("current, tau = 1, T = 0, phi = pi/2: hbar I / e Delta (Delta -> 0)",
        richardson(lambda d: sj(d, 0.0).current([ph])[0] / d), np.sin(ph / 2), rtol=1e-2,
        source="sin(phi/2), Kulik-Omelyanchuk")
r.close("current, U = 1, T = Delta/2, phi = pi/2 (Delta -> 0)",
        richardson(lambda d: sj(d, 1.0).current([ph], 0.5 * d)[0] / d), JJ.beenakker_current(ph, 1.0, tau1, 0.5),
        rtol=1e-2, source="Beenakker 1991")
F = sj(0.2, 1.0).free_energy([ph - 1e-4, ph + 1e-4], 0.1)
r.close("I = (2e/hbar) dF/dphi (U = 1, T = Delta/2)", sj(0.2, 1.0).current([ph], 0.1)[0], 2 * (F[1] - F[0]) / 2e-4,
        rtol=1e-6, source="thermodynamics, exact")
tau20 = sj(0.1, 20.0).normal_transmission(0.0)[0] / 2


def IcRN(d, T):
    """I_c R_N / (pi Delta / 2e) = 2 hbar I_c / (e tau Delta) (R_N = h / 2 e^2 tau); I_c from a parabola at pi/2."""
    x = np.pi / 2 + np.array([-0.15, 0.0, 0.15])
    y = sj(d, 20.0).current(x, T)
    a, b, c = np.polyfit(x, y, 2)
    return 2 * (c - b ** 2 / (4 * a)) / (tau20 * d)


for f in (0.0, 0.5):
    r.close(f"tunnel limit (tau = {tau20:.3f}): I_c R_N / (pi Delta / 2e), T = {f:g} Delta (Delta -> 0)".replace("T = 0 Delta", "T = 0"),
            richardson(lambda d: IcRN(d, f * d)), np.tanh(1 / (2 * f)) if f else 1.0, rtol=5e-3,
            source="tanh(Delta/2T), Ambegaokar-Baratoff (O(tau) corr.)")

# ------------------------------------------------------------------ 3. topological junctions: 4 pi periodicity
mu_k = 0.5
kF = np.arccos(-mu_k / 2)                                              # Kitaev chain band -2t cos k - mu


def kj(D_, U=1.0):
    return JJ.junction(kitaev(mu_k, D_), int(12 / D_), int(12 / D_), barrier=U)


tauk = kj(0.1).normal_transmission(0.0)[0]
r.close("Kitaev junction, U = 1: E(0) / (Delta_0 sqrt(tau)) (Delta -> 0)",
        richardson(lambda d: kj(d).follow([0.0])["E"][0] / (2 * d * np.sin(kF) * np.sqrt(tauk)), (0.1, 0.05)), 1.0,
        rtol=2e-3, source="Kwon, Sengupta, Yakovenko; Delta_0 = 2 Delta sin k_F")
phis = np.unique(np.r_[0.0, (np.arange(80) + 0.5) * np.pi / 20, 2 * np.pi, 4 * np.pi])    # avoids phi = pi, 3 pi
i2 = int(np.argmin(np.abs(phis - 2 * np.pi)))
br = kj(0.1).follow(phis)
r.close("Kitaev junction: E(2 pi) / E(0), level followed", br["E"][i2] / br["E"][0], -1.0, atol=1e-9,
        source="4 pi periodic (Kitaev 2001)")
r.close("Kitaev junction: E(4 pi) / E(0)", br["E"][-1] / br["E"][0], 1.0, atol=1e-9, source="")
cross = phis[:-1][np.nonzero(np.diff(np.sign(br["E"])))[0]]
r.true("Kitaev junction: the level changes sign in", np.allclose(cross, [np.pi - np.pi / 40,
       3 * np.pi - np.pi / 40], atol=1e-9), ", ".join(f"({c / np.pi:.3f}, {c / np.pi + 0.05:.3f}) pi" for c in cross),
       source="phi = pi, 3 pi (parity protected)")
pw = np.unique(np.r_[0.0, (np.arange(40) + 0.5) * np.pi / 10, 2 * np.pi, 4 * np.pi])
bw = JJ.junction(wire(), 120, 120, barrier=1.0).follow(pw)
i2w = int(np.argmin(np.abs(pw - 2 * np.pi)))
r.close("nanowire junction (V_z = 0.6, U = 1): E(2 pi) / E(0)", bw["E"][i2w] / bw["E"][0], -1.0, atol=1e-9,
        source="4 pi periodic")
ps = np.linspace(np.pi, 3 * np.pi, 41)
bs = sj(0.2, 1.0).follow(ps)
r.true("s-wave junction (U = 1): level followed from pi to 3 pi stays > 0 and returns",
       bs["E"].min() > 0 and abs(bs["E"][-1] - bs["E"][0]) < 1e-12,
       f"min E / Delta = {bs['E'].min() / 0.2:.4f}", source="2 pi periodic, gap Delta sqrt(1 - tau)")

# ------------------------------------------------------------------ 4. qkt run [josephson] vs the Python API
pj = cfg["josephson"]
jr = JJ.junction(m, pj["n_left"], pj["n_left"], barrier=pj["barrier"])
idx = [0, 10, 25]                                                      # phi = 0.05, 1.05, 2.55 pi
ph_run = np.asarray(jos["phi"])[idx]
lv_api = jr.andreev_levels(ph_run, pj["levels"])
r.close("[josephson] levels E_n(phi) vs JosephsonJunction.andreev_levels, max deviation",
        np.max(np.abs(np.asarray(jos["E"])[idx] - lv_api)), 0.0, atol=1e-12, source="same BdG matrix")
dI = max(np.max(np.abs(np.asarray(jos["I"])[a][idx] - jr.current(ph_run, t))) for a, t in enumerate(jos["T"]))
r.close("[josephson] current I(phi), T = 0 and 0.05, vs JosephsonJunction.current", dI, 0.0, atol=1e-12,
        source="same formula")
Ef = np.asarray(jos["follow"]["E"])                                    # grid step pi / 10: phi + 2 pi is 20 steps on
r.close("[josephson] followed level: max |E(phi + 2 pi) + E(phi)| / E(0.05 pi)",
        np.max(np.abs(Ef[20:] + Ef[:-20])) / Ef[0], 0.0, atol=1e-9, source="4 pi periodic (topological)")
r.finish()
