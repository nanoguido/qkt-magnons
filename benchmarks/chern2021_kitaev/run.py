"""
Chern, Zhang and Kim, PRL 126, 147201 (2021): K-Gamma-Gamma' honeycomb magnet polarized by an in-plane field.
Computes, with qkt-magnons and with the independent reference (reference.py):

  1. the frame: cubic axes of frame = "kitaev", theta_z = 180, against their a = [11-2], b = [-110], c = [111];
  2. bands and Berry curvature, point by point, against their Eq. (S3) (physical phases), for fields along
     +a, -a, b and a generic in-plane angle;
  3. Chern numbers for fields along +-a (both parameter sets) and the band touching for the field along b;
  4. kappa^2D/T versus T (1 ... 20 K for |K| = 80 K) for the fields of their Fig. 2 (+a, -a, b, both sets), with
     the reference in the physical (bond) gauge and Eq. (S3) read literally (cell phases, Zeeman entry h);
  5. kappa^2D/T versus the in-plane field angle phi (from a towards b) at 5, 10, 15 K, at h/S|K| = 0.3 (set 1) and
     0.6 (set 2), fields above both critical fields of their Fig. 2;
  6. the classical partially polarized state of the follow-up paper (PRB 103, 174402, Tables I and II),
     relaxed by the package for a field tilted by 60 degrees from c towards a;
  7. independence of the choice of the unit cell (package, two cells) against the cell phases of (S3).

Energies in |K| (K = -1), S = 1/2, field h = x S|K| with x = h/S|K| as in their legends, kappa^2D/T in units of
(pi/6) k_B^2/hbar (their right axes).  Cost: about 1.5 h on one core (k grids N = 300/200 for set 1, 600/400 for set 2).
"""
import copy
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import reference as REF  # noqa: E402
from qktmag import config as C, QKTGrid, responses as R  # noqa: E402
from qktmag.config import kitaev_axes, check_stability  # noqa: E402
from qktmag.engines.kinetic import band_curvature  # noqa: E402
from qktmag.analysis import chern_numbers  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
S = 0.5
SETS = {1: (-1.0, 0.2, -0.02), 2: (-1.0, 0.4, -0.04)}
H_FIG2 = {1: {"+a": 0.2, "-a": 0.2, "b": 0.3}, 2: {"+a": 0.4, "-a": 0.4, "b": 0.6}}   # h/S|K| of their Fig. 2
PHI_FIELD = {"+a": 0.0, "-a": np.pi, "b": np.pi / 2}
H_ANGLE = {1: 0.3, 2: 0.6}
TK = np.linspace(1.0, 20.0, 20)                    # kelvin, |K| = 80 K
TK_ANGLE = np.array([5.0, 10.0, 15.0])
PHI_DEG = np.arange(0.0, 360.0, 7.5)
# k grids per parameter set: set 2 has two bands only ~0.01 |K| apart near a few k points (h/S|K| = 0.6), whose
# Berry curvature peaks need the finer grid; the reference integrates plaquette fluxes and converges faster.
N_MAIN, N_CHECK, N_REF = {1: 300, 2: 600}, {1: 200, 2: 400}, {1: 300, 2: 400}
if os.environ.get("BENCH_QUICK"):                   # smoke test of the script only (coarse grids, few angles)
    N_MAIN, N_CHECK, N_REF = {1: 48, 2: 48}, {1: 36, 2: 36}, {1: 48, 2: 48}
    PHI_DEG, TK = np.arange(0.0, 360.0, 30.0), np.linspace(1.0, 20.0, 5)
UNIT = np.pi / 6                                    # (pi/6) k_B^2/hbar


def model(K, G, Gp, x, phi, sites=None, B=None, dirs=None, relax=False):
    """Polarized state along the in-plane field h = x S|K| (cos phi, sin phi, 0), crystal frame x = a, y = b."""
    c = copy.deepcopy(C.load(os.path.join(HERE, "model.toml")))
    it = c["interaction"][0]; it["K"], it["Gamma"], it["Gamma_p"] = K, G, Gp
    n = [float(np.cos(phi)), float(np.sin(phi)), 0.0]
    c["field"]["B"] = [float(v) for v in (x * S * abs(K) * np.array(n) if B is None else B)]
    c["lattice"]["directions"] = [n, n] if dirs is None else dirs
    if relax:
        c["lattice"]["relax"] = True
    if sites is not None:
        c["lattice"] = {"a1": [np.sqrt(3), 0.0], "a2": [np.sqrt(3) / 2, 1.5], "sites": sites,
                        "directions": c["lattice"]["directions"]}
    return C.model_from_config(c), c


def kappa_over_T(g, TK_list):
    """Transport kappa^2D/T (per area) in units of (pi/6) k_B^2/hbar."""
    out = []
    for tk in np.atleast_1d(TK_list):
        T = tk / REF.K_KELVIN
        out.append(R.linear(g, T, "heat", "gradient")["hall"] / g.cell_area / T / UNIT)
    return np.array(out)


def main():
    t0 = time.time(); out = {"TK": TK, "TK_angle": TK_ANGLE, "phi_deg": PHI_DEG}
    # 1. frame
    ax = kitaev_axes(180.0)
    M = np.array([ax["x"], ax["y"], ax["z"]]).T                          # crystal = M @ cubic
    out["frame_err"] = np.abs(np.array([M @ REF.AX_A, M @ REF.AX_B, M @ REF.AX_C]) - np.eye(3)).max()
    print(f"frame error {out['frame_err']:.1e}", flush=True)

    # 2. bands and Berry curvature, point by point
    cases = [(1, "+a", 0.2, 0.0), (1, "-a", 0.2, np.pi), (1, "b", 0.3, np.pi / 2), (2, "+a", 0.4, 0.0),
             (1, "phi17", 0.3, np.radians(17.0))]
    be, ce = [], []
    for s, name, x, phi in cases:
        m, _ = model(*SETS[s], x, phi)
        g = QKTGrid(m, N=60, shift=0.37)
        k = g.k.reshape(-1, 2)
        E, Om = REF.berry_kubo(k, *SETS[s], x, phi, S=S)
        L = g.L.reshape(-1, 4); O = band_curvature(g).reshape(-1, 4)
        # package order: particles first by decreasing energy -> columns 1 (lower) and 0 (upper)
        be.append(max(np.abs(L[:, 1] - E[:, 0]).max(), np.abs(L[:, 0] - E[:, 1]).max()))
        far = (E[:, 1] - E[:, 0]) > 0.02                                 # away from the touching points (field b)
        ce.append(max(np.abs(O[far, 1] - Om[far, 0]).max(), np.abs(O[far, 0] - Om[far, 1]).max()))
        print(f"set {s} {name}: band error {be[-1]:.1e}, curvature error {ce[-1]:.1e}", flush=True)
    out["band_err"] = np.array(be); out["curv_err"] = np.array(ce)

    # 3. Chern numbers (package: [upper, lower, holes]; reported as [lower, upper]) and the touching for b
    for s in (1, 2):
        for name in ("+a", "-a"):
            m, _ = model(*SETS[s], H_FIG2[s][name], PHI_FIELD[name])
            g = QKTGrid(m, N=N_MAIN[s], shift=0.5)
            ch = chern_numbers(g)
            out[f"chern_set{s}_{name}"] = np.array([ch[1], ch[0]])
            out[f"chern_ref_set{s}_{name}"] = REF.chern(*SETS[s], H_FIG2[s][name], PHI_FIELD[name], N=N_MAIN[s])
            out[f"gap_set{s}_{name}"] = g.min_gap
            print(f"set {s} {name}: Chern (lower, upper) = {out[f'chern_set{s}_{name}']}, ref "
                  f"{out[f'chern_ref_set{s}_{name}']}", flush=True)
    from scipy.optimize import minimize
    for s in (1, 2):
        x = H_FIG2[s]["b"]
        kk, _ = REF.grid(200)
        E, _ = REF.bands_vectors(kk.reshape(-1, 2), *SETS[s], x, np.pi / 2)
        i = np.argmin(E[:, 1] - E[:, 0])
        f = lambda q: np.diff(REF.bands_vectors(q[None], *SETS[s], x, np.pi / 2)[0][0])[0]
        r = minimize(f, kk.reshape(-1, 2)[i], method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-15))
        out[f"gap_b_set{s}"] = r.fun; out[f"k_touch_b_set{s}"] = r.x
        print(f"set {s} b: minimum band gap {r.fun:.1e} at k = {r.x}", flush=True)

    # 4. kappa^2D/T versus T, fields of Fig. 2
    for s in (1, 2):
        for name in ("+a", "-a", "b"):
            x, phi = H_FIG2[s][name], PHI_FIELD[name]
            m, _ = model(*SETS[s], x, phi)
            out[f"emin_set{s}_{name}"] = check_stability(m)
            out[f"kT_set{s}_{name}"] = kappa_over_T(QKTGrid(m, N=N_MAIN[s], shift=0.5), TK)
            out[f"kT_check_set{s}_{name}"] = kappa_over_T(QKTGrid(m, N=N_CHECK[s], shift=0.5), TK)
            print(f"set {s} {name}: kappa/T = {np.round(out[f'kT_set{s}_{name}'], 4)}  ({time.time()-t0:.0f} s)",
                  flush=True)
        T = TK / REF.K_KELVIN
        out[f"ref_bond_set{s}"] = REF.kappa2d(T, *SETS[s], H_FIG2[s]["+a"], 0.0, N=N_REF[s]) / T / UNIT
        out[f"ref_literal_set{s}"] = REF.kappa2d_literal(T, *SETS[s], H_FIG2[s]["+a"], 0.0, N=N_REF[s]) / T / UNIT
        TF = (REF.FIG2A_T if s == 1 else REF.FIG2B_T) / REF.K_KELVIN
        out[f"fig2_T_set{s}"] = TF * REF.K_KELVIN
        out[f"ref_literal_at_fig2_set{s}"] = REF.kappa2d_literal(TF, *SETS[s], H_FIG2[s]["+a"], 0.0, N=N_REF[s]) / TF / UNIT
        m, _ = model(*SETS[s], H_FIG2[s]["+a"], 0.0)
        out[f"ours_at_fig2_set{s}"] = kappa_over_T(QKTGrid(m, N=N_MAIN[s], shift=0.5), TF * REF.K_KELVIN)

    # 5. kappa^2D/T versus the in-plane angle
    for s in (1, 2):
        rows, rows_c, emin = [], [], []
        for p in PHI_DEG:
            m, _ = model(*SETS[s], H_ANGLE[s], np.radians(p))
            emin.append(check_stability(m))
            rows.append(kappa_over_T(QKTGrid(m, N=N_MAIN[s], shift=0.5), TK_ANGLE))
            rows_c.append(kappa_over_T(QKTGrid(m, N=N_CHECK[s], shift=0.5), TK_ANGLE))
        out[f"angle_set{s}"] = np.array(rows); out[f"angle_check_set{s}"] = np.array(rows_c)
        out[f"angle_emin_set{s}"] = np.array(emin)
        print(f"set {s}: angle sweep done, kappa/T(phi = 0) = {rows[0]}  ({time.time()-t0:.0f} s)", flush=True)

    # 6. classical partially polarized state (PRB 103, 174402, Tables I and II)
    for tab, (gpar, gperp) in (("I", (1.0, 1.0)), ("II", (2.3, 1.3))):
        table = REF.TABLE_I if tab == "I" else REF.TABLE_II
        ours, ref = [], []
        for x in table[:, 0]:
            t = np.radians(60.0)
            B = x * S * np.array([gpar * np.sin(t), 0.0, gperp * np.cos(t)])          # crystal (a, b, c)
            m, _ = model(*SETS[1], x, 0.0, B=B, dirs=[[1.0, 0.0, 0.3], [1.0, 0.0, 0.3]], relax=True)
            ours.append(np.asarray(m["directions"])[0])
            ref.append(REF.uniform_canting(x, gpar, gperp))
        out[f"table{tab}_ours"] = np.array(ours); out[f"table{tab}_uniform"] = np.array(ref)

    # 7. choice of the unit cell
    T = 10.0 / REF.K_KELVIN
    vals = []
    for sites in ([[0.0, 0.0], [0.0, -1.0]], [[0.0, 0.0], [np.sqrt(3) / 2, 0.5]]):
        m, _ = model(*SETS[1], 0.2, 0.0, sites=sites)
        g = QKTGrid(m, N=N_CHECK[1], shift=0.5)
        vals.append(R.linear(g, T)["hall"] / g.cell_area / T / UNIT)
    out["cell_ours"] = np.array(vals)
    out["cell_ref"] = np.array([REF.kappa2d(T, *SETS[1], 0.2, 0.0, N=N_REF[1], gauge=gg)[0] / T / UNIT
                                for gg in ("bond", "cell", "cell_x")])
    print(f"cells: package {vals}, reference bond/cell/cell_x {out['cell_ref']}", flush=True)

    _, cfg = model(*SETS[1], 0.2, 0.0)
    common.save(__file__, out, dict(model=cfg, sets={str(k): v for k, v in SETS.items()},
                                     h_fig2={str(k): v for k, v in H_FIG2.items()}, h_angle=H_ANGLE,
                                     N=dict(main=N_MAIN, check=N_CHECK, reference=N_REF), K_kelvin=REF.K_KELVIN,
                                     units="kappa^2D/T in (pi/6) k_B^2/hbar; T in K for |K| = 80 K",
                                     frame="frame = kitaev, theta_z = 180: crystal x = a = [11-2], y = b = [-110]"))
    print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
