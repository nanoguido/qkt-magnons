"""
Command line interface.

    qkt check  input.toml     model summary, bonds per shell, magnon gap, stability
    qkt bands  input.toml     magnon bands along a high-symmetry path (Gamma-M-K-Gamma, Gamma-X-M-Gamma, ...)
    qkt run    input.toml     every calculation table present in the file ([bulk], [ribbon], [flake], [heater], [light])
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from ..inputs import config as C
from ..engines import responses as R
from ..geometries import realspace as RS
from ..engines.kinetic import QKTGrid
from ..exporters import figures as P
from .. import analysis as AN

XY = "xy"
POL = {"x": (1, 0), "y": (0, 1), "sigma+": (1, 1j), "sigma-": (1, -1j)}


def _log(msg):
    print(msg, flush=True)


_TK = {"factor": None}            # set by cmd_run when [units] temperature = "K": code energy -> kelvin


def tstr(T):
    """Temperature for the log: kelvin when the input was given in kelvin, code units otherwise."""
    return f"{T * _TK['factor']:.4g} K" if _TK["factor"] else f"{T:.4g}"


def tlist(Ts):
    return "[" + ", ".join(tstr(t) for t in Ts) + "]"


def parse_comp(txt):
    """'x;yy' -> (0, 1, 1)."""
    c, ab = txt.replace(" ", "").split(";")
    return ("xy".index(c), "xy".index(ab[0]), "xy".index(ab[1]))


def _comp(c, a, b):
    return f"{XY[c]};{XY[a]}{XY[b]}"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, complex):
        return [x.real, x.imag]
    return x


# ------------------------------------------------------------------ check / bands
def cmd_check(cfg):
    model = C.model_from_config(cfg)
    lat = model["lattice"]
    _log(f"model      : {model['name']}")
    _log(f"cell       : a1 = {lat.a1}, a2 = {lat.a2}, area = {lat.cell_area:.6g}, {lat.n} sites")
    if model.get("bdg", False):
        for i, (r, d) in enumerate(zip(lat.sites, model["directions"])):
            th, ph = np.degrees(np.arccos(np.clip(d[2], -1, 1))), np.degrees(np.arctan2(d[1], d[0]))
            _log(f"  site {i} ({lat.names[i]}): r = {r}, spin along [{d[0]:+.6f}, {d[1]:+.6f}, {d[2]:+.6f}] "
                 f"(theta = {th:.4f}, phi = {ph:.4f} deg)")
        _log("order      : rotated local frames, bosonic BdG (classical stationary point checked)")
    else:
        for i, (r, s) in enumerate(zip(lat.sites, np.diag(model['metric']))):
            _log(f"  site {i} ({lat.names[i]}): r = {r}, spin {'up' if s > 0 else 'down'}")
    for k, d in enumerate(lat.shell_distances(4), 1):
        _log(f"  shell {k}: |d| = {d:.6g}, {len(lat.shell(k)) // 2} bonds per cell")
    emin = C.check_stability(model)
    _log(f"stable     : yes (min eigenvalue of H(k) = {emin:.4g})")
    sh = C.grid_shift(model)
    if sh:
        _log("note       : zero modes at k = 0 (Goldstone); k grids are shifted by half a step")
    g = QKTGrid(model, N=48, shift=sh)
    E = np.abs(g.L)
    _log(f"magnons    : gap = {E.min():.6g}, top of the band = {E.max():.6g} (energy units of the input)")
    return model


def high_symmetry_points(lat, tol=1e-6):
    """Corners of the band path.  Detected from the reciprocal vectors: square (|b1| = |b2|, b1 . b2 = 0):
    Gamma-X-M-Gamma; hexagonal (|b1| = |b2|, 60 or 120 degrees): Gamma-M-K-Gamma; otherwise
    Gamma - b1/2 - (b1+b2)/2 - Gamma."""
    b1, b2 = lat.b1, lat.b2
    n1, n2 = np.linalg.norm(b1), np.linalg.norm(b2)
    c = b1 @ b2 / (n1 * n2)
    G = np.zeros(2)
    if abs(n1 - n2) < tol * n1:
        if abs(c) < tol:
            return [G, 0.5 * b1, 0.5 * (b1 + b2), G], [r"$\Gamma$", r"$X$", r"$M$", r"$\Gamma$"]
        if abs(abs(c) - 0.5) < tol:
            K = (b1 + b2) / 3 if c > 0 else (2 * b1 + b2) / 3
            return [G, 0.5 * b1, K, G], [r"$\Gamma$", r"$M$", r"$K$", r"$\Gamma$"]
    return [G, 0.5 * b1, 0.5 * (b1 + b2), G], [r"$\Gamma$", r"$b_1/2$", r"$(b_1+b_2)/2$", r"$\Gamma$"]


def band_path(lat, n=120):
    pts, labels = high_symmetry_points(lat)
    ks, x, ticks = [], [], [0.0]
    s = 0.0
    for p, q in zip(pts[:-1], pts[1:]):
        seg = np.linspace(0, 1, n, endpoint=False)[:, None] * (q - p) + p
        step = np.linalg.norm(q - p) / n
        for kk in seg:
            ks.append(kk); x.append(s); s += step
        ticks.append(s)
    ks.append(pts[-1]); x.append(s)
    return np.array(ks), np.array(x), ticks, labels


def cmd_bands(cfg, folder):
    model = C.model_from_config(cfg)
    C.check_stability(model)
    k, x, ticks, labels = band_path(model["lattice"])
    # physical bands: particle eigenvalues of K(k) (magnons of spin-up sites, spin -1) and minus the hole
    # eigenvalues of K(-k) (magnons of spin-down sites, spin +1)
    eta = model["metric"]
    Lp = np.linalg.eigvals(np.einsum("ij,...jk->...ik", eta, model["H"](k))).real
    Lm = np.linalg.eigvals(np.einsum("ij,...jk->...ik", eta, model["H"](-k))).real
    npart = int(np.sum(np.diag(eta) > 0))
    up = np.sort(Lp, -1)[:, len(eta) - npart:]                      # positive eigenvalues
    dn = -np.sort(Lm, -1)[:, :len(eta) - npart]                     # minus the negative ones
    if model.get("bdg", False):                                      # BdG: the holes repeat the particles
        dn = dn[:, :0]
    path = P.bands(x, up, dn, ticks, labels, folder)
    _log(f"bands -> {path}")


# ------------------------------------------------------------------ calculations
def run_bulk(model, cfg, Ts, folder):
    b = cfg["bulk"]
    N = int(b.get("N", 150))
    obs = b.get("observables", ["heat", "spin"])
    drives = b.get("drives", ["gradient"])
    orders = b.get("orders", [1, 2])
    transport = bool(b.get("transport", True))
    taus = [float(t) for t in b.get("tau", [])]
    relax = b.get("relaxation", "same")
    ordering = b.get("ordering", "luttinger")
    decompose = bool(b.get("decompose", False))
    exact_taus = [float(t) for t in b.get("exact_tau", [])]
    comp = parse_comp(b.get("component", "x;yy"))
    orbital = bool(b.get("orbital", False))
    heater_h = bool(b.get("heater", False))
    _log(f"[bulk] k grid {N} x {N}, T = {tlist(Ts)}" + (f", force relaxation '{relax}'" if "force" in drives else ""))
    sh = C.grid_shift(model)
    g = QKTGrid(model, N=N, shift=sh)
    if sh:
        _log("  zero modes at k = 0 (Goldstone): k grid shifted by half a step; check convergence in N")
    Emax = float(np.max(np.abs(g.L)))
    if 2 in orders and g.min_gap < 1e-2 * Emax:
        _log(f"  warning: near-degenerate bands (smallest interband gap {g.min_gap:.2g}, band top {Emax:.3g}): the "
             "series coefficients kappa^(1), kappa^(0) (and band-resolved Drude terms) may not converge in N; "
             "the finite-tau response (exact_tau = [...]) is regularized by 1/tau and converges")
    res = []
    for T in Ts:
        row = dict(T=T)
        for o in obs:
            for d in drives:
                tag = f"{o}_{d}"
                if 1 in orders:
                    row[f"linear_{tag}"] = R.linear(g, T, o, d)
                if 2 in orders:
                    t0 = time.time()
                    so = R.second_order(g, T, o, d, transport=transport, relaxation=relax, ordering=ordering)
                    row[f"second_{tag}"] = {f"n={n}": {_comp(c, a, bb): so[n][c, a, bb]
                                                      for c in (0, 1) for a in (0, 1) for bb in (a, 1) if bb >= a}
                                            for n in (2, 1, 0)}
                    if taus:
                        row[f"second_{tag}_total"] = {f"tau={t}": {_comp(c, a, bb): sum(t ** n * so[n][c, a, bb]
                                                                                      for n in (2, 1, 0))
                                                                   for c in (0, 1) for a in (0, 1) for bb in (a, 1)}
                                                      for t in taus}
                    if d == "gradient" and exact_taus:
                        row[f"second_{tag}_exact"] = {f"tau={t}": {_comp(c, a, bb): v[c, a, bb]
                                                                   for c in (0, 1) for a in (0, 1) for bb in (a, 1)}
                                                      for t in exact_taus
                                                      for v in [AN.second_order_exact(g, T, t, o, transport)]}
                    if d == "gradient" and decompose:
                        sec_ = AN.kappa0_sectors(g, T, comp, o)
                        if o == "heat":
                            geo = AN.kappa0_geometry(g, T, comp)
                            sec_.update({f"geometry_{k}": geo[k] for k in ("metric", "dipole", "dispersion", "rest")})
                        row[f"kappa0_sectors_{o}"] = sec_
                    if d == "gradient" and heater_h:
                        hh = {f"n={n}": AN.heat_harmonics(so[n]) for n in (2, 1, 0)}
                        row[f"heater_harmonics_{o}"] = hh
                        _log(f"  T = {tstr(T)}  {tag:15s} heater harmonics (Drude): "
                             + ", ".join(f"{k} {v:+.4g}" for k, v in hh["n=2"].items()))
                    _log(f"  T = {tstr(T)}  {tag:15s} second order done ({time.time() - t0:.1f} s)")
        if orbital:
            o_ = AN.orbital_response(g, T)
            row["orbital"] = dict(drude2={_comp(c, a, bb): o_["drude2"][c, a, bb]
                                          for c in (0, 1) for a in (0, 1) for bb in (a, 1)},
                                  polarization=o_["polarization"])
            _log(f"  T = {tstr(T)}  orbital L^z: Drude {_comp(*comp)} {o_['drude2'][comp]:+.4g}, branch polarization"
                 f" (per tau d_xT) {o_['polarization']['eta+'][0]:+.4g} / {o_['polarization']['eta-'][0]:+.4g}")
        res.append(row)
    with open(os.path.join(folder, "bulk.json"), "w") as f:
        json.dump(_jsonable(res), f, indent=1)
    P.bulk_tables(res, folder)
    if orbital:
        rows = [dict(T=r["T"], **{f"drude2_{k}": v for k, v in r["orbital"]["drude2"].items()},
                     **{f"pol_{br}_{'xy'[a]}": r["orbital"]["polarization"][br][a]
                        for br in ("eta+", "eta-") for a in (0, 1)}) for r in res]
        P.write_csv(rows, os.path.join(folder, "bulk_orbital.csv"))
        _log("  orbital angular momentum -> bulk_orbital.csv")
    if exact_taus:
        for o in obs:
            key = f"second_{o}_gradient_exact"
            rows = [dict(T=r["T"], **{f"{t}_{c}": v for t, comps in r[key].items() for c, v in comps.items()})
                    for r in res if key in r]
            if rows:
                P.write_csv(rows, os.path.join(folder, f"bulk_{o}_exact_tau.csv"))
                _log(f"  finite-tau second order ({o}) -> bulk_{o}_exact_tau.csv")
    if decompose:
        for o in obs:
            rows = [dict(T=r["T"], **r[f"kappa0_sectors_{o}"]) for r in res if f"kappa0_sectors_{o}" in r]
            if rows:
                P.write_csv(rows, os.path.join(folder, f"bulk_kappa0_sectors_{o}.csv"))
                _log(f"  kappa0 by sectors ({b.get('component', 'x;yy')}) -> bulk_kappa0_sectors_{o}.csv")
    if "units" in cfg:
        run_units(res, cfg, folder, comp, model["lattice"].cell_area, obs)
    if cfg.get("output", {}).get("plots", True) and len(Ts) > 1:
        for p in P.bulk_plots(res, folder):
            _log(f"  figure -> {p}")
    _log(f"[bulk] results -> {os.path.join(folder, 'bulk.json')} and bulk_*.csv")
    return res


def run_units(res, cfg, folder, comp, area, observables=("heat",)):
    """Physical currents of the statistical drive for the [units] table: heat in W/m, spin in J/m."""
    u = cfg["units"]
    E0, a = float(u["energy_meV"]), float(u["length_A"])
    taus = u.get("tau_ps", [10.0]); taus = taus if isinstance(taus, list) else [taus]
    gT = float(u.get("gradT_K_per_um", 1.0)); Kph = u.get("phonon_sheet_conductance")
    key = _comp(*comp)
    for o in observables:
        rows = []
        for r in res:
            sec, lin = r.get(f"second_{o}_gradient"), r.get(f"linear_{o}_gradient")
            if not sec or not lin:
                continue
            for t in taus:
                p = AN.physical_currents(sec["n=2"][key], sec["n=1"][key], sec["n=0"][key], lin["drude_xx"], r["T"],
                                         area, E0, a, float(t), gT, None if Kph is None else float(Kph), observable=o)
                rows.append(dict(T=r["T"], T_K=r["T"] * E0 * AN.MEV / AN.KB, tau_ps=t, **p))
        if not rows:
            _log(f"  [units] {o}: needs [bulk] with drives 'gradient' and orders [1, 2]")
            continue
        name = "physical.csv" if o == "heat" else f"physical_{o}.csv"
        P.write_csv(rows, os.path.join(folder, name))
        _log(f"  physical {o} currents ({'W/m' if o == 'heat' else 'J/m (hbar per s and m)'}, |grad T| = {gT:g} K/um,"
             f" component {key}) -> {name}")


def run_torus(model, cfg, Ts, folder):
    """Closed ribbon (no edges) with T = T0 + (g/q) sin(q y): net current (zero) and local coefficient."""
    r = cfg["torus"]
    Ny, Nkx = int(r.get("Ny", 120)), int(r.get("Nkx", 80))
    taus = [float(t) for t in r.get("tau", [0.0, 1.0])]
    obs = r.get("observables", ["heat"])
    A = model["lattice"].cell_area
    _log(f"[torus] Ny = {Ny}, Nkx = {Nkx}, tau = {taus}, T = {tlist(Ts)}")
    _log("  note: the local coefficient converges to the bulk as (q l)^2, q = 2 pi / width, l = mean free path;"
         " compare two widths (Ny, 2 Ny) and extrapolate")
    out = []
    for T in Ts:
        for tau in taus:
            for o in obs:
                t0 = time.time()
                y, rows, q = RS.torus_profile(model, Ny, T, tau, Nkx=Nkx, kind=o)
                c = AN.torus_coefficients(y, rows[2], q, A, o)
                out.append(dict(T=T, tau=tau, observable=o, y=y, second_order_current=rows[2], **c))
                _log(f"  T = {tstr(T)} tau = {tau:g} {o}: net current through a section {c['mean']:+.1e},"
                     f" local coefficient {c['local']:+.6g} ({time.time() - t0:.1f} s)")
    with open(os.path.join(folder, "torus.json"), "w") as f:
        json.dump(_jsonable(out), f, indent=1)
    return out


def run_ribbon(model, cfg, Ts, folder):
    r = cfg["ribbon"]
    Ny, Nkx = int(r.get("Ny", 80)), int(r.get("Nkx", 160))
    taus = r.get("tau", [5.0]); taus = [float(t) for t in (taus if isinstance(taus, list) else [taus])]
    obs = r.get("observables", ["heat"]); drives = r.get("drives", ["gradient"])
    relax = r.get("relaxation", "same")
    direction = r.get("direction", "along")
    if direction not in ("along", "across"):
        raise C.ConfigError("[ribbon] direction must be 'along' (current along x) or 'across' (along y)")
    rib = RS.Ribbon(model, Ny)
    prof = r.get("profile", "linear")
    s = None
    if prof == "plateau":
        fade = float(r.get("fade", 0.25))
        s = lambda yy, W=rib.W, f=fade: AN.plateau_profile(yy, W, f)        # evaluated at pair midpoints (Weyl)
    elif prof != "linear":
        raise C.ConfigError("[ribbon] profile must be 'linear' or 'plateau'")
    A = model["lattice"].cell_area
    out = []
    _log(f"[ribbon] Ny = {Ny}, Nkx = {Nkx}, tau = {taus}, T = {tlist(Ts)}")
    _log("  note: the centre reaches the bulk value only when the ribbon is much wider than the mean free path "
         "(edge channels are ~ v tau wide); increase Ny until the 'centre' value stops changing")
    for T in Ts:
        for tau in taus:
            for o in obs:
                for d in drives:
                    t0 = time.time()
                    sg = 1.0 if o == "heat" else -1.0
                    if d == "gradient" and direction == "across":
                        y, rows = RS.ribbon_cross_profile(rib, T, tau, Nkx=Nkx, s=s, kind=o)
                        k2 = -A * sg * rows[2]                       # j_y per (d_yT)^2: compare kappa_{y;yy}
                    elif d == "gradient":
                        y, rows, I = RS.ribbon_profile(rib, T, tau, Nkx=Nkx, kind=o, s=s)
                        k2 = -A * sg * rows[2]                       # per (d_yT)^2
                    else:
                        y, rows = RS.ribbon_force_profile(rib, T, tau, Nkx=Nkx, relaxation=relax, kind=o)
                        k2 = -A * sg * rows[2] / T ** 2               # E_T = -grad T / T
                    mid = np.abs(y) < max(2 * model["lattice"].a2[1], 0.1 * rib.W)   # centre of the ribbon
                    # value at y = 0 from a linear fit: with a linear Hall response the second-order profile has the
                    # slope d(first-order coefficient)/dT of the local temperature, which a plain average picks up
                    slope, centre = np.polyfit(y[mid], k2[mid], 1) if mid.sum() > 2 else (0.0, float(k2[mid].mean()))
                    rec = dict(T=T, tau=tau, observable=o, drive=d, profile=prof, y=y, coefficient_profile=k2,
                               centre=float(centre), centre_slope=float(slope), equilibrium_current=rows[0],
                               first_order=rows[1])
                    rec["direction"] = direction if d == "gradient" else "along"
                    if d == "gradient" and direction == "along":
                        Mprof, Mc = AN.ribbon_magnetization(y, rows[0], A, model["lattice"].a2[1], o)
                        rec.update(magnetization_profile=Mprof, magnetization_centre=Mc)
                    out.append(rec)
                    extra = (f", equilibrium M at the centre {rec['magnetization_centre']:+.6g}"
                             if "magnetization_centre" in rec else "")
                    _log(f"  T = {tstr(T)} tau = {tau:g} {o}/{d}: centre second-order coefficient {rec['centre']:+.6g}"
                         f"{extra} ({time.time() - t0:.1f} s)")
                    if d == "gradient" and abs(rows[1][mid].mean()) > 1e-6 * max(np.abs(rows[1]).max(), 1e-300):
                        _log("    note: linear transverse response present: the local profile also carries magnetization "
                             "currents (the slope, and a uniform curl of the gradient-induced magnetization), so the "
                             "centre value is not the bulk transport coefficient")
    with open(os.path.join(folder, "ribbon.json"), "w") as f:
        json.dump(_jsonable(out), f, indent=1)
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.ribbon_plot(out, folder)}")
    return out


def run_flake(model, cfg, Ts, folder):
    fcfg = cfg["flake"]
    Nx, Ny = int(fcfg.get("Nx", 20)), int(fcfg.get("Ny", 20))
    tau = float(fcfg.get("tau", 5.0)); axis = {"x": 0, "y": 1}[fcfg.get("gradient_axis", "y")]
    alpha = float(fcfg.get("alpha", 0.0))
    fl = _make_flake(model, fcfg, Nx, Ny)
    _log(f"[flake] {Nx} x {Ny} cells ({len(fl.r_sites)} sites), tau = {tau}" + (f", Gilbert alpha = {alpha}" if alpha else "")
         + f", gradient along {'xy'[axis]}")
    out = []
    for T in Ts:
        t0 = time.time()
        st = RS.flake_steady(fl, T, tau, axis=axis, cut_axis=1 - axis, alpha=alpha)
        rec = dict(T=T, tau=tau, r=fl.r_sites, spin_accumulation=st["ds"], energy_accumulation=st["de"],
                   continuity_error=st["cont_err"], continuity_error_energy=st["cont_err_energy"],
                   cut_spin_current=st["cut_spin"], cut_heat_current=st["cut_heat"])
        out.append(rec)
        _log(f"  T = {tstr(T)}: continuity error {np.nanmax(st['cont_err'] + st['cont_err_energy']):.1e}; net current through"
             f" the central cut, orders 1 and 2: spin {rec['cut_spin_current'][1]:+.4g}, {rec['cut_spin_current'][2]:+.4g};"
             f" heat {rec['cut_heat_current'][1]:+.4g}, {rec['cut_heat_current'][2]:+.4g} ({time.time() - t0:.1f} s)")
    with open(os.path.join(folder, "flake.json"), "w") as f:
        json.dump(_jsonable(out), f)
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.flake_plot(out, folder)}")
    return out


def _make_flake(model, fcfg, Nx, Ny, dirs0=None):
    """Flake (bulk order) or RelaxedFlake (relaxed = true: classical order relaxed site by site, free edges);
    radius = R cuts a disk from the Nx x Ny patch."""
    keep = None
    if "radius" in fcfg:
        Rd = float(fcfg["radius"])
        keep = lambda rc: np.hypot(rc[:, 0], rc[:, 1]) < Rd
    if bool(fcfg.get("relaxed", False)) or keep is not None:
        if not model.get("bdg", False):
            raise C.ConfigError("[flake]/[heater] relaxed or radius: needs a BdG model (set [model] bdg = true)")
        return RS.RelaxedFlake(model, Nx, Ny, keep=keep, dirs0=dirs0, relax=bool(fcfg.get("relaxed", False)))
    return RS.Flake(model, Nx, Ny)


def _reversed_config(cfg):
    """The time-reversed partner: every spin and the field reversed (the other domain, -L or -M)."""
    import copy
    c = copy.deepcopy(cfg); L = c["lattice"]
    if "spins" in L:
        L["spins"] = [-x for x in L["spins"]]
    elif "directions" in L:
        L["directions"] = [[-x for x in d] for d in L["directions"]]
    elif "angles" in L:
        L["angles"] = [[180.0 - t, p + 180.0] for t, p in L["angles"]]
    fd = c.get("field", {})
    for k in ("Bz", "B"):
        if k in fd:
            fd[k] = (-np.asarray(fd[k], float)).tolist()
    return c


def run_heater(model, cfg, Ts, folder):
    """Self-consistent heater on a lattice disk: g_ph L v - q[v] = p for both domains; the part odd in the order
    is the three-fold pattern (heater.heat_balance)."""
    from ..geometries import heater as HT
    h = cfg["heater"]
    Rd = float(h.get("radius", 20.0)); sig = float(h.get("sigma", Rd / 6))
    tau = float(h.get("tau", 1.0)); alpha = float(h.get("alpha", 0.0))
    leq = h.get("local_eq", "weyl"); ratio = float(h.get("phonon_ratio", 1.0))
    mm = None if "tau_mm" not in h else dict(tau=float(h["tau_mm"]))
    lat = model["lattice"]
    Nx = int(h.get("Nx", np.ceil(2.4 * Rd / lat.a1[0]) + 4)); Ny = int(h.get("Ny", np.ceil(2.4 * Rd / lat.a2[1]) + 4))
    fc = dict(radius=Rd, relaxed=bool(h.get("relaxed", False)))
    fp = _make_flake(model, fc, Nx, Ny)
    mrev = C.model_from_config(_reversed_config(cfg))
    fm = _make_flake(mrev, fc, Nx, Ny)
    r = fp.r_sites - [fp.x0, fp.y0]
    p = np.exp(-(r[:, 0] ** 2 + r[:, 1] ** 2) / (2 * sig ** 2)); p /= p.sum()
    _log(f"[heater] disk of radius {Rd} ({len(r)} sites), sigma = {sig}, tau = {tau}"
         + (f", Gilbert alpha = {alpha}" if alpha else "") + f", local equilibrium {leq}"
         + (f", magnon-magnon tau = {mm['tau']}" if mm else "") + f", g_ph / g_mag = {ratio}")
    lap = HT.laplacian(fp)
    out = []
    for T in Ts:
        t0 = time.time()
        sol = [HT.heat_balance(HT.FlakeResponse(fp, T, tau, alpha=alpha, local_eq=leq, mm=mm), p, ratio=ratio, lap=lap)]
        sol.append(HT.heat_balance(HT.FlakeResponse(fm, T, tau, alpha=alpha, local_eq=leq, mm=mm), p,
                                   g_ph=sol[0]["g_ph"], lap=lap))      # the same phonon network for both domains
        vp, vm = sol[0]["v"], sol[1]["v"]
        odd = 0.5 * (vp - vm); ph = np.arctan2(r[:, 1], r[:, 0]); rr = np.hypot(r[:, 0], r[:, 1])
        rings = []
        for a, b in zip(np.arange(0, Rd, 3.0), np.arange(3.0, Rd + 3.0, 3.0)):
            k = (rr >= a) & (rr < b)
            if k.sum() > 6:
                rings.append(dict(r=0.5 * (a + b), cos3=2 * float(np.mean(odd[k] * np.cos(3 * ph[k]))),
                                  sin3=2 * float(np.mean(odd[k] * np.sin(3 * ph[k]))),
                                  cos1=2 * float(np.mean(odd[k] * np.cos(ph[k]))),
                                  sin1=2 * float(np.mean(odd[k] * np.sin(ph[k])))))
        rec = dict(T=T, tau=tau, r=r, p=p, v_plus=vp, v_minus=vm, odd=odd, even=0.5 * (vp + vm), rings=rings,
                   g_mag=sol[0]["g_mag"], g_ph=sol[0]["g_ph"], residual=[o["residual"] for o in sol])
        out.append(rec)
        _log(f"  T = {tstr(T)}: max odd / max even = {np.abs(odd).max() / np.abs(rec['even']).max():.3e}, "
             f"residual {max(rec['residual']):.1e} ({time.time() - t0:.1f} s)")
    with open(os.path.join(folder, "heater.json"), "w") as f:
        json.dump(_jsonable(out), f)
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.heater_plot(out, folder)}")
    return out


def run_light(model, cfg, Ts, folder):
    l = cfg["light"]
    w = l["omega"]
    omegas = list(np.linspace(w["start"], w["stop"], int(w["num"]))) if isinstance(w, dict) else \
        ([float(w)] if isinstance(w, (int, float)) else [float(x) for x in w])
    pols = l.get("polarization", ["x"]); gamma = float(l.get("gamma", 0.05))
    obs = l.get("observables", ["spin"]); N = int(l.get("N", 120))
    if "light" in model and np.abs(model["light"]["linear"]).max() > 1e-8:
        _log("  warning: the light field also couples linearly to single magnons (one-magnon / electromagnon "
             f"process, strength {np.abs(model['light']['linear']).max():.3g}); the bilinear theory used here "
             "includes only two-magnon processes")
    g = QKTGrid(model, N=N, shift=C.grid_shift(model))
    _log(f"[light] {len(omegas)} frequencies, polarizations {pols}, gamma = {gamma}, T = {tlist(Ts)}")
    out = []
    for T in Ts:
        for pname in pols:
            pol = POL[pname] if isinstance(pname, str) else tuple(pname)
            for o in obs:
                spec = dict(T=T, polarization=pname, observable=o, omega=omegas, current=[], shift=[], injection=[],
                            absorption=[])
                for om in omegas:
                    r = R.light(g, om, pol, T, gamma=gamma, observable=o)
                    for kk in ("current", "shift", "injection"):
                        spec[kk].append(r[kk])
                    spec["absorption"].append(r["absorption"])
                out.append(spec)
                _log(f"  T = {tstr(T)} pol {pname} {o}: done")
    with open(os.path.join(folder, "light.json"), "w") as f:
        json.dump(_jsonable(out), f, indent=1)
    if cfg.get("output", {}).get("plots", True) and len(omegas) > 1:
        _log(f"  figure -> {P.light_plot(out, folder)}")
    return out


def cmd_run(cfg, folder):
    model = cmd_check(cfg)
    Ts = C.temperatures(cfg.get("calculation", {}).get("temperatures", 1.0))
    u = cfg.get("units", {})
    if u.get("temperature", "code") == "K":
        Ts = [AN.temperature_to_code(t, float(u["energy_meV"])) for t in Ts]
        _TK["factor"] = float(u["energy_meV"]) * AN.MEV / AN.KB
    else:
        _TK["factor"] = None
    done = False
    for name, fn in (("bulk", run_bulk), ("ribbon", run_ribbon), ("torus", run_torus), ("flake", run_flake),
                     ("heater", run_heater), ("light", run_light)):
        if name in cfg:
            fn(model, cfg, Ts, folder); done = True
    if not done:
        _log("nothing to run: add a [bulk], [ribbon], [torus], [flake], [heater] or [light] table to the input file")


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")                    # files only; the library itself leaves the backend alone (Jupyter)
    ap = argparse.ArgumentParser(prog="qkt", description="Quantum kinetic theory of magnon heat, spin and light responses")
    ap.add_argument("command", choices=["check", "bands", "run"])
    ap.add_argument("input", help="TOML input file")
    ap.add_argument("-o", "--output", help="output folder (default: [output] folder, or results/<input name>)")
    a = ap.parse_args(argv)
    try:
        cfg = C.load(a.input)
        folder = a.output or cfg.get("output", {}).get("folder") or \
            os.path.join("results", os.path.splitext(os.path.basename(a.input))[0])
        os.makedirs(folder, exist_ok=True)
        if a.command == "check":
            cmd_check(cfg)
        elif a.command == "bands":
            cmd_bands(cfg, folder)
        else:
            cmd_run(cfg, folder)
    except C.ConfigError as e:
        print(f"input error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
