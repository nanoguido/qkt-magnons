"""
Command line interface.

    qkt check  input.toml     model summary, bonds per shell, magnon gap, stability
    qkt bands  input.toml     magnon bands along Gamma - b1/2 - (b1+b2)/2 - Gamma
    qkt run    input.toml     every calculation table present in the file ([bulk], [ribbon], [flake], [light])
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from . import config as C
from . import responses as R
from . import realspace as RS
from .engine import QKTGrid
from . import plotting as P

XY = "xy"
POL = {"x": (1, 0), "y": (0, 1), "sigma+": (1, 1j), "sigma-": (1, -1j)}


def _log(msg):
    print(msg, flush=True)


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
    for i, (r, s) in enumerate(zip(lat.sites, np.diag(model['metric']))):
        _log(f"  site {i} ({lat.names[i]}): r = {r}, spin {'up' if s > 0 else 'down'}")
    for k, d in enumerate(lat.shell_distances(4), 1):
        _log(f"  shell {k}: |d| = {d:.6g}, {len(lat.shell(k)) // 2} bonds per cell")
    emin = C.check_stability(model)
    _log(f"stable     : yes (min eigenvalue of H(k) = {emin:.4g})")
    g = QKTGrid(model, N=48)
    E = np.abs(g.L)
    _log(f"magnons    : gap = {E.min():.6g}, top of the band = {E.max():.6g} (energy units of the input)")
    return model


def band_path(lat, n=120):
    pts = [np.zeros(2), 0.5 * lat.b1, 0.5 * (lat.b1 + lat.b2), np.zeros(2)]
    ks, x, ticks = [], [], [0.0]
    s = 0.0
    for p, q in zip(pts[:-1], pts[1:]):
        seg = np.linspace(0, 1, n, endpoint=False)[:, None] * (q - p) + p
        step = np.linalg.norm(q - p) / n
        for kk in seg:
            ks.append(kk); x.append(s); s += step
        ticks.append(s)
    ks.append(pts[-1]); x.append(s)
    return np.array(ks), np.array(x), ticks, [r"$\Gamma$", r"$b_1/2$", r"$(b_1+b_2)/2$", r"$\Gamma$"]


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
    _log(f"[bulk] k grid {N} x {N}, T = {Ts}")
    g = QKTGrid(model, N=N)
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
                    so = R.second_order(g, T, o, d, transport=transport)
                    row[f"second_{tag}"] = {f"n={n}": {_comp(c, a, bb): so[n][c, a, bb]
                                                      for c in (0, 1) for a in (0, 1) for bb in (a, 1) if bb >= a}
                                            for n in (2, 1, 0)}
                    if taus:
                        row[f"second_{tag}_total"] = {f"tau={t}": {_comp(c, a, bb): sum(t ** n * so[n][c, a, bb]
                                                                                      for n in (2, 1, 0))
                                                                   for c in (0, 1) for a in (0, 1) for bb in (a, 1)}
                                                      for t in taus}
                    _log(f"  T = {T:.4g}  {tag:15s} second order done ({time.time() - t0:.1f} s)")
        res.append(row)
    with open(os.path.join(folder, "bulk.json"), "w") as f:
        json.dump(_jsonable(res), f, indent=1)
    P.bulk_tables(res, folder)
    if cfg.get("output", {}).get("plots", True) and len(Ts) > 1:
        for p in P.bulk_plots(res, folder):
            _log(f"  figure -> {p}")
    _log(f"[bulk] results -> {os.path.join(folder, 'bulk.json')} and bulk_*.csv")
    return res


def run_ribbon(model, cfg, Ts, folder):
    r = cfg["ribbon"]
    Ny, Nkx = int(r.get("Ny", 80)), int(r.get("Nkx", 160))
    taus = [float(t) for t in r.get("tau", [5.0])]
    obs = r.get("observables", ["heat"]); drives = r.get("drives", ["gradient"])
    rib = RS.Ribbon(model, Ny)
    A = model["lattice"].cell_area
    out = []
    _log(f"[ribbon] Ny = {Ny}, Nkx = {Nkx}, tau = {taus}, T = {Ts}")
    _log("  note: the centre reaches the bulk value only when the ribbon is much wider than the mean free path "
         "(edge channels are ~ v tau wide); increase Ny until the 'centre' value stops changing")
    for T in Ts:
        for tau in taus:
            for o in obs:
                for d in drives:
                    if d == "force" and o != "heat":
                        _log("  (force drive in ribbons: heat current only)")
                        continue
                    t0 = time.time()
                    sg = 1.0 if o == "heat" else -1.0
                    if d == "gradient":
                        y, rows, I = RS.ribbon_profile(rib, T, tau, Nkx=Nkx, kind=o)
                        k2 = -A * sg * rows[2]                       # per (d_yT)^2
                    else:
                        y, rows = RS.ribbon_force_profile(rib, T, tau, Nkx=Nkx)
                        k2 = -A * sg * rows[2] / T ** 2               # E_T = -grad T / T
                    mid = np.abs(y) < max(2 * model["lattice"].a2[1], 0.1 * rib.W)   # centre of the ribbon
                    rec = dict(T=T, tau=tau, observable=o, drive=d, y=y, coefficient_profile=k2,
                               centre=float(k2[mid].mean()), equilibrium_current=rows[0], first_order=rows[1])
                    out.append(rec)
                    _log(f"  T = {T:.4g} tau = {tau:g} {o}/{d}: centre second-order coefficient {rec['centre']:+.6g}"
                         f" ({time.time() - t0:.1f} s)")
    with open(os.path.join(folder, "ribbon.json"), "w") as f:
        json.dump(_jsonable(out), f, indent=1)
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.ribbon_plot(out, folder)}")
    return out


def run_flake(model, cfg, Ts, folder):
    fcfg = cfg["flake"]
    Nx, Ny = int(fcfg.get("Nx", 20)), int(fcfg.get("Ny", 20))
    tau = float(fcfg.get("tau", 5.0)); axis = {"x": 0, "y": 1}[fcfg.get("gradient_axis", "y")]
    fl = RS.Flake(model, Nx, Ny)
    _log(f"[flake] {Nx} x {Ny} cells ({fl.M} sites), tau = {tau}, gradient along {'xy'[axis]}")
    out = []
    for T in Ts:
        t0 = time.time()
        st = RS.flake_steady(fl, T, tau, axis=axis)
        rec = dict(T=T, tau=tau, r=fl.r, spin_accumulation=st["ds"], energy_accumulation=st["de"],
                   continuity_error=st["cont_err"])
        out.append(rec)
        _log(f"  T = {T:.4g}: continuity error {max(st['cont_err']):.1e} ({time.time() - t0:.1f} s)")
    with open(os.path.join(folder, "flake.json"), "w") as f:
        json.dump(_jsonable(out), f)
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.flake_plot(out, folder)}")
    return out


def run_light(model, cfg, Ts, folder):
    l = cfg["light"]
    w = l["omega"]
    omegas = list(np.linspace(w["start"], w["stop"], int(w["num"]))) if isinstance(w, dict) else \
        ([float(w)] if isinstance(w, (int, float)) else [float(x) for x in w])
    pols = l.get("polarization", ["x"]); gamma = float(l.get("gamma", 0.05))
    obs = l.get("observables", ["spin"]); N = int(l.get("N", 120))
    g = QKTGrid(model, N=N)
    _log(f"[light] {len(omegas)} frequencies, polarizations {pols}, gamma = {gamma}, T = {Ts}")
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
                _log(f"  T = {T:.4g} pol {pname} {o}: done")
    with open(os.path.join(folder, "light.json"), "w") as f:
        json.dump(_jsonable(out), f, indent=1)
    if cfg.get("output", {}).get("plots", True) and len(omegas) > 1:
        _log(f"  figure -> {P.light_plot(out, folder)}")
    return out


def cmd_run(cfg, folder):
    model = cmd_check(cfg)
    Ts = C.temperatures(cfg.get("calculation", {}).get("temperatures", 1.0))
    done = False
    for name, fn in (("bulk", run_bulk), ("ribbon", run_ribbon), ("flake", run_flake), ("light", run_light)):
        if name in cfg:
            fn(model, cfg, Ts, folder); done = True
    if not done:
        _log("nothing to run: add a [bulk], [ribbon], [flake] or [light] table to the input file")


def main(argv=None):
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
