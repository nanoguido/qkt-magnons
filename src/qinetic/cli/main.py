"""
Command line interface.

    qkt check  input.toml     model summary, bonds per shell, magnon gap, stability
    qkt bands  input.toml     magnon bands along a high-symmetry path (Gamma-M-K-Gamma, Gamma-X-M-Gamma, ...)
    qkt run    input.toml     every calculation table present in the file ([bulk], [ribbon], [flake], [heater], [light],
                           [[experiment]])
    qkt symmetry input.toml   magnetic (and spin) point group; allowed response components per power of tau

The runners (one per table) are in runners.py; files are written by qinetic.exporters.
"""
import argparse
import os
import sys

import numpy as np

from ..inputs import config as C
from ..engines.kinetic import QKTGrid
from ..exporters import figures as P
from .. import analysis as AN
from .common import XY, POL, _log, _TK, tstr, tlist, parse_comp, _comp, _jsonable   # noqa: F401
from .runners import (run_bulk, run_units, run_torus, run_ribbon, run_flake, run_heater, run_light,  # noqa: F401
                      _make_flake, _reversed_config)


def cmd_check(cfg):
    model = C.model_from_config(cfg)
    lat = model["lattice"]
    _log(f"model      : {model['name']}")
    _log(f"cell       : a1 = {lat.a1}, a2 = {lat.a2}, area = {lat.cell_area:.6g}, {lat.n} sites")
    if model.get("directions") is None:                    # a quadratic model given directly (no spins)
        _log(f"species    : {model.species.statistics}, {'BdG (pairing)' if model.bdg else 'number conserving'}, "
             f"charges {sorted(model.species.charges) or 'none'}")
        for i, r in enumerate(lat.sites):
            _log(f"  site {i} ({lat.names[i]}): r = {r}")
    elif model.get("bdg", False):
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
        _log("note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step")
    g = QKTGrid(model, N=48, shift=sh)
    E = np.abs(g.L)
    _log(f"{'magnons' if model.get('directions') is not None else 'bands':11s}: gap = {E.min():.6g}, top of the band = "
         f"{E.max():.6g} (energy units of the input)")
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


def cmd_symmetry(cfg, folder):
    """Magnetic point group and, for spin models, the spin point group; Neumann's principle per power of tau."""
    from .. import symmetry as SY
    import copy
    c = copy.deepcopy(cfg)
    if c.get("model", {}).get("hamiltonian", "spins") == "spins":
        c.setdefault("model", {})["bdg"] = True              # the classical data (bonds, moments) are needed
    model = C.model_from_config(c)
    obs = ("heat", "spin") if model.get("Sz") is not None else ("heat",)
    ops = SY.magnetic_point_group(model)
    text = [SY.report(ops, obs, title="magnetic point group")]
    if model.get("classical") is not None:
        sops = SY.spin_point_group(model)
        same = all(SY.table(ops, o_, order=r) == SY.table(sops, o_, order=r) for o_ in obs for r in (1, 2))
        if not same:
            text.append("")
            text.append(SY.report(sops, obs, title="spin point group (spin rotations independent of the lattice; "
                                                    "extra zeros of this model's couplings)"))
    text.append("")
    text.append("Neumann's principle gives the components symmetry allows; a theory can add zeros of its own (e.g. the "
                "tau^1 term is a Berry-curvature dipole, a vector, which C3 removes).")
    out = "\n".join(text)
    _log(out)
    with open(os.path.join(folder, "symmetry.txt"), "w") as f:
        f.write(out + "\n")
    _log(f"[symmetry] -> {os.path.join(folder, 'symmetry.txt')}")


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
    if "experiment" in cfg:                                   # virtual experiments ([[experiment]] tables)
        from ..experiments.runners import run_all
        run_all(model, cfg, folder, log=_log); done = True
    if not done:
        _log("nothing to run: add a [bulk], [ribbon], [torus], [flake], [heater], [light] or [[experiment]] table to "
             "the input file")


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")                    # files only; the library itself leaves the backend alone (Jupyter)
    ap = argparse.ArgumentParser(description="Qinetic: quasiparticle responses (heat, spin, light) from quantum kinetic theory")
    ap.add_argument("command", choices=["check", "bands", "run", "symmetry"])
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
        elif a.command == "symmetry":
            cmd_symmetry(cfg, folder)
        else:
            cmd_run(cfg, folder)
    except C.ConfigError as e:
        print(f"input error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
