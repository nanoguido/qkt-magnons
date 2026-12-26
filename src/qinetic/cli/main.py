"""
Command line interface.

    qkt check  input.toml     model summary, bonds per shell, magnon gap, stability
    qkt bands  input.toml     magnon bands along a high-symmetry path (Gamma-M-K-Gamma, Gamma-X-M-Gamma, ...)
    qkt run    input.toml     every calculation table present in the file ([bulk], [ribbon], [flake], [heater], [light],
                           [[experiment]])
    qkt symmetry input.toml   magnetic (and spin) point group; allowed response components per power of tau
    qkt schema                the reference of the input file (every table and key)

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
                      run_pump, run_finite, run_transport, run_josephson, run_hallbar, run_meanfield,
                      _make_flake, _reversed_config)


def cmd_check(cfg):
    model = C.model_from_config(cfg)
    lat = model["lattice"]
    _log(f"model      : {model['name']}")
    _log(f"cell       : a1 = {lat.a1}, a2 = {lat.a2}, area = {lat.cell_area:.6g}, {lat.n} sites")
    ham = cfg.get("model", {}).get("hamiltonian", "spins")
    spins = ham == "spins"
    if not spins:                                          # phonons or a quadratic model given directly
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
    else:                                                  # collinear spins: S^z conserved, metric diag(+-1)
        for i, (r, s) in enumerate(zip(lat.sites, np.diag(model['metric']))):
            _log(f"  site {i} ({lat.names[i]}): r = {r}, spin {'up' if s > 0 else 'down'}")
        _log("order      : collinear (along z), S^z conserved"
             + ("" if np.all(np.diag(model['metric']) > 0) else " (metric diag(+1, -1): down spins carry the hole block)"))
    for k, d in enumerate(lat.shell_distances(4), 1):
        _log(f"  shell {k}: |d| = {d:.6g}, {len(lat.shell(k)) // 2} bonds per cell")
    emin = C.check_stability(model)
    fermions = model.species.statistics == "fermi"
    if fermions:
        _log(f"fermions   : mu = {model.species.mu:.6g}; energies measured from mu (bottom of the bands {emin:.4g})")
    else:
        _log(f"stable     : yes (min eigenvalue of H(k) = {emin:.4g})")
    sh = C.grid_shift(model)
    if sh:
        _log("note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step")
    g = QKTGrid(model, N=48, shift=sh)
    E = np.abs(g.L)
    if fermions:
        _log(f"bands      : {g.L.min():.6g} to {g.L.max():.6g} from mu; "
             + ("mu in a gap (insulator)" if np.all(np.abs(g.L) > 1e-9) and not np.any(
                 (g.L.min(axis=(0, 1)) < 0) & (g.L.max(axis=(0, 1)) > 0)) else "mu crosses a band (metal)"))
    top = topology(model, g, sector_cfg=cfg.get("polarization"))
    _log("chern      : " + ", ".join("n/a" if c is None else f"{c:+d}" for c in top["chern"])
         + ("  (increasing energy" if g.herm else "  (particle bands, engine order")
         + ("; n/a: the band touches another one somewhere on the grid)" if None in top["chern"] else ")"))
    if top.get("polarization") is not None:
        P = ", ".join("undefined (Chern)" if p is None else f"{p:+.4f}" for p in top["polarization"])
        _log(f"polarization: {P}  (filled bands, units of the charge times a1, a2; mod 1)")
        for name, pc in top.get("polarization_by_charge", {}).items():
            sec = "; ".join(f"{s}: {', '.join(f'{x:+.4f}' for x in v)}" for s, v in pc["sectors"].items())
            _log(f"  by {name:<8}: {sec}  (filled bands per sector {pc['filled']})")
    if model.extra.get("superconductor"):
        _log("superconductor: Bogoliubov-de Gennes bands, +-E pairs; the negative-energy half is filled")
        if "majorana_number" in top:
            M = top["majorana_number"]
            _log("majorana   : " + ("undefined (the gap closes at k = 0 or pi)" if M is None else
                                    f"M = {M:+d}  ({'topological: a Majorana zero mode at each end' if M < 0 else 'trivial'}"
                                    "; Kitaev's Pfaffian invariant of the wire)"))
    if "polarization_per_sector" in top:
        pp = top["polarization_per_sector"]
        sec = "; ".join(f"{s}: ({', '.join(f'{x:+.4f}' for x in v)})" for s, v in pp["sectors"].items())
        _log(f"polarization: lowest {pp['bands_per_sector']} band(s) of every {pp['charge']} sector: {sec}")
    if "magnetoelastic" in cfg:
        _log("hybrid     : magnons and phonons coupled by the magnetoelastic term (magnon polarons)")
    if not fermions:
        _log(f"{'magnons' if spins and 'magnetoelastic' not in cfg else 'bands':11s}: gap = {E.min():.6g}, top of the "
             f"band = {E.max():.6g} (energy units of the input)")
    return model


def topology(model, g=None, N=60, sector_cfg=None):
    """Chern numbers of the physical bands: lattice (Fukui-Hatsugai-Suzuki) method, integer on any grid that resolves
    the gaps; chern_raw is the integral of the Berry curvature on the same grid (it converges to the same integers)."""
    if g is None:
        g = QKTGrid(model, N=N, shift=C.grid_shift(model) or 0.37)
    iso = g.n_degenerate_pairs == 0
    raw = np.asarray(AN.chern_numbers(g))
    ch = np.asarray(AN.chern_numbers_fhs(g))
    npart = int(np.sum(np.diag(g.eta) > 0)) if not g.herm else len(ch)
    sel = slice(0, npart) if model.get("bdg", False) else slice(None)
    ch, raw = ch[sel], raw[sel]
    gap = np.where(np.eye(g.d, dtype=bool), np.inf, np.abs(g.Lqp)).min(axis=tuple(range(g.Lqp.ndim - 2)) + (-1,))
    alone = (gap > g.tol)[sel]                              # band separated from every other band on the grid
    out = {"isolated": bool(iso), "chern": [int(round(c)) if a else None for c, a in zip(ch, alone)],
           "chern_raw": [float(c) for c in raw], "grid_N": g.N}
    if model.species.statistics == "fermi":                # insulator: polarization of the filled bands
        try:
            occ = AN.occupied_bands(g)
        except ValueError:
            occ = None
        if occ:
            pol = [AN.polarization(g, occ, d) for d in (0, 1) if (g.N1, g.N2)[1 - d] >= 1 and (g.N1, g.N2)[d] > 1]
            out["filled_bands"] = [int(i) for i in occ]
            out["polarization"] = [p["P"] if p["winding"] == 0 else None for p in pol]
            out["zak_winding"] = [p["winding"] for p in pol]
            for name, Cq in model.species.charges.items():     # resolved by a conserved charge, e.g. S^z
                vals = np.unique(np.round(np.real(np.diag(np.asarray(Cq))), 12))
                if len(vals) < 2:
                    continue
                try:
                    pc = [AN.polarization_by_charge(g, name, occ, d) for d in range(len(pol))]
                except ValueError:
                    continue
                out.setdefault("polarization_by_charge", {})[name] = {
                    "sectors": {f"{s:g}": [p["sectors"][s] for p in pc] for s in pc[0]["sectors"]},
                    "filled": {f"{s:g}": n for s, n in pc[0]["filled"].items()},
                    "weighted": [p["weighted"] for p in pc]}
    if sector_cfg:                                         # [polarization]: the lowest bands of every sector
        name, n = sector_cfg["charge"], int(sector_cfg.get("bands_per_sector", 1))
        if name not in model.species.charges:
            raise C.ConfigError(f"[polarization] charge {name!r}: the model has no such charge")
        Np = sector_cfg.get("N", N)
        gp = QKTGrid(model, N=Np, shift=0.37) if Np != g.N else g
        try:
            pc = [AN.polarization_by_charge(gp, name, direction=d, per_sector=n) for d in (0, 1)]
        except ValueError as e:
            raise C.ConfigError(f"[polarization] {e}")
        out["polarization_per_sector"] = {
            "charge": name, "bands_per_sector": n,
            "sectors": {f"{s:g}": [p["sectors"][s] for p in pc] for s in pc[0]["sectors"]},
            "total": [p["total"] for p in pc], "weighted": [p["weighted"] for p in pc]}
    if model.extra.get("superconductor") and all(R[1] == 0 for R in model.hoppings):   # a wire along a1
        try:
            out["majorana_number"] = AN.majorana_number(model)["M"]
        except ValueError:
            out["majorana_number"] = None                  # gap closes at k = 0 or pi
    return out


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
    csv = os.path.join(folder, "bands.csv")                          # the data behind the figure
    E = np.hstack([up, dn])
    head = ["path", "kx", "ky"] + [f"E{i + 1}" for i in range(E.shape[1])]
    corners = "; ".join(f"{lab.strip('$').replace(chr(92), '')} at path = {t:.6g}" for lab, t in zip(labels, ticks))
    note = (f"bands of {model['name']}; energies in the energy unit of the input; k in inverse length units of the "
            f"lattice; corners: {corners}")
    np.savetxt(csv, np.column_stack([x, k[:, 0], k[:, 1], E]), delimiter=",", header=note + "\n" + ",".join(head))
    import json
    with open(os.path.join(folder, "topology.json"), "w") as f:
        json.dump(topology(model, sector_cfg=cfg.get("polarization")), f, indent=1)
    _log(f"bands -> {path}, {csv}, topology.json")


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
    if u.get("temperature", "code") not in ("code", "K"):
        raise C.ConfigError(f"[units] temperature must be \"K\" (kelvin, needs energy_meV) or \"code\" (energy units), "
                            f"got {u['temperature']!r}")
    if u.get("temperature") == "K" and "energy_meV" not in u:
        raise C.ConfigError("[units] temperature = \"K\" needs energy_meV (the energy unit in meV)")
    if u.get("temperature", "code") == "K":
        Ts = [AN.temperature_to_code(t, float(u["energy_meV"])) for t in Ts]
        _TK["factor"] = float(u["energy_meV"]) * AN.MEV / AN.KB
    else:
        _TK["factor"] = float(u["energy_meV"]) * AN.MEV / AN.KB if "energy_meV" in u else None   # log and T_K column
    done = False
    for name, fn in (("bulk", run_bulk), ("ribbon", run_ribbon), ("torus", run_torus), ("flake", run_flake),
                     ("heater", run_heater), ("light", run_light), ("pump", run_pump),
                     ("finite", run_finite), ("transport", run_transport), ("josephson", run_josephson),
                     ("hallbar", run_hallbar), ("meanfield", run_meanfield)):
        if name in cfg:
            fn(model, cfg, Ts, folder); done = True
    if "experiment" in cfg:                                   # virtual experiments ([[experiment]] tables)
        from ..experiments.runners import run_all
        run_all(model, cfg, folder, log=_log); done = True
    if not done:
        _log("nothing to run: add a [bulk], [ribbon], [torus], [flake], [heater], [light], [pump], [finite], [transport], [josephson], [hallbar] or [[experiment]] "
             "table to the input file")


def _provenance(a, cfg, folder):
    """Copy the input file into the output folder and write meta.json (code version and commit, machine, date,
    command, units and conventions of the numbers): every result can be traced back to what produced it."""
    import shutil
    from ..analysis import provenance
    src, dst = os.path.abspath(a.input), os.path.abspath(os.path.join(folder, "input.toml"))
    if src != dst:
        shutil.copyfile(src, dst)
    u = cfg.get("units", {})
    conventions = {
        "temperature": "kelvin in the log; code units (energy unit of the input, k_B = 1) in the tables"
                       if u.get("temperature") == "K" else "energy unit of the input (k_B = 1)",
        "energy": f"{u['energy_meV']} meV" if "energy_meV" in u else "energy unit of the input",
        "length": f"{u['length_A']} Angstrom" if "length_A" in u else "length unit of the lattice vectors",
        "normalisation": "thermal and spin coefficients per unit cell (k_B = hbar = 1, spin in units of hbar); "
                         "light currents per unit area (field amplitude 1)",
    }
    columns = {
        "T": "temperature in code units (energy unit of the input, k_B = 1)",
        "T_K": "temperature in kelvin (when [units] energy_meV is given)",
        "linear_hall": "transport Hall coefficient (kappa_xy for heat, alpha_xy for spin), magnetization current removed",
        "linear_hall_local": "the same before removing the magnetization current",
        "linear_drude_xx": "longitudinal coefficient per tau (kappa_xx / tau)",
        "second_n=<n>_<c;ab>": "second-order coefficient kappa^(n)_{c;ab}: the factor of tau^n in the current along c "
                               "for gradient components a and b (n = 2 Drude, 1 Berry-curvature dipole, 0 intrinsic)",
    }
    return provenance.save(folder, inputs=cfg, extra={"command": f"qkt {a.command}", "input_file": a.input,
                                                      "conventions": conventions, "columns": columns,
                                                      "finished": None})


def _finish(meta, folder):
    import datetime
    import json
    meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(folder, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")                    # files only; the library itself leaves the backend alone (Jupyter)
    from .. import __version__
    from ..inputs.validate import prepare
    ap = argparse.ArgumentParser(prog="qkt", description="Qinetic: quasiparticle responses (heat, spin, light) from "
                                 "quantum kinetic theory.  Commands: check (model summary), bands (band structure), "
                                 "run (every calculation table of the file), symmetry (point group, allowed tensors).")
    ap.add_argument("--version", action="version", version=f"qinetic {__version__}")
    ap.add_argument("command", choices=["check", "bands", "run", "symmetry", "schema"],
                    help="schema prints the reference of the input file (no input needed)")
    ap.add_argument("input", nargs="?", help="TOML input file")
    ap.add_argument("-o", "--output", help="output folder (default: [output] folder, or results/<input name>)")
    ap.add_argument("--debug", action="store_true", help="show the full Python traceback of an error")
    a = ap.parse_args(argv)
    if a.command == "schema":
        from ..inputs.schema import reference_markdown
        print(reference_markdown())
        return 0
    if a.input is None:
        ap.error(f"{a.command} needs an input file")
    try:
        try:
            raw = C.load_raw(a.input)
        except FileNotFoundError:
            raise C.ConfigError(f"file not found: {a.input}")
        except C.tomllib.TOMLDecodeError as e:
            raise C.ConfigError(f"{a.input} is not valid TOML: {e}")
        cfg, notes = prepare(raw)
        for msg in notes:
            print(f"warning: {msg}", file=sys.stderr)
        folder = a.output or cfg.get("output", {}).get("folder") or \
            os.path.join("results", os.path.splitext(os.path.basename(a.input))[0])
        if a.command == "check":
            cmd_check(cfg)
        else:
            os.makedirs(folder, exist_ok=True)
            meta = _provenance(a, cfg, folder)
            {"bands": cmd_bands, "symmetry": cmd_symmetry, "run": cmd_run}[a.command](cfg, folder)
            _finish(meta, folder)
    except C.ConfigError as e:
        if a.debug:
            raise
        print(f"input error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as e:                                    # noqa: BLE001  (one clear line instead of a traceback)
        if a.debug:
            raise
        print(f"error: {type(e).__name__}: {e}\n(run again with --debug for the full traceback)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
