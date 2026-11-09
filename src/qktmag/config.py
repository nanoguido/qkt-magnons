"""
Read a TOML input file and build the magnon model.

See examples/*.toml for complete, commented inputs.  Sections:

  [model]          name, S, quantum_anisotropy
  [lattice]        a1, a2, sites, spins (+1 / -1 per site), names (optional)
  [[interaction]]  type = "heisenberg" (key J) or "dmi" (key D), and either shell = n or an explicit bond list;
                   optional filters: direction = [dx, dy] (bonds parallel to it), sites = [i, ...]
  [anisotropy]     K = number or list per site          (K (S^z)^2, K < 0 easy axis)
  [field]          Bz = number or list per site         (-Bz S^z, energy units)
  [calculation]    geometry, temperatures, N, ... and one table per calculation ([bulk], [ribbon], [flake], [light])
  [output]         folder, plots
"""
try:
    import tomllib
except ModuleNotFoundError:              # Python < 3.11
    import tomli as tomllib
import numpy as np

from .lattice import Lattice
from .lswt import Interaction, build_model, kane_mele_nu


class ConfigError(ValueError):
    pass


def _need(d, key, where):
    if key not in d:
        raise ConfigError(f"missing '{key}' in [{where}]")
    return d[key]


def temperatures(spec):
    """A number, a list, or {start, stop, num}."""
    if isinstance(spec, (int, float)):
        return [float(spec)]
    if isinstance(spec, list):
        return [float(x) for x in spec]
    if isinstance(spec, dict):
        return [float(x) for x in np.linspace(spec["start"], spec["stop"], int(spec["num"]))]
    raise ConfigError("temperatures must be a number, a list or {start, stop, num}")


def _bonds(lat, it, k):
    """Ordered bonds (i, j, n1, n2, nu) of one [[interaction]] table."""
    kind = it["type"]
    if "shell" in it:
        raw = [b for b in lat.shell(int(it["shell"]))]
    elif "bonds" in it:
        raw = []
        for b in it["bonds"]:
            i, j, n1, n2 = (int(x) for x in b[:4])
            d = lat.bond_vector(i, j, n1, n2)
            raw.append((i, j, n1, n2, d))
            raw.append((j, i, -n1, -n2, -d))                        # the same bond seen from the other end
    else:
        raise ConfigError(f"[[interaction]] #{k}: give 'shell' or 'bonds'")
    if "direction" in it:
        u = np.asarray(it["direction"], float); u = u / np.linalg.norm(u)
        raw = [b for b in raw if abs(abs(b[4] @ u) - np.linalg.norm(b[4])) < 1e-8]
    if "sites" in it:
        keep = set(int(x) for x in it["sites"])
        raw = [b for b in raw if b[0] in keep and b[1] in keep]
    if not raw:
        raise ConfigError(f"[[interaction]] #{k}: no bonds selected")
    out = []
    for b in raw:
        nu = 1.0
        if kind == "dmi":
            explicit = None
            if "bonds" in it:
                for e in it["bonds"]:
                    if len(e) == 5:
                        i, j, n1, n2, s = e
                        if (b[0], b[1], b[2], b[3]) == (i, j, n1, n2):
                            explicit = float(s)
                        elif (b[0], b[1], b[2], b[3]) == (j, i, -n1, -n2):
                            explicit = -float(s)
            nu = explicit if explicit is not None else kane_mele_nu(lat, *b[:4])
        out.append((b[0], b[1], b[2], b[3], nu))
    return out


def load(path):
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    return cfg


def model_from_config(cfg):
    m = cfg.get("model", {})
    L = _need(cfg, "lattice", "root")
    lat = Lattice(_need(L, "a1", "lattice"), _need(L, "a2", "lattice"), _need(L, "sites", "lattice"),
                  names=L.get("names", []))
    spins = _need(L, "spins", "lattice")
    S = float(m.get("S", 1.0))
    ints = []
    for k, it in enumerate(cfg.get("interaction", []), 1):
        kind = _need(it, "type", f"interaction #{k}")
        if kind == "heisenberg":
            val = float(_need(it, "J", f"interaction #{k}"))
        elif kind == "dmi":
            val = float(_need(it, "D", f"interaction #{k}"))
        else:
            raise ConfigError(f"[[interaction]] #{k}: unknown type {kind!r} (use 'heisenberg' or 'dmi')")
        ints.append(Interaction(kind, val, _bonds(lat, it, k)))
    K = cfg.get("anisotropy", {}).get("K")
    B = cfg.get("field", {}).get("Bz")
    model = build_model(lat, spins, S, ints, K=K, B=B,
                        quantum_anisotropy=bool(m.get("quantum_anisotropy", True)),
                        name=m.get("name", "model"))
    return model


def check_stability(model, N=48):
    """The classical collinear order must be a local minimum: H(k) > 0 on the whole zone."""
    lat = model["lattice"]
    u = np.arange(N) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    k = U[..., None] * lat.b1 + V[..., None] * lat.b2
    ev = np.linalg.eigvalsh(model["H"](k))
    emin = float(ev.min())
    if emin <= 0:
        raise ConfigError(f"the magnon Hamiltonian is not positive (min eigenvalue {emin:.3g}): the collinear order "
                          "given in [lattice] spins is not stable for these interactions (add anisotropy or a field?)")
    return emin
