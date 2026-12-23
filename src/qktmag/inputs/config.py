"""
Read a TOML input file and build the magnon model.

See examples/*.toml for complete, commented inputs.  Sections:

  [model]          name, S, quantum_anisotropy
  [lattice]        a1, a2, sites, names (optional), and the order: spins (+1 / -1 per site, collinear along z)
                   or directions (3-vectors) or angles ([theta, phi] in degrees) for a non-collinear order;
                   or type = "square" | "square_neel" | "triangular" | "honeycomb" | "kagome" | "lieb"
                   (nearest-neighbour distance a, default 1) instead of a1, a2, sites
  [[interaction]]  type = "heisenberg" (key J) or "dmi" (key D), and either shell = n or an explicit bond list;
                   optional filters: direction = [dx, dy] (bonds parallel to it), sites = [i, ...]
  [anisotropy]     K = number or list per site          (K (S.u)^2, K < 0 easy axis), axis = u (default z);
                   several terms as [[anisotropy]] tables, e.g. an easy axis z and a weaker in-plane axis x (BdG)
  [field]          Bz = number or list per site         (-Bz S^z, energy units), or B = 3-vector(s)
  [lattice] relax = true relaxes the given directions to the nearest classical stationary point;
                   relax = "global" takes the lowest of several minimizations (the given order, uniform states,
                   random states), e.g. to follow a spin-flop with the field.
  [model] bdg = true forces the BdG (non-collinear) builder; spin_axis = the spin component of the spin current.
  DMI: D (out of plane, automatic signs), Dp (in plane, z x (r_j - r_i) of the basis sites, jarosite type),
       or bonds [i, j, n1, n2, Dx, Dy, Dz].
  [calculation]    geometry, temperatures, N, ... and one table per calculation ([bulk], [ribbon], [flake], [light])
  [output]         folder, plots
"""
try:
    import tomllib
except ModuleNotFoundError:              # Python < 3.11
    import tomli as tomllib
import numpy as np

from ..models.lattice import Lattice, preset
from ..models.spins.collinear import Interaction, build_model, kane_mele_nu
from ..models.spins import noncollinear as NC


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


def lattice_from_config(L):
    """[lattice] table -> Lattice: either type = <preset> (optional a) or explicit a1, a2, sites."""
    if "type" in L:
        clash = [k for k in ("a1", "a2", "sites") if k in L]
        if clash:
            raise ConfigError(f"[lattice]: give either type or {', '.join(clash)}, not both")
        try:
            lat = preset(L["type"], L.get("a", 1.0))
        except ValueError as e:
            raise ConfigError(f"[lattice]: {e}")
        if "names" in L:
            lat.names = list(L["names"])
        return lat
    return Lattice(_need(L, "a1", "lattice"), _need(L, "a2", "lattice"), _need(L, "sites", "lattice"),
                   names=L.get("names", []))


def _directions(L, n):
    """Spin directions (n x 3) from [lattice] spins (+-1 along z), directions (3-vectors) or angles ([theta, phi] in
    degrees).  Returns (dirs, collinear_spins or None)."""
    given = [k for k in ("spins", "directions", "angles") if k in L]
    if len(given) != 1:
        raise ConfigError("[lattice]: give exactly one of spins (collinear, +1/-1), directions or angles")
    key = given[0]
    if len(L[key]) != n:
        raise ConfigError(f"[lattice]: {len(L[key])} {key} given for {n} sites"
                          + (f" (lattice type {L['type']!r})" if "type" in L else ""))
    if key == "spins":
        s = np.asarray(L["spins"], float)
        return np.outer(s, [0.0, 0.0, 1.0]), [int(x) for x in L["spins"]]
    if key == "directions":
        d = np.asarray(L["directions"], float)
        if d.shape != (n, 3):
            raise ConfigError("[lattice] directions: one 3-vector per site")
    else:
        d = NC.directions_from_angles(L["angles"])
    d = d / np.linalg.norm(d, axis=1)[:, None]
    collinear = np.all(np.abs(np.abs(d[:, 2]) - 1) < 1e-12)
    return d, ([int(np.sign(x)) for x in d[:, 2]] if collinear else None)


def _site_vectors(x, n, name):
    a = np.asarray(x, float)
    if a.shape == (3,):
        return np.tile(a, (n, 1))
    if a.shape == (n, 3):
        return a
    raise ConfigError(f"{name}: a 3-vector or one 3-vector per site")


def _bond_tensors(lat, cfg):
    """Ordered bonds with 3x3 exchange tensors (non-collinear builder).  heisenberg: J 1; dmi: D nu z (automatic
    signs, as in the collinear case) + Dp z x e_ij (in plane), e_ij = unit vector of r_j - r_i between the BASIS
    positions (so the orientation depends on the sublattice pair, not on the bond: invariant under a site inversion,
    antisymmetric, perpendicular to the bonds of the triangle in the cell; the jarosite pattern for kagome), or explicit bonds
    [i, j, n1, n2, Dx, Dy, Dz]."""
    out = []
    for k, it in enumerate(cfg.get("interaction", []), 1):
        kind = _need(it, "type", f"interaction #{k}")
        if kind == "dmi" and "bonds" in it and any(len(b) == 7 for b in it["bonds"]):
            if "direction" in it or "sites" in it:
                raise ConfigError(f"[[interaction]] #{k}: filters do not apply to explicit DMI vectors")
            for b in it["bonds"]:
                if len(b) != 7:
                    raise ConfigError(f"[[interaction]] #{k}: DMI vector bonds need [i, j, n1, n2, Dx, Dy, Dz]")
                i, j, n1, n2 = (int(x) for x in b[:4]); D = np.asarray(b[4:], float)
                out.append(NC.Bond(i, j, (n1, n2), NC.dmi_matrix(D)))
                out.append(NC.Bond(j, i, (-n1, -n2), NC.dmi_matrix(-D)))
            continue
        if kind == "heisenberg":
            J = float(_need(it, "J", f"interaction #{k}"))
            for (i, j, n1, n2, _) in _bonds(lat, it, k):
                out.append(NC.Bond(i, j, (n1, n2), J * np.eye(3)))
        elif kind == "dmi":
            Dz = float(it.get("D", 0.0)); Dp = float(it.get("Dp", 0.0))
            if "D" not in it and "Dp" not in it:
                raise ConfigError(f"[[interaction]] #{k}: give D (out of plane) and/or Dp (in plane)")
            # the automatic (or explicit) out-of-plane signs nu are only needed when D != 0
            raw = _bonds(lat, it, k) if Dz else _bonds(lat, {**it, "type": "heisenberg"}, k)
            for (i, j, n1, n2, nu) in raw:
                D = Dz * nu * np.array([0.0, 0.0, 1.0])
                if Dp:
                    e = lat.sites[j] - lat.sites[i]
                    if np.linalg.norm(e) < 1e-12:
                        raise ConfigError(f"[[interaction]] #{k}: Dp needs bonds between different basis sites")
                    D = D + Dp * np.cross([0.0, 0.0, 1.0], np.array([e[0], e[1], 0.0]) / np.linalg.norm(e))
                out.append(NC.Bond(i, j, (n1, n2), NC.dmi_matrix(D)))
        else:
            raise ConfigError(f"[[interaction]] #{k}: unknown type {kind!r} (use 'heisenberg' or 'dmi')")
    return out


def _needs_bdg(cfg, spins):
    """Collinear z order with z-symmetric terms only -> reduced basis (lswt.py); anything else -> BdG."""
    if bool(cfg.get("model", {}).get("bdg", False)) or spins is None:
        return True
    for it in cfg.get("interaction", []):
        if it.get("type") == "dmi" and ("Dp" in it or any(len(b) == 7 for b in it.get("bonds", []))):
            return True
    if isinstance(cfg.get("anisotropy"), list):
        return True
    if "axis" in cfg.get("anisotropy", {}) or "B" in cfg.get("field", {}):
        return True
    if cfg.get("lattice", {}).get("relax") == "global":
        return True
    return False


def model_from_config(cfg):
    m = cfg.get("model", {})
    L = _need(cfg, "lattice", "root")
    lat = lattice_from_config(L)
    dirs, spins = _directions(L, lat.n)
    S = float(m.get("S", 1.0))
    qa = bool(m.get("quantum_anisotropy", True))
    name = m.get("name", "model")
    if not _needs_bdg(cfg, spins):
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
        return build_model(lat, spins, S, ints, K=K, B=B, quantum_anisotropy=qa, name=name)
    # non-collinear (or forced) BdG
    an = cfg.get("anisotropy", {}); fd = cfg.get("field", {})
    if isinstance(an, list):                                  # [[anisotropy]] tables: several single-ion terms
        K = np.array([np.broadcast_to(np.asarray(_need(t, "K", "anisotropy"), float), (lat.n,)) for t in an])
        axes = np.array([_site_vectors(t.get("axis", [0.0, 0.0, 1.0]), lat.n, "[[anisotropy]] axis") for t in an])
    else:
        K = an.get("K")
        axes = _site_vectors(an.get("axis", [0.0, 0.0, 1.0]), lat.n, "[anisotropy] axis")
    if "B" in fd and "Bz" in fd:
        raise ConfigError("[field]: give B (vector) or Bz, not both")
    if "B" in fd:
        B = _site_vectors(fd["B"], lat.n, "[field] B")
    elif "Bz" in fd:
        B = np.outer(np.broadcast_to(np.asarray(fd["Bz"], float), (lat.n,)), [0.0, 0.0, 1.0])
    else:
        B = None
    bonds = _bond_tensors(lat, cfg)
    relax = L.get("relax", False)
    if relax == "global":
        try:
            dirs, _ = NC.ground_state(lat, bonds, S, K, axes, B, seeds=[dirs])
        except RuntimeError as e:
            raise ConfigError(f"[lattice] relax: {e}")
    elif bool(relax):
        try:
            dirs, _ = NC.relax_directions(lat, dirs, bonds, S, K, axes, B)
        except RuntimeError as e:
            raise ConfigError(f"[lattice] relax: {e}")
    try:
        return NC.build_model(lat, dirs, S, bonds, K=K, axes=axes, B=B, quantum_anisotropy=qa,
                              name=name, spin_axis=m.get("spin_axis", [0.0, 0.0, 1.0]))
    except ValueError as e:
        raise ConfigError(str(e) + " (or set relax = true in [lattice])")


def grid_shift(model, N=48, zero_tol=1e-8):
    """Offset of the k grid: 0, or 0.5 (half a step, avoiding k = 0) for a BdG model with zero modes at k = 0
    (Goldstone modes), where the Bose occupation diverges."""
    if not model.get("bdg", False):
        return 0.0
    ev = np.linalg.eigvalsh(model["H"](np.zeros((1, 2))))
    return 0.5 if ev.min() < zero_tol else 0.0


def check_stability(model, N=48, zero_tol=1e-8):
    """The classical order must be a local minimum: H(k) >= 0 on the whole zone.  Zero eigenvalues (Goldstone modes
    of a continuous symmetry, within zero_tol) are allowed for BdG models; the k grids then need a shift."""
    lat = model["lattice"]
    u = np.arange(N) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    k = U[..., None] * lat.b1 + V[..., None] * lat.b2
    ev = np.linalg.eigvalsh(model["H"](k))
    emin = float(ev.min())
    ok = emin > -zero_tol if model.get("bdg", False) else emin > 0
    if not ok:
        raise ConfigError(f"the magnon Hamiltonian is not positive (min eigenvalue {emin:.3g}): the order given in "
                          "[lattice] is not stable for these interactions (add anisotropy or a field?)")
    return emin
