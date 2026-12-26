"""
Read a TOML input file and build the magnon model.

See examples/*.toml for complete, commented inputs.  Sections:

  [model]          name, statistics ("bose" | "fermi"), mu (fermions), hamiltonian ("spins" | "quadratic" | "phonons"), S,
                   quantum_anisotropy
  [lattice]        a1, a2, sites, names (optional), and the order: spins (+1 / -1 per site, collinear along z)
                   or directions (3-vectors) or angles ([theta, phi] in degrees) for a non-collinear order;
                   or type = "square" | "square_neel" | "triangular" | "honeycomb" | "kagome" | "lieb"
                   (nearest-neighbour distance a, default 1) instead of a1, a2, sites
  [[interaction]]  type = "exchange" (general 3x3: J, Jz, Jxx ... Jzz; frame = "kitaev": J, K, Gamma, Gamma_p;
                   or explicit tensors), or the shortcuts "heisenberg" (key J) and "dmi" (key D),
                   and either shell = n or an explicit bond list;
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
  hamiltonian = "quadratic": [[onsite]] site, eps; [[hopping]] / [[pairing]] bonds = [[i, j, n1, n2, re, im]];
                   [charges] name = per-site list (no spins, no [lattice] order)
  [strain]         uniform strain: tensor, uniaxial (+ angle, poisson), biaxial, shear; bonds chosen on the
                   undeformed lattice, couplings rescaled by strain_exponent / strain_decay / gruneisen (per table)
  hamiltonian = "phonons": [phonons] masses, directions, w0; [[force]] longitudinal / transverse / out_of_plane
                   springs on a shell or bonds, or explicit 3x3 blocks (acoustic sum rule applied)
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
from ..models.strain import strain_tensor, deform, bond_scale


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


def load_raw(path):
    """The input file as written (no checks)."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def load(path):
    """Read, check and prepare an input file (inputs/validate.py): quantities with units are converted to code
    units; unknown keys and deprecated names give warnings; type problems raise ConfigError."""
    import warnings
    from .validate import prepare
    cfg, notes = prepare(load_raw(path))
    for n in notes:
        warnings.warn(n, UserWarning, stacklevel=2)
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


def _bond_tensors(lat, cfg, latd=None):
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
                sc = bond_scale(lat, latd, i, j, n1, n2, it)
                out.append(NC.Bond(i, j, (n1, n2), sc * NC.dmi_matrix(D)))
                out.append(NC.Bond(j, i, (-n1, -n2), sc * NC.dmi_matrix(-D)))
            continue
        if kind == "exchange":
            out += _exchange_bonds(lat, it, k, latd)
        elif kind == "heisenberg":
            J = float(_need(it, "J", f"interaction #{k}"))
            for (i, j, n1, n2, _) in _bonds(lat, it, k):
                out.append(NC.Bond(i, j, (n1, n2), bond_scale(lat, latd, i, j, n1, n2, it) * J * np.eye(3)))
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
                out.append(NC.Bond(i, j, (n1, n2), bond_scale(lat, latd, i, j, n1, n2, it) * NC.dmi_matrix(D)))
        else:
            raise ConfigError(f"[[interaction]] #{k}: unknown type {kind!r} (use 'exchange', 'heisenberg' or 'dmi')")
    return out


_AX = {"x": 0, "y": 1, "z": 2}
_NAMED = [f"J{a}{b}" for a in "xyz" for b in "xyz"]


def kitaev_axes(theta_z=0.0):
    """Cubic spin axes e_x, e_y, e_z in the crystal frame (c = z = [111]): e_g = sqrt(2/3) (cos t_g, sin t_g, 0)
    + (1/sqrt3) z, with t_z = theta_z and the other two at +-120 degrees, ordered so that e_x x e_y = e_z.
    The gamma bond is the bond perpendicular to the in-plane projection of e_gamma (theta_z = 0: z bonds along y)."""
    t = np.deg2rad(theta_z) + np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
    e = [np.sqrt(2 / 3) * np.array([np.cos(a), np.sin(a), 0.0]) + np.array([0.0, 0.0, 1 / np.sqrt(3)]) for a in t]
    ez, e1, e2 = e
    ex, ey = (e1, e2) if np.cross(e1, e2) @ ez > 0 else (e2, e1)
    return {"x": ex, "y": ey, "z": ez}


def _kitaev_tensor(it, d, k):
    """K S^g S^g + Gamma (S^a S^b + S^b S^a) + Gamma_p (S^a S^g + S^g S^a + S^b S^g + S^g S^b) + J S.S on a gamma
    bond (a, b the other two cubic axes), written in the crystal frame."""
    ax = kitaev_axes(float(it.get("theta_z", 0.0)))
    phi = np.arctan2(d[1], d[0]) + np.pi / 2                   # in-plane normal of the bond
    best, g = None, None
    for name, e in ax.items():
        t = np.arctan2(e[1], e[0])
        dev = abs(((phi - t) + np.pi / 2) % np.pi - np.pi / 2)  # equal modulo 180 degrees
        if best is None or dev < best:
            best, g = dev, name
    if best > 1e-6:
        raise ConfigError(f"[[interaction]] #{k}: frame = 'kitaev' needs bonds along the three directions of a "
                          f"honeycomb or triangular lattice (bond {np.round(d, 4).tolist()} is not)")
    a, b = [x for x in "xyz" if x != g]
    eg, ea, eb = ax[g], ax[a], ax[b]
    sym = lambda u, v: np.outer(u, v) + np.outer(v, u)
    return (float(it.get("J", 0.0)) * np.eye(3) + float(it.get("K", 0.0)) * np.outer(eg, eg)
            + float(it.get("Gamma", 0.0)) * sym(ea, eb) + float(it.get("Gamma_p", 0.0)) * (sym(ea, eg) + sym(eb, eg)))


def _exchange_bonds(lat, it, k, latd=None):
    """General 3x3 exchange S_i^T J_ij S_j on every selected bond.
    crystal frame (default): J (isotropic), Jz (XXZ: diag(J, J, Jz)), and any of Jxx ... Jzz set one component;
    frame = 'kitaev': J, K, Gamma, Gamma_p in the cubic frame (bond type from the bond direction);
    explicit: bonds = [[i, j, n1, n2, Jxx, Jxy, Jxz, Jyx, Jyy, Jyz, Jzx, Jzy, Jzz], ...] (each bond once).
    On a shell every physical bond appears from both ends; the tensor is used on the bond oriented with d_x > 0
    (or d_x = 0, d_y > 0) and its transpose on the reversed one."""
    where = f"interaction #{k}"
    if "bonds" in it and any(len(b) == 13 for b in it["bonds"]):
        if any(len(b) != 13 for b in it["bonds"]):
            raise ConfigError(f"[[interaction]] #{k}: explicit tensors need [i, j, n1, n2, 9 components]")
        out = []
        for b in it["bonds"]:
            i, j, n1, n2 = (int(x) for x in b[:4])
            Jt = bond_scale(lat, latd, i, j, n1, n2, it) * np.asarray(b[4:], float).reshape(3, 3)
            out.append(NC.Bond(i, j, (n1, n2), Jt)); out.append(NC.Bond(j, i, (-n1, -n2), Jt.T))
        return out
    frame = it.get("frame", "crystal")
    if frame not in ("crystal", "kitaev"):
        raise ConfigError(f"[[interaction]] #{k}: frame = 'crystal' or 'kitaev'")
    if frame == "crystal":
        if not any(x in it for x in ["J", "Jz"] + _NAMED):
            raise ConfigError(f"[[interaction]] #{where}: give J, Jz or components Jxx ... Jzz")
        J = float(it.get("J", 0.0))
        T0 = np.diag([J, J, float(it.get("Jz", J))])
        for nm in _NAMED:
            if nm in it:
                T0[_AX[nm[1]], _AX[nm[2]]] = float(it[nm])
    out = []
    for (i, j, n1, n2, _) in _bonds(lat, {**it, "type": "heisenberg"}, k):
        d = lat.bond_vector(i, j, n1, n2)
        Jt = _kitaev_tensor(it, d, k) if frame == "kitaev" else T0
        forward = d[0] > 1e-9 or (abs(d[0]) <= 1e-9 and d[1] > 0)
        sc = bond_scale(lat, latd, i, j, n1, n2, it)
        out.append(NC.Bond(i, j, (n1, n2), sc * (Jt if forward else Jt.T)))
    return out


def _needs_bdg(cfg, spins):
    """Collinear z order with z-symmetric terms only -> reduced basis (lswt.py); anything else -> BdG."""
    if bool(cfg.get("model", {}).get("bdg", False)) or spins is None or "magnetoelastic" in cfg:
        return True
    if any(it.get("type") == "exchange" for it in cfg.get("interaction", [])):
        return True
    for it in cfg.get("interaction", []):
        if it.get("type") == "dmi" and ("Dp" in it or any(len(b) == 7 for b in it.get("bonds", []))):
            return True
    if isinstance(cfg.get("anisotropy"), list):
        return True
    if "axis" in cfg.get("anisotropy", {}) or "B" in cfg.get("field", {}):
        return True
    if cfg.get("lattice", {}).get("relax") == "global" or "strain" in cfg or "layers" in cfg:
        return True
    return False


class _Layers:
    """Monolayer and multilayer lattices (undeformed and strained) of a [layers] table."""

    def __init__(self, cfg, mono, monod):
        from ..models.layers import stack
        ly = cfg["layers"]
        known = {"number", "stacking", "shifts", "interlayer_distance", "sliding", "spins", "directions"}
        bad = set(ly) - known
        if bad:
            raise ConfigError(f"[layers]: unknown keys {sorted(bad)} (use {sorted(known)})")
        try:
            kw = dict(number=_need(ly, "number", "layers"), stacking=ly.get("stacking"), shifts=ly.get("shifts"),
                      interlayer_distance=float(ly.get("interlayer_distance", 1.0)), sliding=ly.get("sliding", (0.0, 0.0)))
            self.ml = stack(mono, **kw)
            self.mld = None if monod is None else stack(monod, **kw)
        except ValueError as e:
            raise ConfigError(str(e))
        self.mono, self.monod, self.N, self.n = mono, monod, int(ly["number"]), mono.n
        self.table = ly

    def geometry(self):
        return self.mld if self.mld is not None else self.ml

    def intra(self, rows):
        from ..models.layers import replicate
        return replicate(rows, self.n, self.N)

    def inter(self, it, k):
        """Interlayer pairs (i, j, n1, n2, factor, d3) of a table with layers = [a, b] and cutoff."""
        from ..models.layers import interlayer_pairs, interlayer_scale
        la, lb = (int(x) for x in _need(it, "layers", f"#{k}"))
        cut = float(_need(it, "cutoff", f"#{k}"))
        d0 = abs(self.ml.z[self.ml.layer == la][0] - self.ml.z[self.ml.layer == lb][0])
        try:
            pairs = interlayer_pairs(self.geometry(), la, lb, cut)
            rows = [(i, j, a, b, interlayer_scale(np.linalg.norm(d3), d0, it), d3) for i, j, a, b, d3 in pairs]
        except ValueError as e:
            raise ConfigError(f"#{k}: {e}")
        # couplings that enter abruptly at the cutoff make results jump as the geometry changes (e.g. with sliding)
        w_cut = interlayer_scale(cut, d0, it)
        if w_cut > 0.01 and any(k_ in it for k_ in ("decay_length", "strain_decay", "strain_exponent")):
            import warnings
            warnings.warn(f"[[interaction]] #{k}: an interlayer pair at the cutoff {cut} still has {w_cut:.0%} of the "
                          f"coupling, so bonds enter abruptly when the geometry changes; raise the cutoff until this "
                          f"weight is below 1% and check convergence", stacklevel=2)
        return rows

    def tile(self, a):
        from ..models.layers import tile_sites
        return tile_sites(a, self.N)


def _crystal_tensor(it, k):
    """3x3 exchange of a table in the crystal frame: heisenberg J, or exchange J, Jz, Jxx ... Jzz."""
    if it.get("type") == "heisenberg":
        return float(_need(it, "J", f"interaction #{k}")) * np.eye(3)
    if it.get("type") != "exchange" or it.get("frame", "crystal") != "crystal" or "bonds" in it:
        raise ConfigError(f"[[interaction]] #{k}: interlayer couplings take type 'heisenberg' or 'exchange' "
                          "(crystal frame: J, Jz, Jxx ... Jzz)")
    J = float(it.get("J", 0.0))
    T0 = np.diag([J, J, float(it.get("Jz", J))])
    for nm in _NAMED:
        if nm in it:
            T0[_AX[nm[1]], _AX[nm[2]]] = float(it[nm])
    return T0


def _layer_spin_bonds(cfg, LY):
    out = []
    for k, it in enumerate(cfg.get("interaction", []), 1):
        if "layers" in it:
            T0 = _crystal_tensor(it, k)
            for idx, (i, j, a, b, f, d3) in enumerate(LY.inter(it, k)):
                out.append(NC.Bond(i, j, (a, b), f * (T0 if idx % 2 == 0 else T0.T)))
        else:
            mono = _bond_tensors(LY.mono, {"interaction": [it]}, LY.monod)
            for (i, j, a, b, Jt) in LY.intra([(x.i, x.j, x.R[0], x.R[1], x.Jt) for x in mono]):
                out.append(NC.Bond(i, j, (a, b), Jt))
    return out


def _quadratic_from_config(cfg, lat, name, statistics, latd=None, LY=None, mu=0.0):
    """[[onsite]] site, eps;  [[hopping]] / [[pairing]] bonds = [[i, j, n1, n2, re, (im)], ...] (each bond once);
    [charges] name = per-site list."""
    from ..models.quadratic import build_quadratic
    onsite = []
    for k, t in enumerate(cfg.get("onsite", []), 1):
        onsite.append((int(_need(t, "site", f"onsite #{k}")), float(_need(t, "eps", f"onsite #{k}"))))
    if LY is not None:                                         # monolayer sites, copied to every layer
        onsite = [(i + l * LY.n, e) for l in range(LY.N) for i, e in onsite]
    def bonds(key):
        out = []
        for k, t in enumerate(cfg.get(key, []), 1):
            if LY is not None and "layers" in t:                       # interlayer, by distance
                v0 = t.get("t", t.get("Delta"))
                if v0 is None:
                    raise ConfigError(f"[[{key}]] #{k}: interlayer terms take t (or Delta) = value or [re, im]")
                v0 = complex(*v0) if isinstance(v0, (list, tuple)) else complex(float(v0))
                pairs = LY.inter(t, k)
                out += [(i, j, a, b, f * v0) for idx, (i, j, a, b, f, _) in enumerate(pairs) if idx % 2 == 0]
                continue
            rows = []
            for b in _need(t, "bonds", f"{key} #{k}"):
                if len(b) not in (5, 6):
                    raise ConfigError(f"[[{key}]] #{k}: bonds are [i, j, n1, n2, re] or [i, j, n1, n2, re, im]")
                v = complex(float(b[4]), float(b[5]) if len(b) == 6 else 0.0)
                i, j, n1, n2 = (int(x) for x in b[:4])
                if LY is not None:
                    rows.append((i, j, n1, n2, bond_scale(LY.mono, LY.monod, i, j, n1, n2, t) * v))
                else:
                    rows.append((i, j, n1, n2, bond_scale(lat, latd, i, j, n1, n2, t) * v))
            out += LY.intra(rows) if LY is not None else rows
        return out
    try:
        charges = cfg.get("charges", {})
        if LY is not None:
            charges = {kk: LY.tile(np.broadcast_to(np.asarray(v, float), (LY.n,))) for kk, v in charges.items()}
        return build_quadratic(latd or lat, onsite, bonds("hopping"), bonds("pairing"), charges,
                               statistics=statistics, name=name, mu=mu)
    except NotImplementedError as e:
        raise ConfigError(str(e))


def _phonons_from_config(cfg, lat, name, latd=None, LY=None):
    """[phonons] masses, directions ('xyz' | 'xy' | 'z'), w0;  [[force]] springs (longitudinal, transverse,
    out_of_plane) on a shell or explicit bonds, or explicit blocks bonds = [[i, j, n1, n2, 9 components]]."""
    from ..models.phonons import build_phonons, spring_block
    ph = _need(cfg, "phonons", "root")
    masses = _need(ph, "masses", "phonons")
    if LY is not None:
        masses = LY.tile(np.broadcast_to(np.asarray(masses, float), (LY.n,)))
    blocks = []
    for k, it in enumerate(_need(cfg, "force", "root"), 1):
        if LY is not None and "layers" in it:                          # interlayer central springs
            kL = float(_need(it, "longitudinal", f"force #{k}"))
            for (i, j, a, b, f, d3) in LY.inter(it, k):
                e = d3 / np.linalg.norm(d3)
                blocks.append((i, j, a, b, -f * kL * np.outer(e, e)))
            continue
        if LY is not None:                                             # monolayer springs, copied to every layer
            sub = _phonons_from_config({**cfg, "force": [it], "phonons": {**ph, "masses": ph["masses"]}},
                                       LY.mono, name, LY.monod)
            blocks += LY.intra(sub.extra["force_blocks"])
            continue
        if "bonds" in it and any(len(b) == 13 for b in it["bonds"]):
            for b in it["bonds"]:
                if len(b) != 13:
                    raise ConfigError(f"[[force]] #{k}: explicit blocks need [i, j, n1, n2, 9 components]")
                i, j, n1, n2 = (int(x) for x in b[:4])
                X = bond_scale(lat, latd, i, j, n1, n2, it) * np.asarray(b[4:], float).reshape(3, 3)
                blocks.append((i, j, n1, n2, X)); blocks.append((j, i, -n1, -n2, X.T))
            continue
        kL, kT, kZ = (float(it.get(x, 0.0)) for x in ("longitudinal", "transverse", "out_of_plane"))
        if not (kL or kT or kZ):
            raise ConfigError(f"[[force]] #{k}: give longitudinal, transverse and/or out_of_plane spring constants")
        for (i, j, n1, n2, _) in _bonds(lat, {**it, "type": "heisenberg"}, k):
            sc = bond_scale(lat, latd, i, j, n1, n2, it)
            blocks.append((i, j, n1, n2, spring_block((latd or lat).bond_vector(i, j, n1, n2), sc * kL, sc * kT, sc * kZ)))
    dirs = ph.get("directions", "xyz")
    if dirs not in ("xyz", "xy", "z"):
        raise ConfigError("[phonons] directions: 'xyz', 'xy' or 'z'")
    try:
        raman = ph.get("raman")
        if raman is not None and LY is not None:
            raman = LY.tile(np.broadcast_to(np.asarray(raman, float), (LY.n,)))
        return build_phonons(latd or lat, masses, blocks, directions=dirs, w0=float(ph.get("w0", 1.0)), name=name,
                             raman=raman)
    except ValueError as e:
        raise ConfigError(f"[phonons]: {e}")


def model_from_config(cfg):
    """QuadraticModel of an input file.  With [[magnetoelastic]] tables, the spin-wave model is coupled to the phonons
    of [phonons] and [[force]] (magnon polarons, models/magnetoelastic.py)."""
    if "magnetoelastic" in cfg and cfg.get("model", {}).get("hamiltonian", "spins") == "spins":
        model = _magnetoelastic_from_config(cfg)
    else:
        model = _model_from_config(cfg)
    if "meanfield" in cfg:                                     # Hubbard U: the self-consistent mean-field model
        model = meanfield_from_config(model, cfg["meanfield"])
    if "floquet" in cfg:                                       # a periodic drive: the high-frequency effective model
        model = floquet_from_config(model, cfg["floquet"])
    return model


def meanfield_from_config(model, p):
    """[meanfield] U, order, T, N, filling, mixing, tol, max_iter, hartree, spins, pattern, seed (models/meanfield.py)."""
    from ..models import meanfield as MF
    if "U" not in p:
        raise ConfigError("[meanfield] needs U (on-site Hubbard interaction)")
    if model.species.statistics != "fermi" or model.bdg:
        raise ConfigError("[meanfield] needs a fermion model without pairing (hamiltonian = \"quadratic\", "
                          "statistics = \"fermi\"); the pairing comes out of the self-consistency")
    res = MF.solve(model, float(p["U"]), float(p.get("T", 0.0)), p.get("order", "para"), N=int(p.get("N", 64)),
                   spins=p.get("spins"), pattern=p.get("pattern"), filling=p.get("filling"),
                   mixing=float(p.get("mixing", 0.5)), tol=float(p.get("tol", 1e-10)),
                   max_iter=int(p.get("max_iter", 2000)), seed=float(p.get("seed", 0.3)),
                   hartree=bool(p.get("hartree", True)))
    if not res.converged:
        raise ConfigError(f"[meanfield] not converged after {res.iterations} iterations (error {res.error:.2e}); "
                          "lower mixing or raise max_iter")
    return res.model                                           # the summary is in model.extra["meanfield"]


def floquet_from_config(model, f):
    """[floquet] omega, A0, polarization ('left', 'right', 'linear'), angle (degrees, linear)."""
    from ..models import floquet as FQ
    if "omega" not in f or "A0" not in f:
        raise ConfigError("[floquet] needs omega (drive frequency) and A0 (amplitude of the Peierls phase per unit "
                          "length)")
    try:
        return FQ.effective_model(model, float(f["omega"]), float(f["A0"]), f.get("polarization", "left"),
                                  float(f.get("angle", 0.0)), mmax=int(f.get("harmonics", 3)))
    except (NotImplementedError, ValueError) as e:
        raise ConfigError(f"[floquet] {e}")


def _magnetoelastic_from_config(cfg):
    """[[magnetoelastic]] bonds = [[i, j, n1, n2, 9 components]]: the term dS_i^T Lambda u_j(R), Lambda with rows the
    spin components x, y, z and columns the displacement components x, y, z (energy per unit length)."""
    from ..models.magnetoelastic import couple
    if "layers" in cfg or "strain" in cfg:
        raise ConfigError("[[magnetoelastic]]: multilayers and strain are not supported yet")
    mag = _model_from_config(cfg)
    ph = _phonons_from_config(cfg, mag.lattice, "phonons")
    rows = []
    for k, it in enumerate(cfg["magnetoelastic"], 1):
        for b in _need(it, "bonds", f"magnetoelastic #{k}"):
            if len(b) != 13:
                raise ConfigError(f"[[magnetoelastic]] #{k}: each bond is [i, j, n1, n2, 9 components]")
            rows.append((int(b[0]), int(b[1]), int(b[2]), int(b[3]), np.reshape(np.asarray(b[4:], float), (3, 3))))
    try:
        return couple(mag, ph, rows, name=cfg.get("model", {}).get("name", "magnon-phonon"))
    except ValueError as e:
        raise ConfigError(str(e))


def _model_from_config(cfg):
    m = cfg.get("model", {})
    L = _need(cfg, "lattice", "root")
    lat = lattice_from_config(L)                              # bonds are chosen on the undeformed lattice
    latd = None
    if "strain" in cfg:
        try:
            latd = deform(lat, strain_tensor(cfg["strain"]))     # couplings follow the deformed bond lengths
        except ValueError as e:
            raise ConfigError(str(e))
    LY = None
    if "layers" in cfg:                                        # a multilayer built from the monolayer [lattice]
        LY = _Layers(cfg, lat, latd)
        lat, latd = LY.ml, LY.mld
    statistics = m.get("statistics", "bose"); ham = m.get("hamiltonian", "spins")
    if statistics not in ("bose", "fermi"):
        raise ConfigError("[model] statistics: 'bose' or 'fermi'")
    if ham not in ("spins", "quadratic", "phonons"):
        raise ConfigError("[model] hamiltonian: 'spins', 'quadratic' or 'phonons'")
    if ham == "quadratic":
        return _quadratic_from_config(cfg, lat, m.get("name", "quadratic model"), statistics, latd, LY,
                                      mu=float(m.get("mu", 0.0)))
    if statistics != "bose":
        raise ConfigError(f"[model] hamiltonian = '{ham}' describes bosons: statistics = 'bose'")
    if ham == "phonons":
        return _phonons_from_config(cfg, lat, m.get("name", "phonons"), latd, LY)
    if LY is None:
        dirs, spins = _directions(L, lat.n)
    else:
        ly = cfg["layers"]
        if "spins" in ly or "directions" in ly:
            key = "spins" if "spins" in ly else "directions"
            per = ly[key]
            if len(per) != LY.N:
                raise ConfigError(f"[layers] {key}: one list per layer")
            flat = [x for layer in per for x in layer]
        else:
            key = next((kk for kk in ("spins", "directions", "angles") if kk in L), None)
            if key is None:
                raise ConfigError("[lattice]: give the order of the monolayer (spins, directions or angles)")
            flat = list(L[key]) * LY.N
        dirs, spins = _directions({key: flat}, lat.n)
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
    ns = lat.n if LY is None else LY.n                        # per-site values refer to the monolayer
    if isinstance(an, list):                                  # [[anisotropy]] tables: several single-ion terms
        K = np.array([np.broadcast_to(np.asarray(_need(t, "K", "anisotropy"), float), (ns,)) for t in an])
        axes = np.array([_site_vectors(t.get("axis", [0.0, 0.0, 1.0]), ns, "[[anisotropy]] axis") for t in an])
        if LY is not None:
            K = np.array([LY.tile(x) for x in K]); axes = np.array([LY.tile(x) for x in axes])
    else:
        K = an.get("K")
        axes = _site_vectors(an.get("axis", [0.0, 0.0, 1.0]), ns, "[anisotropy] axis")
        if LY is not None:
            K = None if K is None else LY.tile(np.broadcast_to(np.asarray(K, float), (ns,)))
            axes = LY.tile(axes)
    if "B" in fd and "Bz" in fd:
        raise ConfigError("[field]: give B (vector) or Bz, not both")
    if "B" in fd:
        B = _site_vectors(fd["B"], ns, "[field] B")
    elif "Bz" in fd:
        B = np.outer(np.broadcast_to(np.asarray(fd["Bz"], float), (ns,)), [0.0, 0.0, 1.0])
    else:
        B = None
    if LY is not None and B is not None:
        B = LY.tile(B)
    bonds = _bond_tensors(lat, cfg, latd) if LY is None else _layer_spin_bonds(cfg, LY)
    lat_model = latd if latd is not None else lat
    relax = L.get("relax", False)
    if relax == "global":
        try:
            dirs, _ = NC.ground_state(lat_model, bonds, S, K, axes, B, seeds=[dirs])
        except RuntimeError as e:
            raise ConfigError(f"[lattice] relax: {e}")
    elif bool(relax):
        try:
            dirs, _ = NC.relax_directions(lat_model, dirs, bonds, S, K, axes, B)
        except RuntimeError as e:
            raise ConfigError(f"[lattice] relax: {e}")
    try:
        return NC.build_model(lat_model, dirs, S, bonds, K=K, axes=axes, B=B, quantum_anisotropy=qa,
                              name=name, spin_axis=m.get("spin_axis", [0.0, 0.0, 1.0]))
    except ValueError as e:
        raise ConfigError(str(e) + " (or set relax = true in [lattice])")


def grid_shift(model, N=48, zero_tol=1e-8):
    """Offset of the k grid: 0, or 0.5 (half a step, avoiding k = 0) when there are zero modes at k = 0
    (Goldstone modes), where the Bose occupation diverges.  Fermions: 0 (energies of either sign are fine)."""
    if model.species.statistics == "fermi":
        return 0.0
    ev = np.linalg.eigvalsh(model["H"](np.zeros((1, 2))))
    return 0.5 if ev.min() < zero_tol else 0.0


def check_stability(model, N=48, zero_tol=1e-8):
    """The classical order must be a local minimum: H(k) >= 0 on the whole zone.  Zero eigenvalues (Goldstone modes
    of a continuous symmetry, within zero_tol) are allowed; the k grids then need a shift.  Fermions: no condition
    (bands below the chemical potential are filled); returns the lowest band energy."""
    lat = model["lattice"]
    u = np.arange(N) / N
    U, V = np.meshgrid(u, u, indexing="ij")
    k = U[..., None] * lat.b1 + V[..., None] * lat.b2
    ev = np.linalg.eigvalsh(model["H"](k))
    emin = float(ev.min())
    if model.species.statistics == "fermi":
        return emin
    if emin <= -zero_tol:
        raise ConfigError(f"the magnon Hamiltonian is not positive (min eigenvalue {emin:.3g}): the order given in "
                          "[lattice] is not stable for these interactions (add anisotropy or a field?)")
    return emin


def set_striction_light(model, cfg, striction):
    """AC electric field coupled through the exchange-striction polarization (e.g. Fujiwara, Kitamura and Morimoto,
    PRB 107, 064403 (2023)):  H' = -E(t) sum_<ij> Pi_ij S_i.S_j.  'striction' is a list of [[interaction]]-type
    tables (Heisenberg couplings Pi in place of J); the one-photon vertex is the Bloch table of those bonds, built
    by the same builder as the Hamiltonian (hence it lives in the input layer).  The field enters as pol[0]."""
    import copy
    from ..models.light import set_light_vertex
    c = copy.deepcopy(cfg)
    c["interaction"] = [dict(t) for t in striction]
    for key in ("field", "anisotropy"):
        c.pop(key, None)
    return set_light_vertex(model, model_from_config(c)["hoppings"])
