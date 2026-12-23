"""
Commensurate multilayers built from a monolayer: stacking, sliding and interlayer couplings.

    [layers]  number, stacking ("AA", "AB", "ABC", ...) or shifts, interlayer_distance, sliding, spins

The multilayer keeps the Bravais lattice of the monolayer (no supercell).  Layer l is the monolayer shifted in plane
by s_l and placed at height z_l = (l - (N - 1)/2) d.  Stacking letters A, B, C shift a layer by 0, delta, 2 delta,
with delta = r_1 - r_0 of the monolayer (for the honeycomb lattice: Bernal AB puts a site of the upper layer above
the other sublattice of the lower one).  `sliding` adds a rigid in-plane shift to every layer above the first.

Intralayer couplings are the monolayer ones, copied to every layer.  Interlayer couplings join every pair of sites
in the layers given that lie within `cutoff` (3D distance), with a value that decays from its value at the
reference distance d0 = |z_a - z_b|:
    decay_length = delta :  X(d) = X exp[-(d - d0)/delta]          (Slater-Koster form of bilayer graphene)
    strain_decay = b     :  X(d) = X exp[-b (d/d0 - 1)]
    strain_exponent = b  :  X(d) = X (d0/d)^b
so sliding changes the interlayer couplings continuously.  Sites are numbered layer by layer: site i of layer l is
i + l n_monolayer.
"""
import numpy as np

from .lattice import Lattice


def stack(mono, number, stacking=None, shifts=None, interlayer_distance=1.0, sliding=(0.0, 0.0)):
    """The multilayer Lattice (sites with z and layer index)."""
    N = int(number)
    if N < 1:
        raise ValueError("[layers] number must be at least 1")
    if shifts is not None:
        sh = np.asarray(shifts, float)
        if sh.shape != (N, 2):
            raise ValueError("[layers] shifts: one in-plane shift [sx, sy] per layer")
    else:
        stacking = stacking or "A" * N
        if len(stacking) != N or set(stacking) - set("ABC"):
            raise ValueError("[layers] stacking: one letter A, B or C per layer (e.g. 'AB' for two layers)")
        if mono.n < 2 and set(stacking) != {"A"}:
            raise ValueError("[layers] stacking B or C needs a monolayer with two sites or more (or give shifts)")
        delta = mono.sites[1] - mono.sites[0] if mono.n >= 2 else np.zeros(2)
        sh = np.array([{"A": 0, "B": 1, "C": 2}[c] * delta for c in stacking])
    sh = sh + np.array([[0.0, 0.0]] + [list(sliding)] * (N - 1))
    d = float(interlayer_distance)
    sites, names, z, layer = [], [], [], []
    for l in range(N):
        for i in range(mono.n):
            sites.append(mono.sites[i] + sh[l]); names.append(f"{mono.names[i]}_L{l}")
            z.append((l - (N - 1) / 2) * d); layer.append(l)
    return Lattice(mono.a1.copy(), mono.a2.copy(), np.array(sites), names=names, z=np.array(z), layer=np.array(layer))


def replicate(rows, n_mono, n_layers):
    """Copy monolayer rows (i, j, n1, n2, value) to every layer."""
    return [(i + l * n_mono, j + l * n_mono, a, b, X) for l in range(n_layers) for (i, j, a, b, X) in rows]


def interlayer_pairs(lat, la, lb, cutoff, nmax=4):
    """Ordered pairs (i, j, n1, n2, d3) with i in layer la, j in layer lb (and the reversed ones), |d3| <= cutoff."""
    if la == lb:
        raise ValueError("interlayer couplings need two different layers")
    out = []
    I = np.where(lat.layer == la)[0]; J = np.where(lat.layer == lb)[0]
    for i in I:
        for j in J:
            for n1 in range(-nmax, nmax + 1):
                for n2 in range(-nmax, nmax + 1):
                    d3 = lat.bond_vector3(i, j, n1, n2)
                    if np.linalg.norm(d3) <= cutoff + 1e-9:
                        out.append((int(i), int(j), n1, n2, d3))
                        out.append((int(j), int(i), -n1, -n2, -d3))
    if not out:
        raise ValueError(f"no interlayer pairs within cutoff {cutoff} between layers {la} and {lb}")
    return out


def interlayer_scale(d, d0, table):
    """Value at distance d relative to the reference distance d0 (see the module docstring)."""
    keys = [k for k in ("decay_length", "strain_decay", "strain_exponent") if k in table]
    if len(keys) > 1:
        raise ValueError(f"give only one of decay_length, strain_decay, strain_exponent (got {keys})")
    if not keys:
        return 1.0
    b = float(table[keys[0]])
    if keys[0] == "decay_length":
        return float(np.exp(-(d - d0) / b))
    if keys[0] == "strain_decay":
        return float(np.exp(-b * (d / d0 - 1.0)))
    return (d0 / d) ** b


def tile_sites(a, n_layers):
    """Per-site array of the monolayer (first axis = sites) repeated for every layer."""
    return np.concatenate([np.asarray(a)] * n_layers, axis=0)
