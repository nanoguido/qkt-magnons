"""
Two-dimensional Bravais lattice with a basis, and neighbor shells.

Conventions
-----------
* Primitive vectors a1, a2 (Cartesian, any length unit; results are in that unit).
* Basis positions r_s (Cartesian), s = 0 .. n-1.
* A bond is (i, j, R) with R = (n1, n2): it joins site i in cell 0 to site j in cell R,
  bond vector d = r_j + n1 a1 + n2 a2 - r_i.
* Reciprocal vectors b_i with a_i . b_j = 2 pi delta_ij.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Lattice:
    a1: np.ndarray
    a2: np.ndarray
    sites: np.ndarray                      # (n, 2) Cartesian basis positions
    names: list = field(default_factory=list)
    z: np.ndarray = None                   # (n,) height of every site (layers); 0 for a monolayer
    layer: np.ndarray = None               # (n,) layer index of every site; 0 for a monolayer

    def __post_init__(self):
        self.a1 = np.asarray(self.a1, float)
        self.a2 = np.asarray(self.a2, float)
        self.sites = np.atleast_2d(np.asarray(self.sites, float))
        if not self.names:
            self.names = [f"s{i}" for i in range(self.n)]
        self.z = np.zeros(self.n) if self.z is None else np.asarray(self.z, float)
        self.layer = np.zeros(self.n, int) if self.layer is None else np.asarray(self.layer, int)
        A = np.array([self.a1, self.a2])
        if abs(np.linalg.det(A)) < 1e-12:
            raise ValueError("a1 and a2 are parallel")
        B = 2 * np.pi * np.linalg.inv(A).T
        self.b1, self.b2 = B[0], B[1]

    @property
    def n(self):
        return len(self.sites)

    @property
    def cell_area(self):
        return abs(self.a1[0] * self.a2[1] - self.a1[1] * self.a2[0])

    def R(self, n1, n2):
        return n1 * self.a1 + n2 * self.a2

    def bond_vector(self, i, j, n1, n2):
        return self.sites[j] + self.R(n1, n2) - self.sites[i]

    def bond_vector3(self, i, j, n1, n2):
        """Bond vector with its z component (layers)."""
        d = self.bond_vector(i, j, n1, n2)
        return np.array([d[0], d[1], self.z[j] - self.z[i]])

    @property
    def n_layers(self):
        return int(self.layer.max()) + 1

    def all_bonds(self, nmax=4):
        """Every ordered bond (i, j, n1, n2, d, |d|) with |n1|,|n2| <= nmax, excluding the on-site one."""
        out = []
        for i in range(self.n):
            for j in range(self.n):
                for n1 in range(-nmax, nmax + 1):
                    for n2 in range(-nmax, nmax + 1):
                        if i == j and n1 == 0 and n2 == 0:
                            continue
                        d = self.bond_vector(i, j, n1, n2)
                        out.append((i, j, n1, n2, d, float(np.linalg.norm(d))))
        return out

    def shell_distances(self, nshell=6, tol=1e-6, nmax=4):
        """Sorted distinct bond lengths (the first nshell)."""
        ds = sorted(b[5] for b in self.all_bonds(nmax))
        shells = []
        for d in ds:
            if not shells or d - shells[-1] > tol:
                shells.append(d)
            if len(shells) == nshell:
                break
        return shells

    def shell(self, k, tol=1e-6, nmax=4):
        """Ordered bonds (i, j, n1, n2, d) of the k-th neighbor shell (k = 1: nearest neighbors).
        Every bond appears twice, once from each end."""
        dk = self.shell_distances(k, tol, nmax)[k - 1]
        return [b[:5] for b in self.all_bonds(nmax) if abs(b[5] - dk) < tol]


# ------------------------------------------------------------------ predefined lattices
_S3 = np.sqrt(3.0)
# Nearest-neighbour distance 1, a1 along +x (as the finite geometries need).  Each entry: a1, a2, sites, names.
PRESETS = {
    # one site per cell
    "square":      ([1.0, 0.0], [0.0, 1.0], [[0.0, 0.0]], ["A"]),
    "triangular":  ([1.0, 0.0], [0.5, _S3 / 2], [[0.0, 0.0]], ["A"]),
    # two sites: checkerboard (Neel) cell of the square lattice
    "square_neel": ([2.0, 0.0], [1.0, 1.0], [[0.0, 0.0], [1.0, 0.0]], ["A", "B"]),
    # two sites: honeycomb, zigzag edges along x (the cell of the paper)
    "honeycomb":   ([_S3, 0.0], [_S3 / 2, 1.5], [[0.0, 0.0], [0.0, -1.0]], ["A", "B"]),
    # three sites: kagome (corner-sharing triangles)
    "kagome":      ([2.0, 0.0], [1.0, _S3], [[0.0, 0.0], [1.0, 0.0], [0.5, _S3 / 2]], ["A", "B", "C"]),
    # three sites: Lieb (CuO2-like; A = corner, B and C = edge centres)
    "lieb":        ([2.0, 0.0], [0.0, 2.0], [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], ["A", "B", "C"]),
}


def preset(name, a=1.0):
    """A predefined lattice, nearest-neighbour distance a.  Names: see PRESETS."""
    key = str(name).lower()
    if key not in PRESETS:
        raise ValueError(f"unknown lattice type {name!r}; available: {', '.join(PRESETS)}")
    a1, a2, sites, names = PRESETS[key]
    a = float(a)
    return Lattice(a * np.asarray(a1), a * np.asarray(a2), a * np.asarray(sites), names=list(names))
