"""
Magnetic point group of a model, found by checking every candidate operation on the data that define it.

Candidates: g = (R, t, theta) with R a 3x3 orthogonal matrix that keeps the plane (in-plane block R2 mapping the
lattice onto itself, R_zz = +-1), a translation t, and theta = +1 (unitary) or -1 (with time reversal).  g is a
symmetry when it maps the sites onto sites and leaves every term invariant:

  spins     moments  n_i -> theta det(R) R n_i          (axial, odd under time reversal)
            exchange J_ij(d) -> R J R^T on the bond g(i) -> g(j) with vector R d
            single ion  sum K u u^T -> R (.) R^T;  field B -> theta det(R) R B
  phonons   masses; force blocks Phi_ij(d) -> R Phi R^T  (polar); time reversal is always a symmetry
  quadratic onsite energies; hoppings and pairings t_ij(d) -> t (unitary) or conj(t) (with time reversal)
  hybrids   spins and phonons as above, and the magnetoelastic tensors Lambda_ij(d) -> theta U Lambda R^T (spin
            axial and odd under time reversal, displacement polar and even)

The point group is the set of (R, theta) for which some t works (the translation part of a glide or screw does not
change macroscopic tensors).
"""
from dataclasses import dataclass

import numpy as np

TOL = 1e-6


@dataclass
class Operation:
    R: np.ndarray          # 3x3
    theta: int             # +1 unitary, -1 antiunitary (with time reversal)
    perm: np.ndarray       # site i -> perm[i]
    t: np.ndarray          # translation (2,)
    name: str = ""
    U: np.ndarray = None   # action on spins (3x3); det(R) R for a magnetic point group operation

    def __post_init__(self):
        if self.U is None:
            self.U = float(np.round(np.linalg.det(self.R))) * self.R

    @property
    def R2(self):
        return self.R[:2, :2]

    @property
    def det(self):
        return float(np.round(np.linalg.det(self.R)))


def _name(R, theta):
    R2, rz = R[:2, :2], int(round(R[2, 2]))
    d2 = np.linalg.det(R2)
    if d2 > 0:
        ang = int(round(np.degrees(np.arctan2(R2[1, 0], R2[0, 0])))) % 360
        if rz == 1:
            nm = "E" if ang == 0 else f"C{360 // np.gcd(ang, 360)}z" + ("" if ang <= 180 else "^-1")
        else:
            nm = "Mz" if ang == 0 else ("P" if ang == 180 else f"S{360 // np.gcd(ang, 360)}z" + ("" if ang <= 180 else "^-1"))
    else:
        phi = 0.5 * np.degrees(np.arctan2(R2[1, 0], R2[0, 0]))          # mirror line at angle phi
        if rz == 1:
            nrm = (phi + 90) % 180
            nm = {0: "Mx", 90: "My"}.get(int(round(nrm)) % 180, f"M({nrm:.0f})")
        else:
            nm = {0: "C2x", 90: "C2y"}.get(int(round(phi)) % 180, f"C2({phi % 180:.0f})")
    return nm + ("'" if theta == -1 else "")


def _candidates(lat):
    """In-plane orthogonal R2 mapping the lattice onto itself (rotations by multiples of 30 or 45 degrees and the
    corresponding mirrors), each with R_zz = +1 and -1."""
    A = np.array([lat.a1, lat.a2]).T                       # columns a1, a2
    Ai = np.linalg.inv(A)
    out = []
    angles = sorted(set([15 * k for k in range(24)]))
    for a in angles:
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        for R2 in (np.array([[c, -s], [s, c]]), np.array([[np.cos(np.radians(2 * a)), np.sin(np.radians(2 * a))],
                                                          [np.sin(np.radians(2 * a)), -np.cos(np.radians(2 * a))]])):
            M = Ai @ R2 @ A
            if np.allclose(M, np.round(M), atol=1e-8) and not any(np.allclose(R2, x, atol=1e-9) for x in out):
                out.append(R2)
    Rs = []
    for R2 in out:
        for rz in (1, -1):
            R = np.zeros((3, 3)); R[:2, :2] = R2; R[2, 2] = rz
            Rs.append(R)
    return Rs


class Structure:
    """The data a symmetry must preserve, extracted from a model (see the module docstring)."""

    def __init__(self, model):
        self.lat = lat = model["lattice"]
        self.n = lat.n
        self.A = np.array([lat.a1, lat.a2]).T
        self.Ai = np.linalg.inv(self.A)
        self.kind = None
        cl = model.get("classical"); ex = model.extra if hasattr(model, "extra") else {}
        if cl is not None:
            self.kind = "spins"
            self.moments = np.asarray(model["directions"], float)
            self.bonds = self._bond_table([(b.i, b.j, b.R, np.asarray(b.Jt, float)) for b in cl["bonds"]])
            aniso = np.zeros((self.n, 3, 3))
            for Kt, ut in cl.get("terms", []):
                for i in range(self.n):
                    aniso[i] += Kt[i] * np.outer(ut[i], ut[i])
            self.aniso = aniso
            self.field = np.zeros((self.n, 3)) if cl.get("B") is None else np.asarray(cl["B"], float)
            if "magnetoelastic" in ex:                                 # magnon-phonon hybrid: lattice data too
                self.kind = "hybrid"
                self.masses = np.asarray(ex["masses"], float)
                self.springs = self._bond_table([(i, j, (a, b), X) for i, j, a, b, X in ex.get("force_blocks", [])])
                self.melastic = self._bond_table([(i, j, (a, b), L) for i, j, a, b, L in ex["magnetoelastic"]])
        elif "force_blocks" in ex:
            self.kind = "phonons"
            self.masses = np.asarray(ex["masses"], float)
            self.bonds = self._bond_table([(i, j, (a, b), X) for i, j, a, b, X in ex["force_blocks"]])
        elif "quadratic" in ex:
            self.kind = "quadratic"
            q = ex["quadratic"]
            self.onsite = np.zeros(self.n)
            for i, e in q["onsite"]:
                self.onsite[int(i)] += e
            self.hop = self._bond_table([(i, j, (a, b), t) for i, j, a, b, t in q["hoppings"]], herm=True)
            self.pair = self._bond_table([(i, j, (a, b), t) for i, j, a, b, t in q["pairings"]], sym=True)
        else:
            raise ValueError("symmetry analysis needs a model built from an input file (spins with their classical "
                             "data, phonons or a quadratic model)")

    def _vec(self, i, j, R):
        return self.lat.R(*R) + self.lat.sites[j] - self.lat.sites[i]

    def _bond_table(self, rows, herm=False, sym=False):
        """{(i, j, n1, n2): summed value}; herm adds the h.c. (j, i, -n): conj(t); sym adds (j, i, -n): t."""
        tab = {}
        for i, j, R, X in rows:
            i, j, a, b = int(i), int(j), int(R[0]), int(R[1])
            items = [((i, j, a, b), X)]
            if herm:
                items.append(((j, i, -a, -b), np.conj(X)))
            elif sym:
                items.append(((j, i, -a, -b), X))
            for key, val in items:
                tab[key] = tab.get(key, 0) + np.asarray(val)
        return tab

    # -------------------------------------------------------------- site map
    def site_map(self, R2, t, rz=1):
        """Site permutation of x -> R2 x + t, z -> rz z (rz = R_zz: layers are exchanged by the horizontal mirror)."""
        f = (self.Ai @ (self.lat.sites @ R2.T + t).T).T              # fractional coordinates of the images
        F = (self.Ai @ self.lat.sites.T).T
        z = self.lat.z
        perm = -np.ones(self.n, int)
        for i in range(self.n):
            diff = F - f[i]
            ok = np.where(np.all(np.abs(diff - np.round(diff)) < TOL, axis=1) & (np.abs(z - rz * z[i]) < TOL))[0]
            if len(ok) != 1:
                return None
            perm[i] = ok[0]
        return perm if len(set(perm)) == self.n else None

    def _image_cell(self, i, j, a, b, R2, perm):
        """Cell of the image of the bond i -> j(a, b): R2 d = R(n') + r_j' - r_i'."""
        d = self._vec(i, j, (a, b))
        s = self.lat.sites
        f = self.Ai @ (R2 @ d - s[perm[j]] + s[perm[i]])
        if np.abs(f - np.round(f)).max() > TOL:
            return None
        return int(round(f[0])), int(round(f[1]))

    def _same_table(self, tab, R, perm, transform):
        for (i, j, a, b), X in tab.items():
            c = self._image_cell(i, j, a, b, R[:2, :2], perm)
            if c is None:
                return False
            Y = tab.get((int(perm[i]), int(perm[j])) + c)
            if Y is None:
                if np.abs(transform(X)).max() > TOL:
                    return False
                continue
            if np.abs(np.asarray(Y) - transform(X)).max() > TOL:
                return False
        return True

    def invariant(self, R, theta, perm, U=None):
        """U: action on the spin components (default det(R) R, spin-orbit coupled: magnetic point group)."""
        U = float(np.round(np.linalg.det(R))) * R if U is None else U
        if self.kind == "hybrid":
            if np.abs(self.masses[perm] - self.masses).max() > TOL:
                return False
            if not self._same_table(self.springs, R, perm, lambda X: R @ X @ R.T):
                return False
            if not self._same_table(self.melastic, R, perm, lambda X: theta * U @ X @ R.T):
                return False
        if self.kind in ("spins", "hybrid"):
            if np.abs(self.moments[perm] - theta * self.moments @ U.T).max() > TOL:
                return False
            if np.abs(self.field[perm] - theta * self.field @ U.T).max() > TOL:
                return False
            if np.abs(self.aniso[perm] - np.einsum("ab,ibc,dc->iad", U, self.aniso, U)).max() > TOL:
                return False
            return self._same_table(self.bonds, R, perm, lambda X: U @ X @ U.T)
        if self.kind == "phonons":
            if np.abs(self.masses[perm] - self.masses).max() > TOL:
                return False
            return self._same_table(self.bonds, R, perm, lambda X: R @ X @ R.T)
        if np.abs(self.onsite[perm] - self.onsite).max() > TOL:
            return False
        tr = (lambda X: X) if theta == 1 else np.conj
        return self._same_table(self.hop, R, perm, tr) and self._same_table(self.pair, R, perm, tr)


def magnetic_point_group(model):
    """List of Operation (one representative translation for each (R, theta)) leaving the model invariant."""
    S = Structure(model)
    lat = S.lat
    ops = []
    for R in _candidates(lat):
        R2 = R[:2, :2]
        img0 = R2 @ lat.sites[0]
        for theta in (1, -1):
            for j in range(S.n):
                t = lat.sites[j] - img0
                perm = S.site_map(R2, t, int(round(R[2, 2])))
                if perm is not None and S.invariant(R, theta, perm):
                    ops.append(Operation(R, theta, perm, t, _name(R, theta)))
                    break
    return ops


_SPIN_EXTRA = {"": np.eye(3), "C2x(s)": np.diag([1.0, -1.0, -1.0]), "C2y(s)": np.diag([-1.0, 1.0, -1.0]),
               "C2z(s)": np.diag([-1.0, -1.0, 1.0])}


def spin_point_group(model):
    """Spin point group: the lattice operation R and the spin rotation U are independent.  U = det(R) R V with V a
    two-fold spin rotation about x, y or z (or the identity).  For models whose couplings do not tie the spins to
    the lattice completely (Heisenberg exchange plus a DMI along z, say), these extra operations give further zeros
    of the response tensors (e.g. the effective time reversal of a collinear antiferromagnet).  Only spin models;
    for phonons and quadratic models it equals the magnetic point group."""
    S = Structure(model)
    if S.kind not in ("spins", "hybrid"):
        return magnetic_point_group(model)
    lat = S.lat
    ops = []
    for R in _candidates(lat):
        R2 = R[:2, :2]
        img0 = R2 @ lat.sites[0]
        for vname, V in _SPIN_EXTRA.items():
            U = float(np.round(np.linalg.det(R))) * R @ V
            for theta in (1, -1):
                for j in range(S.n):
                    t = lat.sites[j] - img0
                    perm = S.site_map(R2, t, int(round(R[2, 2])))
                    if perm is not None and S.invariant(R, theta, perm, U):
                        nm = _name(R, theta)
                        ops.append(Operation(R, theta, perm, t, (nm + "*" + vname) if vname else nm, U))
                        break
    return ops
