"""
Uniform in-plane strain: the lattice is deformed and every coupling follows the new length of its bond.

    r -> (1 + eps) r          (sites and lattice vectors; eps the symmetric 2x2 strain tensor)

Bonds are selected on the undeformed lattice (shells, directions, Kitaev bond types keep their meaning) and each
coupling is rescaled with the ratio of its deformed and undeformed lengths d / d0:

    strain_exponent = b :  X(d) = X (d0/d)^b              (power law; Bloch's rule for superexchange, b ~ 10)
    strain_decay    = b :  X(d) = X exp[-b (d/d0 - 1)]    (exponential; graphene hopping, b ~ 3.37)
    gruneisen       = g :  k(d) = k (d0/d)^(2 g)           (phonon springs, Grueneisen parameter)

Without any of these keys a coupling keeps its value (only the geometry changes).  Phonons: the springs are taken
around the strained positions without the tension (pre-stress) terms of an anharmonic potential.
"""
import numpy as np

from .lattice import Lattice


def strain_tensor(st):
    """[strain] table -> symmetric 2x2 eps.  Keys (they add up): tensor = [[exx, exy], [exy, eyy]];
    uniaxial = e with angle (degrees from x, default 0) and poisson (default 0); biaxial = e; shear = exy."""
    eps = np.zeros((2, 2))
    known = {"tensor", "uniaxial", "angle", "poisson", "biaxial", "shear"}
    unknown = set(st) - known
    if unknown:
        raise ValueError(f"[strain]: unknown keys {sorted(unknown)} (use {sorted(known)})")
    if "tensor" in st:
        T = np.asarray(st["tensor"], float)
        if T.shape != (2, 2) or not np.allclose(T, T.T):
            raise ValueError("[strain] tensor: a symmetric 2x2 matrix [[exx, exy], [exy, eyy]]")
        eps += T
    if "uniaxial" in st:
        a = np.radians(float(st.get("angle", 0.0))); nu = float(st.get("poisson", 0.0))
        n = np.array([np.cos(a), np.sin(a)]); t = np.array([-np.sin(a), np.cos(a)])
        eps += float(st["uniaxial"]) * (np.outer(n, n) - nu * np.outer(t, t))
    if "biaxial" in st:
        eps += float(st["biaxial"]) * np.eye(2)
    if "shear" in st:
        eps += float(st["shear"]) * np.array([[0.0, 1.0], [1.0, 0.0]])
    return eps


def deform(lat, eps):
    """The lattice after the strain eps (sites and lattice vectors multiplied by 1 + eps)."""
    F = np.eye(2) + np.asarray(eps, float)
    return Lattice(F @ lat.a1, F @ lat.a2, lat.sites @ F.T, names=list(lat.names), z=lat.z.copy(), layer=lat.layer.copy())


def bond_scale(lat0, lat, i, j, n1, n2, table):
    """Factor of a coupling on the bond i -> j(n1, n2) from its length before (lat0) and after (lat) the strain."""
    if lat is None or lat is lat0:
        return 1.0
    d0 = np.linalg.norm(lat0.bond_vector(i, j, n1, n2)); d = np.linalg.norm(lat.bond_vector(i, j, n1, n2))
    keys = [k for k in ("strain_exponent", "strain_decay", "gruneisen") if k in table]
    if len(keys) > 1:
        raise ValueError(f"give only one of strain_exponent, strain_decay, gruneisen (got {keys})")
    if not keys:
        return 1.0
    b = float(table[keys[0]])
    if keys[0] == "strain_exponent":
        return (d0 / d) ** b
    if keys[0] == "strain_decay":
        return float(np.exp(-b * (d / d0 - 1.0)))
    return (d0 / d) ** (2 * b)
