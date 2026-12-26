"""
The contract between the model builders and the engines.

Every builder (spins, quadratic bosons, later phonons and fermions) returns a QuadraticModel; every engine and
geometry consumes one and sees only what is here: the Bloch blocks of a quadratic Hamiltonian and the Species
(statistics, metric, charges).  Nothing downstream needs to know where the model came from.

    H = (nambu) sum_k Psi_k^dag H(k) Psi_k ,    H(k) = sum_R H(R) e^{i k.R},    K(k) = metric H(k)

Bosons: metric eta = diag(+-1) (para-unitary diagonalization, Colpa); nambu = 1 for the reduced collinear basis,
1/2 for the doubled BdG basis.  Fermions (later): metric 1 (unitary diagonalization).

For compatibility with code written for the earlier dict models, a QuadraticModel also answers model["H"],
model["metric"], model["Sz"], model.get("bdg"), "classical" in model, and so on.
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from .lattice import Lattice


@dataclass
class Species:
    """What kind of particle the quadratic model describes.
    statistics : 'bose' or 'fermi'
    metric     : (d, d) diagonal metric (eta for bosons, identity for fermions)
    charges    : conserved (or tracked) one-body densities besides the energy, as (d, d) matrices in the basis of the
                 model, e.g. {'spin': Sz} for magnons; the heat current needs no entry
    nambu      : 1 (no doubling) or 1/2 (BdG doubling)
    mu         : chemical potential (fermions; already subtracted in H)
    """
    statistics: str = "bose"
    metric: np.ndarray = None
    charges: Dict[str, np.ndarray] = field(default_factory=dict)
    nambu: float = 1.0
    mu: float = 0.0

    def __post_init__(self):
        if self.statistics not in ("bose", "fermi"):
            raise ValueError("statistics must be 'bose' or 'fermi'")


@dataclass
class QuadraticModel:
    """A quadratic (single-particle) Hamiltonian on a lattice with a basis.
    lattice   : Lattice
    hoppings  : {(n1, n2): (d, d) matrix H(R)}, R = n1 a1 + n2 a2
    positions : (d, 2) position of every component (BdG: particle and hole share the site)
    species   : Species
    name      : label
    bdg       : True for the doubled (a, a^dag) basis
    directions, classical, light : optional data of spin models (ordered moments, classical bonds and single-ion
                terms, light vertices); None when not applicable
    extra     : anything else a builder wants to carry
    """
    lattice: Lattice
    hoppings: Dict[Tuple[int, int], np.ndarray]
    positions: np.ndarray
    species: Species
    name: str = "model"
    bdg: bool = False
    directions: Optional[np.ndarray] = None
    classical: Optional[dict] = None
    light: Optional[dict] = None
    extra: Dict[str, Any] = field(default_factory=dict)
    _H_override: Optional[Callable] = field(default=None, repr=False)

    def __post_init__(self):
        self.hoppings = {(int(R[0]), int(R[1])): np.asarray(M) for R, M in self.hoppings.items()}
        self._refresh()

    def _refresh(self):
        Rs = sorted(self.hoppings)
        self._mats = np.array([self.hoppings[R] for R in Rs])
        n = np.array(Rs, float).reshape(-1, 2)
        self._Rcart = n[:, :1] * self.lattice.a1 + n[:, 1:] * self.lattice.a2

    # -------------------------------------------------------------- the Hamiltonian
    def H(self, k):
        """Bloch Hamiltonian H(k) for k of shape (..., 2)."""
        if self._H_override is not None:
            return self._H_override(k)
        ph = np.exp(1j * np.einsum("...i,ri->...r", k, self._Rcart))
        return np.einsum("...r,rab->...ab", ph, self._mats)

    @property
    def bloch_table(self):
        """{R: H(R)} when it describes H(k); None after model["H"] = f (then engines take velocities from f by finite
        differences instead of a stale table)."""
        return None if self._H_override is not None else self.hoppings

    @property
    def spin(self):
        """S^z of every component (the 'spin' charge), or None (e.g. phonons)."""
        return self.species.charges.get("spin")

    @property
    def dim(self):
        return self._mats.shape[-1]

    # -------------------------------------------------------------- dict-style access (earlier code)
    _ALIASES = {"metric": lambda m: m.species.metric, "Sz": lambda m: m.species.charges.get("spin"),
                "nambu": lambda m: m.species.nambu, "stat": lambda m: m.species.statistics,
                "pos": lambda m: m.positions, "H": lambda m: m.H}

    def __getitem__(self, key):
        if key in self._ALIASES:
            v = self._ALIASES[key](self)
        elif key in ("lattice", "hoppings", "name", "bdg", "directions", "classical", "light", "species"):
            v = getattr(self, key)
        elif key in self.extra:
            v = self.extra[key]
        else:
            raise KeyError(key)
        if v is None and key not in ("bdg",):
            raise KeyError(key)
        return v

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key):
        return self.get(key) is not None

    def __setitem__(self, key, value):
        if key == "H":
            self._H_override = value
        elif key == "metric":
            self.species.metric = value
        elif key == "Sz":
            self.species.charges["spin"] = value
        elif key == "stat":
            self.species.statistics = value
        elif key == "nambu":
            self.species.nambu = value
        elif key == "pos":
            self.positions = value
        elif key == "hoppings":
            self.hoppings = value; self._refresh()
        elif key in ("lattice", "name", "bdg", "directions", "classical", "light"):
            setattr(self, key, value)
        else:
            self.extra[key] = value

    # -------------------------------------------------------------- summary (Jupyter, print)
    def summary(self, N=36):
        """Short description: lattice, species, size, magnon gap and band top on an N x N grid."""
        lat = self.lattice
        u = np.arange(N) / N
        U, V = np.meshgrid(u, u, indexing="ij")
        k = U[..., None] * lat.b1 + V[..., None] * lat.b2
        K = np.diag(self.species.metric)[:, None] * self.H(k) if self.species.metric is not None else self.H(k)
        ev = np.linalg.eigvals(K).real
        pos = ev[ev > 1e-12] if self.species.statistics == "bose" else ev
        lines = [f"{self.name}",
                 f"  lattice   : {lat.n} sites per cell, a1 = {np.round(lat.a1, 4).tolist()}, a2 = {np.round(lat.a2, 4).tolist()}",
                 f"  species   : {self.species.statistics}, {'BdG' if self.bdg else 'reduced'} basis, dimension {self.dim}, "
                 f"charges {sorted(self.species.charges) or 'none'}",
                 f"  hoppings  : {len(self.hoppings)} cell vectors"]
        if pos.size:
            lines.append(f"  bands     : min {pos.min():.6g}, max {pos.max():.6g} (grid {N} x {N})")
        return "\n".join(lines)

    def __repr__(self):
        return f"QuadraticModel({self.name!r}, {self.lattice.n} sites, {self.species.statistics}, dim {self.dim})"

    def _repr_pretty_(self, p, cycle):
        p.text(self.summary())
