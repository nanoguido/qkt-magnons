"""
Virtual experiments: laboratory signals (K, V, A/m, T, 1/s) from the response coefficients of the engine and a
geometry.  One module per set-up (docs/experiments_roadmap.md), each validated against published results in
benchmarks/.  The laser heater lives in geometries/heater.py.

  lockin_2omega           Hall bar with AC heaters, lock-in at omega and 2 omega (2D heat equation, tensor kappa^(n))
  edge_accumulation       spin Nernst edge accumulation with spin diffusion, open edges or heavy-metal contacts
  nonlocal_pt             nonlocal magnon transport between Pt strips (electrical 1 omega, thermal 2 omega)
  spin_seebeck            longitudinal spin Seebeck effect in a magnet|Pt bilayer
  neutron                 LSWT dynamical structure factor and unpolarized neutron intensity
  nv_relaxometry          NV-centre T1 relaxation rate from the transverse spin correlations
  photocurrent_detection  light-driven magnon currents: ISHE voltage in Pt, absorbance, THz emission
"""
from . import (lockin_2omega, edge_accumulation, nonlocal_pt, spin_seebeck, neutron, nv_relaxometry,  # noqa: F401
               photocurrent_detection)

__all__ = ["lockin_2omega", "edge_accumulation", "nonlocal_pt", "spin_seebeck", "neutron", "nv_relaxometry",
           "photocurrent_detection"]
