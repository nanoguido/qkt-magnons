"""Compatibility alias: qinetic.realspace is qinetic.geometries.realspace (layout of version 0.5)."""
import sys
from .geometries import realspace as _module

sys.modules[__name__] = _module
