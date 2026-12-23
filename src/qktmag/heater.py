"""Compatibility alias: qktmag.heater is qktmag.geometries.heater (layout of version 0.5)."""
import sys
from .geometries import heater as _module

sys.modules[__name__] = _module
