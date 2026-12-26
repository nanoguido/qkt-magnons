"""Compatibility alias: qinetic.engine is qinetic.engines.kinetic (layout of version 0.5)."""
import sys
from .engines import kinetic as _module

sys.modules[__name__] = _module
