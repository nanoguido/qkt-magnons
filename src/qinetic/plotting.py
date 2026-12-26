"""Compatibility alias: qinetic.plotting is qinetic.exporters.figures (layout of version 0.5)."""
import sys
from .exporters import figures as _module

sys.modules[__name__] = _module
