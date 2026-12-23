"""Compatibility alias: qktmag.responses is qktmag.engines.responses (layout of version 0.5)."""
import sys
from .engines import responses as _module

sys.modules[__name__] = _module
