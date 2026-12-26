"""Deprecated alias: the package is now called ``qinetic``.

``import qktmag`` and ``import qktmag.<submodule>`` keep working (they return the ``qinetic`` modules) so that old
scripts and cluster jobs run unchanged; new code should import ``qinetic``."""
import importlib
import importlib.abc
import importlib.util
import sys
import warnings

warnings.warn("the package 'qktmag' was renamed to 'qinetic'; please update your imports", DeprecationWarning, stacklevel=2)


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serve qktmag.X as qinetic.X (the very same module object)."""

    def find_spec(self, name, path=None, target=None):
        if name.startswith("qktmag."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return importlib.import_module("qinetic" + spec.name[len("qktmag"):])

    def exec_module(self, module):                  # already executed as qinetic.X
        pass


sys.meta_path.insert(0, _Alias())
_q = importlib.import_module("qinetic")
globals().update({k: v for k, v in vars(_q).items() if not k.startswith("__")})
__path__ = []
