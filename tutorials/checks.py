"""
Shared helpers of the tutorial checks: every tutorial has a check.py that compares what `qkt` wrote with the
published numbers (or the paper's closed formulas, kept in benchmarks/<case>/reference.py) and prints a table.

    python check.py [results folder]       # exit code 0 when every comparison passes
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def results_folder(default):
    return sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", default)


def reference(case):
    """The paper's formulas, as coded in benchmarks/<case>/reference.py."""
    path = os.path.join(ROOT, "benchmarks", case, "reference.py")
    spec = importlib.util.spec_from_file_location(f"{case}_reference", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def inputs(folder):
    """The input file of the run (qkt copies it into the results folder)."""
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    with open(os.path.join(folder, "input.toml"), "rb") as f:
        return tomllib.load(f)


def load(folder, name):
    with open(os.path.join(folder, name)) as f:
        return json.load(f)


def save_figure(fig, name, folder=None):
    """The tutorial's reference figure: docs/images/<name>.png (embedded in the README) and, when given, a copy in
    the results folder so users can put theirs next to it."""
    import matplotlib.pyplot as plt
    paths = [os.path.join(ROOT, "docs", "images", name + ".png")]
    if folder and os.path.isdir(folder):
        paths.append(os.path.join(folder, name + ".png"))
    for p in paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


def style():
    """matplotlib with the Qinetic figure style; returns (plt, COLOR, INK, MUTED)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from qinetic.exporters.figures import COLOR, INK, MUTED
    return plt, COLOR, INK, MUTED


class Report:
    """Rows of (quantity, Qinetic, publication, verdict); finish() prints them and exits with 0 or 1."""

    def __init__(self, title):
        self.title, self.rows, self.ok = title, [], True

    def close(self, what, ours, theirs, rtol=1e-6, atol=0.0, source=""):
        good = abs(ours - theirs) <= atol + rtol * abs(theirs)
        self._row(what, f"{ours:.6g}", f"{theirs:.6g}", good, source)

    def equal(self, what, ours, theirs, source=""):
        self._row(what, str(ours), str(theirs), ours == theirs, source)

    def true(self, what, cond, detail="", source=""):
        self._row(what, detail, "", bool(cond), source)

    def _row(self, what, a, b, good, source):
        self.ok &= good
        self.rows.append((what, a, b, "ok" if good else "DIFFERS", source))

    def finish(self):
        w = [max(len(r[i]) for r in self.rows + [("quantity", "Qinetic", "publication", "", "")]) for i in range(4)]
        print(f"\n{self.title}\n")
        print(f"{'quantity':{w[0]}}  {'Qinetic':>{w[1]}}  {'publication':>{w[2]}}  check")
        for r in self.rows:
            print(f"{r[0]:{w[0]}}  {r[1]:>{w[1]}}  {r[2]:>{w[2]}}  {r[3]}" + (f"   ({r[4]})" if r[4] else ""))
        print("\nall checks pass" if self.ok else "\nSOME CHECKS DIFFER")
        sys.exit(0 if self.ok else 1)
