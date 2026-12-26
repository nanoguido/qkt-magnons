"""
Reference figures of the tutorials: run every tutorial as tests/test_tutorials.py does (qkt bands, qkt run, check.py),
copy every figure it produces to docs/images/tutorial_NN_<name>.png and list them in the tutorial's README between
the markers <!-- figures --> and <!-- /figures --> (created at the end of the README if absent).  Users compare
their own results/... figures with these.

    python tutorials/figures.py              # all tutorials
    python tutorials/figures.py 02 26        # some of them

Tutorials whose README already embeds a hand-made figure (a docs/images/tutorial_NN_ link outside the markers) are
skipped.  Heavy: run it on the cluster (benchmarks/cluster/figures.sbatch).
"""
import glob
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMAGES = os.path.join(ROOT, "docs", "images")
OUT = os.path.join(ROOT, "results", "figures")
RUN_TABLES = ("bulk", "ribbon", "torus", "flake", "heater", "light", "pump", "finite", "transport", "josephson",
              "hallbar", "meanfield", "experiment")
BEGIN, END = "<!-- figures -->", "<!-- /figures -->"


def handmade(readme, nn):
    """True when the README embeds a docs/images/tutorial_NN_ figure outside the generated block."""
    text = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), "", readme, flags=re.S)
    return f"docs/images/tutorial_{nn}_" in text


def run(case):
    from qinetic.cli.main import main
    from qinetic.inputs import config as C
    folder = os.path.join(HERE, case)
    inp = os.path.join(folder, "input.toml")
    out = os.path.join(OUT, case)
    shutil.rmtree(out, ignore_errors=True)
    cfg = C.load_raw(inp)
    if "lattice" in cfg:
        main(["bands", inp, "-o", out])
    if any(t in cfg for t in RUN_TABLES):
        main(["run", inp, "-o", out])
    r = subprocess.run([sys.executable, os.path.join(folder, "check.py"), out], capture_output=True, text=True)
    if r.returncode:
        print(f"{case}: check.py failed\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
    return out


def caption(name):
    """A short caption from the file name produced by qkt."""
    base = name[:-4]
    known = {"bands": "magnon / quasiparticle bands along the high-symmetry path",
             "bulk_heat": "heat-current coefficients vs temperature (qkt run, [bulk])",
             "bulk_spin": "spin-current coefficients vs temperature (qkt run, [bulk])",
             "light_spectra": "absorption spectra ([light])", "flake_maps": "flake: accumulation maps ([flake])",
             "ribbon_profiles": "ribbon: current profiles ([ribbon])", "finite": "finite system ([finite])",
             "transport": "transmission T(E) ([transport])", "andreev": "Andreev conductance ([transport] andreev)",
             "josephson": "Josephson junction ([josephson])"}
    if base in known:
        return known[base]
    m = re.match(r"experiment_(\d+)_(\w+)", base)
    if m:
        return f"virtual experiment {m.group(1)} ({m.group(2).replace('_', ' ')})"
    return base.replace("_", " ")


def update(case):
    nn = case[:2]
    readme_path = os.path.join(HERE, case, "README.md")
    readme = open(readme_path).read()
    if handmade(readme, nn):
        print(f"{case}: hand-made figure in the README, skipped")
        return
    out = run(case)
    os.makedirs(IMAGES, exist_ok=True)
    for old in glob.glob(os.path.join(IMAGES, f"tutorial_{nn}_*.png")):
        os.remove(old)
    lines = [BEGIN, "## Expected figures", "",
             "Your `results/` folder should contain the same figures (up to the colours of your matplotlib).", ""]
    for png in sorted(glob.glob(os.path.join(out, "*.png"))):
        name = os.path.basename(png)
        target = f"tutorial_{nn}_{name}"
        shutil.copy(png, os.path.join(IMAGES, target))
        lines += [f"**`{name}`**: {caption(name)}", "", f"![{caption(name)}](../../docs/images/{target})", ""]
    if len(lines) == 5:
        print(f"{case}: no figure produced")
        return
    block = "\n".join(lines).rstrip() + "\n" + END
    if BEGIN in readme:
        readme = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: block, readme, flags=re.S)
    else:
        readme = readme.rstrip() + "\n\n" + block + "\n"
    open(readme_path, "w").write(readme)
    print(f"{case}: {len(glob.glob(os.path.join(out, '*.png')))} figure(s)")


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, os.path.join(ROOT, "src"))
    cases = sorted(d for d in os.listdir(HERE) if os.path.isfile(os.path.join(HERE, d, "input.toml")))
    if len(sys.argv) > 1:
        cases = [c for c in cases if c[:2] in sys.argv[1:]]
    for c in cases:
        update(c)
