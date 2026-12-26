"""
Provenance of a calculation: what produced a number.

metadata(inputs) returns a dict with the package version and git commit (when run from a clone), the versions of
Python, numpy and scipy, the host, the Slurm job (when there is one), the date and the inputs themselves.  save()
writes it next to the results as meta.json, so that every benchmark figure can be traced back to the code and the
parameters that made it.
"""
import datetime
import json
import os
import platform
import socket
import subprocess

import numpy as np
import scipy



def _git(*args):
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        out = subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def metadata(inputs=None):
    """Dict describing the code, the machine and the inputs of a run."""
    slurm = {k: os.environ[k] for k in ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION",
                                        "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK") if k in os.environ}
    return {
        "qinetic_version": __import__("qinetic").__version__,
        "git_commit": _git("rev-parse", "HEAD"),
        # modified tracked files, except the results that the runs themselves write (benchmarks/*/results)
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no", "--", ":/",
                               ":(exclude,glob)benchmarks/*/results/**")) if _git("rev-parse", "HEAD") else None,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "host": socket.gethostname(),
        "slurm": slurm or None,
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "inputs": inputs,
    }


def save(folder, inputs=None, extra=None, name="meta.json"):
    """Write metadata(inputs) (plus extra) to folder/name and return the dict."""
    os.makedirs(folder, exist_ok=True)
    meta = metadata(inputs)
    if extra:
        meta.update(extra)
    with open(os.path.join(folder, name), "w") as f:
        json.dump(meta, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return meta
