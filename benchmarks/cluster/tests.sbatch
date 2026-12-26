#!/bin/bash
# Full test suite (fast + slow) on iffslurm, with the 25 slowest tests listed.
#   cd ~/magnon_qkt/qkt-magnons && sbatch benchmarks/cluster/tests.sbatch
#SBATCH --job-name=qkt-tests
#SBATCH --partition=th1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=20G
#SBATCH --time=06:00:00
#SBATCH --output=benchmarks/cluster/logs/%x_%j.out

set -uo pipefail
export PYTHONPYCACHEPREFIX=/tmp/pyc_$USER
export PYTHONPATH=$PWD/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLBACKEND=Agg
echo "tests on $(hostname), $(date), commit $(cat .commit 2>/dev/null)"
python3 -c "import pytest" 2>/dev/null || python3 -m pip install --user -q pytest
python3 -m pytest -q -p no:cacheprovider --durations=25 "$@"
echo "done $(date)"
