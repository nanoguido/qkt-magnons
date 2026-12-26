#!/bin/bash
# Reference figures of every tutorial (tutorials/figures.py), then the full test suite (fast + slow).
#   cd ~/magnon_qkt/qkt-magnons && sbatch benchmarks/cluster/figures.sbatch
#SBATCH --job-name=qkt-figures
#SBATCH --partition=th1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=20G
#SBATCH --time=08:00:00
#SBATCH --output=benchmarks/cluster/logs/%x_%j.out

set -uo pipefail
export PYTHONPYCACHEPREFIX=/tmp/pyc_$USER
export PYTHONPATH=$PWD/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLBACKEND=Agg
echo "figures on $(hostname), $(date)"
python3 tutorials/figures.py "$@"
echo "figures done $(date)"
python3 -m pytest -q -p no:cacheprovider --durations=25
echo "done $(date)"
