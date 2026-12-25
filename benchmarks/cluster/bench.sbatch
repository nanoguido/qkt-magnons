#!/bin/bash
# Benchmarks of qkt-magnons on iffslurm: one array task per case.
#   cd ~/magnon_qkt/qkt-magnons
#   sbatch --array=0-1%4 benchmarks/cluster/bench.sbatch zyuzin2016_spin_nernst cheng2016_spin_nernst
# Each task runs  benchmarks/<case>/run.py  and then  compare.py  (figure + report.json).
#SBATCH --job-name=qkt-bench
#SBATCH --partition=th1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=20G
#SBATCH --time=24:00:00
#SBATCH --output=benchmarks/cluster/logs/%x_%A_%a.out

set -euo pipefail
CASES=("$@")
CASE=${CASES[$SLURM_ARRAY_TASK_ID]}
export PYTHONPYCACHEPREFIX=/tmp/pyc_$USER          # Python bytecode on node-local disk (CephFS stalls)
export PYTHONPATH=$PWD/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MPLBACKEND=Agg
echo "case $CASE on $(hostname), $(date)"
python3 -u benchmarks/$CASE/run.py
python3 -u benchmarks/$CASE/compare.py
echo "done $(date)"
