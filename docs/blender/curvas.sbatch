#!/bin/bash
# Characteristic curves of the virtual experiments (composite figures), one array task per experiment:
#   cd ~/magnon_qkt/qkt-magnons && sbatch --array=0-6%4 docs/blender/curvas.sbatch
#SBATCH --job-name=qkt-curvas
#SBATCH --partition=th1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=docs/blender/curvas/%x_%A_%a.out
set -euo pipefail
NAMES=(lockin edge neutron nonlocal lsse nv photo)
export PYTHONPYCACHEPREFIX=/tmp/pyc_$USER
export PYTHONPATH=$PWD/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg
echo "${NAMES[$SLURM_ARRAY_TASK_ID]} on $(hostname) $(date)"
python3 -u docs/blender/curvas.py ${NAMES[$SLURM_ARRAY_TASK_ID]}
echo "done $(date)"
