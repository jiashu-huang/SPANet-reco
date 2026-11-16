#!/usr/bin/env bash
# Stage 1 on Oscar: one GPU, Slurm settings as in C6. Submit from the stage-1 checkout:
#
#   sbatch <C6 options> scripts/slurm_stage1_oscar.sh PYTHON smoke DATA --version v1 --device cuda
#   sbatch <C6 options> scripts/slurm_stage1_oscar.sh PYTHON train DATA RUN --version v1 --seed 101
#
# Everything after PYTHON goes to `python -m spanet_reco.stage1`. A training job
# stops cleanly before the time limit (or on Slurm's USR1 warning) and prints
# PAUSED; submitting the same command again continues from the last checkpoint.
# The exact commands are in HANDOVER.md.
set -euo pipefail
if [[ $# -lt 3 ]]; then
  echo 'Expected: PYTHON smoke|train|summarize ARGUMENTS...' >&2
  exit 2
fi
stage1_python="$1"
shift
case "$1" in smoke|train|summarize) ;; *) echo "Unknown command: $1" >&2; exit 2 ;; esac
cd "${SLURM_SUBMIT_DIR:?Submit from the stage-1 checkout}"
export PYTHONPATH="$PWD/src"
export PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/stage1-mpl-${SLURM_JOB_ID}"
"$stage1_python" -m pip check
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# exec preserves the batch PID: Slurm's B:USR1 reaches the Python signal handler.
exec "$stage1_python" -m spanet_reco.stage1 "$@"
