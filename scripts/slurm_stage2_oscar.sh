#!/usr/bin/env bash
# Stage 2 on Oscar: one GPU, Slurm settings as in stage 1. Submit from the stage-2 checkout:
#
#   sbatch <options> scripts/slurm_stage2_oscar.sh PYTHON smoke DATA --fold 0 --device cuda --batches 200
#   sbatch <options> scripts/slurm_stage2_oscar.sh PYTHON train DATA RUN --fold 0 --seed 101
#   sbatch <CPU options> scripts/slurm_stage2_oscar.sh PYTHON combine DATA RUN_FOLD_0 RUN_FOLD_1
#
# Everything after PYTHON goes to `python -m spanet_reco.stage2`. A training job stops cleanly
# before the time limit (or on Slurm's USR1 warning) and prints PAUSED; submitting the same
# command again continues from the last checkpoint. `combine` needs no GPU.
# The exact commands are in HANDOVER.md.
set -euo pipefail
if [[ $# -lt 3 ]]; then
  echo 'Expected: PYTHON smoke|train|finish|combine ARGUMENTS...' >&2
  exit 2
fi
stage2_python="$1"
shift
case "$1" in smoke|train|finish|combine) ;; *) echo "Unknown command: $1" >&2; exit 2 ;; esac
cd "${SLURM_SUBMIT_DIR:?Submit from the stage-2 checkout}"
export PYTHONPATH="$PWD/src"
export PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/stage2-mpl-${SLURM_JOB_ID}"
"$stage2_python" -m pip check
if [[ "$1" != combine ]]; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
fi
# exec preserves the batch PID: Slurm's B:USR1 reaches the Python signal handler.
exec "$stage2_python" -m spanet_reco.stage2 "$@"
