#!/usr/bin/env bash
# Resource requests and output locations come from the hashed execution manifest.
# Each successful paused segment queues exactly one successor with afterok.
set -euo pipefail
if [[ $# != 3 ]]; then
  echo 'Expected: EXECUTION_JSON SEED PYTHON' >&2
  exit 2
fi
cd "${SLURM_SUBMIT_DIR:?Submit from the immutable C6 checkout}"
export PYTHONPATH="$PWD/src"
export PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/grand-c6-mpl-${SLURM_JOB_ID}"
"$3" -m pip check
# exec preserves the batch PID: Slurm's B:USR1 reaches the Python signal handler.
exec "$3" -m spanet_reco.production run "$1" --seed "$2" --chain
