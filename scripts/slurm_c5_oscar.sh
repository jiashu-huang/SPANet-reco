#!/usr/bin/env bash
# Submit from the immutable C5 checkout. No C6 production is launched.
# sbatch scripts/slurm_c5_oscar.sh checks|overfit|stages DATA INDEX PLAN OUTPUT
# For the separate NCCL check: --gres=gpu:2 --export=ALL,C5_WORKERS=2
#SBATCH --job-name=grand-c5
#SBATCH --partition=l40s-gcondo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/grand-c5-%j.out
#SBATCH --error=outputs/grand-c5-%j.err
set -euo pipefail
if [[ $# != 5 ]]; then
  echo 'Expected: checks|overfit|stages DATA INDEX PLAN OUTPUT' >&2
  exit 2
fi
case "$1" in checks|overfit|stages) ;; *) exit 2 ;; esac
cd "${SLURM_SUBMIT_DIR:?Submit from the C5 checkout}"
c5_python="${C5_PYTHON:-$HOME/.conda/envs/grand-network-c5-20261108/bin/python}"
c5_workers="${C5_WORKERS:-1}"
if [[ "$c5_workers" != 1 && "$c5_workers" != 2 ]]; then
  echo 'C5 supports one GPU or the two-worker NCCL check.' >&2
  exit 2
fi
if [[ "$c5_workers" == 2 && "$1" != checks ]]; then
  echo 'The first overfit and stage pilots use one GPU.' >&2
  exit 2
fi
export PYTHONPATH="$PWD/src"
export PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/grand-c5-mpl-${SLURM_JOB_ID}"
"$c5_python" -m pip check
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if [[ "$c5_workers" == 2 ]]; then
  exec "$c5_python" -m torch.distributed.run --standalone --nproc_per_node=2 \
    -m spanet_reco.pilot "$@"
fi
exec "$c5_python" -m spanet_reco.pilot "$@"
