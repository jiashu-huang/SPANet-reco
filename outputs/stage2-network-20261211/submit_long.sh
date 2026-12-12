#!/usr/bin/env bash
# Longer stage-2 training: the six runs of 2026-12-01 (same code, data, seeds, folds and
# settings), with 150,000 batches instead of 30,000. Chained 1-hour jobs, as in HANDOVER.md.
set -euo pipefail
cd /oscar/home/jhuan166/grand-network/stage2/code
DATA=/oscar/scratch/jhuan166/grand-network/stage2
RUNS=/oscar/scratch/jhuan166/grand-network/stage2-runs-long-20261211
PY=/oscar/home/jhuan166/.conda/envs/grand-network-c5-20261108/bin/python
mkdir -p "$RUNS/slurm"
SLURM="--partition=l40s-gcondo --qos=lgouskos-l40s-gcondo --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --gres=gpu:l40s:1 --signal=B:USR1@600 --no-requeue --open-mode=append --output=$RUNS/slurm/%x-%j.out --error=$RUNS/slurm/%x-%j.err"
PIECES=4
for S in 101 202 303; do for F in 0 1; do
  J=""
  for PIECE in $(seq $PIECES); do
    J=$(sbatch --parsable ${J:+--dependency=afterok:$J --kill-on-invalid-dep=yes} $SLURM --time=01:00:00 --job-name=s2long-$S-$F scripts/slurm_stage2_oscar.sh $PY train $DATA $RUNS/seed-$S-fold-$F --fold $F --seed $S --precision float32 --batches 150000 --max-seconds 2700)
    J=${J%%;*}
    echo "seed $S fold $F piece $PIECE: job $J" | tee -a "$RUNS/slurm/submitted.txt"
  done
done; done
