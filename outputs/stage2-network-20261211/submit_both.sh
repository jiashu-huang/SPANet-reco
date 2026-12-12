#!/usr/bin/env bash
# Stage 2 with both changes of 2026-12-11: signal w-pair (fake TTCB with a top's b jet
# missing added) and 150,000 batches. Same six seeds and folds as 2026-12-01, the files of
# stage2-handover-20261211-v1, code 2fe2b17. Chained 1-hour jobs.
set -euo pipefail
DATA=/oscar/scratch/jhuan166/grand-network/stage2-20261211
CODE=/oscar/home/jhuan166/grand-network/stage2/code-2fe2b17
RUNS=/oscar/scratch/jhuan166/grand-network/stage2-runs-w-pair-long-20261211
PY=/oscar/home/jhuan166/.conda/envs/grand-network-c5-20261108/bin/python
test -d "$CODE/src/spanet_reco/stage2" && test -f "$DATA/manifest.json"
mkdir -p "$RUNS/slurm"
cd "$CODE"
SLURM="--partition=l40s-gcondo --qos=lgouskos-l40s-gcondo --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --gres=gpu:l40s:1 --signal=B:USR1@600 --no-requeue --open-mode=append --output=$RUNS/slurm/%x-%j.out --error=$RUNS/slurm/%x-%j.err"
PIECES=4
for S in 101 202 303; do for F in 0 1; do
  J=""
  for PIECE in $(seq $PIECES); do
    J=$(sbatch --parsable ${J:+--dependency=afterok:$J --kill-on-invalid-dep=yes} $SLURM --time=01:00:00 --job-name=s2both-$S-$F scripts/slurm_stage2_oscar.sh $PY train $DATA $RUNS/seed-$S-fold-$F --fold $F --seed $S --precision float32 --batches 150000 --max-seconds 2700)
    J=${J%%;*}
    echo "seed $S fold $F piece $PIECE: job $J" | tee -a "$RUNS/slurm/submitted.txt"
  done
done; done
squeue -u jhuan166 -t R,PD -o "%.10i %.16j %.2t %.10M %.22R" | grep -v Dependency
