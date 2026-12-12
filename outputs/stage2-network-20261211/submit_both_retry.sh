#!/usr/bin/env bash
# Second submission of four of the six runs of submit_both.sh. Their first jobs all started on
# node gpu3103 and stopped within a minute on "CUDA error: uncorrectable ECC error
# encountered" before any batch; the node is left out here. Nothing else differs.
set -euo pipefail
DATA=/oscar/scratch/jhuan166/grand-network/stage2-20261211
CODE=/oscar/home/jhuan166/grand-network/stage2/code-2fe2b17
RUNS=/oscar/scratch/jhuan166/grand-network/stage2-runs-w-pair-long-20261211
PY=/oscar/home/jhuan166/.conda/envs/grand-network-c5-20261108/bin/python
test -d "$CODE/src/spanet_reco/stage2" && test -f "$DATA/manifest.json"
cd "$CODE"
SLURM="--partition=l40s-gcondo --qos=lgouskos-l40s-gcondo --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --gres=gpu:l40s:1 --exclude=gpu3103 --signal=B:USR1@600 --no-requeue --open-mode=append --output=$RUNS/slurm/%x-%j.out --error=$RUNS/slurm/%x-%j.err"
PIECES=4
for PAIR in "101 0" "101 1" "202 1" "303 0"; do
  set -- $PAIR; S=$1; F=$2
  test ! -e "$RUNS/seed-$S-fold-$F/state.json"
  J=""
  for PIECE in $(seq $PIECES); do
    J=$(sbatch --parsable ${J:+--dependency=afterok:$J --kill-on-invalid-dep=yes} $SLURM --time=01:00:00 --job-name=s2both-$S-$F scripts/slurm_stage2_oscar.sh $PY train $DATA $RUNS/seed-$S-fold-$F --fold $F --seed $S --precision float32 --batches 150000 --max-seconds 2700)
    J=${J%%;*}
    echo "second submission, seed $S fold $F piece $PIECE: job $J" | tee -a "$RUNS/slurm/submitted.txt"
  done
done
squeue -u jhuan166 -t R,PD -o "%.10i %.16j %.2t %.10M %.22R" | grep -v Dependency
