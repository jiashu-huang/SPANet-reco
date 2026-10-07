#!/usr/bin/env bash
# Extract the fully matched events of the entire September 8 Summer24 TTtoLNu2Q
# production (3671 of its 3672 files) with configs/extract-vcb-1006-2Qbkgd.yaml.
# Run from the SPANet-reco root; it takes about 13 minutes.
#
# batch_3586.root is left out: entry 27897 (run 1, lumi 521780, event 384551156)
# has METPt = inf and METPhi = nan, which the extractor rejects. It is the only
# non-finite mapped input in the production.
#
# The files are split into parts of 100 by batch number (part00 is batch_0000 to
# batch_0099, ..., part36 is batch_3600 to batch_3671; part35 is split into
# part35a-c to skip batch_3586), run JOBS at a time. Each part is extracted in
# full to $OUT/full/, then scripts/keep_fully_matched.py
# writes the events whose four target masks are all true (after the jet cuts) to
# $OUT/background/partNN.h5, and the full file is deleted. A part whose output
# already exists is skipped, so after a failure the script can simply be rerun.
# Check logs/status.txt for one exit=0 line per part; each part's log ends with
# its event counts.
#
# CONFIG, OUT, and JOBS select another mapping, output directory, and number of
# parts run at once, for example
#   JOBS=12 OUT=data/extracted/mc20261006-new scripts/extract_mc20261006.sh
set -uo pipefail
M=/isilon/export/home/jhuan166/Vcb/MC
E=../nano-spanet-extractor/.venv/bin
CONFIG=${CONFIG:-configs/extract-vcb-1006-2Qbkgd.yaml}
O=${OUT:-data/extracted/mc20261006}
JOBS=${JOBS:-8}
BKG=$M/TTtoLNu2Q_Summer24MiniAODv6/NanoAOD-processed/prod_20260908_TTtoLNu2Q_syst/roots
mkdir -p "$O/background" "$O/full" "$O/logs"
run() {  # part pattern
  local log=$O/logs/background-$1.log full=$O/full/$1.h5 out=$O/background/$1.h5
  if [[ -e $out ]]; then
    echo "background $1 skipped (output exists)" >> "$O/logs/status.txt"
    return
  fi
  "$E/nano-spanet-extract" --input-dir "$BKG" --pattern "$2" \
    --config "$CONFIG" --output "$full" --overwrite > "$log" 2>&1 \
    && "$E/python" scripts/keep_fully_matched.py "$full" "$out" >> "$log" 2>&1 \
    && rm "$full"
  echo "background $1 exit=$?" >> "$O/logs/status.txt"
}
start() {  # part pattern; waits until fewer than JOBS parts are running
  while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n; done
  run "$@" &
}
for h in $(printf '%s\n' "$BKG"/batch_*.root | sed -n 's|.*/batch_\([0-9][0-9]\)[0-9][0-9]\.root$|\1|p' | sort -u); do
  if [[ $h == 35 ]]; then
    start part35a 'batch_35[0-7][0-9].root'   # batch_3500 to batch_3579
    start part35b 'batch_358[0-57-9].root'    # batch_3580 to batch_3589 except batch_3586
    start part35c 'batch_359[0-9].root'       # batch_3590 to batch_3599
  else
    start "part$h" "batch_$h[0-9][0-9].root"
  fi
done
wait
rmdir "$O/full" 2>/dev/null
echo "all done" >> "$O/logs/status.txt"
