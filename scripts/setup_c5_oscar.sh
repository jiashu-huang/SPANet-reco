#!/usr/bin/env bash
# Run on Oscar after loading an available conda/micromamba module.
# Usage: bash scripts/setup_c5_oscar.sh NEW_ENV_PREFIX PINNED_SPANET_SOURCE
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'Expected a new environment prefix and the clean pinned SPANet source directory.' >&2
  exit 2
fi
c5_prefix="$1"
c5_native="$2"
if [[ -e "$c5_prefix" ]]; then
  echo 'The environment already exists; validate it separately instead of modifying it.' >&2
  exit 1
fi
if command -v micromamba >/dev/null 2>&1; then
  micromamba create --yes --prefix "$c5_prefix" --file configs/grand-network/c3-environment.conda.lock
elif command -v conda >/dev/null 2>&1; then
  conda create --yes --prefix "$c5_prefix" --file configs/grand-network/c3-environment.conda.lock
else
  echo 'Load an Oscar module providing conda or micromamba first.' >&2
  exit 1
fi
"$c5_prefix/bin/python" -m pip install --no-deps -r configs/grand-network/c3-environment.pip.txt
"$c5_prefix/bin/python" -m pip install --no-deps --no-build-isolation -e "$c5_native"
"$c5_prefix/bin/python" -m pip check
PYTHONNOUSERSITE=1 PYTHONPATH=src "$c5_prefix/bin/python" -c \
  'import json; from spanet_reco.grand.artifact import runtime_versions; print(json.dumps(runtime_versions(), indent=2))'
