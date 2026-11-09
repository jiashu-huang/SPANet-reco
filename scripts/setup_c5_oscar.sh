#!/usr/bin/env bash
# Run on Oscar after loading an available conda/micromamba module.
# Usage: bash scripts/setup_c5_oscar.sh NEW_ENV_PREFIX PINNED_SPANET_SOURCE \
#          [EXACT_CONDA_ARCHIVE_DIRECTORY WHEEL_DIRECTORY]
# Put the environment, native source and CONDA_PKGS_DIRS in home/persistent
# storage. Scratch is subject to file cleanup.
set -euo pipefail
if [[ $# != 2 && $# != 4 ]]; then
  echo 'Expected ENV SOURCE, optionally followed by exact Conda archive and wheel directories.' >&2
  exit 2
fi
c5_prefix="$1"
c5_native="$2"
if [[ -e "$c5_prefix" ]]; then
  echo 'The environment already exists; validate it separately instead of modifying it.' >&2
  exit 1
fi
if command -v micromamba >/dev/null 2>&1; then
  c5_conda=micromamba
elif command -v conda >/dev/null 2>&1; then
  c5_conda=conda
else
  echo 'Load an Oscar module providing conda or micromamba first.' >&2
  exit 1
fi
c5_lock=configs/grand-network/c3-environment.conda.lock
c5_conda_options=()
c5_pip_options=()
if [[ $# == 4 ]]; then
  [[ -d "$3" && -d "$4" ]] || exit 2
  # Reuse original package bytes when a channel URL no longer matches its
  # recorded checksum. Never bypass checksum verification or resolve new versions.
  python3 - "$c5_lock" "$3" "${c5_prefix}.explicit.lock" <<'C5_PY'
import hashlib
import sys
from pathlib import Path
from urllib.parse import urlsplit
source, archives, output = map(Path, sys.argv[1:])
lines = ['@EXPLICIT']
for line in source.read_text().splitlines():
    if not line.startswith('https://'):
        continue
    url = urlsplit(line)
    package = archives.resolve() / Path(url.path).name
    checksum = hashlib.md5()
    with package.open('rb') as handle:
        while block := handle.read(8 * 1024 * 1024):
            checksum.update(block)
    if checksum.hexdigest() != url.fragment:
        raise ValueError(f'Original package checksum differs: {package}')
    lines.append(package.as_uri() + '#' + url.fragment)
output.parent.mkdir(parents=True, exist_ok=True)
with output.open('x') as handle:
    handle.write('\n'.join(lines) + '\n')
C5_PY
  c5_lock="${c5_prefix}.explicit.lock"
  c5_conda_options=(--offline)
  c5_pip_options=(--no-index --find-links "$4")
fi
"$c5_conda" create --yes "${c5_conda_options[@]}" --prefix "$c5_prefix" --file "$c5_lock"
"$c5_prefix/bin/python" -m pip install --no-deps "${c5_pip_options[@]}" \
  -r configs/grand-network/c3-environment.pip.txt
"$c5_prefix/bin/python" -m pip install --no-deps --no-build-isolation -e "$c5_native"
"$c5_prefix/bin/python" -m pip check
PYTHONNOUSERSITE=1 PYTHONPATH=src "$c5_prefix/bin/python" -c \
  'import json; from spanet_reco.grand.artifact import runtime_versions; print(json.dumps(runtime_versions(), indent=2))'
