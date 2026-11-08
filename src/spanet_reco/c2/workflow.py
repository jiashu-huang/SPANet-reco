"""Prepare an inspectable, resumable Condor DAG; submission is a separate action."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path

from .manifest import load_manifest


def prepare_workflow(directory):
    directory = Path(directory).resolve()
    manifest, _ = load_manifest(directory)
    target = directory / "condor"
    target.mkdir(exist_ok=True)
    (target / "logs").mkdir(exist_ok=True)
    worker = target / "worker.sh"
    q = shlex.quote
    worker.write_text(
        "#!/bin/bash\nset -euo pipefail\n"
        f"export PYTHONPATH={q(str(directory / 'code'))}\n"
        "export OPENBLAS_NUM_THREADS=1\nexport OMP_NUM_THREADS=1\n"
        f'exec {q(sys.executable)} -m spanet_reco.c2 "$@"\n'
    )
    worker.chmod(0o755)
    submit = target / "worker.sub"
    submit.write_text(
        "universe = vanilla\n"
        f"executable = {worker}\narguments = $(args)\n"
        f"initialdir = {directory}\n"
        "getenv = false\nshould_transfer_files = NO\n"
        "request_cpus = 1\nrequest_memory = 4GB\nrequest_disk = 2GB\n"
        f"output = {target}/logs/$(node).out\nerror = {target}/logs/$(node).err\n"
        f"log = {target}/logs/jobs.log\n"
        "on_exit_hold = (ExitBySignal == True) || (ExitCode != 0)\nqueue\n"
    )
    if any(c.isspace() or c in '"\\' for c in str(directory)):
        raise ValueError(
            "Condor dataset directory must contain no whitespace, quotes or backslashes"
        )
    lines, scans, writes = [], [], []

    def node(name, arguments):
        lines.extend((f"JOB {name} {submit}", f'VARS {name} node="{name}" args="{arguments}"'))

    for i, shard in enumerate(manifest["shards"]):
        scan, write = f"scan_{i}", f"write_{i}"
        scans.append(scan)
        writes.append(write)
        node(scan, f"worker {directory} scan {shard['id']}")
        node(write, f"worker {directory} write {shard['id']}")
    node("fit", f"fit {directory}")
    node("finalize", f"finalize {directory}")
    node("verify", f"verify {directory}")
    # The first 40-file scan is the batch-environment pilot. Release the bulk
    # scans only when it succeeds, without requiring an interactive session.
    if len(scans) > 1:
        lines.append(f"PARENT {scans[0]} CHILD {' '.join(scans[1:])}")
    lines.extend(
        (
            f"PARENT {' '.join(scans)} CHILD fit",
            f"PARENT fit CHILD {' '.join(writes)}",
            f"PARENT {' '.join(writes)} CHILD finalize",
            "PARENT finalize CHILD verify",
        )
    )
    path = target / "dataset.dag"
    path.write_text("\n".join(lines) + "\n")
    return str(path)
