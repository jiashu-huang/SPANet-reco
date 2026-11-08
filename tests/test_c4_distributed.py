import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("spanet")


def test_two_rank_global_reduction_and_exact_restart(c4_data, c4_specification):
    dataset, _, _ = c4_data
    root = dataset.parent
    (root / "specification.json").write_text(json.dumps(c4_specification))
    processes = []
    logs = []
    try:
        for rank in range(2):
            log = (root / f"worker-{rank}.log").open("w")
            logs.append(log)
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("c4_distributed_worker.py")),
                        str(root),
                        str(rank),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "GLOO_SOCKET_IFNAME": "lo",
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                    },
                )
            )
        for rank, process in enumerate(processes):
            code = process.wait(timeout=180)
            assert code == 0, (root / f"worker-{rank}.log").read_text()[-10000:]
            assert json.loads((root / f"rank-{rank}.json").read_text())["state"] == "passed"
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
        for log in logs:
            log.close()
