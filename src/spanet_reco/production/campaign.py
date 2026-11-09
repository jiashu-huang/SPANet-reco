"""Seed pipeline and Slurm continuation; failed jobs never retry automatically."""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import torch

from spanet_reco.c2.common import content_digest, read_json, write_json
from spanet_reco.pilot.runtime import configure_gpu, evidence
from spanet_reco.training.data import PhysicalReader, load_index

from .evaluation import collect_campaign, full_validation
from .plan import load_monitor, load_plan
from .runner import StageRun, read_progress, selected_checkpoint, stage_name, stage_sequence


def load_execution(path):
    execution = read_json(path)
    if (
        execution["format"] != "grand-network-c6-execution-v1"
        or execution["execution_hash"]
        != content_digest({k: v for k, v in execution.items() if k != "execution_hash"})
        or execution["partition"] != "l40s-gcondo"
        or execution["gpus"] != 1
        or not 60 <= execution["segment_seconds"] <= 12600
    ):
        raise ValueError("Changed or invalid C6 execution manifest")
    return execution


def submit(execution_path, seed, *, continuation=None):
    """Idempotent initial submission; exactly one recorded successor per finished segment."""
    execution_path = Path(execution_path).resolve()
    ex = load_execution(execution_path)
    plan = read_json(Path(ex["plan"]) / "plan.json")
    if seed not in plan["rules"]["seeds"] or plan["plan_hash"] != ex["plan_hash"]:
        raise ValueError("Execution seed or plan differs")
    root = Path(ex["output"]) / f"seed-{seed}"
    ledger = root / "submissions"
    ledger.mkdir(parents=True, exist_ok=True)
    key = "initial" if continuation is None else "after-" + str(continuation)
    if continuation is not None:
        if not str(continuation).isdigit():
            raise ValueError("Invalid Slurm continuation job")
        segment = read_json(root / "segments" / f"{continuation}.json")
        if segment["status"] != "paused" or segment["plan_hash"] != plan["plan_hash"]:
            raise ValueError("Only a successful saved segment may continue")
    with (ledger / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record_path = ledger / (key + ".json")
        if record_path.exists():
            record = read_json(record_path)
            if record["status"] != "submitted":
                raise RuntimeError(
                    "Unresolved Slurm submission: inspect the recorded request before retrying"
                )
            return record
        logs = Path(ex["output"]) / "slurm"
        logs.mkdir(parents=True, exist_ok=True)
        token = uuid.uuid4().hex
        command = [
            "sbatch",
            "--parsable",
            "--job-name",
            f"grand-c6-{seed}",
            "--partition",
            ex["partition"],
            "--qos",
            ex["qos"],
            "--nodes=1",
            "--ntasks=1",
            f"--cpus-per-task={ex['cpus']}",
            f"--mem={ex['memory_gib']}G",
            "--gres=gpu:l40s:1",
            "--time=04:00:00",
            "--signal=B:USR1@600",
            "--no-requeue",
            "--open-mode=append",
            "--comment",
            "grand-c6-" + token,
            "--output",
            str(logs / "%x-%j.out"),
            "--error",
            str(logs / "%x-%j.err"),
            "--chdir",
            ex["code"],
        ]
        if continuation is not None:
            command += ["--dependency", "afterok:" + str(continuation)]
        command += [
            str(Path(ex["code"]) / "scripts/slurm_c6_oscar.sh"),
            str(execution_path),
            str(seed),
            ex["python"],
        ]
        record = {
            "status": "submitting",
            "seed": seed,
            "execution_hash": ex["execution_hash"],
            "request_token": token,
            "command": command,
            "continuation_of": continuation,
        }
        write_json(record_path, record)
        try:
            result = subprocess.run(
                command, check=True, capture_output=True, text=True, timeout=60, cwd=ex["code"]
            )
            job = result.stdout.strip().split(";")[0]
            if not job.isdigit():
                raise ValueError("Unrecognized sbatch response")
            record.update(
                status="submitted", job_id=job, stdout=result.stdout, stderr=result.stderr
            )
        except Exception as exc:
            record.update(status="submission_unresolved", error=repr(exc))
            write_json(record_path, record)
            raise
        write_json(record_path, record)
        return record


def run_seed(execution_path, seed, *, max_batches=None, chain=False):
    ex = load_execution(execution_path)
    device = configure_gpu()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("C6 production is frozen to one GPU per seed")
    job = os.environ["SLURM_JOB_ID"]
    root = Path(ex["output"]) / f"seed-{seed}"
    root.mkdir(parents=True, exist_ok=True)
    interrupted = {"pause": False, "cancel": False}

    def handle_signal(signum, frame):
        interrupted["pause"] = True
        if signum != signal.SIGUSR1:
            interrupted["cancel"] = True

    for signum in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, handle_signal)
    with (root / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        deadline = started + ex["segment_seconds"]
        index = load_index(ex["index"])
        plan, spec = load_plan(ex["plan"], index)
        if seed not in plan["rules"]["seeds"] or plan["plan_hash"] != ex["plan_hash"]:
            raise ValueError("C6 execution uses another plan or seed")
        runtime = evidence(device, plan)
        identity = {
            "plan_hash": plan["plan_hash"],
            "seed": seed,
            "gpu": runtime["gpu"],
            "world_size": 1,
            "execution_hash": ex["execution_hash"],
        }
        if (root / "identity.json").exists():
            if read_json(root / "identity.json") != identity:
                raise ValueError("C6 resume changed seed, plan, hardware or execution")
        else:
            write_json(root / "identity.json", identity)
        segment_path = root / "segments" / f"{job}.json"
        # One invocation per job. A retry is a new Slurm allocation and a new ledger entry.
        if segment_path.exists():
            raise FileExistsError(segment_path)
        segment = {
            "status": "running",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "plan_hash": plan["plan_hash"],
            "seed": seed,
            "runtime": runtime,
            "execution_hash": ex["execution_hash"],
        }
        write_json(segment_path, segment)
        try:
            monitor = load_monitor(ex["plan"], plan, index)
            completed = True
            used_batches = 0
            for stage, control in stage_sequence():
                directory = root / stage_name(stage, control)
                if (directory / "current.json").exists() and read_progress(directory, plan)[0][
                    "complete"
                ]:
                    continue
                if time.monotonic() >= deadline or interrupted["pause"]:
                    completed = False
                    break
                parent = (
                    None
                    if stage == 0
                    else selected_checkpoint(root / stage_name(stage - 1, "joint"), plan)
                )
                run = StageRun(
                    ex["dataset"],
                    ex["index"],
                    index,
                    plan,
                    spec,
                    monitor,
                    directory,
                    stage,
                    seed,
                    control,
                    parent=parent,
                    device=device,
                )
                initial = run.engine.attempts
                remaining = None if max_batches is None else max(0, max_batches - used_batches)
                done = run.run(
                    deadline=deadline,
                    stop_requested=lambda: interrupted["pause"],
                    max_batches=remaining,
                )
                used_batches += run.engine.attempts - initial
                del run
                torch.cuda.empty_cache()
                if not done:
                    completed = False
                    break
            if completed:
                del monitor
                for control in plan["rules"]["controls"]:
                    directory = root / stage_name(3, control)
                    checkpoint = selected_checkpoint(directory, plan)
                    reader = PhysicalReader(ex["dataset"], index, spec)
                    if not full_validation(
                        checkpoint,
                        reader,
                        plan,
                        root / "validation" / control,
                        device=device,
                        deadline=deadline,
                        stop_requested=lambda: interrupted["pause"],
                    ):
                        completed = False
                        break
            segment.update(
                status="complete" if completed else "paused",
                elapsed_seconds=time.monotonic() - started,
                ended_utc=datetime.now(timezone.utc).isoformat(),
            )
            if completed:
                write_json(
                    root / "complete.json",
                    {
                        "plan_hash": plan["plan_hash"],
                        "seed": seed,
                        "shared_stages": {
                            str(s): read_progress(root / stage_name(s, "joint"), plan)[0]
                            for s in range(3)
                        },
                        "arms": {
                            c: read_progress(root / stage_name(3, c), plan)[0]
                            for c in plan["rules"]["controls"]
                        },
                    },
                )
            if interrupted["cancel"]:
                segment["status"] = "cancelled_after_checkpoint"
            write_json(segment_path, segment)
            if completed:
                collect_campaign(ex["output"], plan)
        except Exception as exc:
            segment.update(
                status="failed",
                error=repr(exc),
                elapsed_seconds=time.monotonic() - started,
                ended_utc=datetime.now(timezone.utc).isoformat(),
            )
            write_json(segment_path, segment)
            raise
        if interrupted["cancel"]:
            raise SystemExit(143)
    if chain and segment["status"] == "paused":
        print(submit(execution_path, seed, continuation=job), flush=True)
    return segment
