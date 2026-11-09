"""C5 measurements and bounded experiments using the unchanged C4 engine."""

from __future__ import annotations

import os
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from spanet_reco.c2.common import content_digest, digest, write_json
from spanet_reco.grand.artifact import runtime_versions
from spanet_reco.grand.model import GrandNetwork
from spanet_reco.training.checkpoint import checkpoint_model, save_checkpoint, training_fingerprint
from spanet_reco.training.data import TASKS, PhysicalReader
from spanet_reco.training.engine import Engine, RuntimeConfig, seed_everything, stage_model
from spanet_reco.training.objectives import Metrics, active_tasks, task_sums
from spanet_reco.training.sampling import StageSampler, derived_seed

from .data import ReplaySampler


def rank_world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def configure_gpu():
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("C5 training must run in an Oscar Slurm GPU allocation")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Pin the attention backend for the restart comparison.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        from datetime import timedelta

        dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    device = f"cuda:{local}"
    # A real kernel catches incompatible accelerator/PyTorch combinations.
    assert (torch.ones(8, device=device) @ torch.ones(8, device=device)).item() == 8
    return device


def evidence(device, plan):
    gpu = torch.cuda.get_device_properties(device)
    root = Path(__file__).resolve().parent
    return {
        "plan_hash": plan["plan_hash"],
        "runtime": runtime_versions(),
        "training_python_sha256": training_fingerprint(),
        "pilot_python_sha256": content_digest(
            {p.name: digest(p) for p in sorted(root.glob("*.py"))}
        ),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "rank": rank_world()[0],
        "world_size": rank_world()[1],
        "gpu": {"name": gpu.name, "capability": [gpu.major, gpu.minor], "bytes": gpu.total_memory},
        "driver": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True
        ).strip(),
        "nccl": list(torch.cuda.nccl.version()),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "tf32": False,
        "attention_backend": "math",
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_copy(v) for v in value)
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def assert_equal(a, b, location="state"):
    if isinstance(a, torch.Tensor):
        if (
            not isinstance(b, torch.Tensor)
            or a.dtype != b.dtype
            or not torch.equal(a.cpu(), b.cpu())
        ):
            raise AssertionError(f"Restart differs at {location}")
    elif isinstance(a, np.ndarray):
        if not np.array_equal(a, b):
            raise AssertionError(f"Prediction differs at {location}")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(f"Keys differ at {location}")
        for key in a:
            assert_equal(a[key], b[key], f"{location}/{key}")
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise AssertionError(f"Length differs at {location}")
        for i, (av, bv) in enumerate(zip(a, b, strict=True)):
            assert_equal(av, bv, f"{location}/{i}")
    elif a != b:
        raise AssertionError(f"Value differs at {location}")


@torch.no_grad()
def evaluate_references(model, reader, refs, *, split, device, batch_size=64, cached_batch=None):
    """Fixed diagnostic rows, with rank-zero inference buffers in distributed runs."""
    rank, world = rank_world()
    tasks = active_tasks(model.mode)
    metric = Metrics(tasks)
    training = model.training
    buffers = {k: v.clone() for k, v in model.named_buffers()} if world > 1 else {}
    model.eval()
    try:
        if world > 1:
            for value in model.buffers():
                dist.broadcast(value, 0)
        refs = np.asarray(refs, dtype=np.uint64)
        if cached_batch is not None:
            if not np.array_equal(cached_batch.metadata["references"], refs):
                raise ValueError("Cached validation rows differ from the fixed plan")
            local_batch = cached_batch.select(np.arange(len(refs))[rank::world])
        local = refs[rank::world]
        for start in range(0, len(local), batch_size):
            batch = (
                local_batch.select(slice(start, start + batch_size))
                if cached_batch is not None
                else reader.read(local[start : start + batch_size], split=split)
            ).to(device)
            out = model(model.validate_observables(batch.inputs))
            metric.update(out, batch, task_sums(out, batch, tasks))
        return metric.report(device=device)
    finally:
        for key, value in model.named_buffers():
            if key in buffers:
                value.copy_(buffers[key])
        model.train(training)


def run_updates(engine, count, log_path):
    import json

    start, attempts, times = engine.updates, 0, []
    while engine.updates - start < count:
        before = time.monotonic()
        report = engine.update()
        torch.cuda.synchronize(engine.device)
        elapsed = time.monotonic() - before
        times.append(elapsed)
        attempts += 1
        if engine.rank == 0:
            with Path(log_path).open("a") as file:
                file.write(
                    json.dumps({**report, "elapsed_seconds": elapsed}, sort_keys=True) + "\n"
                )
            if attempts == 1 or attempts % 10 == 0:
                print(
                    f"{Path(log_path).parent.name}: update {engine.updates}, {elapsed:.2f}s",
                    flush=True,
                )
        if attempts > count + 20:
            raise RuntimeError("Pilot exhausted its allowance for skipped AMP/empty updates")
    return {
        "updates": engine.updates - start,
        "attempts": attempts,
        "first_attempt_seconds": times[0],
        "median_attempt_seconds": float(np.median(times)),
        "elapsed_seconds": sum(times),
        "events_per_second": engine.config.effective_batch * attempts / sum(times),
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(engine.device),
        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(engine.device),
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "reader": engine.reader.cache_statistics(),
        "skipped_empty_total": engine.skipped_empty,
        "skipped_nonfinite_total": engine.skipped_nonfinite,
    }


def io_probe(reader, references):
    times = []
    for _ in range(2):
        before = time.monotonic()
        reader.read(np.asarray(references, dtype=np.uint64))
        times.append(time.monotonic() - before)
    return {
        "first_read_seconds": times[0],
        "repeat_read_seconds": times[1],
        "note": "Reader-cache first/repeat read; operating-system storage cache is not controlled",
        "reader": reader.cache_statistics(),
    }


def stages(dataset, index_directory, index, spec, plan, output, device):
    if rank_world()[1] != 1:
        raise ValueError("First stage pilot uses one GPU; use checks for the separate NCCL gate")
    config = RuntimeConfig(
        microbatch=plan["microbatch"], effective_batch=plan["effective_batch"], precision="float16"
    )
    parent = None
    results = {}
    reader = PhysicalReader(dataset, index, spec)
    before = time.monotonic()
    validation = {
        source: reader.read(np.asarray(refs, dtype=np.uint64), split="validation")
        for source, refs in plan["validation_references"].items()
    }
    write_json(
        output / "validation-cache.json",
        {
            "loading_seconds": time.monotonic() - before,
            "rows": sum(len(batch) for batch in validation.values()),
            "note": "Fixed, checksum-verified C2 observables and supervision cached in CPU memory",
        },
    )
    for stage, control in [
        (0, "joint"),
        (1, "joint"),
        (2, "joint"),
        *[(3, c) for c in plan["controls"]],
    ]:
        name = f"stage-{stage}-{control}"
        directory = output / name
        directory.mkdir()
        seed_everything(derived_seed(plan["seed"], stage, "C5 training"))
        previous, header = checkpoint_model(parent) if parent else (None, None)
        model = stage_model(spec, stage, plan["seed"], previous=previous, control=control)
        del previous
        sampler = StageSampler(
            index_directory, index, stage, plan["seed"], effective_batch=config.effective_batch
        )
        probe = io_probe(reader, sampler.fork().next_batch())
        engine = Engine(
            model,
            reader,
            sampler,
            stage,
            plan["seed"],
            config,
            device=device,
            parent=None if header is None else header["checkpoint_hash"],
        )
        before_validation = {
            source: evaluate_references(
                model,
                reader,
                refs,
                split="validation",
                device=device,
                cached_batch=validation[source],
            )
            for source, refs in plan["validation_references"].items()
        }
        frozen = (
            {
                k: v.cpu().clone()
                for k, v in model.state_dict().items()
                if not k.startswith("classification_decoder.")
            }
            if stage == 2
            else {}
        )
        torch.cuda.reset_peak_memory_stats(device)
        cost = run_updates(engine, plan["stage_updates"][str(stage)], directory / "updates.jsonl")
        for key, value in frozen.items():
            assert_equal(value, model.state_dict()[key], key)
        after_validation = {
            source: evaluate_references(
                model,
                reader,
                refs,
                split="validation",
                device=device,
                cached_batch=validation[source],
            )
            for source, refs in plan["validation_references"].items()
        }
        record = save_checkpoint(directory / "final", engine, purpose="C5 bounded stage pilot")
        results[name] = {
            "checkpoint_hash": record["checkpoint_hash"],
            "cost": cost,
            "io": probe,
            "validation_before": before_validation,
            "validation_after": after_validation,
            "sampler": sampler.state_dict(),
            "parent": record["parent"],
        }
        write_json(directory / "result.json", results[name])
        if stage < 3:
            parent = directory / "final"
        del engine, model
        torch.cuda.empty_cache()
    return results


def overfit(dataset, index, spec, plan, output, device):
    if rank_world()[1] != 1:
        raise ValueError("Tiny overfit uses one GPU")
    refs = plan["tiny_training_references"]
    gate = plan["tiny_gate"]
    seed_everything(plan["seed"])
    reader = PhysicalReader(dataset, index, spec)
    engine = Engine(
        GrandNetwork(spec),
        reader,
        ReplaySampler(refs, index["index_hash"]),
        3,
        101,
        RuntimeConfig(microbatch=len(refs), effective_batch=len(refs), precision="float16"),
        device=device,
    )
    # This explicit diagnostic rate is not a change to the four-stage policy.
    for group in engine.optimizer.param_groups:
        group["lr"] = group["initial_lr"] = gate["learning_rate"]
    engine.scheduler = torch.optim.lr_scheduler.LambdaLR(engine.optimizer, lambda _: 1.0)
    history, costs = [], []
    torch.cuda.reset_peak_memory_stats(device)
    while True:
        metrics = evaluate_references(engine.model, reader, refs, split="train", device=device)
        history.append({"updates": engine.updates, "metrics": metrics})
        passed = all(
            metrics[t]["accuracy"] is not None and metrics[t]["accuracy"] >= gate["accuracy"]
            for t in (*TASKS, "full_assignment")
        )
        write_json(output / "learning.json", {"history": history, "passed": passed, "costs": costs})
        if passed or engine.updates >= gate["maximum_updates"]:
            break
        costs.append(
            run_updates(
                engine,
                min(gate["check_every"], gate["maximum_updates"] - engine.updates),
                output / "updates.jsonl",
            )
        )
    record = save_checkpoint(
        output / "final", engine, purpose="C5 tiny-set memorization diagnostic"
    )
    return {
        "passed": passed,
        "history": history,
        "costs": costs,
        "checkpoint_hash": record["checkpoint_hash"],
        "rows": len(refs),
        "scope": "Training-set memorization only; no generalization or physics claim",
    }
