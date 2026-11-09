"""GPU/NCCL loss reduction, full restart state, and observable-only reload checks."""

from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist

from spanet_reco.grand.model import GrandNetwork, ModelOutputs
from spanet_reco.training.checkpoint import (
    checkpoint_model,
    load_checkpoint,
    rng_state,
    save_checkpoint,
)
from spanet_reco.training.data import TASKS, PhysicalReader
from spanet_reco.training.engine import (
    Engine,
    RuntimeConfig,
    seed_everything,
    sum_parameter_gradients,
)
from spanet_reco.training.objectives import (
    denominators,
    distributed_sum,
    normalized_loss,
    task_sums,
)
from spanet_reco.training.sampling import derived_seed

from .data import ReplaySampler
from .runtime import assert_equal, cpu_copy, rank_world, run_updates


def gradient_oracle(reader, references, device):
    """Software probe: hide a different task on each rank; never alter source labels."""
    rank, world = rank_world()
    tasks = TASKS[2:]
    pieces = []
    for worker in range(world):
        batch = reader.read(np.asarray(references[:8], dtype=np.uint64)).to(device)
        # Intentionally missing supervision is a test of the adapter, not MC truth.
        missing = tasks[worker % 2]
        batch.targets[missing][:] = -1
        batch.masks[missing][:] = False
        x = torch.arange(24, device=device, dtype=torch.float32).reshape(8, 3) / 20 + worker
        pieces.append((x, batch))
    x, batch = pieces[rank]
    parameter = (
        torch.arange(21, device=device, dtype=torch.float32).reshape(3, 7) / 50
    ).requires_grad_()

    def objective(x, batch, p, den):
        pred = x @ p
        outputs = ModelOutputs({}, dict(zip(tasks, (pred[:, :2], pred[:, 2:]), strict=True)))
        return normalized_loss(task_sums(outputs, batch, tasks), tasks, den)

    den = distributed_sum(denominators(batch, tasks))
    objective(x, batch, parameter, den).backward()
    unused = torch.nn.Parameter(torch.ones(2, device=device))
    one_rank = torch.nn.Parameter(torch.ones(2, device=device))
    one_rank.grad = torch.ones(2, device=device) if rank == 0 else None
    sum_parameter_gradients([parameter, unused, one_rank])
    if unused.grad is not None or not torch.equal(one_rank.grad, torch.ones(2, device=device)):
        raise AssertionError("Distributed unused-gradient semantics failed")
    expected = parameter.detach().clone().requires_grad_()
    for x, batch in pieces:
        objective(x, batch, expected, den).backward()
    torch.testing.assert_close(parameter.grad, expected.grad, rtol=1e-6, atol=1e-8)
    return {
        "world_size": world,
        "empty_local_tasks": "passed",
        "unused_gradients": "passed",
        "maximum_absolute_gradient_difference": float((parameter.grad - expected.grad).abs().max()),
    }


def run_checks(dataset, index, spec, plan, output, device):
    rank, world = rank_world()
    if world not in (1, 2):
        raise ValueError("C5 validates one GPU and two GPU workers")
    reader = PhysicalReader(dataset, index, spec)
    refs = plan["tiny_training_references"]
    oracle = gradient_oracle(reader, refs, device)
    checks = []
    for precision in ("float32", "float16"):
        config = RuntimeConfig(microbatch=12, effective_batch=len(refs), precision=precision)
        for point in ("boundary", "mid_accumulation", "after_last_backward"):
            name = f"{precision}-{point}"
            directory = output / name
            if rank == 0:
                directory.mkdir()
            if world > 1:
                dist.barrier()
            seed_everything(derived_seed(101, rank, "C5 restart"))
            engine = Engine(
                GrandNetwork(spec),
                reader,
                ReplaySampler(refs, index["index_hash"]),
                3,
                101,
                config,
                device=device,
            )
            run_updates(engine, 2, directory / "warmup.jsonl")
            if point != "boundary":
                engine.begin()
                engine.microstep()
                if point == "after_last_backward":
                    while engine.pending["cursor"] < len(engine.pending["references"]):
                        engine.microstep()
            record = save_checkpoint(
                directory / "saved", engine, purpose="C5 GPU restart diagnostic"
            )
            # Fixed attempts, including any overflow, must replay exactly.
            engine.update()
            engine.update()
            expected, expected_rng = cpu_copy(engine.state_dict()), cpu_copy(rng_state())
            del engine
            torch.cuda.empty_cache()
            resumed, _ = load_checkpoint(
                directory / "saved", reader, ReplaySampler(refs, index["index_hash"]), device=device
            )
            resumed.update()
            resumed.update()
            assert_equal(expected, resumed.state_dict())
            assert_equal(expected_rng, rng_state(), "rng")
            if world > 1:
                for parameter in resumed.model.parameters():
                    peer = parameter.detach().clone()
                    dist.broadcast(peer, 0)
                    assert_equal(parameter, peer, "synchronized parameters")
            final = save_checkpoint(
                directory / "roundtrip", resumed, purpose="C5 observable-only reload diagnostic"
            )
            # The exported model uses rank zero's normalization buffers.
            if world > 1:
                for value in resumed.model.buffers():
                    dist.broadcast(value, 0)
            observables = reader.read(np.asarray(refs[:8], dtype=np.uint64)).to(device).inputs
            resumed.model.eval()
            predicted = cpu_copy(resumed.model.predict_observables(observables))
            restored, _ = checkpoint_model(directory / "roundtrip")
            restored.to(device).eval()
            assert_equal(predicted, restored.predict_observables(observables), "inference")
            checks.append(
                {
                    "precision": precision,
                    "point": point,
                    "resume": "bitwise identical",
                    "inference": "bitwise identical",
                    "checkpoint_hash": record["checkpoint_hash"],
                    "roundtrip_hash": final["checkpoint_hash"],
                }
            )
            del resumed, restored, expected, predicted
            torch.cuda.empty_cache()
    return {"gradient_oracle": oracle, "checks": checks, "passed": True}
