"""Two-rank Gloo regression worker on synthetic data, not a training job."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from spanet_reco.c2.common import read_json
from spanet_reco.grand.model import GrandNetwork, ModelOutputs
from spanet_reco.training.checkpoint import load_checkpoint, save_checkpoint
from spanet_reco.training.data import TASKS, PhysicalReader, load_index
from spanet_reco.training.engine import (
    Engine,
    RuntimeConfig,
    seed_everything,
    sum_parameter_gradients,
)
from spanet_reco.training.evaluation import evaluate
from spanet_reco.training.objectives import (
    denominators,
    distributed_sum,
    normalized_loss,
    task_sums,
)
from spanet_reco.training.sampling import StageSampler


def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    else:
        assert a == b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("rank", type=int)
    a = p.parse_args()
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(a.directory / "rendezvous").as_uri(), rank=a.rank, world_size=2
    )
    spec = read_json(a.directory / "specification.json")
    index = load_index(a.directory / "index")
    reader = PhysicalReader(a.directory / "data", index, spec)
    tasks = TASKS[2:]
    batch = reader.read(np.arange(8, dtype=np.uint64))
    # Each rank has a different empty task. Global denominators must still be
    # shared, and gradient SUM must agree with a single-process effective batch.
    missing = tasks[a.rank]
    batch.targets[missing][:] = -1
    batch.masks[missing][:] = False
    x = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 20 + a.rank
    parameter = (torch.arange(21, dtype=torch.float32).reshape(3, 7) / 50).requires_grad_()
    prediction = x @ parameter
    outputs = ModelOutputs(
        {}, dict(zip(tasks, (prediction[:, :2], prediction[:, 2:]), strict=True))
    )
    den = distributed_sum(denominators(batch, tasks))
    normalized_loss(task_sums(outputs, batch, tasks), tasks, den).backward()
    unused = torch.nn.Parameter(torch.ones(2))
    one_rank = torch.nn.Parameter(torch.ones(2))
    one_rank.grad = torch.ones(2) if a.rank == 1 else None
    sum_parameter_gradients([parameter, unused, one_rank])
    distributed_gradient = parameter.grad.clone()
    assert unused.grad is None
    assert torch.equal(one_rank.grad, torch.ones(2))
    pieces = [None, None]
    dist.all_gather_object(pieces, {"x": x, "batch": batch})
    oracle = parameter.detach().clone().requires_grad_()
    for piece in pieces:
        pred = piece["x"] @ oracle
        out = ModelOutputs({}, dict(zip(tasks, (pred[:, :2], pred[:, 2:]), strict=True)))
        normalized_loss(task_sums(out, piece["batch"], tasks), tasks, den).backward()
    torch.testing.assert_close(distributed_gradient, oracle.grad, rtol=1e-6, atol=1e-8)
    seed_everything(101)
    sampler = StageSampler(a.directory / "index", index, 3, 101, effective_batch=16)
    engine = Engine(
        GrandNetwork(spec), reader, sampler, 3, 101, RuntimeConfig(microbatch=4, effective_batch=16)
    )
    engine.update()
    if a.rank == 1:
        with torch.no_grad():
            for name, value in engine.model.named_buffers():
                if name.startswith("classification_decoder.") and name.endswith("running_mean"):
                    value.add_(2.0)
                    break
    before_validation = copy.deepcopy(engine.model.state_dict())
    parallel = evaluate(engine.model, reader, batch_size=7)
    equal(before_validation, engine.model.state_dict())
    reference = [
        evaluate(engine.model, reader, batch_size=7, distributed=False) if a.rank == 0 else None
    ]
    dist.broadcast_object_list(reference, src=0)
    for source, metrics in parallel["sources"].items():
        for task, values in metrics.items():
            for key, value in values.items():
                other = reference[0]["sources"][source][task][key]
                if value is None:
                    assert other is None
                else:
                    np.testing.assert_allclose(value, other, rtol=1e-12, atol=1e-12)
    parameters = torch.cat([v.detach().reshape(-1) for v in engine.model.parameters()])
    peer = parameters.clone()
    dist.broadcast(peer, 0)
    assert torch.equal(parameters, peer)
    engine.begin()
    engine.microstep()
    save_checkpoint(
        a.directory / "distributed-checkpoint", engine, purpose="synthetic two-rank C4 regression"
    )
    engine.update()
    engine.update()
    expected = copy.deepcopy(engine.state_dict())
    sampler = StageSampler(a.directory / "index", index, 3, 101, effective_batch=16)
    resumed, _ = load_checkpoint(a.directory / "distributed-checkpoint", reader, sampler)
    resumed.update()
    resumed.update()
    equal(expected, resumed.state_dict())
    (a.directory / f"rank-{a.rank}.json").write_text(
        json.dumps(
            {
                "state": "passed",
                "rank": a.rank,
                "world_size": 2,
                "gradient_reduction": "sum",
                "empty_local_tasks": "passed",
                "global_loss_gradient_oracle": "passed",
                "native_parameters_synchronized": "passed",
                "validation_matches_rank_zero_inference": "passed",
                "rank_local_training_buffers_restored": "passed",
                "mid_accumulation_resume": "bitwise identical",
                "data": "synthetic only",
            }
        )
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
