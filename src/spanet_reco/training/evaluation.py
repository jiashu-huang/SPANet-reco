"""Bounded validation, with separate source reports and independently masked metrics."""

from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist

from .objectives import Metrics, active_tasks, task_sums


@torch.no_grad()
def evaluate(model, reader, *, batch_size=64, device="cpu", distributed=True):
    if not 1 <= batch_size <= 4096:
        raise ValueError("Invalid evaluation batch size")
    collective = distributed and dist.is_initialized()
    rank = dist.get_rank() if collective else 0
    world = dist.get_world_size() if collective else 1
    tasks = active_tasks(model.mode)
    reports = {name: Metrics(tasks) for name in ("TT2Q", "TTCB", "TTBB")}
    was_training = model.training
    # Inference exports rank zero's model. Use those same normalization buffers
    # on every validation rank, then restore each rank's training state exactly.
    saved_buffers = (
        {name: value.detach().clone() for name, value in model.named_buffers()}
        if collective
        else {}
    )
    model.eval()
    try:
        if collective:
            for value in model.buffers():
                dist.broadcast(value, src=0)
        for sid, shard in enumerate(reader.catalog["shards"]):
            if shard["split"] != "validation" or sid % world != rank:
                continue
            record = next(r for r in reader.index["reports"] if r["shard_id"] == sid)
            for start in range(0, record["counts"]["rows"], batch_size):
                rows = np.arange(
                    start, min(start + batch_size, record["counts"]["rows"]), dtype=np.uint64
                )
                refs = (np.uint64(sid) << np.uint64(32)) | rows
                batch = reader.read(refs, split="validation").to(device)
                outputs = model(model.validate_observables(batch.inputs))
                reports[shard["sample"]].update(outputs, batch, task_sums(outputs, batch, tasks))
        return {
            "split": "validation",
            "weighting": "C2 nonnegative learning weights",
            "normalization_state": "rank_zero" if collective else "local",
            "sources": {
                name: metric.report(device=device, distributed=collective)
                for name, metric in reports.items()
            },
        }
    finally:
        for name, value in model.named_buffers():
            if name in saved_buffers:
                value.copy_(saved_buffers[name])
        model.train(was_training)
