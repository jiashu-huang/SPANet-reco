"""Atomic, hash-bound training checkpoints, including mid-accumulation state."""

from __future__ import annotations

import os
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from spanet_reco.c2.common import content_digest, digest, read_json, write_json
from spanet_reco.grand.artifact import runtime_versions
from spanet_reco.grand.model import GrandNetwork
from spanet_reco.grand.schema import validate_specification

from .engine import Engine, RuntimeConfig


def training_fingerprint():
    directory = Path(__file__).parent
    return content_digest({p.name: digest(p) for p in sorted(directory.glob("*.py"))})


def rng_state():
    n = np.random.get_state()
    return {
        "python": random.getstate(),
        "torch": torch.random.get_rng_state(),
        "numpy": {
            "kind": n[0],
            "keys": torch.tensor(n[1].astype(np.int64)),
            "position": n[2],
            "gaussian": n[3],
            "cached": n[4],
        },
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    torch.random.set_rng_state(state["torch"].cpu())
    n = state["numpy"]
    np.random.set_state(
        (
            n["kind"],
            n["keys"].cpu().numpy().astype(np.uint32),
            n["position"],
            n["gaussian"],
            n["cached"],
        )
    )
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA device topology differs from checkpoint")
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu(v) for v in value)
    return value


def _gather(value, world):
    if world == 1:
        return [value]
    items = [None] * world
    dist.all_gather_object(items, value)
    return items


def save_checkpoint(directory, engine, *, purpose):
    """Collective across all ranks. Checkpoints are immutable and never overwritten."""
    directory = Path(directory)
    temporary = directory.with_name("." + directory.name + ".pending")
    rank, world = engine.rank, engine.world_size
    error = None
    if rank == 0:
        try:
            if directory.exists() or temporary.exists():
                raise FileExistsError(directory)
            directory.parent.mkdir(parents=True, exist_ok=True)
            temporary.mkdir()
            validate_specification(engine.model.specification)
            write_json(temporary / "specification.json", engine.model.specification)
        except Exception as exc:
            error = repr(exc)
    errors = _gather(error, world)
    if any(errors):
        raise ValueError(f"Checkpoint preparation failed: {errors}")
    name = f"rank-{rank:04d}.pt"
    error = None
    record = None
    try:
        payload = {"state": engine.state_dict(), "rng": rng_state()}
        torch.save(_cpu(payload), temporary / name)
        record = {
            "file": name,
            "sha256": digest(temporary / name),
            "updates": engine.updates,
            "attempts": engine.attempts,
            "cursor": None if engine.pending is None else engine.pending["cursor"],
            "sampler_sha256": content_digest(engine.sampler.state_dict()),
        }
    except Exception as exc:
        error = repr(exc)
    errors = _gather(error, world)
    if any(errors):
        raise ValueError(f"Checkpoint rank save failed: {errors}")
    ranks = _gather(record, world)
    if len({(r["updates"], r["attempts"], r["cursor"], r["sampler_sha256"]) for r in ranks}) != 1:
        raise ValueError("Distributed ranks reached different checkpoint positions")
    manifest = {
        "format": "grand-network-training-v1",
        "stage": engine.stage,
        "mode": engine.model.mode,
        "seed": engine.seed,
        "world_size": world,
        "device_type": engine.device.type,
        "config": asdict(engine.config),
        "index_hash": engine.sampler.index_hash,
        "parent": engine.parent,
        "runtime": runtime_versions(),
        "training_python_sha256": training_fingerprint(),
        "purpose": purpose,
        "specification_sha256": digest(temporary / "specification.json"),
        "ranks": ranks,
    }
    manifest["checkpoint_hash"] = content_digest(manifest)
    # Every rank must finish reading temporary metadata before rank zero
    # renames the directory. Also reject differing runtime/source records.
    peers = _gather(manifest, world)
    if any(peer != manifest for peer in peers):
        raise ValueError("Distributed ranks disagree on checkpoint metadata")
    error = None
    if rank == 0:
        try:
            write_json(temporary / "manifest.json", manifest)
            os.rename(temporary, directory)
        except Exception as exc:
            error = repr(exc)
    errors = _gather(error, world)
    if any(errors):
        raise ValueError(f"Checkpoint publication failed: {errors}")
    if engine.pending is None:
        engine.model.artifact_hash = manifest["checkpoint_hash"]
    return manifest


def inspect_checkpoint(directory):
    directory = Path(directory)
    m = read_json(directory / "manifest.json")
    if m["format"] != "grand-network-training-v1" or m["checkpoint_hash"] != content_digest(
        {k: v for k, v in m.items() if k != "checkpoint_hash"}
    ):
        raise ValueError("Changed training checkpoint manifest")
    if m["runtime"] != runtime_versions() or m["training_python_sha256"] != training_fingerprint():
        raise ValueError("Training runtime or source differs from checkpoint")
    if digest(directory / "specification.json") != m["specification_sha256"]:
        raise ValueError("Changed training specification")
    spec = read_json(directory / "specification.json")
    validate_specification(spec)
    if [r["file"] for r in m["ranks"]] != [f"rank-{i:04d}.pt" for i in range(m["world_size"])]:
        raise ValueError("Invalid rank checkpoint set")
    for r in m["ranks"]:
        if digest(directory / r["file"]) != r["sha256"]:
            raise ValueError("Changed training state file")
    return m, spec


def load_checkpoint(directory, reader, sampler, *, device="cpu"):
    m, spec = inspect_checkpoint(directory)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    if world != m["world_size"] or torch.device(device).type != m["device_type"]:
        raise ValueError("Exact restart requires the same world size and device type")
    if sampler.index_hash != m["index_hash"]:
        raise ValueError("Changed training data/sampling index")
    with torch.random.fork_rng(devices=[]):
        model = GrandNetwork(spec, m["mode"])
    engine = Engine(
        model,
        reader,
        sampler,
        m["stage"],
        m["seed"],
        RuntimeConfig(**m["config"]),
        device=device,
        parent=m["parent"],
    )
    payload = torch.load(
        Path(directory) / m["ranks"][rank]["file"], map_location="cpu", weights_only=True
    )
    engine.load_state_dict(payload["state"])
    restore_rng(payload["rng"])
    engine.model.artifact_hash = m["checkpoint_hash"]
    return engine, m


def checkpoint_model(directory):
    """Read a completed stage for transfer or inference, without restoring training RNG."""
    m, spec = inspect_checkpoint(directory)
    payload = torch.load(
        Path(directory) / m["ranks"][0]["file"], map_location="cpu", weights_only=True
    )
    if payload["state"]["pending"] is not None:
        raise ValueError("Stage transfer requires an optimizer-boundary checkpoint")
    with torch.random.fork_rng(devices=[]):
        model = GrandNetwork(spec, m["mode"])
    model.load_state_dict(payload["state"]["model"], strict=True)
    model.eval()
    model.artifact_hash = m["checkpoint_hash"]
    return model, m
