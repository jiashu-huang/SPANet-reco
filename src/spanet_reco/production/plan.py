"""Bind the C6 rules and a compact validation cache before any optimization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spanet.dataset.types import Source

from spanet_reco.c2.common import content_digest, digest, read_json, write_json
from spanet_reco.grand.artifact import runtime_versions
from spanet_reco.grand.schema import validate_specification, verify_c2
from spanet_reco.pilot.data import validation_references
from spanet_reco.training.checkpoint import training_fingerprint
from spanet_reco.training.data import Batch, PhysicalReader, load_index, validate_supervision
from spanet_reco.training.engine import RuntimeConfig
from spanet_reco.training.sampling import SAMPLING_POLICY, StageSampler

SOURCES = ("TT2Q", "TTCB", "TTBB")
CONTROLS = ("joint", "classifier_only", "frozen_classifier", "reconstruction_only")


def source_fingerprint():
    root = Path(__file__).parent
    return content_digest(
        {
            str(p.relative_to(root.parent)): digest(p)
            for folder in (root, root.parent / "pilot")
            for p in sorted(folder.glob("*.py"))
        }
    )


def rules_path():
    return Path(__file__).resolve().parents[3] / "configs/grand-network/c6-production.json"


def adaptation_batches(sampler):
    """First batch boundary covering all matched signal rows; no event reads."""
    target = sampler.pool_counts["train/matched/TTCB"]
    lo, hi = 0, (target * 3 + sampler.effective_batch - 1) // sampler.effective_batch + 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if sampler.draw_counts(mid)["train/matched/TTCB"] >= target:
            hi = mid
        else:
            lo = mid
    return hi


def pack(batch):
    arrays = {}
    for name, src in batch.inputs.items():
        arrays[f"inputs/{name}/data"] = src.data.numpy()
        arrays[f"inputs/{name}/mask"] = src.mask.numpy()
    for group in ("targets", "masks", "weights", "metadata"):
        for name, value in getattr(batch, group).items():
            arrays[f"{group}/{name}"] = value.numpy() if isinstance(value, torch.Tensor) else value
    return arrays


def unpack(arrays):
    inputs = {
        name: Source(
            torch.from_numpy(arrays[f"inputs/{name}/data"]),
            torch.from_numpy(arrays[f"inputs/{name}/mask"]),
        )
        for name in ("Jets", "Event")
    }
    groups = []
    for group in ("targets", "masks", "weights", "metadata"):
        groups.append(
            {
                name.removeprefix(group + "/"): value
                if group == "metadata"
                else torch.from_numpy(value)
                for name, value in arrays.items()
                if name.startswith(group + "/")
            }
        )
    result = Batch(inputs, *groups)
    validate_supervision(result)
    return result


def prepare(dataset, index_directory, specification, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    verify_c2(dataset)
    index = load_index(index_directory)
    spec = read_json(specification)
    validate_specification(spec)
    rules = read_json(rules_path())
    RuntimeConfig(**rules["runtime"]).validate(1)
    output.mkdir(parents=True)
    (output / "specification.json").write_bytes(Path(specification).read_bytes())
    reader = PhysicalReader(dataset, index, spec)
    caches = {}
    for name in SOURCES:
        refs = validation_references(
            index, name, rules["monitor_events_per_source"], rules["monitor_seed"]
        )
        chunks = [
            pack(reader.read(refs[start : start + 4096], split="validation"))
            for start in range(0, len(refs), 4096)
        ]
        arrays = {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
        filename = f"monitor-{name}.npz"
        np.savez_compressed(output / filename, **arrays)
        caches[name] = {
            "file": filename,
            "sha256": digest(output / filename),
            "rows": len(refs),
            "references_sha256": content_digest(refs.tolist()),
        }
        print(f"C6 monitor cache: {name}, {len(refs)} validation events", flush=True)
    sampler = StageSampler(
        index_directory, index, 1, 101, effective_batch=rules["runtime"]["effective_batch"]
    )
    adaptation = adaptation_batches(sampler)
    plan = {
        "format": "grand-network-c6-plan-v1",
        "rules": rules,
        "rules_sha256": digest(rules_path()),
        "sampling_policy": SAMPLING_POLICY,
        "index_hash": index["index_hash"],
        "pool_counts": {k: p["count"] for k, p in index["pools"].items()},
        "specification_sha256": digest(specification),
        "runtime": runtime_versions(),
        "training_python_sha256": training_fingerprint(),
        "production_python_sha256": source_fingerprint(),
        "validation_cache": caches,
        "validation_selection": "Uniform per source, without replacement, no truth conditioning",
        "stage1_batches": adaptation,
        "stage1_draw_counts": sampler.draw_counts(adaptation),
        "reserved_test_events_read": 0,
    }
    plan["plan_hash"] = content_digest(plan)
    write_json(output / "plan.json", plan)
    return plan


def load_plan(directory, index):
    directory = Path(directory)
    p = read_json(directory / "plan.json")
    if (
        p["format"] != "grand-network-c6-plan-v1"
        or p["plan_hash"] != content_digest({k: v for k, v in p.items() if k != "plan_hash"})
        or p["rules_sha256"] != digest(rules_path())
        or p["rules"] != read_json(rules_path())
        or p["sampling_policy"] != SAMPLING_POLICY
        or p["index_hash"] != index["index_hash"]
        or p["pool_counts"] != {k: pool["count"] for k, pool in index["pools"].items()}
        or p["specification_sha256"] != digest(directory / "specification.json")
        or p["runtime"] != runtime_versions()
        or p["training_python_sha256"] != training_fingerprint()
        or p["production_python_sha256"] != source_fingerprint()
        or set(p["validation_cache"]) != set(SOURCES)
        or p["reserved_test_events_read"] != 0
    ):
        raise ValueError("Changed C6 plan, rules, code, data, sampling or runtime")
    spec = read_json(directory / "specification.json")
    validate_specification(spec)
    return p, spec


def load_monitor(directory, plan, index):
    result = {}
    shards = index["definition"]["catalog"]["shards"]
    reports = {r["shard_id"]: r for r in index["reports"]}
    for source, record in plan["validation_cache"].items():
        if record["file"] != f"monitor-{source}.npz":
            raise ValueError("Invalid C6 cache filename")
        path = Path(directory) / record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError("Changed C6 monitor cache")
        with np.load(path, allow_pickle=False) as stored:
            batch = unpack(dict(stored))
        refs = batch.metadata["references"]
        if (
            len(refs) != record["rows"]
            or len(set(refs)) != len(refs)
            or content_digest(refs.tolist()) != record["references_sha256"]
        ):
            raise ValueError("Invalid C6 monitor references")
        for ref in refs:
            sid, row = int(ref) >> 32, int(ref) & (2**32 - 1)
            if (
                sid not in reports
                or shards[sid]["split"] != "validation"
                or shards[sid]["sample"] != source
                or row >= reports[sid]["counts"]["rows"]
            ):
                raise ValueError("C6 monitor crosses a source or protected split")
        result[source] = batch
    return result
