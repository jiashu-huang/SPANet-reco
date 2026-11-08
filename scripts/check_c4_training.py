#!/usr/bin/env python3
"""Audit every C4 row index and exercise the MC bridge without optimizer updates."""

from __future__ import annotations

import argparse
import gc
import resource
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from spanet_reco.c2.common import digest, read_json, write_json
from spanet_reco.grand.model import GrandNetwork
from spanet_reco.grand.schema import validate_specification
from spanet_reco.training.checkpoint import training_fingerprint
from spanet_reco.training.data import TASKS, PhysicalReader, file_identity, load_index
from spanet_reco.training.objectives import active_tasks, denominators, normalized_loss, task_sums
from spanet_reco.training.sampling import StageSampler


def audit_indices(dataset, directory, index, specification):
    reader = PhysicalReader(dataset, index, specification)
    selected = matched = entries = sampled_rows = 0
    for report in index["reports"]:
        sid = report["shard_id"]
        shard = index["definition"]["catalog"]["shards"][sid]
        path = dataset / shard["relative_path"]
        before = file_identity(path)
        n = report["counts"]["rows"]
        files = {name: (directory / shard["id"] / name).open("rb") for name in report["files"]}
        try:
            with h5py.File(path, "r") as f:
                for start in range(0, n, 65536):
                    stop = min(n, start + 65536)
                    mask = f["TARGETS/had_top/MASK"][start:stop]
                    w = f["CLASSIFICATIONS/EVENT/w_decay"][start:stop]
                    nb = f["CLASSIFICATIONS/EVENT/extra_b_bin"][start:stop]
                    subsets = {
                        "matched.bin": mask,
                        "stratum0.bin": w == 1,
                        "stratum1.bin": (w == 0) & (nb == 0),
                        "stratum2.bin": (w == 0) & (nb > 0),
                        "stratum3.bin": (w == 0) & (nb == -1),
                        "stratum4.bin": w == -1,
                    }
                    for name, keep in subsets.items():
                        expected = (np.flatnonzero(keep) + start).astype("<u4")
                        actual = np.fromfile(files[name], dtype="<u4", count=len(expected))
                        if not np.array_equal(expected, actual):
                            raise ValueError(f"Wrong sampled membership: {shard['id']}/{name}")
                        entries += len(actual)
                    selected += len(w)
                    matched += int(mask.sum())
                for stream in files.values():
                    if stream.read(1):
                        raise ValueError("Trailing or duplicate index rows")
                rows = np.unique(np.array([0, n // 2, n - 1], dtype=np.uint64))
                refs = (np.uint64(sid) << np.uint64(32)) | rows
                batch = reader.read(refs, split=shard["split"])
                for group, field in (("Jets", "jet_features"), ("Event", "event_features")):
                    source = batch.inputs[group]
                    for col, feature in enumerate(specification[field]):
                        for offset, channel in enumerate((feature, feature + "_valid")):
                            expected = f[f"INPUTS/{group}/{channel}"][rows.astype(np.int64)]
                            actual = source.data[..., 2 * col + offset].numpy()
                            if group == "Event":
                                actual = actual[:, 0]
                            np.testing.assert_array_equal(actual, expected.astype(np.float32))
                    expected = f[f"INPUTS/{group}/MASK"][rows.astype(np.int64)]
                    actual = source.mask.numpy()
                    if group == "Event":
                        actual = actual[:, 0]
                    np.testing.assert_array_equal(actual, expected)
                for name in TASKS:
                    if name in TASKS[:2]:
                        names = ["b", "q1", "q2"] if name == "had_top" else ["b"]
                        expected = np.column_stack([f[f"TARGETS/{name}/{k}"][rows] for k in names])
                        weight = f[f"TARGETS/{name}/WEIGHT"][rows]
                    else:
                        expected = f[f"CLASSIFICATIONS/{name}"][rows]
                        weight = f["AUX/learning_weight"][rows]
                    np.testing.assert_array_equal(batch.targets[name].numpy(), expected)
                    np.testing.assert_array_equal(batch.weights[name].numpy(), weight)
                np.testing.assert_array_equal(
                    batch.metadata["entry"], f["META/B0SourceEntry"][rows]
                )
                np.testing.assert_array_equal(
                    batch.metadata["signed_weight"], f["AUX/nominal_signed_weight"][rows]
                )
                sampled_rows += len(rows)
        finally:
            for stream in files.values():
                stream.close()
        if before != file_identity(path):
            raise ValueError("Shard changed during independent index audit")
        print(f"Audited {shard['id']}: {n:,} rows", flush=True)
    return {
        "state": "passed",
        "shards": len(index["reports"]),
        "selected_rows": selected,
        "matched_rows": matched,
        "row_references_checked": entries,
        "all_column_readback_rows": sampled_rows,
        "reader": reader.cache_statistics(),
        "validation_model_scores_examined": False,
        "test_rows_read": 0,
    }


def model_bridge(dataset, directory, index, spec):
    reader = PhysicalReader(dataset, index, spec)
    stages = {}
    for stage in range(4):
        sampler = StageSampler(directory, index, stage, 101, effective_batch=512)
        refs = sampler.next_batch()
        before = time.perf_counter()
        batch = reader.read(refs)
        elapsed = time.perf_counter() - before
        mode = (
            "reconstruction_only" if stage < 2 else "frozen_classifier" if stage == 2 else "joint"
        )
        torch.manual_seed(101)
        model = GrandNetwork(spec, mode).eval()
        tasks = active_tasks(mode)
        b = batch.select(slice(0, 64))
        outputs = model(model.validate_observables(b.inputs))
        sums = task_sums(outputs, b, tasks)
        loss = normalized_loss(sums, tasks, denominators(b, tasks))
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or any(not torch.isfinite(v).all() for v in gradients):
            raise ValueError("Missing or nonfinite MC bridge gradients")
        stages[str(stage)] = {
            "state": "passed",
            "mode": mode,
            "sampled_events": len(batch),
            "forward_backward_events": len(b),
            "source_counts": np.bincount(batch.metadata["source_id"], minlength=3).tolist(),
            "stratum_counts": np.bincount(batch.metadata["stratum"], minlength=5).tolist(),
            "eligible_counts": {k: int(batch.masks[k].sum()) for k in TASKS},
            "count_bin_counts": {
                str(k): int((batch.targets[TASKS[3]] == k).sum()) for k in range(-1, 5)
            },
            "read_seconds": elapsed,
            "software_probe_loss": float(loss.detach()),
            "optimizer_updates": 0,
            "model_in_evaluation_mode": True,
        }
        if stage == 3:
            full = torch.cat(
                [
                    (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                    for p in model.parameters()
                    if p.requires_grad
                ]
            )
            model.zero_grad(set_to_none=True)
            den = denominators(b, tasks)
            accumulated = 0.0
            for start in range(0, len(b), 16):
                micro = b.select(slice(start, start + 16))
                out = model(model.validate_observables(micro.inputs))
                value = normalized_loss(task_sums(out, micro, tasks), tasks, den)
                accumulated += float(value.detach())
                value.backward()
            partial = torch.cat(
                [
                    (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                    for p in model.parameters()
                    if p.requires_grad
                ]
            )
            torch.testing.assert_close(full, partial, rtol=2e-4, atol=2e-5)
            np.testing.assert_allclose(accumulated, float(loss.detach()), rtol=1e-5, atol=1e-6)
            stages[str(stage)]["accumulated_gradient_max_abs_error"] = float(
                (full - partial).abs().max()
            )
            stages[str(stage)]["accumulated_loss_abs_error"] = abs(
                accumulated - float(loss.detach())
            )
            del full, partial
        del model, outputs, loss, gradients, sums
        gc.collect()
        print(
            f"Passed stage {stage} MC bridge: 512 sampled, 64 forward/backward, zero updates",
            flush=True,
        )
    return {"stages": stages, "reader": reader.cache_statistics()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "index", "specification", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    start = time.monotonic()
    code = {
        str(p.relative_to(Path(__file__).resolve().parents[1])): digest(p)
        for p in sorted(
            (Path(__file__).resolve().parents[1] / "src/spanet_reco/training").glob("*.py")
        )
    }
    code["scripts/check_c4_training.py"] = digest(Path(__file__))
    index = load_index(args.index)
    spec = read_json(args.specification)
    validate_specification(spec)
    audit = audit_indices(args.dataset, args.index, index, spec)
    bridge = model_bridge(args.dataset, args.index, index, spec)
    result = {
        "state": "passed",
        "checkpoint": "C4",
        "index_hash": index["index_hash"],
        "index_file_sha256": digest(args.index / "index.json"),
        "specification_sha256": digest(args.specification),
        "code_files": code,
        "training_python_sha256": training_fingerprint(),
        "audit": audit,
        "bridge": bridge,
        "elapsed_seconds": time.monotonic() - start,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "mc_optimizer_updates": 0,
        "training_jobs_submitted": False,
        "validation_test_model_scores_examined": False,
        "gpu_execution_tested": False,
    }
    write_json(args.output / "validation.json", result)
    print("C4 full index and bounded MC integration passed", flush=True)


if __name__ == "__main__":
    main()
