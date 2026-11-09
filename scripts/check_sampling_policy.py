#!/usr/bin/env python3
"""Audit revised sampling against the frozen index and real training rows on BRUX."""

import argparse
import math
from pathlib import Path

import numpy as np

from spanet_reco.c2.common import digest, read_json, write_json
from spanet_reco.grand.schema import validate_specification
from spanet_reco.training.data import PhysicalReader, load_index
from spanet_reco.training.sampling import SAMPLING_POLICY, StageSampler


def audit(dataset, index_directory, specification):
    index = load_index(index_directory)
    spec = read_json(specification)
    validate_specification(spec)
    reader = PhysicalReader(dataset, index, spec)
    sampler = StageSampler(index_directory, index, 3, 101)
    counts = sampler.pool_counts
    unknown_count = counts.get("train/stratum3", 0)
    background_count = sum(counts[name] for name in sampler.names[1:])
    projections = {}
    for batches in (2_000, 50_000):
        draws = sampler.draw_counts(batches)
        projections[str(batches)] = {
            "draws": draws,
            "draws_per_pool_event": {name: n / counts[name] for name, n in draws.items()},
            "previous_equal_quota_unknown_draws": batches * 128 if unknown_count else 0,
        }
    # Audit rounding and batch sizes over the provisional long-run horizon,
    # without reading its events or executing optimizer updates.
    previous = sampler.draw_counts(0)
    for batches in range(1, 50_001):
        draws = sampler.draw_counts(batches)
        differences = [draws[name] - previous[name] for name in sampler.names]
        if sum(differences) != 512 or min(differences) < 0:
            raise ValueError("Incorrect batch allocation")
        background = sum(draws[name] for name in sampler.names[1:])
        remainder = background * unknown_count - draws.get("train/stratum3", 0) * background_count
        if not 0 <= remainder < background_count:
            raise ValueError("Unknown count exposure exceeds integer rounding tolerance")
        previous = draws
    first_unknown = None
    if unknown_count:
        low, high = 0, 1
        while sampler.draw_counts(high)["train/stratum3"] == 0:
            high *= 2
        while high - low > 1:
            middle = (low + high) // 2
            if sampler.draw_counts(middle)["train/stratum3"]:
                high = middle
            else:
                low = middle
        first_unknown = high
    if first_unknown and first_unknown > 10_000:
        raise ValueError("Real-row probe would exceed its bounded index-reading budget")
    observations = {}
    for seed in (101, 202, 303):
        sampler = StageSampler(index_directory, index, 3, seed)
        probes = {}
        for batch_number in range(1, (first_unknown or 1) + 1):
            refs = sampler.next_batch()
            if batch_number in (1, first_unknown):
                probes[batch_number] = refs
        results = {}
        for number, refs in probes.items():
            batch = reader.read(refs, split="train")
            strata = batch.metadata["stratum"]
            unknown = strata == 3
            expected = StageSampler(index_directory, index, 3, seed)
            before, after = expected.draw_counts(number - 1), expected.draw_counts(number)
            observed = np.bincount(strata, minlength=5).tolist()
            wanted = [
                after.get(f"train/stratum{i}", 0) - before.get(f"train/stratum{i}", 0)
                for i in range(5)
            ]
            if observed != wanted:
                raise ValueError("Actual training rows disagree with the exposure plan")
            if (
                not (batch.targets["EVENT/w_decay"][unknown] == 0).all()
                or not batch.masks["EVENT/w_decay"][unknown].all()
                or not (batch.targets["EVENT/extra_b_bin"][unknown] == -1).all()
                or batch.masks["EVENT/extra_b_bin"][unknown].any()
            ):
                raise ValueError("Unknown-count supervision was discarded or mislabeled")
            results[str(number)] = {
                "rows": len(refs),
                "strata": observed,
                "source_counts": np.bincount(batch.metadata["source_id"], minlength=3).tolist(),
                "assignment_eligible": int(batch.masks["had_top"].sum()),
                "unknown_references": refs[unknown].tolist(),
                "unknown_W_eligible": int(batch.masks["EVENT/w_decay"][unknown].sum()),
                "unknown_count_eligible": int(batch.masks["EVENT/extra_b_bin"][unknown].sum()),
                "unknown_assignment_eligible": int(batch.masks["had_top"][unknown].sum()),
            }
        observations[str(seed)] = results
    return {
        "state": "passed",
        "sampling_policy": SAMPLING_POLICY,
        "index_hash": index["index_hash"],
        "specification_sha256": digest(specification),
        "sampler_python_sha256": digest(
            Path(__file__).parents[1] / "src/spanet_reco/training/sampling.py"
        ),
        "effective_batch": 512,
        "pool_counts": counts,
        "background_unknown_frequency": {
            "numerator": unknown_count,
            "denominator": background_count,
        },
        "mean_unknown_draws_per_batch": (512 * 2 / 3) * unknown_count / background_count,
        "mean_batches_per_unknown_draw": None
        if not unknown_count
        else background_count / ((512 * 2 / 3) * unknown_count),
        "first_unknown_batch": first_unknown,
        "batch_allocation_checks": 50_000,
        "projections": projections,
        "real_training_row_probes": observations,
        "reader": reader.cache_statistics(),
        "optimizer_updates": 0,
        "validation_rows_read": 0,
        "test_rows_read": 0,
        "scope": "Sampling/readback audit only. Budgets are projections, not production launches. AMP skips consume additional batch attempts.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("specification", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = audit(args.dataset, args.index, args.specification)
    if not math.isfinite(result["mean_unknown_draws_per_batch"]):
        raise ValueError("Invalid sampling rate")
    write_json(args.output, result)
    print(
        f"Sampling audit passed; first unknown background in batch {result['first_unknown_batch']}"
    )


if __name__ == "__main__":
    main()
