"""Freeze small diagnostic populations by physical C2 references, never by copying truth."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spanet_reco.c2.common import content_digest, digest, read_json, write_json
from spanet_reco.grand.artifact import runtime_versions
from spanet_reco.grand.schema import validate_specification, verify_c2
from spanet_reco.training.data import PhysicalReader, load_index
from spanet_reco.training.sampling import SAMPLING_POLICY, PoolCycle, derived_seed


def validation_references(index, sample, count, seed):
    """Uniform without replacement within a source, using only split sizes."""
    shards = index["definition"]["catalog"]["shards"]
    reports = {r["shard_id"]: r for r in index["reports"]}
    ids = [i for i, s in enumerate(shards) if s["split"] == "validation" and s["sample"] == sample]
    sizes = np.array([reports[i]["counts"]["rows"] for i in ids], dtype=np.int64)
    if count < 1 or not len(ids):
        raise ValueError("Validation requires a positive count and a populated source")
    offsets = np.sort(
        np.random.default_rng(derived_seed(seed, sample, "C5 validation")).choice(
            int(sizes.sum()), min(count, int(sizes.sum())), replace=False
        )
    )
    ends = sizes.cumsum()
    positions = np.searchsorted(ends, offsets, side="right")
    starts = np.r_[0, ends[:-1]]
    return (np.asarray(ids, dtype=np.uint64)[positions] << np.uint64(32)) | (
        offsets - starts[positions]
    ).astype(np.uint64)


def prepare(dataset, index_directory, specification, output, *, tiny_per_source=16, val_count=2048):
    dataset, index_directory, output = map(Path, (dataset, index_directory, output))
    if output.exists():
        raise FileExistsError(output)
    if not 2 <= tiny_per_source <= 64 or not 1 <= val_count <= 4096:
        raise ValueError("Pilot populations exceed their bounded size")
    certificate = verify_c2(dataset)
    spec = read_json(specification)
    validate_specification(spec)
    index = load_index(index_directory)
    reader = PhysicalReader(dataset, index, spec)
    tiny, populations = [], {}
    for source in ("TT2Q", "TTCB", "TTBB"):
        name = f"train/matched/{source}"
        cycle = PoolCycle(index_directory, index["pools"][name], 101, name)
        chosen = []
        # All examples are real, fully matched, with both labels and positive
        # learning weights. Never manufacture support for absent count bins.
        budget = min(index["pools"][name]["count"], 32768)
        while len(chosen) < tiny_per_source and cycle.draws < budget:
            refs = cycle.take(min(512, budget - cycle.draws))
            batch = reader.read(refs)
            valid = np.ones(len(refs), dtype=bool)
            for task in batch.targets:
                valid &= (batch.masks[task] & (batch.weights[task] > 0)).numpy()
            chosen.extend(refs[valid].tolist())
        if len(chosen) < tiny_per_source:
            raise ValueError(f"Not enough eligible tiny-sample rows in {source}")
        tiny.extend(chosen[:tiny_per_source])
        populations[source] = validation_references(index, source, val_count, 101).tolist()
    tiny = np.array(tiny, dtype=np.uint64)
    np.random.default_rng(derived_seed(101, "C5 tiny ordering")).shuffle(tiny)
    batch = reader.read(tiny)
    plan = {
        "format": "grand-network-c5-plan-v2",
        "sampling_policy": SAMPLING_POLICY,
        "purpose": "Oscar engineering pilot; no C6 or physics acceptance claim",
        "index_hash": index["index_hash"],
        "specification_sha256": digest(specification),
        "runtime": runtime_versions(),
        "seed": 101,
        "stage_updates": {"0": 40, "1": 20, "2": 40, "3": 40},
        "controls": ["joint", "classifier_only", "frozen_classifier", "reconstruction_only"],
        "effective_batch": 512,
        "microbatch": 64,
        "tiny_training_references": tiny.tolist(),
        "tiny_label_counts": {
            task: {
                str(int(k)): int(v)
                for k, v in zip(
                    *np.unique(batch.targets[task].numpy(), return_counts=True), strict=True
                )
            }
            for task in ("EVENT/w_decay", "EVENT/extra_b_bin")
        },
        "tiny_gate": {
            "accuracy": 0.95,
            "maximum_updates": 2000,
            "check_every": 25,
            "learning_rate": 3e-4,
            "note": "Diagnostic only: all trainable parameters use this rate on the tiny set",
        },
        "validation_references": populations,
        "validation_selection": "Uniform per source, without replacement; no truth conditioning",
        "reserved_test_events_read": 0,
        "pool_counts": {k: p["count"] for k, p in index["pools"].items()},
    }
    plan["plan_hash"] = content_digest(plan)
    output.mkdir(parents=True)
    write_json(output / "plan.json", plan)
    # Preserve the exact specification bytes bound by the plan.
    (output / "specification.json").write_bytes(Path(specification).read_bytes())
    c2_files = {"checkpoint.json", *certificate["evidence"]}
    c2_files.update(
        s["relative_path"]
        for s in index["definition"]["catalog"]["shards"]
        if s["split"] in ("train", "validation")
    )
    (output / "c2-transfer.list").write_text("\n".join(sorted(c2_files)) + "\n")
    index_files = {"index.json", "definition.json"}
    for report in index["reports"]:
        shard = index["definition"]["catalog"]["shards"][report["shard_id"]]
        index_files.update(f"{shard['id']}/{name}" for name in ("report.json", *report["files"]))
    (output / "index-transfer.list").write_text("\n".join(sorted(index_files)) + "\n")
    return plan


def load_plan(directory, index):
    directory = Path(directory)
    plan = read_json(directory / "plan.json")
    if (
        plan["format"] != "grand-network-c5-plan-v2"
        or plan.get("sampling_policy") != SAMPLING_POLICY
        or plan["plan_hash"] != content_digest({k: v for k, v in plan.items() if k != "plan_hash"})
        or plan["index_hash"] != index["index_hash"]
        or plan.get("pool_counts") != {k: p["count"] for k, p in index["pools"].items()}
        or plan["specification_sha256"] != digest(directory / "specification.json")
        or plan["runtime"] != runtime_versions()
    ):
        raise ValueError("Changed C5 plan, sampling policy, specification, index or runtime")
    spec = read_json(directory / "specification.json")
    validate_specification(spec)
    shards = index["definition"]["catalog"]["shards"]
    reports = {r["shard_id"]: r for r in index["reports"]}
    if set(plan["validation_references"]) != {"TT2Q", "TTCB", "TTBB"}:
        raise ValueError("Pilot validation requires each source separately")
    for refs, split, source in [
        (plan["tiny_training_references"], "train", None),
        *[(refs, "validation", name) for name, refs in plan["validation_references"].items()],
    ]:
        if not refs or len(refs) != len(set(refs)):
            raise ValueError("Empty or duplicate C5 diagnostic references")
        for ref in refs:
            sid, row = ref >> 32, ref & (2**32 - 1)
            if (
                sid not in reports
                or shards[sid]["split"] != split
                or row >= reports[sid]["counts"]["rows"]
            ):
                raise ValueError("Pilot references cross a protected split or physical file")
            if source is not None and shards[sid]["sample"] != source:
                raise ValueError("Pilot validation reference belongs to another source")
    return plan, spec


class ReplaySampler:
    """Repeat one explicitly recorded train set for overfit/restart diagnostics."""

    def __init__(self, references, index_hash, *, seed=101, stage=3):
        self.references = np.asarray(references, dtype=np.uint64)
        if self.references.ndim != 1 or not 4 <= len(self.references) <= 4096:
            raise ValueError("Replay requires 4–4096 recorded references")
        self.index_hash, self.seed, self.stage = index_hash, seed, stage
        self.effective_batch, self.step = len(self.references), 0
        self.reference_hash = content_digest(self.references.tolist())

    def state_dict(self):
        return {
            "kind": "C5 diagnostic replay",
            "index_hash": self.index_hash,
            "reference_hash": self.reference_hash,
            "seed": self.seed,
            "stage": self.stage,
            "effective_batch": self.effective_batch,
            "step": self.step,
        }

    def load_state_dict(self, state):
        expected = self.state_dict()
        if (
            any(state.get(k) != v for k, v in expected.items() if k != "step")
            or type(state.get("step")) is not int
            or state["step"] < 0
        ):
            raise ValueError("Changed replay population or position")
        self.step = state["step"]

    def next_batch(self):
        result = self.references.copy()
        np.random.default_rng(derived_seed(self.seed, self.stage, self.step, "C5 replay")).shuffle(
            result
        )
        self.step += 1
        return result
