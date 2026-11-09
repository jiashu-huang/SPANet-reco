#!/usr/bin/env python3
"""Collect completed C5 evidence; fail closed when any required experiment is missing."""

import argparse
import json
import math
from pathlib import Path

from spanet_reco.c2.common import content_digest, digest
from spanet_reco.training.checkpoint import inspect_checkpoint
from spanet_reco.training.sampling import SAMPLING_POLICY


def read(path):
    return json.loads(Path(path).read_text())


def check_updates(path, updates, attempts):
    """Check the recorded attempts, including safe AMP skips, before accepting a run."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != attempts or not rows or rows[-1]["updates"] != updates:
        raise ValueError(f"Missing optimizer attempts: {path}")
    previous = 0
    for attempt, row in enumerate(rows, 1):
        if (
            row["attempts"] != attempt
            or row["updates"] - previous not in (0, 1)
            or row["updates"] + row["skipped_empty"] + row["skipped_nonfinite"] != attempt
            or not math.isfinite(row["elapsed_seconds"])
            or row["elapsed_seconds"] <= 0
        ):
            raise ValueError(f"Inconsistent optimizer history: {path}")
        for task, metric in row["tasks"].items():
            if task != "full_assignment" and metric["weight_sum"] > 0:
                if metric["loss"] is None or not math.isfinite(metric["loss"]):
                    raise ValueError(f"Nonfinite eligible task loss: {path}/{task}")
        previous = row["updates"]
    return rows


def summarize(root, plan_directory):
    root, plan_directory = Path(root), Path(plan_directory)
    plan = read(plan_directory / "plan.json")
    if plan["plan_hash"] != content_digest({k: v for k, v in plan.items() if k != "plan_hash"}):
        raise ValueError("Changed pilot plan")
    if digest(plan_directory / "specification.json") != plan["specification_sha256"]:
        raise ValueError("Changed pilot specification")
    if plan.get("sampling_policy") != SAMPLING_POLICY:
        raise ValueError("Changed pilot sampling policy; audit historical runs in their checkout")
    verified = {}

    def check_artifact(directory, expected_hash, world):
        key = str(directory.relative_to(root))
        if key not in verified:
            manifest, _ = inspect_checkpoint(directory)
            if (
                manifest["checkpoint_hash"] != expected_hash
                or manifest["index_hash"] != plan["index_hash"]
                or manifest["specification_sha256"] != plan["specification_sha256"]
                or manifest["world_size"] != world
                or manifest["device_type"] != "cuda"
            ):
                raise ValueError(f"Checkpoint belongs to a different experiment: {key}")
            verified[key] = manifest
        elif verified[key]["checkpoint_hash"] != expected_hash:
            raise ValueError(f"Ranks report different checkpoints: {key}")
        return verified[key]

    reports = {}
    for phase, world in (("gpu-checks", 1), ("tiny", 1), ("stages", 1), ("nccl-checks", 2)):
        ranks = []
        for rank in range(world):
            report = read(root / phase / f"result-rank-{rank:04d}.json")
            runtime = report["runtime"]
            if (
                report["state"] != "passed"
                or runtime["plan_hash"] != plan["plan_hash"]
                or runtime["rank"] != rank
                or runtime["world_size"] != world
                or runtime["runtime"] != plan["runtime"]
            ):
                raise ValueError(f"Incomplete, changed or failed experiment: {phase}/{rank}")
            ranks.append(report)
        reports[phase] = ranks
    signatures = {
        (r["runtime"]["training_python_sha256"], r["runtime"]["pilot_python_sha256"])
        for ranks in reports.values()
        for r in ranks
    }
    if len(signatures) != 1:
        raise ValueError("C5 phases used different training or pilot code")
    expected = {
        (p, k)
        for p in ("float32", "float16")
        for k in ("boundary", "mid_accumulation", "after_last_backward")
    }
    for phase in ("gpu-checks", "nccl-checks"):
        for report in reports[phase]:
            checks = report["result"]["checks"]
            oracle = report["result"]["gradient_oracle"]
            world = report["runtime"]["world_size"]
            if (
                not report["result"]["passed"]
                or oracle["world_size"] != world
                or oracle["empty_local_tasks"] != "passed"
                or oracle["unused_gradients"] != "passed"
                or not math.isfinite(oracle["maximum_absolute_gradient_difference"])
                or {(c["precision"], c["point"]) for c in checks} != expected
                or len(checks) != len(expected)
                or any(
                    c["resume"] != "bitwise identical" or c["inference"] != "bitwise identical"
                    for c in checks
                )
            ):
                raise ValueError("GPU restart or inference evidence is incomplete")
            for check in checks:
                directory = root / phase / f"{check['precision']}-{check['point']}"
                check_artifact(directory / "saved", check["checkpoint_hash"], world)
                check_artifact(directory / "roundtrip", check["roundtrip_hash"], world)
    tiny = reports["tiny"][0]["result"]
    last = tiny["history"][-1]
    accuracy = {k: v["accuracy"] for k, v in last["metrics"].items()}
    if (
        not tiny["passed"]
        or tiny["rows"] != len(plan["tiny_training_references"])
        or last["updates"] > plan["tiny_gate"]["maximum_updates"]
        or set(accuracy)
        != {"had_top", "lep_top", "EVENT/w_decay", "EVENT/extra_b_bin", "full_assignment"}
        or any(
            v is None or not math.isfinite(v) or v < plan["tiny_gate"]["accuracy"]
            for v in accuracy.values()
        )
    ):
        raise ValueError("Tiny-sample memorization gate did not pass")
    check_updates(
        root / "tiny/updates.jsonl", last["updates"], sum(c["attempts"] for c in tiny["costs"])
    )
    tiny_manifest = check_artifact(root / "tiny/final", tiny["checkpoint_hash"], 1)
    if tiny_manifest["ranks"][0]["updates"] != last["updates"]:
        raise ValueError("Tiny checkpoint disagrees with the learning history")
    stages = reports["stages"][0]["result"]
    names = [
        "stage-0-joint",
        "stage-1-joint",
        "stage-2-joint",
        *[f"stage-3-{c}" for c in plan["controls"]],
    ]
    if set(stages) != set(names):
        raise ValueError("Missing stage or comparison arm")
    for name in names:
        stage = int(name.split("-")[1])
        result = stages[name]
        cost = result["cost"]
        if (
            cost["updates"] != plan["stage_updates"][str(stage)]
            or cost["skipped_empty_total"]
            or not math.isfinite(cost["events_per_second"])
            or cost["events_per_second"] <= 0
        ):
            raise ValueError(f"Invalid stage budget or throughput: {name}")
        parent = None if stage == 0 else stages[f"stage-{stage - 1}-joint"]["checkpoint_hash"]
        if result["parent"] != parent:
            raise ValueError(f"Stage used a different parent: {name}")
        rows = check_updates(
            root / "stages" / name / "updates.jsonl", cost["updates"], cost["attempts"]
        )
        manifest = check_artifact(root / "stages" / name / "final", result["checkpoint_hash"], 1)
        if (
            manifest["parent"] != parent
            or manifest["stage"] != stage
            or manifest["ranks"][0]["updates"] != cost["updates"]
            or manifest["ranks"][0]["attempts"] != cost["attempts"]
            or manifest["config"]["effective_batch"] != plan["effective_batch"]
            or manifest["config"]["microbatch"] != plan["microbatch"]
            or manifest["config"]["precision"] != "float16"
            or rows[-1]["sampler"] != result["sampler"]
            or not math.isclose(
                sum(row["elapsed_seconds"] for row in rows), cost["elapsed_seconds"], abs_tol=1e-9
            )
        ):
            raise ValueError(f"Stage report disagrees with its checkpoint or logs: {name}")
    arms = {c: stages[f"stage-3-{c}"] for c in plan["controls"]}
    # Report overflow-induced unequal exposure honestly. The C5 learning proof
    # can pass while a C6 comparison policy still needs a separate decision.
    same_exposure = len({json.dumps(r["sampler"], sort_keys=True) for r in arms.values()}) == 1
    return {
        "state": "engineering_gates_passed",
        "plan_hash": plan["plan_hash"],
        "tiny": {"updates": last["updates"], "rows": tiny["rows"], "accuracy": accuracy},
        "gpu_restart": "one and two workers; float32 and AMP; all three interruption points",
        "verified_checkpoint_artifacts": {k: v["checkpoint_hash"] for k, v in verified.items()},
        "stages": {name: stages[name]["cost"] for name in names},
        "paired_controls_same_warmed_parent": True,
        "paired_controls_identical_final_sampler_positions": same_exposure,
        "production_authorized": False,
        "review_before_C6": [
            "Unknown-count background reuse and production sampling mixture",
            "Production update budgets, validation selection and early stopping",
            *(
                []
                if same_exposure
                else ["AMP skips caused unequal control exposure; fix comparison policy"]
            ),
        ],
        "scope": "C5 engineering evidence only; no physics performance acceptance or C6 launch",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = summarize(args.runs, args.plan)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
