"""Resumable C6 stages. Selection state and optimizer state commit as one unit."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path

import numpy as np

from spanet_reco.c2.common import content_digest, read_json, write_json
from spanet_reco.pilot.runtime import evaluate_references
from spanet_reco.training.checkpoint import (
    checkpoint_model,
    inspect_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from spanet_reco.training.data import PhysicalReader
from spanet_reco.training.engine import Engine, RuntimeConfig, seed_everything, stage_model
from spanet_reco.training.sampling import StageSampler, derived_seed

from .plan import CONTROLS, SOURCES


def stage_sequence():
    return [(0, "joint"), (1, "joint"), (2, "joint"), *[(3, arm) for arm in CONTROLS]]


def stage_name(stage, control):
    if (stage, control) not in stage_sequence():
        raise ValueError("Invalid C6 stage/control")
    return f"stage-{stage}" if stage < 3 else f"stage-3-{control}"


def stage_budget(plan, stage):
    r = plan["rules"]
    return {
        0: r["stage0_cap"],
        1: plan["stage1_batches"],
        2: r["stage2_batches"],
        3: r["stage3_batches"],
    }[stage]


def selection_score(report, stage, control):
    """Larger is better. Source means deliberately do not pool source yields."""
    sources = ("TT2Q", "TTBB") if stage == 0 else SOURCES
    reconstruction = stage < 2 or control == "reconstruction_only"
    task = "full_assignment" if reconstruction else "EVENT/w_decay"
    field = "accuracy" if reconstruction else "loss"
    values = [report["sources"][s][task][field] for s in sources]
    if any(v is None or not math.isfinite(v) for v in values):
        raise ValueError("C6 selection has an absent or nonfinite validation metric")
    mean = sum(values) / len(values)
    return mean if reconstruction else -mean


def monitor_report(model, reader, monitor, stage, device, microbatch):
    before = time.monotonic()
    sources = ("TT2Q", "TTBB") if stage == 0 else SOURCES
    result = {
        "split": "validation",
        "population": "frozen C6 monitor sample",
        "weighting": "C2 nonnegative learning weights",
        "sources": {
            name: evaluate_references(
                model,
                reader,
                monitor[name].metadata["references"],
                split="validation",
                device=device,
                batch_size=microbatch,
                cached_batch=monitor[name],
            )
            for name in sources
        },
    }
    result["elapsed_seconds"] = time.monotonic() - before
    return result


def read_progress(directory, plan):
    directory = Path(directory)
    pointer = read_json(directory / "current.json")
    name = pointer["snapshot"]
    if Path(name).name != name or not name.startswith("batch-"):
        raise ValueError("Invalid C6 snapshot name")
    state = read_json(directory / "snapshots" / name / "state.json")
    if (
        state["state_hash"] != content_digest({k: v for k, v in state.items() if k != "state_hash"})
        or pointer["state_hash"] != state["state_hash"]
        or state["plan_hash"] != plan["plan_hash"]
    ):
        raise ValueError("Changed C6 progress or plan binding")
    return state, directory / "snapshots" / name / "model"


def selected_checkpoint(directory, plan):
    state, _ = read_progress(directory, plan)
    if not state["complete"] or state["best_snapshot"] is None:
        raise ValueError("Parent C6 stage is not complete")
    path = Path(directory) / "snapshots" / state["best_snapshot"] / "model"
    header, _ = inspect_checkpoint(path)
    if header["checkpoint_hash"] != state["best_checkpoint_hash"]:
        raise ValueError("Selected C6 parent hash changed")
    return path


class StageRun:
    """One seed/stage. Synthetic CPU callers exercise the same recovery code."""

    def __init__(
        self,
        dataset,
        index_directory,
        index,
        plan,
        specification,
        monitor,
        output,
        stage,
        seed,
        control="joint",
        *,
        parent=None,
        device="cpu",
    ):
        self.directory, self.plan, self.monitor = Path(output), plan, monitor
        self.stage, self.seed, self.control = stage, seed, control
        self.key = stage_name(stage, control)
        self.budget = stage_budget(plan, stage)
        self.directory.mkdir(parents=True, exist_ok=True)
        reader = PhysicalReader(dataset, index, specification)
        config = RuntimeConfig(**plan["rules"]["runtime"])
        sampler = StageSampler(
            index_directory, index, stage, seed, effective_batch=config.effective_batch
        )
        expected_parent = None
        if parent is not None:
            record, parent_spec = inspect_checkpoint(parent)
            if (record["stage"], record["seed"], record["index_hash"]) != (
                stage - 1,
                seed,
                index["index_hash"],
            ):
                raise ValueError("C6 parent stage, seed or data differs")
            if parent_spec != specification:
                raise ValueError("C6 parent model specification differs")
            expected_parent = record["checkpoint_hash"]
        if (stage == 0) != (parent is None):
            raise ValueError("C6 stage initialization needs its completed parent")
        if (self.directory / "current.json").exists():
            self.state, checkpoint = read_progress(self.directory, plan)
            if (
                self.state["key"] != self.key
                or self.state["seed"] != seed
                or self.state["parent"] != expected_parent
                or self.state["budget_batches"] != self.budget
            ):
                raise ValueError("Changed C6 stage, seed, parent or budget")
            self.engine, header = load_checkpoint(checkpoint, reader, sampler, device=device)
            if (
                header["config"] != vars(config)
                or self.engine.attempts != self.state["attempts"]
                or self.engine.updates != self.state["updates"]
                or header["checkpoint_hash"] != self.state["checkpoint_hash"]
                or self.engine.pending is not None
                or self.engine.parent != expected_parent
                or self.engine.model.specification != specification
                or self.engine.sampler.state_dict() != self.state["sampler"]
            ):
                raise ValueError("C6 controller and optimizer checkpoint disagree")
        else:
            seed_everything(derived_seed(seed, 0, "training"))
            previous = checkpoint_model(parent)[0] if parent is not None else None
            model = stage_model(specification, stage, seed, previous=previous, control=control)
            self.engine = Engine(
                model, reader, sampler, stage, seed, config, device=device, parent=expected_parent
            )
            self.state = {
                "format": "grand-network-c6-stage-v1",
                "plan_hash": plan["plan_hash"],
                "key": self.key,
                "seed": seed,
                "parent": expected_parent,
                "budget_batches": self.budget,
                "attempts": 0,
                "updates": 0,
                "last_validation": None,
                "best_score": None,
                "best_attempt": None,
                "best_snapshot": None,
                "best_checkpoint_hash": None,
                "checks_without_improvement": 0,
                "complete": False,
                "stop_reason": None,
                "training_seconds": 0.0,
                "validation_seconds": 0.0,
                "event_sequence_sha256": hashlib.sha256(b"C6 event sequence v1").hexdigest(),
            }

    def _commit(self, report=None):
        """Publish one transaction; interruption before current.json leaves an orphan only."""
        state = copy.deepcopy(self.state)
        state.pop("state_hash", None)
        state["attempts"], state["updates"] = self.engine.attempts, self.engine.updates
        name = f"batch-{self.engine.attempts:08d}-{uuid.uuid4().hex}"
        destination = self.directory / "snapshots" / name
        temporary = destination.with_name("." + name + ".pending")
        temporary.mkdir(parents=True)
        if report is not None:
            score = selection_score(report, self.stage, self.control)
            state["last_validation"] = self.engine.attempts
            state["validation_seconds"] += report["elapsed_seconds"]
            improved = state["best_score"] is None or score > state["best_score"]
            if self.stage in (1, 2) or improved:
                state.update(
                    best_score=score, best_attempt=self.engine.attempts, best_snapshot=name
                )
                state["checks_without_improvement"] = 0
            else:
                state["checks_without_improvement"] += 1
            write_json(temporary / "validation.json", report)
        if self.engine.attempts >= self.budget:
            state.update(complete=True, stop_reason="prescribed_exposure")
        elif (
            self.stage == 0
            and state["checks_without_improvement"] >= self.plan["rules"]["stage0_patience"]
        ):
            state.update(complete=True, stop_reason="validation_patience")
        checkpoint = save_checkpoint(
            temporary / "model", self.engine, purpose="C6 full B0 campaign"
        )
        state["checkpoint_hash"] = checkpoint["checkpoint_hash"]
        if state["best_snapshot"] == name:
            state["best_checkpoint_hash"] = checkpoint["checkpoint_hash"]
        state["sampler"] = self.engine.sampler.state_dict()
        state["state_hash"] = content_digest(state)
        write_json(temporary / "state.json", state)
        os.rename(temporary, destination)
        write_json(
            self.directory / "current.json", {"snapshot": name, "state_hash": state["state_hash"]}
        )
        self.state = state
        print(
            f"{self.seed}/{self.key}: committed {self.engine.attempts} batches, "
            f"{self.engine.updates} updates; best batch {state['best_attempt']}; "
            f"complete={state['complete']}",
            flush=True,
        )

    def _validate(self):
        return monitor_report(
            self.engine.model,
            self.engine.reader,
            self.monitor,
            self.stage,
            self.engine.device,
            self.engine.config.microbatch,
        )

    def run(self, *, deadline=math.inf, stop_requested=lambda: False, max_batches=None):
        if self.state["complete"]:
            return True
        if self.state["last_validation"] is None:
            self._commit(self._validate())
        started_at = self.engine.attempts
        log = self.directory / f"updates-{uuid.uuid4().hex}.jsonl"
        with log.open("x") as stream:
            stream.write(
                json.dumps(
                    {
                        "resume_from": self.state["checkpoint_hash"],
                        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    }
                )
                + "\n"
            )
            while not self.state["complete"]:
                if (
                    time.monotonic() >= deadline
                    or stop_requested()
                    or (
                        max_batches is not None and self.engine.attempts - started_at >= max_batches
                    )
                ):
                    if self.engine.attempts != self.state["attempts"]:
                        self._commit()
                    return False
                before = time.monotonic()
                self.engine.begin()
                refs = np.asarray(self.engine.pending["global_references"], dtype="<u8")
                sequence = hashlib.sha256(
                    bytes.fromhex(self.state["event_sequence_sha256"]) + refs.tobytes()
                ).hexdigest()
                report = self.engine.update()
                elapsed = time.monotonic() - before
                self.state["event_sequence_sha256"] = sequence
                self.state["training_seconds"] += elapsed
                stream.write(
                    json.dumps({**report, "elapsed_seconds": elapsed}, sort_keys=True) + "\n"
                )
                stream.flush()
                limit = self.plan["rules"]["nonfinite_skip_limit"]
                if self.engine.skipped_empty or self.engine.skipped_nonfinite > max(
                    limit["minimum_allowance"], self.engine.attempts * limit["fraction"]
                ):
                    raise RuntimeError(
                        "C6 stopped: empty supervision or too many nonfinite updates"
                    )
                if (
                    self.engine.attempts % self.plan["rules"]["validation_every"] == 0
                    or self.engine.attempts == self.budget
                ):
                    self._commit(self._validate())
                elif self.engine.attempts % 100 == 0:
                    print(f"{self.seed}/{self.key}: batch {self.engine.attempts}", flush=True)
        return True
