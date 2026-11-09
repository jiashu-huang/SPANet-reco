"""Resumable full-validation predictions and source-separated weighted reports."""

from __future__ import annotations

import copy
import math
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from spanet.network.prediction_selection import extract_predictions

from spanet_reco.c2.common import content_digest, digest, read_json, write_json
from spanet_reco.training.checkpoint import checkpoint_model, inspect_checkpoint
from spanet_reco.training.data import TASKS, Batch
from spanet_reco.training.objectives import Metrics, active_tasks, task_sums

from .plan import SOURCES
from .runner import read_progress, selection_score, stage_name

WEIGHTINGS = ("learning", "absolute_nominal", "unweighted")


def weighted_batch(batch, weighting):
    if weighting == "learning":
        return batch
    values = (
        np.abs(batch.metadata["signed_weight"]).astype(np.float64)
        if weighting == "absolute_nominal"
        else np.ones(len(batch), dtype=np.float64)
    )
    weight = torch.from_numpy(values).to(batch.targets["had_top"].device)
    return Batch(
        batch.inputs, batch.targets, batch.masks, {k: weight for k in TASKS}, batch.metadata
    )


def merge_reports(reports):
    """Merge raw sums, never averages of shard means."""
    result = {}
    for report in reports:
        for task, row in report.items():
            out = result.setdefault(
                task, dict(loss_sum=0.0, weight_sum=0.0, correct_weight_sum=0.0, eligible=0)
            )
            for field in out:
                out[field] += row[field]
    for task, row in result.items():
        den = row["weight_sum"]
        row["accuracy"] = row["correct_weight_sum"] / den if den else None
        row["loss"] = row["loss_sum"] / den if den and task != "full_assignment" else None
    return result


def validate_piece(directory, binding):
    record = read_json(Path(directory) / "report.json")
    if (
        record["binding"] != binding
        or record["report_hash"]
        != content_digest({k: v for k, v in record.items() if k != "report_hash"})
        or digest(Path(directory) / "predictions.npz") != record["predictions_sha256"]
    ):
        raise ValueError("Changed C6 full-validation prediction or provenance")
    return record


@torch.no_grad()
def evaluate_shard(model, reader, sid, rows, device, batch_size, *, start_row=0):
    tasks = active_tasks(model.mode)
    metrics = {w: Metrics(tasks) for w in WEIGHTINGS}
    confusion = (
        {
            w: {
                task: np.zeros((n, n), dtype=np.float64)
                for task, n in zip(TASKS[2:], (2, 5), strict=True)
            }
            for w in WEIGHTINGS
        }
        if model.mode != "reconstruction_only"
        else {w: {} for w in WEIGHTINGS}
    )
    predictions = {}
    before = time.monotonic()
    for start in range(start_row, start_row + rows, batch_size):
        refs = (np.uint64(sid) << np.uint64(32)) | np.arange(
            start, min(start + batch_size, start_row + rows), dtype=np.uint64
        )
        batch = reader.read(refs, split="validation").to(device)
        out = model(model.validate_observables(batch.inputs))
        arrays = {
            key: batch.metadata[key]
            for key in ("references", "file_id", "entry", "source_id", "signed_weight")
        }
        arrays.update({"fully_matched": batch.masks["had_top"].cpu().numpy()})
        for task in TASKS[2:]:
            arrays["truth/" + task] = batch.targets[task].cpu().numpy()
        if out.assignment_log_probabilities:
            hard = extract_predictions(
                [out.assignment_log_probabilities[k].cpu().numpy() for k in TASKS[:2]]
            )
            hard[0][:, 1:].sort(axis=1)
            roles = np.concatenate(hard, axis=1)
            mask = batch.inputs["Jets"].mask.cpu().numpy()
            if (
                (roles < 0).any()
                or (roles >= mask.shape[1]).any()
                or not np.take_along_axis(mask, roles, axis=1).all()
                or any(len(set(row)) != 4 for row in roles)
            ):
                raise ValueError("C6 inference produced an invalid or colliding assignment")
            arrays["assignment"] = roles.astype(np.int16)
        for task, logits in out.classification_logits.items():
            probability = torch.softmax(logits.float(), -1).cpu().numpy()
            if not np.isfinite(probability).all() or not np.allclose(
                probability.sum(1), 1, atol=1e-6
            ):
                raise ValueError("Invalid C6 classification probability")
            arrays["probability/" + task] = probability
        for weighting in WEIGHTINGS:
            wb = weighted_batch(batch, weighting)
            metrics[weighting].update(out, wb, task_sums(out, wb, tasks))
            for task in confusion[weighting]:
                mask = wb.masks[task].cpu().numpy()
                target = arrays["truth/" + task][mask]
                prediction = arrays["probability/" + task][mask].argmax(1)
                weights = wb.weights[task].cpu().numpy()[mask]
                np.add.at(confusion[weighting][task], (target, prediction), weights)
        for name, values in arrays.items():
            predictions.setdefault(name, []).append(values.copy())
    return {
        "metrics": {w: m.report(distributed=False) for w, m in metrics.items()},
        "confusion": {w: {k: a.tolist() for k, a in c.items()} for w, c in confusion.items()},
        "rows": rows,
        "elapsed_seconds": time.monotonic() - before,
    }, {name: np.concatenate(chunks) for name, chunks in predictions.items()}


def full_validation(
    checkpoint,
    reader,
    plan,
    output,
    *,
    device="cpu",
    deadline=math.inf,
    stop_requested=lambda: False,
):
    """Commit a physical validation shard at a time; test shards are never opened."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    header, _ = inspect_checkpoint(checkpoint)
    binding = {
        "plan_hash": plan["plan_hash"],
        "checkpoint_hash": header["checkpoint_hash"],
        "index_hash": reader.index["index_hash"],
        "split": "validation",
    }
    shards = [
        (sid, shard)
        for sid, shard in enumerate(reader.catalog["shards"])
        if shard["split"] == "validation"
    ]
    reports, model = [], None
    sizes = {r["shard_id"]: r["counts"]["rows"] for r in reader.index["reports"]}
    pieces = [
        (sid, shard, start, min(32768, sizes[sid] - start))
        for sid, shard in shards
        for start in range(0, sizes[sid], 32768)
    ]
    for sid, shard, start, count in pieces:
        target = output / f"shard-{sid:05d}-row-{start:08d}"
        expected = {
            **binding,
            "shard_id": sid,
            "shard_sha256": shard["sha256"],
            "start_row": start,
            "rows": count,
        }
        if target.exists():
            reports.append(validate_piece(target, expected))
            continue
        if time.monotonic() >= deadline or stop_requested():
            return False
        if model is None:
            model, _ = checkpoint_model(checkpoint)
            model.to(device).eval()
        report, predictions = evaluate_shard(
            model,
            reader,
            sid,
            count,
            device,
            plan["rules"]["runtime"]["microbatch"],
            start_row=start,
        )
        tmp = target.with_name("." + target.name + "." + uuid.uuid4().hex + ".pending")
        tmp.mkdir()
        np.savez_compressed(tmp / "predictions.npz", **predictions)
        report.update(
            binding=expected,
            source=shard["sample"],
            predictions_sha256=digest(tmp / "predictions.npz"),
        )
        report["report_hash"] = content_digest(report)
        write_json(tmp / "report.json", report)
        os.rename(tmp, target)
        reports.append(report)
        print(
            f"Full validation {header['seed']}/{header['mode']}: {len(reports)}/{len(pieces)} pieces",
            flush=True,
        )
    by_weight = {}
    for weighting in WEIGHTINGS:
        by_weight[weighting] = {
            "sources": {
                source: merge_reports(
                    [r["metrics"][weighting] for r in reports if r["source"] == source]
                )
                for source in SOURCES
            },
            "confusion": {
                source: {
                    task: np.sum(
                        [
                            np.asarray(r["confusion"][weighting][task])
                            for r in reports
                            if r["source"] == source
                        ],
                        axis=0,
                    ).tolist()
                    for task in reports[0]["confusion"][weighting]
                }
                for source in SOURCES
            },
        }
    summary = {
        "format": "grand-network-c6-validation-v1",
        "binding": binding,
        "rows": sum(r["rows"] for r in reports),
        "pieces": len(reports),
        "shards": len(shards),
        "weightings": by_weight,
        "prediction_reports": [r["report_hash"] for r in reports],
        "elapsed_seconds": sum(r["elapsed_seconds"] for r in reports),
        "reserved_test_events_read": 0,
        "physics_status": "C7 pending: jet-origin benchmark groups, signed yields and uncertainty",
    }
    summary["summary_hash"] = content_digest(summary)
    write_json(output / "summary.json", summary)
    return True


def collect_campaign(root, plan):
    """Publish only after every seed finishes all arms and full validation."""
    root = Path(root)
    records = {}
    for seed in plan["rules"]["seeds"]:
        path = root / f"seed-{seed}" / "complete.json"
        if not path.exists():
            return None
        record = read_json(path)
        if record["plan_hash"] != plan["plan_hash"]:
            raise ValueError("Completed seed belongs to another C6 plan")
        records[str(seed)] = record
    selected = {}
    for seed, record in records.items():
        selected[seed] = {}
        parents, sequences = set(), set()
        for control, state in record["arms"].items():
            actual, _ = read_progress(root / f"seed-{seed}" / stage_name(3, control), plan)
            if actual != state:
                raise ValueError("C6 completion record differs from the committed stage")
            parents.add(state["parent"])
            sequences.add(state["event_sequence_sha256"])
            if state["attempts"] != plan["rules"]["stage3_batches"]:
                raise ValueError("Incomplete C6 comparison exposure")
            summary = read_json(root / f"seed-{seed}" / "validation" / control / "summary.json")
            if (
                summary["summary_hash"]
                != content_digest({k: v for k, v in summary.items() if k != "summary_hash"})
                or summary["binding"]["plan_hash"] != plan["plan_hash"]
                or summary["binding"]["checkpoint_hash"] != state["best_checkpoint_hash"]
            ):
                raise ValueError("Changed C6 final-validation summary")
            selected[seed][control] = {
                "checkpoint_hash": state["best_checkpoint_hash"],
                "best_batch": state["best_attempt"],
                "selection_score": selection_score(summary["weightings"]["learning"], 3, control),
                "validation_summary_hash": summary["summary_hash"],
                "metrics": summary["weightings"],
            }
        if (
            len(parents) != 1
            or len(sequences) != 1
            or set(record["arms"]) != set(plan["rules"]["controls"])
        ):
            raise ValueError("C6 controls did not share their parent and event sequence")
        record["segments"] = [
            read_json(p) for p in sorted((root / f"seed-{seed}" / "segments").glob("*.json"))
        ]
    # Higher score is lower W loss. Seed number resolves exact ties.
    candidate = max(
        plan["rules"]["seeds"],
        key=lambda seed: (selected[str(seed)]["joint"]["selection_score"], -seed),
    )
    report = {
        "format": "grand-network-c6-completion-v1",
        "plan_hash": plan["plan_hash"],
        "state": "training_and_validation_complete",
        "seeds": records,
        "comparisons": selected,
        "B0_candidate": {
            "seed": candidate,
            "control": "joint",
            **copy.deepcopy(selected[str(candidate)]["joint"]),
        },
        "B1_decision": "Deferred until C7 can test the reconstruction-assisted rejection hypothesis",
        "physics_acceptance": "Not claimed; C7 remains outstanding",
        "reserved_test_events_read": 0,
    }
    report["report_hash"] = content_digest(report)
    write_json(root / "summary.json", report)
    return report
