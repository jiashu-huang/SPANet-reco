"""Independent native objectives; numerator/denominator statistics never batch means."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
from spanet.network.prediction_selection import extract_predictions
from spanet.network.utilities.divergence_losses import assignment_cross_entropy_loss
from torch.nn import functional as F

from .data import TASKS, validate_supervision


def active_tasks(mode):
    if mode == "reconstruction_only":
        return TASKS[:2]
    if mode in ("classifier_only", "frozen_classifier"):
        return TASKS[2:]
    if mode == "joint":
        return TASKS
    raise ValueError("Unknown training mode")


def distributed_sum(values):
    result = values.detach().clone()
    if dist.is_initialized():
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result


def denominators(batch, tasks):
    validate_supervision(batch)
    return torch.stack([batch.weights[k][batch.masks[k]].double().sum() for k in tasks])


@dataclass
class TaskSums:
    numerator: torch.Tensor
    denominator: torch.Tensor
    eligible: int


def task_sums(outputs, batch, tasks):
    validate_supervision(batch)
    result = {}
    for name in tasks:
        pred = (
            outputs.assignment_log_probabilities
            if name in TASKS[:2]
            else outputs.classification_logits
        )[name].float()
        mask, weight, target = batch.masks[name], batch.weights[name], batch.targets[name]
        selected = mask & (weight > 0)
        pred = pred[selected]
        target = target[selected]
        w = weight[selected].double()
        if len(w) == 0:
            # An empty sum does not read masked -inf assignment cells.
            numerator = pred.reshape(-1)[:0].sum().double()
        else:
            if name in TASKS[:2]:
                # Native SPANet sums the q1/q2 symmetry orbit by multiplying the
                # ordered probability by two. No top-level branch interchange.
                symmetry = 2 if name == "had_top" else 1
                loss = assignment_cross_entropy_loss(
                    pred + math.log(symmetry),
                    target,
                    torch.ones_like(w, dtype=torch.bool),
                    torch.ones_like(w, dtype=torch.float32),
                    0.0,
                ).reshape(-1)
            else:
                loss = F.cross_entropy(pred, target, reduction="none")
            if not torch.isfinite(loss).all():
                raise ValueError(f"Nonfinite eligible loss: {name}")
            numerator = (loss.double() * w).sum()
        if not torch.isfinite(numerator):
            raise ValueError(f"Nonfinite weighted loss sum: {name}")
        result[name] = TaskSums(numerator, w.sum(), int(selected.sum()))
    return result


def normalized_loss(sums, tasks, global_denominators):
    """Local contribution; SUM parameter gradients across ranks after accumulation."""
    if global_denominators.shape != (len(tasks),) or not torch.isfinite(global_denominators).all():
        raise ValueError("Invalid global task denominators")
    parts = []
    for i, name in enumerate(tasks):
        denom = global_denominators[i]
        if denom < 0:
            raise ValueError("Negative task denominator")
        if denom == 0 and sums[name].denominator > 0:
            raise ValueError("A locally populated task cannot have zero global denominator")
        parts.append(sums[name].numerator / (denom if denom > 0 else 1))
    # Keep absent tasks as zero in the fixed stage objective; do not renormalize
    # over only populated heads. Stage3 joint is exactly the specified /4.
    return torch.stack(parts).sum() / len(tasks)


class Metrics:
    """Merge raw weighted counts, loss sums and denominators, including across ranks."""

    def __init__(self, tasks):
        self.tasks = tuple(tasks)
        self.sums = torch.zeros(len(tasks) + 1, 4, dtype=torch.float64)

    @torch.no_grad()
    def update(self, outputs, batch, sums):
        hard = None
        if any(name in TASKS[:2] for name in self.tasks):
            arrays = [
                outputs.assignment_log_probabilities[k].detach().float().cpu().numpy()
                for k in TASKS[:2]
            ]
            hard = extract_predictions(arrays)
        correctness = {}
        for i, name in enumerate(self.tasks):
            mask = batch.masks[name]
            w = batch.weights[name]
            if name in TASKS[:2]:
                branch = 0 if name == "had_top" else 1
                prediction = torch.from_numpy(hard[branch].copy()).to(mask.device)
                target = batch.targets[name]
                if branch == 0:
                    good = (prediction[:, 0] == target[:, 0]) & (
                        prediction[:, 1:].sort(1).values == target[:, 1:].sort(1).values
                    ).all(1)
                else:
                    good = (prediction == target).all(1)
                correctness[name] = good
            else:
                good = outputs.classification_logits[name].argmax(1) == batch.targets[name]
            self.sums[i] += torch.tensor(
                [
                    float(sums[name].numerator.detach()),
                    float(sums[name].denominator),
                    float(w[mask & good].double().sum()),
                    int(mask.sum()),
                ],
                dtype=torch.float64,
            )
        if hard is not None:
            mask = batch.masks["had_top"] & batch.masks["lep_top"]
            good = correctness["had_top"] & correctness["lep_top"]
            w = batch.weights["had_top"]
            self.sums[-1] += torch.tensor(
                [
                    0,
                    float(w[mask].double().sum()),
                    float(w[mask & good].double().sum()),
                    int(mask.sum()),
                ],
                dtype=torch.float64,
            )

    def report(self, *, device="cpu", distributed=True):
        values = self.sums.to(device)
        if distributed:
            values = distributed_sum(values)
        result = {}
        for name, row in zip((*self.tasks, "full_assignment"), values.cpu().tolist(), strict=True):
            numerator, denominator, correct, eligible = row
            result[name] = {
                "loss_sum": numerator,
                "weight_sum": denominator,
                "correct_weight_sum": correct,
                "eligible": int(eligible),
                "loss": numerator / denominator
                if denominator and name != "full_assignment"
                else None,
                "accuracy": correct / denominator if denominator else None,
            }
        return result
