"""W-pair and full-assignment accuracy of a stage-1 model on one evaluation set."""

from __future__ import annotations

import numpy as np
import torch
from spanet.network.prediction_selection import extract_predictions

from spanet_reco.training.data import TASKS
from spanet_reco.training.objectives import task_sums

QUANTITIES = ("w_pair", "had_top_b", "lep_top_b", "had_top", "full_assignment")


def correctness(predicted_had, predicted_lep, target_had, target_lep) -> dict[str, np.ndarray]:
    """Per-event booleans. The W pair is unordered; its two jets may come in either order."""
    w_pair = (np.sort(predicted_had[:, 1:3], axis=1) == np.sort(target_had[:, 1:3], axis=1)).all(1)
    had_b = predicted_had[:, 0] == target_had[:, 0]
    lep_b = predicted_lep[:, 0] == target_lep[:, 0]
    return {
        "w_pair": w_pair,
        "had_top_b": had_b,
        "lep_top_b": lep_b,
        "had_top": w_pair & had_b,
        "full_assignment": w_pair & had_b & lep_b,
    }


@torch.no_grad()
def evaluate_set(model, data, name, *, device="cpu", batch_size=2048, max_rows=None):
    """Weighted (the set's stored weights, mean 1) and unweighted results, in float32."""
    was_training = model.training
    model.eval()
    weight_sum, events = 0.0, 0
    correct = {q: [0.0, 0] for q in QUANTITIES}
    loss = {task: 0.0 for task in TASKS[:2]}
    try:
        references = data.references(name, 0, max_rows)
        for start in range(0, len(references), batch_size):
            batch = data.read(references[start : start + batch_size], split="validation").to(device)
            outputs = model(model.validate_observables(batch.inputs))
            sums = task_sums(outputs, batch, TASKS[:2])
            for task in TASKS[:2]:
                loss[task] += float(sums[task].numerator)
            arrays = [
                outputs.assignment_log_probabilities[task].float().cpu().numpy()
                for task in TASKS[:2]
            ]
            had, lep = extract_predictions(arrays)
            weight = batch.weights["had_top"].double().cpu().numpy()
            good = correctness(
                had, lep, batch.targets["had_top"].cpu().numpy(), batch.targets["lep_top"].cpu().numpy()
            )
            for quantity, flags in good.items():
                correct[quantity][0] += float(weight[flags].sum())
                correct[quantity][1] += int(flags.sum())
            weight_sum += float(weight.sum())
            events += len(weight)
    finally:
        model.train(was_training)
    return {
        "set": name,
        "events": events,
        "weight_sum": weight_sum,
        "loss": {task: value / weight_sum for task, value in loss.items()},
        "accuracy": {q: value[0] / weight_sum for q, value in correct.items()},
        "accuracy_unweighted": {q: value[1] / events for q, value in correct.items()},
    }
