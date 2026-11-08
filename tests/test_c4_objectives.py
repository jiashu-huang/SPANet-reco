import copy
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spanet")
from spanet_reco.grand.model import ModelOutputs  # noqa: E402
from spanet_reco.training.data import TASKS, PhysicalReader, validate_supervision  # noqa: E402
from spanet_reco.training.objectives import (  # noqa: E402
    Metrics,
    denominators,
    normalized_loss,
    task_sums,
)


def logits(n):
    # Synthetic normalized W-symmetric branch distributions on ten real slots.
    had = torch.full((n, 10, 10, 10), -float("inf"))
    for i in range(10):
        for j in range(10):
            for k in range(10):
                if len({i, j, k}) == 3:
                    had[:, i, j, k] = -math.log(720)
    return ModelOutputs(
        {
            "had_top": had.requires_grad_(),
            "lep_top": torch.full((n, 10), -math.log(10), requires_grad=True),
        },
        {
            "EVENT/w_decay": torch.zeros(n, 2, requires_grad=True),
            "EVENT/extra_b_bin": torch.zeros(n, 5, requires_grad=True),
        },
    )


@pytest.fixture
def batch(c4_data, c4_specification):
    dataset, _, index = c4_data
    # Include unknown count, odd classes, nonzero/zero weights, both W labels,
    # fully matched/unmatched signal and backgrounds.
    return PhysicalReader(dataset, index, c4_specification).read(
        np.array(
            [0, 1, 2, 3, 4, 5, 6, 7, (1 << 32) | 3, (1 << 32) | 4, (2 << 32) | 11], dtype=np.uint64
        )
    )


def test_native_symmetry_factor_and_independent_task_denominators(batch):
    out = logits(len(batch))
    sums = task_sums(out, batch, TASKS)
    means = [float(sums[k].numerator / sums[k].denominator) for k in TASKS]
    np.testing.assert_allclose(means, np.log([360, 10, 2, 5]), atol=1e-6)
    assert sums[TASKS[0]].denominator != sums[TASKS[2]].denominator
    assert sums[TASKS[2]].denominator != sums[TASKS[3]].denominator
    swapped = copy.deepcopy(batch)
    swapped.targets["had_top"][:, [1, 2]] = swapped.targets["had_top"][:, [2, 1]]
    assert torch.equal(
        task_sums(out, swapped, TASKS)["had_top"].numerator, sums["had_top"].numerator
    )
    normalized_loss(sums, TASKS, denominators(batch, TASKS)).backward()
    for name, pred in {**out.assignment_log_probabilities, **out.classification_logits}.items():
        assert torch.isfinite(pred.grad).all()
        assert (pred.grad[~batch.masks[name]] == 0).all()


@pytest.mark.parametrize("empty", ["all", "assignments", "count"])
def test_empty_tasks_return_connected_zero_without_reading_invalid_targets(batch, empty):
    tasks = TASKS if empty == "all" else TASKS[:2] if empty == "assignments" else TASKS[3:]
    out = logits(len(batch))
    for name in tasks:
        batch.masks[name][:] = False
        batch.targets[name][:] = -1
    sums = task_sums(out, batch, TASKS)
    loss = normalized_loss(sums, TASKS, denominators(batch, TASKS))
    assert torch.isfinite(loss)
    loss.backward()
    for name in tasks:
        assert sums[name].numerator == 0 and sums[name].denominator == 0
        pred = {**out.assignment_log_probabilities, **out.classification_logits}[name]
        assert pred.grad is not None and (pred.grad == 0).all()


def test_microbatch_accumulation_equals_one_effective_batch_gradient(batch):
    # Use a fixed linear classifier to isolate objective normalization from
    # BatchNorm/dropout, whose behavior depends on the microbatch separately.
    x = torch.linspace(-1, 1, len(batch) * 3).reshape(len(batch), 3)
    initial = torch.arange(21, dtype=torch.float32).reshape(3, 7) / 50
    gradients = []
    values = []
    tasks = TASKS[2:]
    den = denominators(batch, tasks)
    for chunks in ((slice(None),), (slice(0, 2), slice(2, 6), slice(6, None))):
        p = initial.clone().requires_grad_()
        total = 0.0
        for slc in chunks:
            prediction = x[slc] @ p
            out = ModelOutputs(
                {}, dict(zip(tasks, (prediction[:, :2], prediction[:, 2:]), strict=True))
            )
            sums = task_sums(out, batch.select(slc), tasks)
            loss = normalized_loss(sums, tasks, den)
            total += float(loss.detach())
            loss.backward()
        gradients.append(p.grad)
        values.append(total)
    torch.testing.assert_close(gradients[0], gradients[1], atol=2e-8, rtol=1e-6)
    assert values[0] == pytest.approx(values[1], abs=1e-8)


@pytest.mark.parametrize(
    "defect", ["negative", "nan", "mask", "odd_invalid", "duplicate", "padding"]
)
def test_invalid_supervision_rejected(batch, defect):
    if defect in ("negative", "nan"):
        batch.weights[TASKS[2]][1] = -1 if defect == "negative" else float("nan")
    elif defect == "mask":
        batch.masks[TASKS[3]][0] = True
    elif defect == "odd_invalid":
        batch.targets[TASKS[3]][1] = 5
    elif defect == "duplicate":
        batch.targets["had_top"][1, 1] = 0
    else:
        batch.targets["had_top"][1, 1] = 9
    with pytest.raises(ValueError):
        validate_supervision(batch)


def test_masked_metrics_merge_sums_not_batch_means(batch):
    out = logits(len(batch))
    tasks = TASKS[2:]
    full = Metrics(tasks)
    full.update(out, batch, task_sums(out, batch, tasks))
    parts = Metrics(tasks)
    for slc in (slice(0, 3), slice(3, None)):
        b = batch.select(slc)
        part = ModelOutputs({}, {k: v[slc] for k, v in out.classification_logits.items()})
        parts.update(part, b, task_sums(part, b, tasks))
    assert full.report() == parts.report()
    for name in tasks:
        report = full.report()[name]
        expected = batch.weights[name][batch.masks[name]].sum()
        assert report["weight_sum"] == expected
        assert report["eligible"] == int(batch.masks[name].sum())
