import copy
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spanet")
from spanet_reco.grand.model import GrandNetwork, paired_controls  # noqa: E402
from spanet_reco.training.checkpoint import (  # noqa: E402
    checkpoint_model,
    load_checkpoint,
    save_checkpoint,
)
from spanet_reco.training.data import PhysicalReader  # noqa: E402
from spanet_reco.training.engine import (  # noqa: E402
    Engine,
    RuntimeConfig,
    optimizer_for,
    seed_everything,
    stage_model,
)
from spanet_reco.training.sampling import StageSampler  # noqa: E402


def make_engine(data, spec, stage=3, mode="joint"):
    dataset, directory, index = data
    seed_everything(101)
    model = GrandNetwork(spec, mode)
    return Engine(
        model,
        PhysicalReader(dataset, index, spec),
        StageSampler(directory, index, stage, 101, effective_batch=16),
        stage,
        101,
        RuntimeConfig(microbatch=4, effective_batch=16),
    )


def assert_state_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_state_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for av, bv in zip(a, b, strict=True):
            assert_state_equal(av, bv)
    else:
        assert a == b


@pytest.mark.parametrize("microsteps", [0, 1, 4])
def test_exact_native_restart_including_optimizer_rng_sampler_and_gradients(
    c4_data, c4_specification, tmp_path, microsteps
):
    engine = make_engine(c4_data, c4_specification)
    engine.update()
    if microsteps:
        engine.begin()
        for _ in range(microsteps):
            engine.microstep()
    save_checkpoint(tmp_path / "checkpoint", engine, purpose="synthetic C4 software test")
    expected_random = (random.random(), float(np.random.random()), torch.rand(3))
    engine.update()
    engine.update()
    expected = copy.deepcopy(engine.state_dict())
    dataset, directory, index = c4_data
    sampler = StageSampler(directory, index, 3, 101, effective_batch=16)
    resumed, record = load_checkpoint(
        tmp_path / "checkpoint", PhysicalReader(dataset, index, c4_specification), sampler
    )
    actual_random = (random.random(), float(np.random.random()), torch.rand(3))
    assert_state_equal(expected_random, actual_random)
    resumed.update()
    resumed.update()
    assert_state_equal(expected, resumed.state_dict())
    assert record["purpose"] == "synthetic C4 software test"


def test_stage_transitions_freezing_parameter_rates_and_paired_controls(c4_data, c4_specification):
    dataset, directory, index = c4_data
    model = stage_model(c4_specification, 0, 101)
    assert not model.classification_decoder.networks
    config = RuntimeConfig(microbatch=4, effective_batch=16)
    for stage in range(3):
        engine = Engine(
            model,
            PhysicalReader(dataset, index, c4_specification),
            StageSampler(directory, index, stage, 101, effective_batch=16),
            stage,
            101,
            config,
        )
        assert not engine.optimizer.state
        before = copy.deepcopy(model.state_dict())
        engine.update()
        assert engine.optimizer.state
        if stage == 2:
            for name, value in before.items():
                if not name.startswith("classification_decoder."):
                    assert torch.equal(value, model.state_dict()[name]), name
            assert any(
                not torch.equal(v, model.state_dict()[k])
                for k, v in before.items()
                if k.startswith("classification_decoder.")
            )
        parent = copy.deepcopy(model.state_dict())
        model = engine.transition(stage + 1)
        for name in ("embedding", "encoder", "branch_decoders"):
            for key, value in model.state_dict().items():
                if key.startswith(name + "."):
                    assert torch.equal(value, parent[key])
        if stage == 1:
            assert model.mode == "frozen_classifier" and model.classification_decoder.networks
    controls = paired_controls(model)
    for mode, arm in controls.items():
        opt, _ = optimizer_for(arm, 3, config)
        assert not opt.state
        for group in opt.param_groups:
            assert group["lr"] == (3e-4 if group["name"] == "heads" else 3e-5)
            assert all(p.requires_grad for p in group["params"])
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in arm.state_dict().items())
        if mode == "frozen_classifier":
            assert len(opt.param_groups) == 1 and opt.param_groups[0]["name"] == "heads"


def test_empty_effective_batch_does_not_decay_weights_or_update_bn(c4_data, c4_specification):
    engine = make_engine(c4_data, c4_specification)
    original = engine.reader.read

    def zero(*args, **kwargs):
        batch = original(*args, **kwargs)
        for values in batch.weights.values():
            values.zero_()
        return batch

    engine.reader.read = zero
    before = copy.deepcopy(engine.model.state_dict())
    report = engine.update()
    assert report["updates"] == 0 and report["skipped_empty"] == 1
    assert not engine.optimizer.state
    assert_state_equal(before, engine.model.state_dict())


def test_checkpoint_rejects_corruption_changed_sampling_and_partial_transfer(
    c4_data, c4_specification, tmp_path
):
    engine = make_engine(c4_data, c4_specification)
    engine.begin()
    engine.microstep()
    save_checkpoint(tmp_path / "checkpoint", engine, purpose="synthetic C4 software test")
    with pytest.raises(ValueError, match="optimizer-boundary"):
        checkpoint_model(tmp_path / "checkpoint")
    with pytest.raises(ValueError, match="pending|completed batch"):
        engine.transition(3)
    with pytest.raises(ValueError, match="preparation failed"):
        save_checkpoint(tmp_path / "checkpoint", engine, purpose="synthetic C4 software test")
    (tmp_path / "checkpoint/rank-0000.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="state file"):
        checkpoint_model(tmp_path / "checkpoint")


@pytest.mark.parametrize("micro,effective,world", [(1, 512, 1), (3, 4, 1), (4, 8, 3), (4, 4, 4)])
def test_invalid_batchnorm_or_distributed_batch_fails(micro, effective, world):
    with pytest.raises(ValueError):
        RuntimeConfig(microbatch=micro, effective_batch=effective).validate(world)
