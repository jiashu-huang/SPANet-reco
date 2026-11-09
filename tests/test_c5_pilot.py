import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spanet")
from spanet_reco.c2.common import content_digest, write_json  # noqa: E402
from spanet_reco.grand.model import GrandNetwork  # noqa: E402
from spanet_reco.pilot.checks import gradient_oracle  # noqa: E402
from spanet_reco.pilot.data import (  # noqa: E402
    ReplaySampler,
    load_plan,
    prepare,
    validation_references,
)
from spanet_reco.pilot.runtime import (  # noqa: E402
    assert_equal,
    configure_gpu,
    evaluate_references,
)
from spanet_reco.training.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from spanet_reco.training.data import PhysicalReader  # noqa: E402
from spanet_reco.training.engine import Engine, RuntimeConfig, seed_everything  # noqa: E402
from spanet_reco.training.sampling import SAMPLING_POLICY  # noqa: E402


def test_validation_sample_is_unique_reproducible_and_source_split_bound(c4_data):
    _, _, index = c4_data
    refs = validation_references(index, "TTBB", 17, 101)
    assert len(set(refs)) == len(refs) == 17
    assert np.array_equal(refs, validation_references(index, "TTBB", 17, 101))
    assert not np.array_equal(refs, validation_references(index, "TTBB", 17, 202))
    for ref in refs:
        sid = int(ref) >> 32
        shard = index["definition"]["catalog"]["shards"][sid]
        assert shard["split"] == "validation" and shard["sample"] == "TTBB"
    assert len(validation_references(index, "TTBB", 200, 101)) == 30


def test_preparation_keeps_test_files_out_and_rejects_tampering(
    c4_data, c4_specification, tmp_path, monkeypatch
):
    dataset, index_dir, index = c4_data
    monkeypatch.setattr("spanet_reco.pilot.data.verify_c2", lambda _: {"evidence": {}})
    spec = tmp_path / "specification.json"
    write_json(spec, c4_specification)
    output = tmp_path / "pilot"
    plan = prepare(dataset, index_dir, spec, output, tiny_per_source=4, val_count=11)
    assert len(plan["tiny_training_references"]) == 12
    loaded, _ = load_plan(output, index)
    assert loaded == plan
    assert loaded["sampling_policy"] == SAMPLING_POLICY
    for field, value in (
        ("format", "grand-network-c5-plan-v1"),
        ("sampling_policy", None),
        ("sampling_policy", "equal-four-strata"),
        ("pool_counts", {}),
    ):
        altered = {**plan, field: value}
        altered["plan_hash"] = content_digest(
            {k: v for k, v in altered.items() if k != "plan_hash"}
        )
        write_json(output / "plan.json", altered)
        with pytest.raises(ValueError, match="Changed C5.*sampling policy"):
            load_plan(output, index)
    write_json(output / "plan.json", plan)
    files = (output / "c2-transfer.list").read_text().splitlines()
    assert not any("test" in name for name in files)
    assert len([f for f in files if f.endswith(".h5")]) == 6
    reader = PhysicalReader(dataset, index, c4_specification)
    batch = reader.read(np.asarray(plan["tiny_training_references"], dtype=np.uint64))
    assert all(mask.all() for mask in batch.masks.values())
    assert all((weight > 0).all() for weight in batch.weights.values())
    wrong_source = copy.deepcopy(plan)
    wrong_source["validation_references"]["TT2Q"] = plan["validation_references"]["TTBB"]
    wrong_source["plan_hash"] = content_digest(
        {k: v for k, v in wrong_source.items() if k != "plan_hash"}
    )
    write_json(output / "plan.json", wrong_source)
    with pytest.raises(ValueError, match="another source"):
        load_plan(output, index)
    plan["tiny_training_references"][0] = 6 << 32  # Test shard, even after re-signing.
    plan["plan_hash"] = content_digest({k: v for k, v in plan.items() if k != "plan_hash"})
    write_json(output / "plan.json", plan)
    with pytest.raises(ValueError, match="protected split"):
        load_plan(output, index)
    plan["seed"] = 303
    write_json(output / "plan.json", plan)
    with pytest.raises(ValueError, match="Changed C5"):
        load_plan(output, index)
    with pytest.raises(FileExistsError):
        prepare(dataset, index_dir, spec, output)


def test_replay_restart_and_changed_population_rejection():
    sampler = ReplaySampler(np.arange(12, dtype=np.uint64), "index")
    sampler.next_batch()
    state = sampler.state_dict()
    expected = sampler.next_batch()
    other = ReplaySampler(np.arange(12, dtype=np.uint64), "index")
    other.load_state_dict(state)
    assert np.array_equal(expected, other.next_batch())
    changed = ReplaySampler(np.arange(12, dtype=np.uint64) + 1, "index")
    with pytest.raises(ValueError, match="population"):
        changed.load_state_dict(state)


def test_cached_fixed_validation_matches_physical_reader_and_preserves_model(
    c4_data, c4_specification
):
    dataset, _, index = c4_data
    refs = validation_references(index, "TT2Q", 13, 101)
    reader = PhysicalReader(dataset, index, c4_specification)
    batch = reader.read(refs, split="validation")
    model = GrandNetwork(c4_specification)
    before = copy.deepcopy(model.state_dict())
    expected = evaluate_references(
        model, reader, refs, split="validation", device="cpu", batch_size=5
    )
    actual = evaluate_references(
        model, reader, refs, split="validation", device="cpu", batch_size=5, cached_batch=batch
    )
    assert_equal(expected, actual)
    assert_equal(before, model.state_dict())
    assert model.training
    with pytest.raises(ValueError, match="Cached validation"):
        evaluate_references(
            model, reader, refs[::-1], split="validation", device="cpu", cached_batch=batch
        )


def test_replay_uses_native_checkpoint_for_exact_synthetic_cpu_restart(
    c4_data, c4_specification, tmp_path
):
    dataset, _, index = c4_data
    refs = np.arange(12, dtype=np.uint64)
    reader = PhysicalReader(dataset, index, c4_specification)
    seed_everything(101)
    engine = Engine(
        GrandNetwork(c4_specification),
        reader,
        ReplaySampler(refs, index["index_hash"]),
        3,
        101,
        RuntimeConfig(microbatch=4, effective_batch=12),
    )
    engine.update()
    engine.begin()
    engine.microstep()
    save_checkpoint(tmp_path / "saved", engine, purpose="Synthetic C5 replay software test")
    engine.update()
    expected = copy.deepcopy(engine.state_dict())
    resumed, _ = load_checkpoint(
        tmp_path / "saved", reader, ReplaySampler(refs, index["index_hash"])
    )
    resumed.update()
    assert_equal(expected, resumed.state_dict())


def test_masked_gpu_oracle_algebra_on_synthetic_cpu_data(c4_data, c4_specification):
    dataset, _, index = c4_data
    reader = PhysicalReader(dataset, index, c4_specification)
    result = gradient_oracle(reader, list(range(12)), "cpu")
    assert result["maximum_absolute_gradient_difference"] == 0


def test_gpu_experiments_require_slurm(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="Oscar Slurm"):
        configure_gpu()


def test_exact_comparison_detects_nested_tensor_and_array_differences():
    first = {"items": [torch.arange(3), np.arange(2)]}
    assert_equal(first, copy.deepcopy(first))
    changed = copy.deepcopy(first)
    changed["items"][0][0] = -1
    with pytest.raises(AssertionError, match="state/items/0"):
        assert_equal(first, changed)
    changed = copy.deepcopy(first)
    changed["items"][1][0] = -1
    with pytest.raises(AssertionError, match="state/items/1"):
        assert_equal(first, changed)
    with pytest.raises(AssertionError):
        assert_equal(torch.ones(2), torch.ones(2, dtype=torch.float64))
