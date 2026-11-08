import copy
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spanet")
from spanet_reco.grand.model import GrandNetwork  # noqa: E402
from spanet_reco.training.checkpoint import checkpoint_model, save_checkpoint  # noqa: E402
from spanet_reco.training.data import PhysicalReader  # noqa: E402
from spanet_reco.training.engine import Engine, RuntimeConfig, seed_everything  # noqa: E402
from spanet_reco.training.evaluation import evaluate  # noqa: E402
from spanet_reco.training.sampling import StageSampler  # noqa: E402


def test_validation_is_per_source_masked_and_does_not_update_model(c4_data, c4_specification):
    dataset, _, index = c4_data
    model = GrandNetwork(c4_specification).train()
    before = copy.deepcopy(model.state_dict())
    reader = PhysicalReader(dataset, index, c4_specification)
    report = evaluate(model, reader, batch_size=7)
    assert report["split"] == "validation" and model.training
    assert set(report["sources"]) == {"TT2Q", "TTCB", "TTBB"}
    for source, n in [("TT2Q", 24), ("TTCB", 27), ("TTBB", 30)]:
        row = report["sources"][source]
        assert row["EVENT/w_decay"]["eligible"] == n
        assert row["EVENT/extra_b_bin"]["eligible"] == n - (n + 5) // 6
        assert row["full_assignment"]["eligible"] == n * 2 // 3
        assert row["EVENT/w_decay"]["loss"] >= 0
    for name, value in before.items():
        assert torch.equal(value, model.state_dict()[name])


def test_training_checkpoint_inference_needs_only_observables(c4_data, c4_specification, tmp_path):
    dataset, directory, index = c4_data
    seed_everything(101)
    reader = PhysicalReader(dataset, index, c4_specification)
    sampler = StageSampler(directory, index, 3, 101, effective_batch=16)
    engine = Engine(
        GrandNetwork(c4_specification),
        reader,
        sampler,
        3,
        101,
        RuntimeConfig(microbatch=4, effective_batch=16),
    )
    engine.update()
    record = save_checkpoint(
        tmp_path / "model", engine, purpose="synthetic C4 inference regression"
    )
    inputs = reader.read(np.array([1, 2, 3, 4], dtype=np.uint64)).inputs
    engine.model.eval()
    expected = engine.model.predict_observables(inputs)
    with patch(
        "h5py.File", side_effect=AssertionError("Inference must not read truth or data files")
    ):
        model, _ = checkpoint_model(tmp_path / "model")
        actual = model.predict_observables(inputs)
    assert actual["model_hash"] == record["checkpoint_hash"]
    for name, value in expected["classification_probabilities"].items():
        assert torch.equal(value, actual["classification_probabilities"][name])
    for name, value in expected["hard_assignment"].items():
        np.testing.assert_array_equal(value, actual["hard_assignment"][name])
    engine.begin()
    assert engine.model.artifact_hash is None
