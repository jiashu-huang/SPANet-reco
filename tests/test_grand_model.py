"""B0 interface regressions; use the isolated C3 environment, no MC required."""

import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("spanet")
from spanet.dataset.types import Source  # noqa: E402
from spanet.options import Options  # noqa: E402

from spanet_reco.grand.artifact import load_model, save_model  # noqa: E402
from spanet_reco.grand.model import GrandNetwork, paired_controls  # noqa: E402
from spanet_reco.grand.schema import (  # noqa: E402
    C2_CHECKPOINT_SHA256,
    CLASS_COUNTS,
    UPSTREAM_COMMIT,
    upstream_fingerprint,
    wrapper_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def specification():
    # Synthetic schema fixture only; production uses specification_from_c2,
    # which verifies the actual C2 certificate, manifest and normalization.
    torch.set_num_threads(1)
    config = ROOT / "configs/grand-network"
    c2 = json.loads((config / "c2-dataset.json").read_text())
    outputs = yaml.safe_load((config / "b0-native-joint.outputs.yaml").read_text())
    definition = {
        "INPUTS": {
            kind: {
                name: {
                    channel: "false"
                    for feature in c2[key]
                    for channel in (feature, feature + "_valid")
                }
            }
            for kind, name, key in (
                ("SEQUENTIAL", "Jets", "jet_features"),
                ("GLOBAL", "Event", "event_features"),
            )
        },
        **outputs,
    }
    event_yaml = yaml.safe_dump(definition, sort_keys=False)
    options = Options()
    vars(options).update(json.loads((config / "b0-native-joint.options.json").read_text()))
    return {
        "format": "grand-network-model-v1",
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_python_sha256": upstream_fingerprint(),
        "wrapper_python_sha256": wrapper_fingerprint(),
        "input_format": "c2-standardized-observables-v1",
        "max_jets": 10,
        "jet_features": c2["jet_features"],
        "event_features": c2["event_features"],
        "class_counts": CLASS_COUNTS.copy(),
        "w_decay_classes": ["TT2Q", "TTCB"],
        "extra_b_classes": c2["extra_b_classes"],
        "event_yaml": event_yaml,
        "options": vars(options),
        "normalization": {"fit_split": "train"},
        "provenance": {
            "c2_checkpoint_sha256": C2_CHECKPOINT_SHA256,
            "event-joint.yaml": hashlib.sha256(event_yaml.encode()).hexdigest(),
            "synthetic_unit_test": True,
        },
    }


@pytest.fixture
def observables():
    torch.manual_seed(17)
    jets = torch.randn(4, 10, 36)
    jets[..., 1::2] = 1
    mask = torch.arange(10)[None] < torch.tensor([4, 6, 9, 10])[:, None]
    jets[~mask] = 0
    event = torch.randn(4, 1, 30)
    event[..., 1::2] = 1
    return {"Jets": Source(jets, mask), "Event": Source(event, torch.ones(4, 1, dtype=torch.bool))}


def test_model_creation_does_not_read_events_or_infer_vocabulary(specification, observables):
    with patch("h5py.File", side_effect=AssertionError("Unexpected event file")):
        model = GrandNetwork(specification).eval()
        result = model.predict_observables(observables)
    assert result["classification_probabilities"]["EVENT/w_decay"].shape == (4, 2)
    assert result["classification_probabilities"]["EVENT/extra_b_bin"].shape == (4, 5)
    assert "detections" not in result


@pytest.mark.parametrize(
    "defect", ["truth", "fewer_jets", "nonfinite", "dtype", "flags", "missing"]
)
def test_inference_rejects_invalid_observables(specification, observables, defect):
    model = GrandNetwork(specification).eval()
    if defect == "truth":
        observables["GenWDecay"] = torch.ones(4)
    elif defect == "fewer_jets":
        observables["Jets"].mask[0, 3] = False
    elif defect == "nonfinite":
        observables["Jets"].data[0, 0, 0] = float("inf")
    elif defect == "dtype":
        observables["Jets"] = Source(observables["Jets"].data.double(), observables["Jets"].mask)
    elif defect == "flags":
        observables["Jets"].data[0, 0, 1] = 0.5
    elif defect == "missing":
        observables["Jets"].data[0, 0, 1] = 0
        observables["Jets"].data[0, 0, 0] = 10
    with pytest.raises(ValueError):
        model.predict_observables(observables)


@pytest.mark.parametrize(
    "defect",
    [
        "classes",
        "architecture",
        "normalization",
        "upstream",
        "wrapper",
        "source_order",
        "branch_order",
    ],
)
def test_changed_contract_fails(specification, defect):
    spec = copy.deepcopy(specification)
    if defect == "classes":
        spec["class_counts"]["EVENT/extra_b_bin"] = 3
    elif defect == "architecture":
        spec["options"]["hidden_dim"] = 128
    elif defect == "normalization":
        spec["normalization"]["fit_split"] = "validation"
    elif defect == "upstream":
        spec["upstream_python_sha256"] = "0" * 64
    elif defect == "wrapper":
        spec["wrapper_python_sha256"] = "0" * 64
    elif defect in ("source_order", "branch_order"):
        event = yaml.safe_load(spec["event_yaml"])
        field = "INPUTS" if defect == "source_order" else "EVENT"
        event[field] = dict(reversed(list(event[field].items())))
        spec["event_yaml"] = yaml.safe_dump(event, sort_keys=False)
        spec["provenance"]["event-joint.yaml"] = hashlib.sha256(
            spec["event_yaml"].encode()
        ).hexdigest()
    with pytest.raises(ValueError):
        GrandNetwork(spec)


def test_freezing_survives_train_call_and_preserves_rng(specification):
    original = GrandNetwork(specification)
    rng = torch.random.get_rng_state().clone()
    controls = paired_controls(original)
    assert torch.equal(rng, torch.random.get_rng_state())
    frozen = controls["frozen_classifier"].train()
    assert not frozen.embedding.training and not frozen.encoder.training
    assert frozen.classification_decoder.training
    assert all(
        name.startswith("classification_decoder.")
        for name, param in frozen.named_parameters()
        if param.requires_grad
    )
    assert not controls["reconstruction_only"].classification_decoder.networks
    assert all(
        not parameter.requires_grad
        for parameter in controls["classifier_only"].branch_decoders.parameters()
    )


@pytest.mark.parametrize("part", ["weights.pt", "specification.json", "manifest.json"])
def test_corrupt_model_rejected_before_loading(specification, tmp_path, part):
    model = GrandNetwork(specification).eval()
    directory = tmp_path / "model"
    save_model(directory, model, seed=101, evidence={"synthetic_unit_test": True})
    if part == "weights.pt":
        with (directory / part).open("ab") as file:
            file.write(b"corrupt")
    else:
        record = json.loads((directory / part).read_text())
        record["unexpected_change"] = True
        (directory / part).write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Changed model"):
        load_model(directory)


def test_runtime_mismatch_rejected(specification, tmp_path):
    directory = tmp_path / "model"
    save_model(
        directory, GrandNetwork(specification), seed=101, evidence={"synthetic_unit_test": True}
    )
    with patch("spanet_reco.grand.artifact.runtime_versions", return_value={"python": "different"}):
        with pytest.raises(ValueError, match="Runtime differs"):
            load_model(directory)
