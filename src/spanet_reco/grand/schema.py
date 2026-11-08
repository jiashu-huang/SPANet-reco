"""Build a model from the frozen schema, without opening any event dataset."""

from __future__ import annotations

import copy
import hashlib
import subprocess
import tempfile
from collections import OrderedDict
from pathlib import Path

import spanet
import torch
import yaml
from spanet.dataset.event_info import EventInfo
from spanet.options import Options

from spanet_reco.c2.common import content_digest, digest, read_json

UPSTREAM_COMMIT = "46c68051fbc6178b932b8eec562c792886769511"
C2_CHECKPOINT_SHA256 = "841ad0dde17300be5532b1f86ebe81fab1bc78b688ab2b551e7139c9dbb25dad"
CLASS_COUNTS = {"EVENT/w_decay": 2, "EVENT/extra_b_bin": 5}
MODES = ("joint", "reconstruction_only", "classifier_only", "frozen_classifier")


def upstream_fingerprint() -> str:
    root = Path(spanet.__file__).resolve().parent
    return content_digest(
        {str(path.relative_to(root)): digest(path) for path in sorted(root.rglob("*.py"))}
    )


def wrapper_fingerprint() -> str:
    root = Path(__file__).resolve().parent
    return content_digest({path.name: digest(path) for path in sorted(root.glob("*.py"))})


def verify_c2(directory: Path) -> dict:
    """Check the C2 certificate and small evidence files, not all 57 GB again."""
    directory = Path(directory)
    if digest(directory / "checkpoint.json") != C2_CHECKPOINT_SHA256:
        raise ValueError("C3 requires the frozen, complete C2 checkpoint")
    checkpoint = read_json(directory / "checkpoint.json")
    if checkpoint["state"] != "complete" or checkpoint["scope"] != "full":
        raise ValueError("C2 is incomplete")
    for name, expected in checkpoint["evidence"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"C2 evidence changed: {name}")
    return checkpoint


def specification_from_c2(directory: Path, options_file: Path) -> dict:
    directory = Path(directory)
    checkpoint = verify_c2(directory)
    root = Path(spanet.__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError("The SPANet source must be at the pinned revision")
    subprocess.run(
        ["git", "-C", str(root), "diff", "--exit-code", "HEAD", "--", "spanet"],
        check=True,
        capture_output=True,
    )
    manifest = read_json(directory / "manifest.json")
    options = Options()
    overrides = read_json(options_file)
    for name, value in overrides.items():
        if not hasattr(options, name):
            raise ValueError(f"Unknown native option: {name}")
        setattr(options, name, value)
    # These fields describe model construction, never an authorized training run.
    options.num_gpu = 0
    options.num_dataloader_workers = 0
    options.batch_size = 64
    spec = {
        "format": "grand-network-model-v1",
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_python_sha256": upstream_fingerprint(),
        "wrapper_python_sha256": wrapper_fingerprint(),
        "input_format": "c2-standardized-observables-v1",
        "max_jets": manifest["contract"]["max_jets"],
        "jet_features": manifest["contract"]["jet_features"],
        "event_features": manifest["contract"]["event_features"],
        "class_counts": CLASS_COUNTS.copy(),
        "w_decay_classes": ["TT2Q", "TTCB"],
        "extra_b_classes": manifest["contract"]["extra_b_classes"],
        "event_yaml": (directory / "event-joint.yaml").read_text(),
        "options": vars(options).copy(),
        # Preserve the actual normalization, not only a path to another machine.
        "normalization": read_json(directory / "normalization.json"),
        "provenance": {
            "c2_checkpoint_sha256": C2_CHECKPOINT_SHA256,
            **{
                name: checkpoint["evidence"][name]
                for name in (
                    "manifest.json",
                    "normalization.json",
                    "completion.json",
                    "event-joint.yaml",
                )
            },
            "b0_options_sha256": digest(options_file),
        },
    }
    validate_specification(spec)
    return spec


def validate_specification(spec: dict) -> None:
    if spec["format"] != "grand-network-model-v1" or spec["upstream_commit"] != UPSTREAM_COMMIT:
        raise ValueError("Unsupported model specification or upstream revision")
    if spec["upstream_python_sha256"] != upstream_fingerprint():
        raise ValueError("Installed SPANet source differs from the model artifact")
    if spec["wrapper_python_sha256"] != wrapper_fingerprint():
        raise ValueError("Installed B0 wrapper differs from the model artifact")
    if spec["input_format"] != "c2-standardized-observables-v1" or spec["max_jets"] != 10:
        raise ValueError("Unexpected input contract")
    if spec["class_counts"] != CLASS_COUNTS:
        raise ValueError("B0 requires exactly two W logits and five count logits")
    if spec["w_decay_classes"] != ["TT2Q", "TTCB"] or spec["extra_b_classes"] != [
        "0",
        "1",
        "2",
        "3",
        ">=4",
    ]:
        raise ValueError("Changed truth vocabulary")
    definition = yaml.safe_load(spec["event_yaml"])
    if set(definition) != {"INPUTS", "EVENT", "PERMUTATIONS", "CLASSIFICATIONS"}:
        raise ValueError("Unexpected native event definition")
    if definition["EVENT"] != {
        "had_top": [{"b": "Jets"}, {"q1": "Jets"}, {"q2": "Jets"}],
        "lep_top": [{"b": "Jets"}],
    } or definition["PERMUTATIONS"] != {"had_top": [["q1", "q2"]]}:
        raise ValueError("Changed assignment roles or W symmetry")
    if definition["CLASSIFICATIONS"] != {"EVENT": ["w_decay", "extra_b_bin"]}:
        raise ValueError("Classifiers must use the shared event embedding")
    if list(definition["INPUTS"]) != ["SEQUENTIAL", "GLOBAL"] or list(definition["EVENT"]) != [
        "had_top",
        "lep_top",
    ]:
        raise ValueError("Native input-source or assignment-branch order changed")
    expected = {}
    for kind, name, key, size in (
        ("SEQUENTIAL", "Jets", "jet_features", 18),
        ("GLOBAL", "Event", "event_features", 15),
    ):
        if len(spec[key]) != size or len(set(spec[key])) != size:
            raise ValueError("Unexpected feature count")
        expected[kind] = {
            name: {
                channel: "false"
                for feature in spec[key]
                for channel in (feature, feature + "_valid")
            }
        }
    # Mapping order defines channel order as well as the names.
    if definition["INPUTS"] != expected or any(
        list(definition["INPUTS"][kind][name]) != list(values)
        for kind, sources in expected.items()
        for name, values in sources.items()
    ):
        raise ValueError("Input allowlist, order or normalization flags changed")
    event_sha = hashlib.sha256(spec["event_yaml"].encode()).hexdigest()
    if event_sha != spec["provenance"]["event-joint.yaml"]:
        raise ValueError("Event definition provenance mismatch")
    if spec["provenance"]["c2_checkpoint_sha256"] != C2_CHECKPOINT_SHA256:
        raise ValueError("Model is not bound to the frozen C2 checkpoint")
    if spec["normalization"]["fit_split"] != "train":
        raise ValueError("Normalization must have been fitted on training events")
    options = spec["options"]
    for name in ("training_file", "validation_file", "testing_file", "event_info_file"):
        if options[name]:
            raise ValueError("Model specification must not depend on dataset paths")
    for name in ("balance_particles", "balance_jets", "balance_classifications"):
        if options[name]:
            raise ValueError("Native data-derived balancing is disabled")
    for name, expected in {
        "hidden_dim": 64,
        "num_encoder_layers": 3,
        "num_attention_heads": 4,
        "num_classification_layers": 2,
        "dropout": 0.1,
        "partial_events": True,
        "normalize_features": True,
        "mask_sequence_vectors": True,
        "assignment_loss_scale": 1.0,
        "classification_loss_scale": 1.0,
        "detection_loss_scale": 0.0,
        "regression_loss_scale": 0.0,
        "kl_loss_scale": 0.0,
    }.items():
        if options[name] != expected:
            raise ValueError(f"Changed B0 architecture/objective setting: {name}")


class NativeMetadata:
    """Only the metadata needed by native layers; contains no synthetic events.

    In particular, the class vocabulary is declared, never inferred from a
    selected batch's maximum label. C2 has already standardized the values.
    """

    def __init__(self, spec: dict, classifications: bool):
        validate_specification(spec)
        with tempfile.TemporaryDirectory(prefix="spanet-c3-schema-") as temporary:
            path = Path(temporary) / "event.yaml"
            path.write_text(spec["event_yaml"])
            self.event_info = EventInfo.read_from_yaml(str(path))
        # ClassificationDecoder only uses the keys and whether the value is None.
        self.classifications = OrderedDict((name, True) for name in CLASS_COUNTS if classifications)
        self.class_counts = copy.deepcopy(spec["class_counts"]) if classifications else {}

    def compute_classification_class_counts(self):
        return self.class_counts.copy()

    def compute_source_statistics(self):
        return (
            {
                name: torch.zeros(self.event_info.num_features(name))
                for name in self.event_info.input_names
            },
            {
                name: torch.ones(self.event_info.num_features(name))
                for name in self.event_info.input_names
            },
        )
