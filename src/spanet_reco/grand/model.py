"""Native SPANet modules, without its dataset-loading/trainer side effects."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from spanet.network.layers.branch_decoder import BranchDecoder
from spanet.network.layers.classification_decoder import ClassificationDecoder
from spanet.network.layers.embedding import MultiInputVectorEmbedding
from spanet.network.layers.vector_encoder import JetEncoder
from spanet.network.prediction_selection import extract_predictions
from spanet.options import Options
from torch import Tensor, nn

from .schema import MODES, NativeMetadata


@dataclass
class ModelOutputs:
    assignment_log_probabilities: dict[str, Tensor]
    classification_logits: dict[str, Tensor]


class GrandNetwork(nn.Module):
    """B0 and its controls, with the same native shared encoder and event heads.

    Inputs have already received the C2 transforms/standardization. Assignment
    branches return native ordered-tensor log probabilities, symmetric in q1/q2.
    No detection scores or reconstruction-derived classifier inputs are exposed.
    Training objectives and effective-batch reductions belong to C4.
    """

    def __init__(self, specification: dict, mode: str = "joint"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown control: {mode}")
        self.specification = copy.deepcopy(specification)
        self.mode = mode
        self.artifact_hash = None
        metadata = NativeMetadata(specification, classifications=mode != "reconstruction_only")
        options = Options()
        vars(options).update(specification["options"])
        self.options = options
        self.input_names = tuple(metadata.event_info.input_names)
        self.assignment_names = tuple(metadata.event_info.product_symmetries)
        # Preserve native initialization order, including its unused detectors.
        self.embedding = MultiInputVectorEmbedding(options, metadata)
        self.encoder = JetEncoder(options)
        self.branch_decoders = nn.ModuleList(
            [
                BranchDecoder(
                    options,
                    name,
                    metadata.event_info.product_particles[name].names,
                    symmetry,
                    True,
                )
                for name, symmetry in metadata.event_info.product_symmetries.items()
            ]
        )
        self.classification_decoder = ClassificationDecoder(options, metadata)
        # Zero detection loss alone does not stop native detector BN updates.
        # Keep these unused modules fixed and never present them as quality scores.
        for branch in self.branch_decoders:
            branch.detection_classifier.requires_grad_(False)
        if mode in ("classifier_only", "frozen_classifier"):
            self.branch_decoders.requires_grad_(False)
        if mode == "frozen_classifier":
            self.embedding.requires_grad_(False)
            self.encoder.requires_grad_(False)
        self.train(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.mode == "frozen_classifier":
            # Freezing includes dropout and all running normalization state.
            self.embedding.eval()
            self.encoder.eval()
        if self.mode in ("classifier_only", "frozen_classifier"):
            self.branch_decoders.eval()
        for branch in self.branch_decoders:
            branch.detection_classifier.eval()
        return self

    def forward(self, sources, *, reconstruct: bool | None = None) -> ModelOutputs:
        if reconstruct is None:
            reconstruct = self.mode in ("joint", "reconstruction_only")
        embeddings, padding, sequence, global_mask = self.embedding(sources)
        hidden, event_vector = self.encoder(embeddings, padding, sequence)
        assignments = {}
        if reconstruct:
            # Explicitly keep assignment normalization in float32 even when a
            # future C4/C5 runtime autocasts the shared encoder.
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                for name, branch in zip(self.assignment_names, self.branch_decoders, strict=True):
                    assignments[name] = branch(hidden.float(), padding, sequence, global_mask)[0]
        logits = self.classification_decoder({"EVENT": event_vector})
        return ModelOutputs(assignments, logits)

    def validate_observables(self, observables: dict) -> tuple:
        if set(observables) != set(self.input_names):
            raise ValueError("Supply exactly Jets and Event observable tensors, without metadata")
        sources = tuple(observables[name] for name in self.input_names)
        jets, jet_mask = observables["Jets"]
        event, event_mask = observables["Event"]
        if jets.ndim != 3 or jets.shape[2] != 36 or not 4 <= jets.shape[1] <= 10:
            raise ValueError("Expected up to ten jets with 36 input channels")
        if event.shape != (jets.shape[0], 1, 30) or jets.shape[0] < 1:
            raise ValueError("Expected one 30-channel event vector per event")
        for values, mask in sources:
            if values.dtype != torch.float32 or mask.dtype != torch.bool:
                raise ValueError("Inputs must be float32 with boolean object masks")
            if mask.shape != values.shape[:2] or not torch.isfinite(values).all():
                raise ValueError("Invalid object mask shape or non-finite inputs")
            if values.device != jets.device or mask.device != jets.device:
                raise ValueError("Input tensors must be on the same device")
            flags = values[..., 1::2]
            if not ((flags[mask] == 0) | (flags[mask] == 1)).all():
                raise ValueError("Feature-validity channels must be binary on real objects")
            missing = (flags == 0) & mask.unsqueeze(-1)
            if (values[..., 0::2][missing] != 0).any():
                raise ValueError("Missing features must be neutral zero after C2 scaling")
        if not event_mask.all() or (jet_mask.sum(1) < 4).any():
            raise ValueError("Resolved B0 requires a real event vector and at least four jets")
        return sources

    @torch.no_grad()
    def predict_observables(self, observables: dict) -> dict:
        if self.training:
            raise ValueError("Call eval() before inference")
        sources = self.validate_observables(observables)
        outputs = self(sources)
        hard = {}
        if outputs.assignment_log_probabilities:
            arrays = [
                value.detach().cpu().numpy().astype(np.float32, copy=False)
                for value in outputs.assignment_log_probabilities.values()
            ]
            # Keep native -inf masks. Never turn invalid assignments into finite scores.
            if any(np.isnan(value).any() or np.isposinf(value).any() for value in arrays):
                raise ValueError("Invalid assignment probabilities")
            predictions = extract_predictions(arrays)
            predictions[0][:, 1:3].sort(axis=1)  # unordered W pair, canonical presentation
            hard = dict(zip(self.assignment_names, predictions, strict=True))
            chosen = np.concatenate(predictions, axis=1)
            mask = observables["Jets"][1].cpu().numpy()
            if (chosen < 0).any() or (chosen >= mask.shape[1]).any():
                raise ValueError("Native decoder did not produce a complete assignment")
            if not np.take_along_axis(mask, chosen, axis=1).all() or any(
                len(set(row)) != 4 for row in chosen
            ):
                raise ValueError("Native decoder selected padding or reused a jet")
        return {
            "schema_version": self.specification["format"],
            "model_hash": self.artifact_hash,
            "assignment_log_probabilities": outputs.assignment_log_probabilities,
            "hard_assignment": hard,
            "classification_probabilities": {
                name: torch.softmax(value.float(), dim=-1)
                for name, value in outputs.classification_logits.items()
            },
        }

    def parameter_counts(self) -> dict:
        modules = {
            "embedding": self.embedding,
            "shared_encoder": self.encoder,
            "assignment_branches_including_unused_detectors": self.branch_decoders,
            "event_heads": self.classification_decoder,
        }
        return {
            name: {
                "total": sum(p.numel() for p in module.parameters()),
                "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
            }
            for name, module in {"all": self, **modules}.items()
        }


def transfer_reconstruction(source: GrandNetwork, target: GrandNetwork) -> dict:
    """Strictly copy a seed's adapted backbone/decoders; leave new heads intact."""
    if source.specification != target.specification:
        raise ValueError("Cannot transfer between different feature/model specifications")
    copied = []
    for name in ("embedding", "encoder", "branch_decoders"):
        getattr(target, name).load_state_dict(getattr(source, name).state_dict(), strict=True)
        copied.append(name)
    return {"copied": copied, "classification_heads": "unchanged"}


def paired_controls(warmed_joint: GrandNetwork) -> dict[str, GrandNetwork]:
    """Fork a warmed joint model with identical parameters and normalization state."""
    if warmed_joint.mode != "joint":
        raise ValueError("Paired controls require a joint model with initialized event heads")
    result = {"joint": warmed_joint}
    for mode in MODES[1:]:
        # Forking controls must not consume the training process's RNG stream.
        with torch.random.fork_rng(devices=[]):
            control = GrandNetwork(warmed_joint.specification, mode)
        state = warmed_joint.state_dict()
        if mode == "reconstruction_only":
            state = {
                name: value
                for name, value in state.items()
                if not name.startswith("classification_decoder.")
            }
        control.load_state_dict(state, strict=True)
        result[mode] = control
    return result
