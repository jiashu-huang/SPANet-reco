"""The stage-2 network: SPANet's own embedding and encoder with one three-way event output.

The layers and their settings are those of the Grand Network encoder (the options file
configs/grand-network/b0-native-joint.options.json). There is no assignment branch: stage 1
has already named the jets, and its answer comes in as inputs.
"""

from __future__ import annotations

import tempfile
from collections import OrderedDict
from pathlib import Path

import torch
import yaml
from spanet.dataset.event_info import EventInfo
from spanet.network.layers.classification_decoder import ClassificationDecoder
from spanet.network.layers.embedding import MultiInputVectorEmbedding
from spanet.network.layers.vector_encoder import JetEncoder
from spanet.options import Options
from torch import nn

from spanet_reco.c2.common import read_json

from .data import derived_seed
from .layout import CLASSES, EVENT_CHANNELS, JET_CHANNELS

OPTIONS = Path(__file__).resolve().parents[3] / "configs/grand-network/b0-native-joint.options.json"
OUTPUT = "EVENT/kind"


def event_yaml() -> str:
    """Inputs are already scaled, so no channel is normalised by the network."""
    return yaml.safe_dump(
        {
            "INPUTS": {
                "SEQUENTIAL": {"Jets": {name: "false" for name in JET_CHANNELS}},
                "GLOBAL": {"Event": {name: "false" for name in EVENT_CHANNELS}},
            },
            # SPANet's event description needs the particles; stage 2 builds no branch for them.
            "EVENT": {"had_top": [{"b": "Jets"}, {"q1": "Jets"}, {"q2": "Jets"}], "lep_top": [{"b": "Jets"}]},
            "PERMUTATIONS": {"had_top": [["q1", "q2"]]},
            "CLASSIFICATIONS": {"EVENT": ["kind"]},
        },
        sort_keys=False,
    )


class Metadata:
    """What SPANet's layers ask of a dataset: the inputs and the class vocabulary. No events."""

    def __init__(self):
        with tempfile.TemporaryDirectory(prefix="spanet-stage2-") as temporary:
            path = Path(temporary) / "event.yaml"
            path.write_text(event_yaml())
            self.event_info = EventInfo.read_from_yaml(str(path))
        self.classifications = OrderedDict([(OUTPUT, True)])

    def compute_classification_class_counts(self):
        return {OUTPUT: len(CLASSES)}

    def compute_source_statistics(self):
        names = self.event_info.input_names
        return (
            {name: torch.zeros(self.event_info.num_features(name)) for name in names},
            {name: torch.ones(self.event_info.num_features(name)) for name in names},
        )


class Stage2Network(nn.Module):
    def __init__(self, options: dict):
        super().__init__()
        metadata = Metadata()
        if tuple(metadata.event_info.input_names) != ("Jets", "Event"):
            raise ValueError("Unexpected input order")
        if metadata.event_info.num_features("Jets") != len(JET_CHANNELS):
            raise ValueError("Unexpected number of jet channels")
        if metadata.event_info.num_features("Event") != len(EVENT_CHANNELS):
            raise ValueError("Unexpected number of event channels")
        settings = Options()
        vars(settings).update(options)
        self.embedding = MultiInputVectorEmbedding(settings, metadata)
        self.encoder = JetEncoder(settings)
        self.head = ClassificationDecoder(settings, metadata)

    def forward(self, jets, mask, event):
        """Logits [B, 3] in the order of layout.CLASSES."""
        present = torch.ones(len(event), 1, dtype=torch.bool, device=event.device)
        embeddings, padding, sequence, _ = self.embedding(((jets, mask), (event.unsqueeze(1), present)))
        _, event_vector = self.encoder(embeddings, padding, sequence)
        return self.head({"EVENT": event_vector})[OUTPUT]


def build_model(seed: int, fold: int, options: dict | None = None) -> Stage2Network:
    """A freshly initialised network; the initial weights depend on the seed and the fold only."""
    options = read_json(OPTIONS) if options is None else options
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(derived_seed(seed, fold, "stage2-initialization") % (2**63))
        return Stage2Network(options)
