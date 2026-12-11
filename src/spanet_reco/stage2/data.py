"""Stage-2 files in memory, the network's input channels, and the training sampler.

A run trains on one half of the files (`fold`) and scores the other half:

    train       events with a class, in the fold, outside its validation part
    validation  events with a class, in the fold's validation part: chooses the checkpoint
    scored      every event of the other fold, whatever its kind

Real TTCB and the fake hold-out have no class, so no run ever trains on them.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np
import torch

from spanet_reco.c2.common import content_digest, digest, read_json

from .layout import CLASSES, EVENT_CHANNELS, FORMAT, JET_CHANNELS, MAX_JETS, ROLES, SOURCES, STAGE1_VALUES

SAMPLING_POLICY = "stage2-class-balanced-passes-v1"
INPUTS = ("jets", "mask", "score_valid", "roles", "event", "overflow_score_valid", "stage1")
LABELS = ("class", "kind", "weight", "expected", "fold", "validation", "file_index", "fully_matched",
          "w_pair_correct", "top_is_w_charm")
OPTIONAL_LABELS = ("charm_jet",)  # in the files made from a sample that has them (convert.py)


def derived_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "little")


def assemble(jets, mask, score_valid, roles, event, overflow_score_valid, stage1):
    """The network's inputs from the stored columns: jets [B, 10, 11], mask [B, 10], event [B, 23]."""
    flags = torch.zeros(*mask.shape, len(ROLES), dtype=jets.dtype, device=jets.device)
    flags.scatter_(1, roles.long().unsqueeze(1), 1.0)  # flags[b, roles[b, r], r] = 1
    jet_inputs = torch.cat([jets, score_valid.unsqueeze(-1).to(jets.dtype), flags], dim=-1)
    jet_inputs = jet_inputs * mask.unsqueeze(-1)
    event_inputs = torch.cat([event, overflow_score_valid.unsqueeze(-1).to(event.dtype), stage1], dim=-1)
    return jet_inputs, mask, event_inputs


class LoadedSource:
    def __init__(self, directory: Path, name: str, record: dict, *, hash_file: bool, inputs: bool):
        path = directory / record["file"]
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Changed stage-2 file size: {path}")
        if hash_file and digest(path) != record["sha256"]:
            raise ValueError(f"Changed stage-2 file: {path}")
        self.name, self.rows, self.sha256 = name, record["n_events"], record["sha256"]
        with h5py.File(path, "r") as file:
            if file.attrs["format"] != FORMAT or not file.attrs["complete"]:
                raise ValueError(f"Incomplete or foreign stage-2 file: {path}")
            if file.attrs["source"] != name or int(file.attrs["n_events"]) != self.rows:
                raise ValueError(f"Source name or size disagrees with the manifest: {path}")
            self.labels = {key: file[f"labels/{key}"][...] for key in LABELS}
            self.labels.update({key: file[f"labels/{key}"][...] for key in OPTIONAL_LABELS if key in file["labels"]})
            self.inputs = {key: torch.from_numpy(file[f"inputs/{key}"][...]) for key in INPUTS} if inputs else None
        if any(len(v) != self.rows for v in self.labels.values()):
            raise ValueError(f"Inconsistent column length: {path}")
        if inputs:
            shapes = {"jets": (MAX_JETS, 6), "mask": (MAX_JETS,), "score_valid": (MAX_JETS,), "roles": (len(ROLES),),
                      "event": (14,), "overflow_score_valid": (), "stage1": (len(STAGE1_VALUES),)}
            for key, shape in shapes.items():
                if tuple(self.inputs[key].shape) != (self.rows, *shape):
                    raise ValueError(f"Unexpected shape of {key}: {path}")


class Stage2Data:
    def __init__(self, directory, *, hash_files=True, inputs=True, sources=SOURCES):
        directory = Path(directory)
        self.manifest = read_json(directory / "manifest.json")
        if self.manifest["format"] != FORMAT or tuple(self.manifest["classes"]) != CLASSES:
            raise ValueError("Not a stage-2 dataset")
        self.sources = {
            name: LoadedSource(directory, name, self.manifest["sources"][name], hash_file=hash_files, inputs=inputs)
            for name in sources
        }
        shares = self.manifest["background_shares_in_D"]
        self.shares = (shares["TT2Q"], shares["TTBB"])
        self.index_hash = content_digest(
            {
                "format": FORMAT,
                "policy": SAMPLING_POLICY,
                "sources": {name: [s.sha256, s.rows] for name, s in self.sources.items()},
                "channels": [list(JET_CHANNELS), list(EVENT_CHANNELS)],
            }
        )
        # The source that trains each class.
        self.class_source = []
        for index in range(len(CLASSES)):
            found = [name for name, s in self.sources.items() if (s.labels["class"] == index).any()]
            if len(found) != 1:
                raise ValueError(f"Class {CLASSES[index]} must come from exactly one source")
            self.class_source.append(found[0])

    def rows(self, source: str, part: str, fold: int) -> np.ndarray:
        labels = self.sources[source].labels
        if part == "scored":
            return np.flatnonzero(labels["fold"] != fold)
        if part not in ("train", "validation"):
            raise ValueError(f"Unknown part: {part}")
        chosen = (labels["class"] >= 0) & (labels["fold"] == fold) & (labels["validation"] == (part == "validation"))
        return np.flatnonzero(chosen)

    def inputs(self, source: str, rows: np.ndarray, device):
        columns = self.sources[source].inputs
        index = torch.from_numpy(np.asarray(rows, dtype=np.int64))
        return assemble(*(columns[key][index].to(device) for key in INPUTS))

    def labels_for_exam(self) -> dict:
        keys = ("kind", "expected", "weight", "fully_matched", "w_pair_correct", "top_is_w_charm")
        keys += tuple(key for key in OPTIONAL_LABELS if all(key in s.labels for s in self.sources.values()))
        return {name: {key: s.labels[key] for key in keys} for name, s in self.sources.items()}


class BalancedSampler:
    """Equal numbers of the three classes in every batch; each class runs through its own passes.

    Within a class, every training event comes once per pass, in a fresh seeded order. The
    event weight enters through the loss only. The position is a pure function of the batch
    count, so a restart needs nothing but `step`.
    """

    def __init__(self, data: Stage2Data, fold: int, seed: int, *, per_class: int):
        self.index_hash, self.fold, self.seed, self.per_class = data.index_hash, fold, seed, per_class
        self.sources = list(data.class_source)
        self.pools = [data.rows(source, "train", fold) for source in self.sources]
        if min(len(pool) for pool in self.pools) < per_class:
            raise ValueError("A class has fewer training events than one batch takes")
        self.step = 0
        self._orders = [(None, None)] * len(self.pools)

    def state_dict(self):
        return {
            "policy": SAMPLING_POLICY, "index_hash": self.index_hash, "fold": self.fold, "seed": self.seed,
            "per_class": self.per_class, "pool_sizes": [len(pool) for pool in self.pools], "step": self.step,
        }

    def load_state_dict(self, state):
        own = self.state_dict()
        if set(state) != set(own) or any(state[k] != own[k] for k in own if k != "step"):
            raise ValueError("Sampler restart changed the data, fold, seed or batch size")
        if type(state["step"]) is not int or state["step"] < 0:
            raise ValueError("Invalid sampler position")
        self.step = state["step"]

    def order(self, index: int, number: int) -> np.ndarray:
        if self._orders[index][0] != number:
            rng = np.random.default_rng(derived_seed(self.seed, self.fold, SAMPLING_POLICY, index, number))
            self._orders[index] = (number, self.pools[index][rng.permutation(len(self.pools[index]))])
        return self._orders[index][1]

    def next_batch(self) -> list[np.ndarray]:
        """Row numbers of the next batch, one array per class."""
        batch = []
        for index, pool in enumerate(self.pools):
            position, parts, needed = self.step * self.per_class, [], self.per_class
            while needed:
                number, cursor = divmod(position, len(pool))
                part = self.order(index, number)[cursor : cursor + needed]
                parts.append(part)
                position += len(part)
                needed -= len(part)
            batch.append(np.concatenate(parts))
        self.step += 1
        return batch

    def passes(self) -> list[float]:
        return [self.step * self.per_class / len(pool) for pool in self.pools]
