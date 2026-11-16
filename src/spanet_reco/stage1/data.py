"""Stage-1 sets in memory, served to the unmodified Grand Network engine.

The reader returns the Grand Network `Batch` in the full C2 channel layout. A
feature that stage 1 does not show is absent from the files; here it becomes
value 0 with validity 0 on every jet and event. The two classification tasks
are present but masked off, so `training.objectives` and `training.engine` run
unchanged in their reconstruction-only mode.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from spanet.dataset.types import Source

from spanet_reco.c2.common import content_digest, digest, read_json
from spanet_reco.training.data import ROLES, TASKS, Batch, validate_supervision
from spanet_reco.training.sampling import derived_seed

from .layout import (
    EVALUATION_SETS,
    FORMAT,
    MAX_JETS,
    SETS,
    SHOWN_EVENT,
    SHOWN_JET,
    TRAIN_SET,
    check_contract,
)

SAMPLING_POLICY = "stage1-uniform-epochs-v1"


class LoadedSet:
    def __init__(self, directory: Path, name: str, record: dict, specification: dict, *, hash_file):
        path = Path(directory) / record["file"]
        if path.stat().st_size != record["bytes"]:
            raise ValueError(f"Changed stage-1 file size: {path}")
        if hash_file and digest(path) != record["sha256"]:
            raise ValueError(f"Changed stage-1 file: {path}")
        self.name, self.role, self.sha256 = name, SETS[name]["role"], record["sha256"]
        with h5py.File(path, "r") as file:
            if file.attrs["format"] != FORMAT or not file.attrs["complete"]:
                raise ValueError(f"Incomplete or foreign stage-1 file: {path}")
            if file.attrs["set"] != name or int(file.attrs["n_events"]) != record["n_events"]:
                raise ValueError(f"Set name or size disagrees with the manifest: {path}")
            if file.attrs["c2_normalization_sha256"] != specification["provenance"][
                "normalization.json"
            ]:
                raise ValueError("Data and model use different normalisations")
            self.rows = record["n_events"]

            def column(key, dtype):
                values = file[key][...]
                if len(values) != self.rows:
                    raise ValueError(f"Inconsistent column length: {key}")
                return np.ascontiguousarray(values, dtype=dtype)

            self.jet_mask = column("INPUTS/Jets/MASK", bool)
            self.jet_values = np.stack(
                [column(f"INPUTS/Jets/{f}", np.float32) for f in SHOWN_JET], axis=-1
            )
            self.jet_valid = np.stack(
                [column(f"INPUTS/Jets/{f}_valid", bool) for f in SHOWN_JET], axis=-1
            )
            self.event_values = np.stack(
                [column(f"INPUTS/Event/{f}", np.float32) for f in SHOWN_EVENT], axis=-1
            )
            self.event_valid = np.stack(
                [column(f"INPUTS/Event/{f}_valid", bool) for f in SHOWN_EVENT], axis=-1
            )
            self.targets = np.stack([column(f"TARGETS/{role}", np.int64) for role in ROLES], axis=1)
            self.weight = column("TARGETS/had_top/WEIGHT", np.float64)
            if not np.array_equal(self.weight, column("TARGETS/lep_top/WEIGHT", np.float64)):
                raise ValueError("Both assignment branches must carry the same weight")
            if not (column("TARGETS/had_top/MASK", bool) & column("TARGETS/lep_top/MASK", bool)).all():
                raise ValueError("Every stage-1 event is fully matched")
        if self.jet_mask.shape != (self.rows, MAX_JETS):
            raise ValueError("Unexpected jet layout")


class Stage1Data:
    """One training set and the evaluation sets. A row reference is (set id << 32) | row."""

    def __init__(self, directory, specification, version, *, hash_files=True):
        directory = Path(directory)
        check_contract(
            {
                "max_jets": specification["max_jets"],
                "jet_features": specification["jet_features"],
                "event_features": specification["event_features"],
            }
        )
        manifest = read_json(directory / "manifest.json")
        if manifest["format"] != FORMAT:
            raise ValueError("Not a stage-1 dataset")
        self.scope = manifest["scope"]
        self.specification = specification
        self.names = (TRAIN_SET[version], *EVALUATION_SETS)
        self.sets = [
            LoadedSet(directory, name, manifest["sets"][name], specification, hash_file=hash_files)
            for name in self.names
        ]
        self.index_hash = content_digest(
            {
                "format": FORMAT,
                "policy": SAMPLING_POLICY,
                "sets": {s.name: [s.sha256, s.rows] for s in self.sets},
                "normalization": specification["provenance"]["normalization.json"],
            }
        )
        # Channel positions of the shown features in the full C2 layout: value, then validity.
        self.jet_channels = [2 * specification["jet_features"].index(f) for f in SHOWN_JET]
        self.event_channels = [2 * specification["event_features"].index(f) for f in SHOWN_EVENT]
        self.jet_width = 2 * len(specification["jet_features"])
        self.event_width = 2 * len(specification["event_features"])

    def set_id(self, name):
        return self.names.index(name)

    def references(self, name, start=0, stop=None):
        loaded = self.sets[self.set_id(name)]
        rows = np.arange(start, loaded.rows if stop is None else min(stop, loaded.rows))
        return (np.uint64(self.set_id(name)) << np.uint64(32)) | rows.astype(np.uint64)

    def read(self, references, *, split="train"):
        refs = np.asarray(references)
        if refs.dtype != np.uint64 or refs.ndim != 1 or not len(refs):
            raise ValueError("Read a non-empty vector of uint64 row references")
        sids, rows = refs >> np.uint64(32), (refs & np.uint64(2**32 - 1)).astype(np.int64)
        if len(np.unique(sids)) != 1 or int(sids[0]) >= len(self.sets):
            raise ValueError("One read covers one stage-1 set")
        loaded = self.sets[int(sids[0])]
        if loaded.role != split:
            raise ValueError("Row reference crosses the training / evaluation boundary")
        if rows.max() >= loaded.rows:
            raise ValueError("Row reference outside the set")
        n = len(rows)
        jets = np.zeros((n, MAX_JETS, self.jet_width), dtype=np.float32)
        event = np.zeros((n, 1, self.event_width), dtype=np.float32)
        for i, channel in enumerate(self.jet_channels):
            jets[:, :, channel] = loaded.jet_values[rows, :, i]
            jets[:, :, channel + 1] = loaded.jet_valid[rows, :, i]
        for i, channel in enumerate(self.event_channels):
            event[:, 0, channel] = loaded.event_values[rows, i]
            event[:, 0, channel + 1] = loaded.event_valid[rows, i]
        inputs = {
            "Jets": Source(torch.from_numpy(jets), torch.from_numpy(loaded.jet_mask[rows])),
            "Event": Source(torch.from_numpy(event), torch.ones((n, 1), dtype=torch.bool)),
        }
        roles = torch.from_numpy(loaded.targets[rows])
        weight = torch.from_numpy(loaded.weight[rows])
        absent = torch.full((n,), -1, dtype=torch.int64)
        on, off = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        batch = Batch(
            inputs,
            {"had_top": roles[:, :3], "lep_top": roles[:, 3:], TASKS[2]: absent, TASKS[3]: absent},
            {"had_top": on, "lep_top": on, TASKS[2]: off, TASKS[3]: off},
            {name: weight for name in TASKS},
            {"references": refs.copy()},
        )
        validate_supervision(batch)
        return batch


class EpochSampler:
    """Every training event once per epoch, in a fresh seeded order; unit sampling weight.

    The event weight enters through the loss only. The position is a pure
    function of the batch count, so a restart needs nothing but `step`.
    """

    stage = 0

    def __init__(self, data: Stage1Data, seed, *, effective_batch=512):
        self.index_hash, self.seed, self.effective_batch = data.index_hash, seed, effective_batch
        self.set_id = 0
        self.rows = data.sets[0].rows
        if data.sets[0].role != "train" or self.rows < 1:
            raise ValueError("The first set must be the training set")
        self.step = 0
        self._epoch, self._order = None, None

    def state_dict(self):
        return {
            "policy": SAMPLING_POLICY,
            "index_hash": self.index_hash,
            "stage": self.stage,
            "seed": self.seed,
            "effective_batch": self.effective_batch,
            "rows": self.rows,
            "step": self.step,
        }

    def load_state_dict(self, state):
        own = self.state_dict()
        if set(state) != set(own) or any(state[k] != own[k] for k in own if k != "step"):
            raise ValueError("Sampler restart changed the data, seed or batch size")
        if type(state["step"]) is not int or state["step"] < 0:
            raise ValueError("Invalid sampler position")
        self.step = state["step"]

    def order(self, epoch):
        if epoch != self._epoch:
            rng = np.random.default_rng(derived_seed(self.seed, SAMPLING_POLICY, epoch))
            self._order, self._epoch = rng.permutation(self.rows).astype(np.uint64), epoch
        return self._order

    def next_batch(self):
        position = self.step * self.effective_batch
        parts, needed = [], self.effective_batch
        while needed:
            epoch, cursor = divmod(position, self.rows)
            part = self.order(epoch)[cursor : cursor + needed]
            parts.append(part)
            position += len(part)
            needed -= len(part)
        self.step += 1
        return (np.uint64(self.set_id) << np.uint64(32)) | np.concatenate(parts)

    def epochs(self, steps=None):
        return (self.step if steps is None else steps) * self.effective_batch / self.rows
