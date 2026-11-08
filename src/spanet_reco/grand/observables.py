"""Bounded reading of already standardized observables for software checks.

This is not the C4 training loader: it performs no sampling or target/weight
loading and does not traverse production virtual datasets.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from spanet.dataset.types import Source


def read_observables(path: Path, specification: dict, *, start: int, stop: int) -> dict:
    if not 0 <= start < stop or stop - start > 4096:
        raise ValueError("Require an explicit bounded interval of at most 4096 events")
    sources = {}
    with h5py.File(path, "r") as file:
        for name, key in (("Jets", "jet_features"), ("Event", "event_features")):
            group = file[f"INPUTS/{name}"]
            channels = [
                channel
                for feature in specification[key]
                for channel in (feature, feature + "_valid")
            ]
            if set(group) != {*channels, "MASK"}:
                raise ValueError(f"Unexpected inference feature names in {name}")
            # A missing VDS source can return fill values; only standalone
            # bounded files are accepted here. C4 must validate its own views.
            if any(group[channel].is_virtual for channel in (*channels, "MASK")):
                raise ValueError("This bounded reader requires materialized inputs")
            if stop > len(group["MASK"]):
                raise ValueError("Requested interval extends beyond the input file")
            data = np.stack([group[channel][start:stop] for channel in channels], -1)
            mask = group["MASK"][start:stop]
            if data.dtype.kind not in "fbiu" or mask.dtype.kind != "b":
                raise ValueError("Unexpected input types")
            if name == "Event" and data.ndim == 2:
                data, mask = data[:, None, :], mask[:, None]
            sources[name] = Source(
                torch.as_tensor(data, dtype=torch.float32), torch.as_tensor(mask, dtype=torch.bool)
            )
    return sources
