#!/usr/bin/env python3
"""Check a C2 pilot or bounded production readback with pinned SPANet; no training."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np
import spanet
import torch
from spanet.dataset.jet_reconstruction_dataset import JetReconstructionDataset


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    upstream = subprocess.check_output(
        ["git", "-C", str(Path(spanet.__file__).resolve().parents[1]), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if upstream != "46c68051fbc6178b932b8eec562c792886769511":
        raise ValueError("SPANet is not at the pinned baseline revision")
    completion = json.loads((directory / "completion.json").read_text())
    verification = json.loads((directory / "verification.json").read_text())
    if completion["state"] != "complete" or verification["state"] != "verified":
        raise ValueError("A complete and verified dataset is required")
    if verification["completion_sha256"] != digest(directory / "completion.json"):
        raise ValueError("Verification refers to another completion record")
    inputs = [(split, directory / f"{split}.h5") for split in ("train", "validation", "test")]
    readback_sha = None
    if completion["scope"] == "full":
        readback = json.loads((directory / "readback-validation.json").read_text())
        if (
            readback["state"] != "passed"
            or readback["completion_sha256"] != verification["completion_sha256"]
        ):
            raise ValueError("Production requires a matching successful bounded readback")
        sample = directory / "readback/native-compatibility.h5"
        if digest(sample) != readback["native_sample"]["sha256"]:
            raise ValueError("Native compatibility sample has changed")
        inputs = [("sampled_all_sources_and_splits", sample)]
        readback_sha = digest(directory / "readback-validation.json")
    elif completion["scope"] != "pilot":
        raise ValueError("Unknown C2 scope")
    for name, expected in completion["event_definitions"].items():
        if digest(directory / name) != expected:
            raise ValueError("SPANet event definition has changed")
    torch.set_num_threads(1)
    rows = []
    for split, path in inputs:
        dataset = JetReconstructionDataset(
            str(path),
            str(directory / "event-joint.yaml"),
            partial_events=True,
        )
        counts = dataset.compute_classification_class_counts()
        if counts != {"EVENT/w_decay": 2, "EVENT/extra_b_bin": 5}:
            raise ValueError(f"Vocabulary mismatch: {counts}")
        had, lep = dataset.assignments["had_top"], dataset.assignments["lep_top"]
        if not torch.equal(had[1], lep[1]):
            raise ValueError("Native assignment masks differ")
        with h5py.File(path) as file:
            np.testing.assert_array_equal(had[1].numpy(), file["TARGETS/had_top/MASK"][:])
            np.testing.assert_array_equal(
                dataset.classifications["EVENT/extra_b_bin"].numpy(),
                file["CLASSIFICATIONS/EVENT/extra_b_bin"][:],
            )
        for source in dataset.sources.values():
            if not torch.isfinite(source.source_data).all():
                raise ValueError("Non-finite native inputs")
        means, scales = dataset.compute_source_statistics()
        for name in dataset.sources:
            if not torch.all(means[name] == 0) or not torch.all(scales[name] == 1):
                raise ValueError("SPANet would rescale C2 inputs")
        rows.append(
            {
                "split": split,
                "events": len(dataset),
                "class_counts": dict(counts),
                "assignment_eligible": int(had[1].sum()),
                "input_features": {
                    k: int(v.source_data.shape[-1]) for k, v in dataset.sources.items()
                },
            }
        )
        del dataset
    # Also open each production view with the consumer's HDF5 library without
    # materializing its arrays; the native loader above sees only bounded data.
    for name, record in completion["views"].items():
        with h5py.File(directory / name) as file:
            indices = [0, record["events"] - 1]
            if file["META/event"].shape != (record["events"],):
                raise ValueError("Consumer sees the wrong view size")
            if not file["INPUTS/Jets/MASK"][indices].any(1).all():
                raise ValueError("Consumer cannot read virtual sources")
    result = {
        "state": "passed",
        "scope": completion["scope"],
        "mode": "bounded_production_readback" if readback_sha else "pilot",
        "training_started": False,
        "splits": rows,
        "upstream_commit": upstream,
        "manifest_sha256": completion["manifest_sha256"],
        "completion_sha256": verification["completion_sha256"],
        "readback_sha256": readback_sha,
        "checker_sha256": digest(__file__),
        "views_opened": len(completion["views"]),
    }
    (directory / "spanet-validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
