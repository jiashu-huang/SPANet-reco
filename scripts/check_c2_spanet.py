#!/usr/bin/env python3
"""Check C2 pilot interoperability using the pinned SPANet environment; no training."""

import argparse
import json
import subprocess
from pathlib import Path

import h5py
import numpy as np
import spanet
import torch
from spanet.dataset.jet_reconstruction_dataset import JetReconstructionDataset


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
    if completion["scope"] != "pilot" or verification["state"] != "verified":
        raise ValueError("This memory-bounded check requires a verified pilot")
    torch.set_num_threads(1)
    rows = []
    for split in ("train", "validation", "test"):
        dataset = JetReconstructionDataset(
            str(directory / f"{split}.h5"),
            str(directory / "event-joint.yaml"),
            partial_events=True,
        )
        counts = dataset.compute_classification_class_counts()
        if counts != {"EVENT/w_decay": 2, "EVENT/extra_b_bin": 5}:
            raise ValueError(f"Vocabulary mismatch: {counts}")
        had, lep = dataset.assignments["had_top"], dataset.assignments["lep_top"]
        if not torch.equal(had[1], lep[1]):
            raise ValueError("Native assignment masks differ")
        with h5py.File(directory / f"{split}.h5") as file:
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
    result = {
        "state": "passed",
        "training_started": False,
        "splits": rows,
        "upstream_commit": upstream,
        "manifest_sha256": completion["manifest_sha256"],
    }
    (directory / "spanet-validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
