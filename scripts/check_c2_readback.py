#!/usr/bin/env python3
"""Independently compare bounded HDF5 samples with C1; never run a model."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import uproot

from spanet_reco.c2.common import check_file, digest, read_json, write_json


def equal(actual, expected, name):
    np.testing.assert_array_equal(actual, expected, err_msg=name)


def check_rows(saved, raw, contract, normalization, record):
    """Recalculate from C1 columns without calling the C2 conversion functions."""
    jets = contract["max_jets"]
    for group, prefix, features in (
        ("Jets", "B0Jet", contract["jet_features"]),
        ("Event", "B0Event", contract["event_features"]),
    ):
        for feature in features:
            if group == "Jets":
                values = np.stack([raw[f"{prefix}_{feature}_{i}"] for i in range(jets)], 1)
                valid = np.stack(
                    [raw[f"{prefix}_{feature}_valid_{i}"] for i in range(jets)], 1
                ).astype(bool)
            else:
                values = raw[f"{prefix}_{feature}"]
                valid = raw[f"{prefix}_{feature}_valid"].astype(bool)
            key = f"INPUTS/{group}/{feature}"
            stat = normalization["features"][key]
            expected = np.zeros(values.shape, np.float32)
            expected[valid] = (
                values.astype(np.float32)[valid].astype(np.float64) - stat["mean"]
            ) / stat["scale"]
            equal(saved[key], expected, key)
            equal(saved[key + "_valid"], valid, key + "_valid")
    equal(
        saved["INPUTS/Jets/MASK"],
        np.stack([raw[f"B0JetMask{i}"] for i in range(jets)], 1),
        "jet mask",
    )
    equal(saved["INPUTS/Event/MASK"], np.ones(len(raw["event"]), bool), "event mask")
    for key in (
        "run",
        "luminosityBlock",
        "event",
        "B0SourceEntry",
        "GenWDecay",
        "GenNExtraBQuarks",
        "GenNExtraBQuarksStatus",
        "GenWLeptonFlavor",
        "RecoNBJets",
        "RecoNBJetsValid",
        "GenNBJets",
        "GenNBJetsValid",
        "weight",
        "weight_noxsec",
        "single_weight_genweight",
        "finalWeight",
    ):
        equal(saved[f"META/{key}"], raw[key], key)
    for target, prefix in (
        ("source_uuid", "B0SourceUUID"),
        ("original_jet_index", "ak4JetNanoIdx"),
        ("jet_is_b", "B0JetIsB"),
        ("jet_is_b_valid", "B0JetIsBValid"),
    ):
        slots = 4 if target == "source_uuid" else jets
        equal(
            saved[f"META/{target}"],
            np.stack([raw[f"{prefix}{i}"] for i in range(slots)], 1),
            target,
        )
    for key, value in (
        ("file_id", record["file_id"]),
        ("source_id", contract["source_ids"][record["sample"]]),
        ("historical_test_exposure", record["historical_test_exposure"]),
        (
            "primary_test_eligible",
            record["split"] == "test" and not record["historical_test_exposure"],
        ),
    ):
        equal(saved[f"META/{key}"], np.full(len(raw["event"]), value), key)
    w, count = raw["GenWDecay"], raw["GenNExtraBQuarks"]
    equal(saved["CLASSIFICATIONS/EVENT/w_decay"], w, "W truth")
    expected_count = count.copy()
    expected_count[count >= 4] = 4
    equal(saved["CLASSIFICATIONS/EVENT/extra_b_bin"], expected_count, "five extra-b bins")
    equal(saved["AUX/w_decay_valid"], raw["GenWDecayValid"], "W validity")
    equal(saved["AUX/extra_b_valid"], raw["GenNExtraBQuarksValid"], "extra-b validity")
    raw_roles = np.stack(
        [raw[k] for k in ("GenHadBJetIdx", "GenHadQ1JetIdx", "GenHadQ2JetIdx", "GenLepBJetIdx")], 1
    )
    equal(saved["META/raw_assignment"], raw_roles, "raw assignments")
    roles = raw_roles.copy()
    roles[:, 1:3] = np.sort(roles[:, 1:3], axis=1)
    roles[~raw["B0AssignmentMask"].astype(bool)] = -1
    for i, role in enumerate(("had_top/b", "had_top/q1", "had_top/q2", "lep_top/b")):
        equal(saved[f"TARGETS/{role}"], roles[:, i], role)
    equal(saved["AUX/nominal_signed_weight"], raw["finalWeight"], "signed weight")
    equal(saved["AUX/absolute_weight"], np.abs(raw["finalWeight"]), "absolute weight")
    strata = np.full(len(w), 4, np.int8)
    strata[(w == 0) & (count == -1)] = 3
    strata[(w == 0) & (count > 0)] = 2
    strata[(w == 0) & (count == 0)] = 1
    strata[w == 1] = 0
    equal(saved["AUX/stratum"], strata, "sampling strata")
    learning = np.abs(raw["finalWeight"]).copy()
    for stratum in np.unique(strata):
        ref = normalization["weights"].get(f"{record['sample']}/{stratum}")
        scale = ref["mean_abs"] if ref and ref["mean_abs"] > 0 else 1.0
        learning[strata == stratum] /= scale
    equal(saved["AUX/learning_weight"], learning, "learning weights")
    for top in ("had_top", "lep_top"):
        equal(saved[f"TARGETS/{top}/MASK"], raw["B0AssignmentMask"], top + " mask")
        equal(saved[f"TARGETS/{top}/WEIGHT"], learning, top + " weight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--window", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.window <= 64:
        parser.error("--window must be between 1 and 64 rows")
    directory = args.directory.resolve()
    completion = read_json(directory / "completion.json")
    verification = read_json(directory / "verification.json")
    if completion["state"] != "complete" or verification["state"] != "verified":
        raise ValueError("Complete and verified dataset required")
    if verification["completion_sha256"] != digest(directory / "completion.json"):
        raise ValueError("Verification refers to another completion record")
    for name in ("manifest", "normalization"):
        check_file({"path": directory / f"{name}.json", "sha256": completion[f"{name}_sha256"]})
    manifest = read_json(directory / "manifest.json")
    normalization = read_json(directory / "normalization.json")
    contract = manifest["contract"]
    expected_fit = {s["id"] for s in manifest["shards"] if s["split"] == "train"}
    if normalization["fit_split"] != "train" or set(normalization["fit_shards"]) != expected_fit:
        raise ValueError("Normalization fit includes the wrong split or shards")
    output = directory / "readback"
    output.mkdir(exist_ok=True)
    sample_path = output / "native-compatibility.h5"
    temporary = sample_path.with_suffix(".tmp")
    rows, offsets, checked_roots, sampled_files, samples = 0, {}, set(), set(), []
    allowed = {"INPUTS/Event/MASK", "INPUTS/Jets/MASK"}
    for group, features in (
        ("Jets", contract["jet_features"]),
        ("Event", contract["event_features"]),
    ):
        for feature in features:
            allowed.update((f"INPUTS/{group}/{feature}", f"INPUTS/{group}/{feature}_valid"))
    try:
        with h5py.File(temporary, "w", libver=("v110", "v110")) as target:
            for shard in manifest["shards"]:
                name = shard["id"]
                record = completion["shards"][name]
                shard_path = directory / "shards" / f"{name}.h5"
                check_file({**record, "path": shard_path})
                with h5py.File(shard_path, "r") as source:
                    n = len(source["META/event"])
                    starts = sorted({0, max(0, n // 2 - args.window // 2), max(0, n - args.window)})
                    indices = np.unique(
                        np.concatenate([np.arange(s, min(s + args.window, n)) for s in starts])
                    )
                    block = {}
                    source.visititems(
                        lambda key, value, block=block, indices=indices: (
                            block.update({key: value[indices]})
                            if isinstance(value, h5py.Dataset)
                            else None
                        )
                    )
                if {k for k in block if k.startswith("INPUTS/")} != allowed:
                    raise ValueError("Inference columns differ from the observable allowlist")
                # Check every published view at this shard's sampled rows, including joins.
                for view in (f"{shard['split']}.h5", f"{shard['sample']}-{shard['split']}.h5"):
                    offset = offsets.get(view, 0)
                    with h5py.File(directory / view, "r") as virtual:
                        for key, values in block.items():
                            equal(virtual[key][offset + indices], values, view + "/" + key)
                    offsets[view] = offset + n
                for file_id in np.unique(block["META/file_id"]):
                    if int(file_id) not in shard["file_ids"]:
                        raise ValueError("Readback row refers to a file outside its shard")
                    original = manifest["files"][int(file_id)]
                    if int(file_id) not in checked_roots:
                        check_file(original["root"])
                        checked_roots.add(int(file_id))
                    selected = block["META/file_id"] == file_id
                    root_rows = block["META/root_row"][selected].astype(np.int64)
                    with uproot.open(
                        original["root"]["path"], handler=uproot.source.file.MemmapSource
                    ) as root:
                        positions = np.flatnonzero(selected)
                        # Read each contiguous window, never the large gap between windows.
                        runs = np.split(
                            np.arange(len(root_rows)), np.flatnonzero(np.diff(root_rows) != 1) + 1
                        )
                        for run in runs:
                            raw = root["Events"].arrays(
                                filter_name=[
                                    "B0*",
                                    "GenHad*JetIdx",
                                    "GenLepBJetIdx",
                                    "GenWDecay*",
                                    "GenNExtraBQuarks*",
                                    "GenWLeptonFlavor",
                                    "GenNBJets*",
                                    "RecoNBJets*",
                                    "ak4JetNanoIdx*",
                                    "run",
                                    "luminosityBlock",
                                    "event",
                                    "finalWeight",
                                    "weight",
                                    "weight_noxsec",
                                    "single_weight_genweight",
                                ],
                                entry_start=int(root_rows[run[0]]),
                                entry_stop=int(root_rows[run[-1]]) + 1,
                                library="np",
                            )
                            check_rows(
                                {k: v[positions[run]] for k, v in block.items()},
                                raw,
                                contract,
                                normalization,
                                original,
                            )
                    sampled_files.add(int(file_id))
                for key, values in block.items():
                    if key not in target:
                        target.create_dataset(
                            key,
                            shape=(0, *values.shape[1:]),
                            maxshape=(None, *values.shape[1:]),
                            dtype=values.dtype,
                            compression="lzf",
                            shuffle=True,
                        )
                    target[key].resize(rows + len(indices), axis=0)
                    target[key][rows:] = values
                samples.append({"shard": name, "rows": indices.tolist(), "sample_offset": rows})
                rows += len(indices)
                print(
                    f"Checked {len(samples)}/{len(manifest['shards'])} shards; {rows} rows",
                    flush=True,
                )
            target.attrs.update(
                manifest_sha256=completion["manifest_sha256"],
                normalization_sha256=completion["normalization_sha256"],
                technical_validation_only=True,
                training_started=False,
            )
        temporary.replace(sample_path)
    finally:
        temporary.unlink(missing_ok=True)
    for name, record in completion["views"].items():
        if offsets[name] != record["events"]:
            raise ValueError("View offsets do not cover its full event count")
    report = {
        "state": "passed",
        "scope": completion["scope"],
        "training_started": False,
        "manifest_sha256": completion["manifest_sha256"],
        "completion_sha256": digest(directory / "completion.json"),
        "normalization_sha256": completion["normalization_sha256"],
        "checker_sha256": digest(__file__),
        "sampled_rows": rows,
        "sampled_original_files": len(sampled_files),
        "checked_shards": len(samples),
        "checked_views": len(offsets),
        "fit_split": "train",
        "window": args.window,
        "method": "First, middle and last windows of every shard; compare all columns with both virtual views and independently recalculate observables, masks, labels, assignments, identity and weights from C1. No model predictions or performance evaluation.",
        "native_sample": {
            "path": str(sample_path),
            "sha256": digest(sample_path),
            "bytes": sample_path.stat().st_size,
        },
        "samples": samples,
    }
    write_json(directory / "readback-validation.json", report)
    print(f"Readback passed: {rows} rows, {len(samples)} shards, {len(offsets)} views", flush=True)


if __name__ == "__main__":
    main()
