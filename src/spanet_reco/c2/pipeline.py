"""Bounded-memory scan, train-only fit, HDF5 publication and coverage gate."""

from __future__ import annotations

import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import uproot

from .columns import add_moments, branches, convert, feature_keys, merge_moment, standardize
from .common import check_file, digest, read_json, write_json
from .manifest import SOURCES, SPLITS, load_manifest


@contextmanager
def exclusive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A failed worker leaves no completion record. A stale lock needs an
    # explicit operator check, rather than a second writer guessing it is safe.
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def blocks(record, contract, denominator, chunk_size):
    check_file(record["root"])
    path = Path(record["root"]["path"])
    before = path.stat()
    seen_entries = np.zeros(record["entries"], dtype=bool)
    row = 0
    # Local C1 files only. Explicit mmap avoids the asynchronous fsspec reader
    # and permits bounded, synchronous reads on the shared BRUX filesystem.
    with uproot.open(path, handler=uproot.source.file.MemmapSource) as source:
        tree = source["Events"]
        keys = branches(contract)
        if not set(keys).issubset(tree.keys()):
            raise ValueError(f"Missing required C1 branches: {path}")
        for arrays in tree.iterate(keys, step_size=chunk_size, library="np"):
            entry = arrays["B0SourceEntry"]
            result = convert(arrays, contract, record, denominator, row)
            if seen_entries[entry].any():
                raise ValueError("Repeated source entry across chunks")
            seen_entries[entry] = True
            row += len(entry)
            yield result
        if row != tree.num_entries:
            raise ValueError("Incomplete ROOT iteration")
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("C1 ROOT changed while being read")


def count_block(report, block):
    n = len(block["META/event"])
    report["selected"] += n
    report["assignment_eligible"] += int(block["TARGETS/had_top/MASK"].sum())
    report["W_label_valid"] += int(block["AUX/w_decay_valid"].sum())
    report["extra_b_label_valid"] += int(block["AUX/extra_b_valid"].sum())
    report["historical_test_exposure"] += int(block["META/historical_test_exposure"].sum())
    report["primary_test_eligible"] += int(block["META/primary_test_eligible"].sum())
    weight = block["AUX/nominal_signed_weight"]
    report["sumw"] += float(weight.sum())
    report["sumw2"] += float(np.square(weight).sum())
    report["sum_absw"] += float(np.abs(weight).sum())
    for name, key in (
        ("W_decay", "CLASSIFICATIONS/EVENT/w_decay"),
        ("extra_b_quarks", "META/GenNExtraBQuarks"),
        ("extra_b_bin", "CLASSIFICATIONS/EVENT/extra_b_bin"),
    ):
        values, counts = np.unique(block[key], return_counts=True)
        hist = report["histograms"].setdefault(name, {})
        for value, count in zip(values, counts, strict=True):
            hist[str(value)] = hist.get(str(value), 0) + int(count)


def empty_counts():
    return {
        "selected": 0,
        "assignment_eligible": 0,
        "W_label_valid": 0,
        "extra_b_label_valid": 0,
        "historical_test_exposure": 0,
        "primary_test_eligible": 0,
        "sumw": 0.0,
        "sumw2": 0.0,
        "sum_absw": 0.0,
        "histograms": {},
    }


def merge_counts(reports):
    total = empty_counts()
    for report in reports:
        for key in total:
            if key != "histograms":
                total[key] += report[key]
        for name, counts in report["histograms"].items():
            hist = Counter(total["histograms"].get(name, {}))
            hist.update(counts)
            total["histograms"][name] = dict(hist)
    return total


def append_hdf(file, block, offset):
    size = len(block["META/event"])
    for key, array in block.items():
        if key not in file:
            file.create_dataset(
                key,
                shape=(0, *array.shape[1:]),
                maxshape=(None, *array.shape[1:]),
                chunks=(4096, *array.shape[1:]),
                dtype=array.dtype,
                compression="lzf",
                shuffle=True,
            )
        dataset = file[key]
        dataset.resize(offset + size, axis=0)
        dataset[offset : offset + size] = array
    return offset + size


def same_counts(left, right):
    floats = {"sumw", "sumw2", "sum_absw"}
    return left.keys() == right.keys() and all(
        np.isclose(left[k], right[k], rtol=1e-12, atol=1e-15)
        if k in floats
        else left[k] == right[k]
        for k in left
    )


def run_shard(directory, shard_id, phase, chunk_size=20000):
    directory = Path(directory)
    manifest, manifest_sha = load_manifest(directory)
    shard = next(s for s in manifest["shards"] if s["id"] == shard_id)
    if phase not in ("scan", "write") or chunk_size < 1:
        raise ValueError("Invalid worker phase/chunk size")
    contract = manifest["contract"]
    report_path = directory / phase / f"{shard_id}.json"
    hdf_path = directory / "shards" / f"{shard_id}.h5"
    normalization = read_json(directory / "normalization.json") if phase == "write" else None
    norm_sha = digest(directory / "normalization.json") if normalization else None
    if normalization and normalization["manifest_sha256"] != manifest_sha:
        raise ValueError("Normalization belongs to another manifest")
    if report_path.exists():
        report = read_json(report_path)
        if report["manifest_sha256"] != manifest_sha or report["normalization_sha256"] != norm_sha:
            raise ValueError("Existing worker result belongs to another revision")
        if phase == "write":
            check_file(report["hdf5"])
        return report
    with exclusive(directory / "locks" / f"{phase}-{shard_id}.lock"):
        counts, moments, weights, per_file = empty_counts(), {}, {}, []
        tmp = hdf_path.with_suffix(f".{os.getpid()}.tmp")
        hdf_path.parent.mkdir(parents=True, exist_ok=True)
        file = h5py.File(tmp, "w", libver=("v110", "v110")) if phase == "write" else None
        try:
            offset = 0
            for file_id in shard["file_ids"]:
                record = manifest["files"][file_id]
                if (
                    record["file_id"] != file_id
                    or record["sample"] != shard["sample"]
                    or record["split"] != shard["split"]
                ):
                    raise ValueError("Invalid shard partition")
                current = empty_counts()
                denominator = manifest["sources"][record["sample"]]["global_np_nominal"]
                for block in blocks(record, contract, denominator, chunk_size):
                    count_block(current, block)
                    if phase == "scan" and shard["split"] == "train":
                        add_moments(moments, block, contract)
                        for stratum in np.unique(block["AUX/stratum"]):
                            selected = block["AUX/stratum"] == stratum
                            key = f"{record['sample']}/{stratum}"
                            values = weights.setdefault(key, {"count": 0, "sum_abs": 0.0})
                            values["count"] += int(selected.sum())
                            values["sum_abs"] += float(block["AUX/absolute_weight"][selected].sum())
                    if file is not None:
                        offset = append_hdf(
                            file,
                            standardize(block, normalization, contract, record["sample"]),
                            offset,
                        )
                per_file.append({"file_id": file_id, "counts": current})
                counts = merge_counts((counts, current))
            report = {
                "manifest_sha256": manifest_sha,
                "normalization_sha256": norm_sha,
                "shard": shard,
                "counts": counts,
                "files": per_file,
                "moments": moments,
                "weights": weights,
            }
            if file is not None:
                expected = read_json(directory / "scan" / f"{shard_id}.json")
                same_files = len(expected["files"]) == len(per_file) and all(
                    a["file_id"] == b["file_id"] and same_counts(a["counts"], b["counts"])
                    for a, b in zip(expected["files"], per_file, strict=True)
                )
                if expected["manifest_sha256"] != manifest_sha or not same_files:
                    raise ValueError("Write coverage/weights differ from the verified scan")
                if offset != counts["selected"] or offset == 0:
                    raise ValueError("Empty or incomplete HDF5 shard")
                file.attrs.update(
                    manifest_sha256=manifest_sha,
                    normalization_sha256=norm_sha,
                    complete=True,
                    schema_version=1,
                    training_started=False,
                )
                file.close()
                file = None
                os.replace(tmp, hdf_path)
                report["hdf5"] = {
                    "path": str(hdf_path.resolve()),
                    "sha256": digest(hdf_path),
                    "bytes": hdf_path.stat().st_size,
                }
            write_json(report_path, report)
            return report
        finally:
            if file is not None:
                file.close()
            tmp.unlink(missing_ok=True)


def reports_for(directory, manifest, manifest_sha, phase):
    reports = []
    seen = set()
    for shard in manifest["shards"]:
        path = Path(directory) / phase / f"{shard['id']}.json"
        report = read_json(path)
        if report["manifest_sha256"] != manifest_sha or report["shard"] != shard:
            raise ValueError(f"Changed worker result: {path}")
        ids = [f["file_id"] for f in report["files"]]
        if ids != shard["file_ids"] or seen.intersection(ids):
            raise ValueError("Repeated or incomplete input coverage")
        seen.update(ids)
        reports.append(report)
    if seen != set(range(len(manifest["files"]))):
        raise ValueError("Missing original input files")
    return reports


def verify_coverage(manifest, reports):
    counts = {}
    for source in SOURCES:
        source_reports = [r for r in reports if r["shard"]["sample"] == source]
        counts[source] = merge_counts(r["counts"] for r in source_reports)
        if manifest["scope"] == "full":
            expected = manifest["sources"][source]["c1_report"]
            for key in ("selected", "assignment_eligible", "W_label_valid", "extra_b_label_valid"):
                if counts[source][key] != expected["counts"][key]:
                    raise ValueError(f"C1/C2 count mismatch: {source}/{key}")
            for key in ("W_decay", "extra_b_quarks"):
                if counts[source]["histograms"][key] != expected["histograms"][key]:
                    raise ValueError(f"C1/C2 truth histogram mismatch: {source}/{key}")
    return counts


def fit(directory):
    directory = Path(directory)
    manifest, manifest_sha = load_manifest(directory)
    with exclusive(directory / "locks/fit.lock"):
        reports = reports_for(directory, manifest, manifest_sha, "scan")
        counts = verify_coverage(manifest, reports)
        moments, weights, fit_shards = {}, {}, []
        for report in reports:
            if report["shard"]["split"] != "train":
                if report["moments"] or report["weights"]:
                    raise ValueError("Evaluation statistics must not enter normalization")
                continue
            fit_shards.append(report["shard"]["id"])
            for key, value in report["moments"].items():
                moments[key] = merge_moment(moments.get(key, [0, 0.0, 0.0]), value)
            for key, value in report["weights"].items():
                stat = weights.setdefault(key, {"count": 0, "sum_abs": 0.0})
                stat["count"] += value["count"]
                stat["sum_abs"] += value["sum_abs"]
        features = {}
        for key in feature_keys(manifest["contract"]):
            count, mean, m2 = moments.get(key, [0, 0.0, 0.0])
            std = float(np.sqrt(max(0.0, m2 / count))) if count else 0.0
            features[key] = {
                "count": count,
                "mean": mean,
                "scale": std if std >= 1e-5 else 1.0,
                "zero_support": count == 0,
                "constant": std < 1e-5,
            }
        for value in weights.values():
            value["mean_abs"] = value["sum_abs"] / value["count"]
        result = {
            "manifest_sha256": manifest_sha,
            "fit_split": "train",
            "fit_shards": fit_shards,
            "features": features,
            "weights": weights,
            "source_counts": counts,
            "missing_weight_stratum_scale": 1.0,
            "scan_reports": {
                r["shard"]["id"]: digest(directory / "scan" / f"{r['shard']['id']}.json")
                for r in reports
            },
        }
        write_json(directory / "normalization.json", result)
        return result


def event_definition(contract):
    lines = [
        "# Values standardized by C2; validity bits stay binary.",
        "INPUTS:",
        "  SEQUENTIAL:",
        "    Jets:",
    ]
    for feature in contract["jet_features"]:
        lines += [f"      {feature}: 'false'", f"      {feature}_valid: 'false'"]
    lines += ["  GLOBAL:", "    Event:"]
    for feature in contract["event_features"]:
        lines += [f"      {feature}: 'false'", f"      {feature}_valid: 'false'"]
    lines += [
        "EVENT:",
        "  had_top:",
        "    - b: Jets",
        "    - q1: Jets",
        "    - q2: Jets",
        "  lep_top:",
        "    - b: Jets",
        "PERMUTATIONS:",
        "  had_top:",
        "    - [q1, q2]",
    ]
    return "\n".join(lines) + "\n"


def make_view(path, reports, manifest_sha, norm_sha):
    """Portable relative HDF5 virtual datasets; retain the shards/ tree on copy."""
    descriptors = []
    for report in reports:
        check_file(report["hdf5"])
        with h5py.File(report["hdf5"]["path"], "r") as file:
            fields = {}
            file.visititems(
                lambda name, obj, fields=fields: (
                    fields.update({name: (obj.shape, obj.dtype)})
                    if isinstance(obj, h5py.Dataset)
                    else None
                )
            )
            if (
                file.attrs.get("manifest_sha256") != manifest_sha
                or file.attrs.get("normalization_sha256") != norm_sha
            ):
                raise ValueError("Shard header provenance mismatch")
        descriptors.append((report, fields))
    first = descriptors[0][1]
    total = sum(r["counts"]["selected"] for r, _ in descriptors)
    tmp = path.with_suffix(".tmp")
    # HDF5 2.x "latest" datatypes cannot be read by the pinned SPANet HDF5 1.x.
    # VDS requires 1.10; pin both bounds for portable enum/bool datatypes too.
    with h5py.File(tmp, "w", libver=("v110", "v110")) as target:
        for key, (shape, dtype) in first.items():
            layout = h5py.VirtualLayout(shape=(total, *shape[1:]), dtype=dtype)
            offset = 0
            for report, fields in descriptors:
                if (
                    set(fields) != set(first)
                    or fields[key][1] != dtype
                    or fields[key][0][1:] != shape[1:]
                ):
                    raise ValueError("Incompatible shard schemas")
                n = report["counts"]["selected"]
                if fields[key][0][0] != n:
                    raise ValueError("Incomplete shard column")
                relative = os.path.relpath(report["hdf5"]["path"], path.parent)
                layout[offset : offset + n] = h5py.VirtualSource(
                    relative, key, shape=(n, *shape[1:])
                )
                offset += n
            target.create_virtual_dataset(key, layout)
        target.attrs.update(
            manifest_sha256=manifest_sha, normalization_sha256=norm_sha, complete=True
        )
    os.replace(tmp, path)


def finalize(directory):
    directory = Path(directory)
    manifest, manifest_sha = load_manifest(directory)
    norm_sha = digest(directory / "normalization.json")
    normalization = read_json(directory / "normalization.json")
    if normalization["manifest_sha256"] != manifest_sha:
        raise ValueError("Normalization belongs to another dataset")
    with exclusive(directory / "locks/finalize.lock"):
        reports = reports_for(directory, manifest, manifest_sha, "write")
        counts = verify_coverage(manifest, reports)
        for r in reports:
            if r["normalization_sha256"] != norm_sha:
                raise ValueError("Shard used obsolete normalization")
            check_file(
                {
                    "path": str(directory / "scan" / f"{r['shard']['id']}.json"),
                    "sha256": normalization["scan_reports"][r["shard"]["id"]],
                }
            )
        views = {}
        for split in SPLITS:
            for source in (None, *SOURCES):
                selected = [
                    r
                    for r in reports
                    if r["shard"]["split"] == split
                    and (source is None or r["shard"]["sample"] == source)
                ]
                if not selected:
                    raise ValueError("Missing source/split coverage")
                name = f"{source + '-' if source else ''}{split}.h5"
                make_view(directory / name, selected, manifest_sha, norm_sha)
                views[name] = {
                    "sha256": digest(directory / name),
                    "events": sum(r["counts"]["selected"] for r in selected),
                }
        definition = event_definition(manifest["contract"])
        (directory / "event-reconstruction.yaml").write_text(definition)
        (directory / "event-joint.yaml").write_text(
            definition + "CLASSIFICATIONS:\n  EVENT:\n    - w_decay\n    - extra_b_bin\n"
        )
        result = {
            "state": "complete",
            "scope": manifest["scope"],
            "checkpoint": "C2",
            "manifest_sha256": manifest_sha,
            "normalization_sha256": norm_sha,
            "counts": counts,
            "views": views,
            "training_started": False,
            "shards": {r["shard"]["id"]: r["hdf5"] for r in reports},
            "split_counts": {
                split: merge_counts(r["counts"] for r in reports if r["shard"]["split"] == split)
                for split in SPLITS
            },
            "limitations": manifest["contract"]["limitations"],
            "event_definitions": {
                name: digest(directory / name)
                for name in ("event-reconstruction.yaml", "event-joint.yaml")
            },
        }
        write_json(directory / "completion.json", result)
        return result


def verify(directory):
    """Required before consuming virtual views, including after transfer."""
    directory = Path(directory)
    completion = read_json(directory / "completion.json")
    if completion["state"] != "complete":
        raise ValueError("Dataset is not complete")
    for name, sha in (
        ("manifest.json", completion["manifest_sha256"]),
        ("normalization.json", completion["normalization_sha256"]),
        *completion["event_definitions"].items(),
    ):
        check_file({"path": str(directory / name), "sha256": sha})
    for name, record in completion["shards"].items():
        check_file({**record, "path": str(directory / "shards" / f"{name}.h5")})
    for name, record in completion["views"].items():
        check_file({"path": str(directory / name), "sha256": record["sha256"]})
        with h5py.File(directory / name, "r") as file:
            if file["META/event"].shape != (record["events"],):
                raise ValueError("Virtual view has wrong size")
            if not file["INPUTS/Jets/MASK"][[0, record["events"] - 1]].any(1).all():
                raise ValueError("Virtual sources are missing or unreadable")
    result = {
        "state": "verified",
        "scope": completion["scope"],
        "manifest_sha256": completion["manifest_sha256"],
        "completion_sha256": digest(directory / "completion.json"),
        "training_started": False,
    }
    write_json(directory / "verification.json", result)
    return result
