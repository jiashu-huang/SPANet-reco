"""Read physical C2 shards in bounded blocks; keep supervision outside inputs."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from spanet.dataset.types import Source

from spanet_reco.c2.common import content_digest, digest, read_json, write_json
from spanet_reco.grand.schema import verify_c2

TASKS = ("had_top", "lep_top", "EVENT/w_decay", "EVENT/extra_b_bin")
ROLES = ("had_top/b", "had_top/q1", "had_top/q2", "lep_top/b")
BLOCK_ROWS = 4096


def file_identity(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


@dataclass
class Batch:
    inputs: dict
    targets: dict
    masks: dict
    weights: dict
    metadata: dict

    def __len__(self):
        return len(self.inputs["Jets"].data)

    def to(self, device):
        return Batch(
            {k: Source(v.data.to(device), v.mask.to(device)) for k, v in self.inputs.items()},
            *(
                {k: v.to(device) for k, v in group.items()}
                for group in (self.targets, self.masks, self.weights)
            ),
            self.metadata,
        )

    def select(self, index):
        return Batch(
            {k: Source(v.data[index], v.mask[index]) for k, v in self.inputs.items()},
            *(
                {k: v[index] for k, v in group.items()}
                for group in (self.targets, self.masks, self.weights, self.metadata)
            ),
        )


def validate_supervision(batch):
    """Reject malformed truth, without letting one task veto another task."""
    n = len(batch)
    if any(set(group) != set(TASKS) for group in (batch.targets, batch.masks, batch.weights)):
        raise ValueError("Exactly four supervision tasks are required")
    for name in TASKS:
        target, mask, weight = batch.targets[name], batch.masks[name], batch.weights[name]
        shape = (n, 3 if name == "had_top" else 1) if name in TASKS[:2] else (n,)
        if target.dtype != torch.int64 or target.shape != shape:
            raise ValueError(f"Invalid target shape/type: {name}")
        if mask.dtype != torch.bool or mask.shape != (n,):
            raise ValueError(f"Invalid mask: {name}")
        if (
            not weight.is_floating_point()
            or weight.shape != (n,)
            or weight.requires_grad
            or not torch.isfinite(weight).all()
            or (weight < 0).any()
        ):
            raise ValueError(f"Learning weights must be finite and nonnegative: {name}")
        if len({target.device, mask.device, weight.device, batch.inputs["Jets"].data.device}) != 1:
            raise ValueError("Supervision and input devices differ")
        if name in TASKS[2:]:
            classes = 2 if name == TASKS[2] else 5
            if ((target < -1) | (target >= classes)).any() or not torch.equal(mask, target >= 0):
                raise ValueError(f"Classification target/mask mismatch: {name}")
        elif (target[~mask] != -1).any():
            raise ValueError("Masked assignment targets must use -1")
    if not torch.equal(batch.masks["had_top"], batch.masks["lep_top"]):
        raise ValueError("B0 requires the shared full-match mask on both branches")
    valid = batch.masks["had_top"]
    roles = torch.cat([batch.targets[k][valid] for k in TASKS[:2]], 1)
    jets = batch.inputs["Jets"].mask[valid]
    if ((roles < 0) | (roles >= jets.shape[1])).any():
        raise ValueError("Assignment outside retained jets")
    if roles.numel() and (
        not jets.gather(1, roles).all() or (roles.sort(1).values.diff(dim=1) == 0).any()
    ):
        raise ValueError("Assignment references padding or reuses a jet")


def catalog_from_c2(directory):
    directory = Path(directory)
    cert = verify_c2(directory)
    manifest = read_json(directory / "manifest.json")
    complete = read_json(directory / "completion.json")
    return {
        "format": "c4-physical-catalog-v1",
        "provenance": cert["evidence"],
        "contract": manifest["contract"],
        "split_counts": complete["split_counts"],
        "shards": [
            {
                **{k: shard[k] for k in ("id", "sample", "split")},
                "relative_path": f"shards/{shard['id']}.h5",
                "bytes": complete["shards"][shard["id"]]["bytes"],
                "sha256": complete["shards"][shard["id"]]["sha256"],
            }
            for shard in manifest["shards"]
        ],
    }


def check_shard(path, shard, catalog, *, hash_file=True):
    if path.stat().st_size != shard["bytes"]:
        raise ValueError(f"Changed shard size: {path}")
    if hash_file and digest(path) != shard["sha256"]:
        raise ValueError(f"Changed physical shard: {path}")
    with h5py.File(path, "r") as file:
        if not file.attrs.get("complete", False):
            raise ValueError(f"Incomplete shard: {path}")
        for name in ("manifest", "normalization"):
            if file.attrs[f"{name}_sha256"] != catalog["provenance"][f"{name}.json"]:
                raise ValueError(f"Changed shard provenance: {path}")
        n = len(file["AUX/stratum"])

        def check_dataset(name, node):
            if isinstance(node, h5py.Dataset):
                if node.is_virtual or not node.shape or node.shape[0] != n:
                    raise ValueError(f"Virtual or inconsistent physical column: {name}")

        file.visititems(check_dataset)
    return n


def build_index(dataset, output, *, catalog=None, splits=("train", "validation"), progress=print):
    """Resumable per-shard index. Read labels/masks only; hash physical inputs once.

    Store uint32 row indices, chunked into bounded shuffle blocks. No observable
    is copied. Test rows are deliberately excluded from this training index.
    """
    dataset, output = Path(dataset), Path(output)
    if not set(splits) <= {"train", "validation"} or not splits:
        raise ValueError("Training index supports train/validation only; test stays reserved")
    output.mkdir(parents=True, exist_ok=True)
    catalog = catalog_from_c2(dataset) if catalog is None else catalog
    definition = {"catalog": catalog, "splits": list(splits), "block_rows": BLOCK_ROWS}
    binding = content_digest(definition)
    if (output / "definition.json").exists():
        if read_json(output / "definition.json") != definition:
            raise ValueError("Index belongs to a different dataset or split selection")
    else:
        write_json(output / "definition.json", definition)
    reports = []
    for sid, shard in enumerate(catalog["shards"]):
        if shard["split"] not in splits:
            continue
        path, part = dataset / shard["relative_path"], output / shard["id"]
        part.mkdir(exist_ok=True)
        report_path = part / "report.json"
        if report_path.exists():
            report = read_json(report_path)
            if report["binding"] != binding or report["identity"] != file_identity(path):
                raise ValueError(f"Changed input to existing index: {path}")
            for name, sha in report["files"].items():
                if digest(part / name) != sha:
                    raise ValueError(f"Damaged row index: {part / name}")
            reports.append(report)
            continue
        before = file_identity(path)
        n = check_shard(path, shard, catalog)
        if n >= 2**32:
            raise ValueError("A physical shard exceeds the uint32 row-index contract")
        blocks, counts = {}, {"rows": n, "matched": 0, "strata": [0] * 5}
        names = ["matched", *(f"stratum{i}" for i in range(5))]
        handles = {name: (part / f"{name}.bin").open("wb") for name in names}
        try:
            with h5py.File(path, "r") as file:
                for start in range(0, n, BLOCK_ROWS):
                    stop = min(start + BLOCK_ROWS, n)
                    full = file["TARGETS/had_top/MASK"][start:stop]
                    strata = file["AUX/stratum"][start:stop]
                    w = file["CLASSIFICATIONS/EVENT/w_decay"][start:stop]
                    nb = file["CLASSIFICATIONS/EVENT/extra_b_bin"][start:stop]
                    expected = np.select(
                        (w == 1, (w == 0) & (nb == 0), (w == 0) & (nb > 0), (w == 0) & (nb == -1)),
                        (0, 1, 2, 3),
                        default=4,
                    )
                    if full.dtype.kind != "b" or not np.array_equal(strata, expected):
                        raise ValueError("Index truth strata or matching mask is invalid")
                    if not np.array_equal(full, file["TARGETS/lep_top/MASK"][start:stop]):
                        raise ValueError("Inconsistent branch masks")
                    for name, mask in [
                        ("matched", full),
                        *[(f"stratum{i}", strata == i) for i in range(5)],
                    ]:
                        rows = (np.flatnonzero(mask) + start).astype("<u4")
                        if not len(rows):
                            continue
                        offset = handles[name].tell() // 4
                        rows.tofile(handles[name])
                        blocks.setdefault(name, []).append([offset, len(rows)])
                    counts["matched"] += int(full.sum())
                    for i in range(5):
                        counts["strata"][i] += int((strata == i).sum())
        finally:
            for handle in handles.values():
                handle.close()
        if before != file_identity(path):
            raise ValueError("Physical input changed during indexing")
        report = {
            "binding": binding,
            "shard_id": sid,
            "identity": before,
            "counts": counts,
            "blocks": blocks,
            "files": {f"{name}.bin": digest(part / f"{name}.bin") for name in names},
        }
        write_json(report_path, report)
        reports.append(report)
        progress(f"Indexed {shard['id']}: {n:,} rows")
    pools = {}
    for report in reports:
        sid = report["shard_id"]
        shard = catalog["shards"][sid]
        for name, blocks in report["blocks"].items():
            pool = (
                f"{shard['split']}/matched/{shard['sample']}"
                if name == "matched"
                else f"{shard['split']}/{name}"
            )
            entry = pools.setdefault(pool, {"count": 0, "blocks": []})
            relative = f"{shard['id']}/{name}.bin"
            for offset, count in blocks:
                entry["blocks"].append([sid, relative, offset, count])
                entry["count"] += count
    for split in splits:
        subset = [r for r in reports if catalog["shards"][r["shard_id"]]["split"] == split]
        expected = catalog["split_counts"][split]
        if sum(r["counts"]["rows"] for r in subset) != expected["selected"]:
            raise ValueError("Index does not cover the complete split")
        if sum(r["counts"]["matched"] for r in subset) != expected["assignment_eligible"]:
            raise ValueError("Index matching count differs from C2")
    result = {
        "format": "c4-sampling-index-v1",
        "state": "complete",
        "definition": definition,
        "binding": binding,
        "pools": pools,
        "reports": reports,
    }
    result["index_hash"] = content_digest(result)
    write_json(output / "index.json", result)
    return result


def load_index(directory):
    result = read_json(Path(directory) / "index.json")
    if result["state"] != "complete" or result["index_hash"] != content_digest(
        {k: v for k, v in result.items() if k != "index_hash"}
    ):
        raise ValueError("Incomplete or modified sampling index")
    # Validate the small on-disk index files once before sampling; no event arrays.
    for report in result["reports"]:
        shard = result["definition"]["catalog"]["shards"][report["shard_id"]]
        for name, sha in report["files"].items():
            if digest(Path(directory) / shard["id"] / name) != sha:
                raise ValueError("Sampling row file changed")
    return result


class PhysicalReader:
    """LRU of bounded contiguous blocks, never a virtual view or full input array."""

    def __init__(self, dataset, index, specification, *, cache_blocks=4, rare_cache_rows=4096):
        if not 1 <= cache_blocks <= 32:
            raise ValueError("Use between one and 32 cached blocks")
        if not 0 <= rare_cache_rows <= 4096:
            raise ValueError("Rare-row cache is bounded at 4096 events")
        self.dataset = Path(dataset)
        self.index = index
        self.catalog = index["definition"]["catalog"]
        self.specification = specification
        for key in ("manifest.json", "normalization.json"):
            if specification["provenance"][key] != self.catalog["provenance"][key]:
                raise ValueError("Model and data provenance disagree")
        self.identities = {r["shard_id"]: r["identity"] for r in index["reports"]}
        self.cache_blocks, self.cache = cache_blocks, OrderedDict()
        self.rare_cache_rows, self.rare_cache = rare_cache_rows, OrderedDict()
        self.rare_cache_hits = self.physical_blocks_read = 0
        self.max_loaded_rows = 0

    def _check_identity(self, sid):
        shard = self.catalog["shards"][sid]
        path = self.dataset / shard["relative_path"]
        identity = file_identity(path)  # Missing files must fail even on a cache hit.
        if identity != self.identities.get(sid):
            check_shard(path, shard, self.catalog)
            self.identities[sid] = identity
            self.cache = OrderedDict((k, v) for k, v in self.cache.items() if k[0] != sid)
            self.rare_cache = OrderedDict((k, v) for k, v in self.rare_cache.items() if k[0] != sid)
        return path, identity

    def _block(self, sid, start):
        path, identity = self._check_identity(sid)
        key = (sid, start)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        arrays = {}
        with h5py.File(path, "r") as file:
            stop = min(start + BLOCK_ROWS, len(file["AUX/stratum"]))
            if not 0 <= start < stop:
                raise ValueError("Row reference outside physical shard")
            keys = [
                *(f"TARGETS/{name}" for name in ROLES),
                *(f"TARGETS/{name}/{field}" for name in TASKS[:2] for field in ("MASK", "WEIGHT")),
                *(f"CLASSIFICATIONS/{name}" for name in TASKS[2:]),
                "AUX/w_decay_valid",
                "AUX/extra_b_valid",
                "AUX/learning_weight",
                "AUX/nominal_signed_weight",
                "AUX/stratum",
                "META/source_id",
                "META/file_id",
                "META/B0SourceEntry",
            ]
            for group, field in (("Jets", "jet_features"), ("Event", "event_features")):
                keys += [f"INPUTS/{group}/MASK"]
                keys += [
                    f"INPUTS/{group}/{channel}"
                    for name in self.specification[field]
                    for channel in (name, name + "_valid")
                ]
            for name in keys:
                if file[name].is_virtual:
                    raise ValueError("Training requires physical inputs")
                arrays[name] = file[name][start:stop]
        if file_identity(path) != identity:
            raise ValueError("Input changed while reading")
        self.max_loaded_rows = max(self.max_loaded_rows, stop - start)
        self.physical_blocks_read += 1
        self.cache[key] = arrays
        while len(self.cache) > self.cache_blocks:
            self.cache.popitem(last=False)
        # Unknown-count background rows are sparse and sampled frequently by
        # the frozen C0 policy. Cache detached rows, never views that retain
        # thousands of otherwise unused events. This changes I/O only.
        for row in np.flatnonzero(arrays["AUX/stratum"] == 3):
            self.rare_cache[(sid, start + int(row))] = {
                name: np.array(values[row], copy=True) for name, values in arrays.items()
            }
            while len(self.rare_cache) > self.rare_cache_rows:
                self.rare_cache.popitem(last=False)
        return arrays

    def cache_statistics(self):
        return {
            "physical_blocks_read": self.physical_blocks_read,
            "max_rows_per_read": self.max_loaded_rows,
            "blocks_cached": len(self.cache),
            "rare_rows_cached": len(self.rare_cache),
            "rare_cache_hits": self.rare_cache_hits,
            "array_bytes": sum(
                value.nbytes
                for cache in (self.cache, self.rare_cache)
                for arrays in cache.values()
                for value in arrays.values()
            ),
        }

    def read(self, references, *, split="train"):
        refs = np.asarray(references)
        if refs.dtype != np.uint64 or refs.ndim != 1 or not 0 < len(refs) <= 4096:
            raise ValueError("Read 1–4096 uint64 row references at a time")
        if split not in ("train", "validation"):
            raise ValueError("Test data are reserved for C7")
        sids, rows = refs >> np.uint64(32), refs & np.uint64(2**32 - 1)
        keys = np.column_stack((sids, rows // BLOCK_ROWS))
        output = {}
        for sid, block in np.unique(keys, axis=0):
            sid, start = int(sid), int(block) * BLOCK_ROWS
            if sid >= len(self.catalog["shards"]) or self.catalog["shards"][sid]["split"] != split:
                raise ValueError("Row reference crosses the requested protected split")
            positions = np.flatnonzero((sids == sid) & (rows // BLOCK_ROWS == block))
            self._check_identity(sid)
            row_keys = [(sid, int(row)) for row in rows[positions]]
            if all(key in self.rare_cache for key in row_keys):
                data = {
                    name: np.stack([self.rare_cache[key][name] for key in row_keys])
                    for name in self.rare_cache[row_keys[0]]
                }
                self.rare_cache_hits += len(row_keys)
                for key in row_keys:
                    self.rare_cache.move_to_end(key)
            else:
                block_data = self._block(sid, start)
                data = {
                    name: values[(rows[positions] - start).astype(np.int64)]
                    for name, values in block_data.items()
                }
            for name, values in data.items():
                if name not in output:
                    output[name] = np.empty((len(refs), *values.shape[1:]), dtype=values.dtype)
                output[name][positions] = values
        a = {
            name: torch.from_numpy(values)
            for name, values in output.items()
            if not name.startswith("META/")
        }
        inputs = {}
        for group, field in (("Jets", "jet_features"), ("Event", "event_features")):
            values = torch.stack(
                [
                    a[f"INPUTS/{group}/{channel}"].float()
                    for name in self.specification[field]
                    for channel in (name, name + "_valid")
                ],
                -1,
            )
            mask = a[f"INPUTS/{group}/MASK"]
            if group == "Event":
                values, mask = values[:, None, :], mask[:, None]
            inputs[group] = Source(values, mask)
        targets = {
            "had_top": torch.stack([a[f"TARGETS/{k}"] for k in ROLES[:3]], 1),
            "lep_top": a["TARGETS/lep_top/b"][:, None],
            **{name: a[f"CLASSIFICATIONS/{name}"] for name in TASKS[2:]},
        }
        masks = {
            **{name: a[f"TARGETS/{name}/MASK"] for name in TASKS[:2]},
            TASKS[2]: a["AUX/w_decay_valid"],
            TASKS[3]: a["AUX/extra_b_valid"],
        }
        weights = {
            **{name: a[f"TARGETS/{name}/WEIGHT"] for name in TASKS[:2]},
            **{name: a["AUX/learning_weight"] for name in TASKS[2:]},
        }
        # Preserve unsigned event identities as NumPy; Torch 2.3 cannot construct uint64.
        metadata = {
            "source_id": output["META/source_id"],
            "stratum": output["AUX/stratum"],
            "file_id": output["META/file_id"],
            "entry": output["META/B0SourceEntry"],
            "signed_weight": output["AUX/nominal_signed_weight"],
            "references": refs.copy(),
        }
        batch = Batch(inputs, targets, masks, weights, metadata)
        validate_supervision(batch)
        return batch
