"""Freeze original-file lineage, historical exposure and deterministic splits."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .common import checked_json, code_digest, content_digest, digest, read_json, write_json

SOURCES = ("TT2Q", "TTCB", "TTBB")
SPLITS = ("train", "validation", "test")


def assign_groups(files, links, seed):
    """Connected replicas/old aggregates stay together, independent of input order."""
    parent = {f["source_lfn"]: f["source_lfn"] for f in files}
    if len(parent) != len(files):
        raise ValueError("Duplicate original MiniAOD lineage; resolve before freezing")

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for group in links:
        if not group or any(x not in parent for x in group):
            raise ValueError("Unresolved lineage link")
        for x in group[1:]:
            a, b = sorted((root(group[0]), root(x)))
            parent[b] = a
    groups = {}
    for key in sorted(parent):
        groups.setdefault(root(key), []).append(key)
    result = {}
    for members in groups.values():
        group_id = content_digest(members)
        uniform = int(content_digest([seed, group_id])[:16], 16) / 2**64
        split = "train" if uniform < 0.8 else "validation" if uniform < 0.9 else "test"
        for member in members:
            result[member] = (group_id, split)
    return result


def historical_lineage(workspace, files):
    """Resolve known legacy batch-level splits through their frozen input lists.

    Old training membership is recorded, not binding for a fresh model. All
    three members of a historical aggregate are conservatively kept together.
    Performance-test exposure is retained separately and never relabelled clean.
    """
    workspace = Path(workspace)
    by_nano = {f["nano_file"]: f for f in files}
    by_original = {(f["sample"], Path(f["source_lfn"]).stem): f for f in files}
    if len(by_original) != len(files):
        raise ValueError("Ambiguous original-file UUIDs")
    links, evidence, batch_members = [], [], {}
    for source, dataset in (("TT2Q", "TTtoLNu2Q"), ("TTCB", "TTtoLNuCB")):
        path = workspace / "Calib_ChargeTagger_JH/condor/runs" / f"prod_20260908_{dataset}_syst"
        campaign, ref = checked_json(path / "campaign.json")
        evidence.append(ref)
        for job in campaign["jobs"]:
            listing = Path(job["job_dir"]) / "input_list.txt"
            nanos = [s.strip() for s in listing.read_text().splitlines() if s.strip()]
            if len(nanos) != job["n_input_files"]:
                raise ValueError(f"Unresolved historical aggregate: {listing}")
            resolved, aliases = [], []
            for nano in nanos:
                current = by_nano.get(nano)
                if current is None:
                    # C1 replaced incomplete old conversions of the same original
                    # MiniAOD. Their old events are correlated with the recovery.
                    name = Path(nano).name
                    suffix = "_CMSSW_15_CHARGE_NanoAOD.root"
                    key = (source, name.removesuffix(suffix))
                    if not name.endswith(suffix) or key not in by_original:
                        raise ValueError(f"Unresolved historical aggregate: {listing}: {nano}")
                    current = by_original[key]
                    aliases.append(
                        {
                            "historical_nano": nano,
                            "current_nano": current["nano_file"],
                            "original_lfn": current["source_lfn"],
                        }
                    )
                resolved.append(current)
            members = [f["source_lfn"] for f in resolved]
            if any(f["sample"] != source for f in resolved):
                raise ValueError("Historical aggregate mixes sources")
            batch_members[(source, job["batch"])] = members
            links.append(members)
            evidence.append(
                {"path": str(listing), "sha256": digest(listing), "recovered_aliases": aliases}
            )
    histories = {f["source_lfn"]: [] for f in files}
    base = workspace / "SPANet-reco"
    records = (
        base / "data/datasets/mc20260908-v1/summary.json",
        base / "data/datasets/mc20261006-v1/summary.json",
        base / "outputs/inclusive-charm-wp-20261013/splits.json",
    )
    for path in records:
        data, ref = checked_json(path)
        evidence.append(ref)
        maps = [data["split_files"]] if "split_files" in data else list(data.values())
        for splits in maps:
            for split, paths in splits.items():
                if split not in SPLITS:
                    raise ValueError(f"Unknown historical split: {split}")
                for old in paths:
                    source = (
                        "TTCB" if "TTtoLNuCB" in old else "TT2Q" if "TTtoLNu2Q" in old else None
                    )
                    key = (source, Path(old).stem)
                    if key not in batch_members:
                        raise ValueError(f"Unresolved historical source: {old}")
                    for lfn in batch_members[key]:
                        histories[lfn].append(
                            {"record": str(path), "split": split, "aggregate": old}
                        )
    # Keep the known TTBB technical pilot in the ledger too. These ten partial
    # conversions have exact original LFNs; they are not independent new files.
    path = base / "outputs/ttbb-fixweights-pilot-20261017/results/validation_provenance.json"
    pilot, ref = checked_json(path)
    evidence.append(ref)
    for item in pilot["manifest"]["files"]:
        if item["lfn"] not in histories:
            raise ValueError("Unresolved historical TTBB pilot lineage")
        histories[item["lfn"]].append(
            {
                "record": str(path),
                "split": "technical_validation",
                "entry_start": item["skip_events"],
                "entry_stop": item["skip_events"] + item["max_events"],
            }
        )
    return links, histories, evidence


def freeze(c1, workspace, contract_path, output, files_per_shard=40, pilot_groups=0):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to replace frozen dataset directory: {output}")
    if files_per_shard < 1 or pilot_groups < 0:
        raise ValueError("Invalid shard or pilot size")
    contract, contract_ref = checked_json(contract_path)
    readiness, ready_ref = checked_json(Path(c1) / "c1-input-readiness.json")
    if (
        readiness["state"] != "complete"
        or readiness["schema_sha256"] != contract["processor_schema_sha256"]
    ):
        raise ValueError("C1 is incomplete or does not match the C2 contract")
    files, sources = [], {}
    for source in SOURCES:
        report = readiness["sources"][source]
        base = Path(report["campaign"])
        done, done_ref = checked_json(base / "completion.json", report["completion_sha256"])
        publication, pub_ref = checked_json(base / "publication.json", done["publication_sha256"])
        campaign, campaign_ref = checked_json(base / "campaign.json")
        inventory, inventory_ref = checked_json(
            base / "inventory.json", campaign["inventory_sha256"]
        )
        norm, norm_ref = checked_json(done["normalization"])
        if done["state"] != "complete" or len(inventory["files"]) != done["files"]:
            raise ValueError(f"Incomplete source: {source}")
        source_schema = None
        recovery = done.get("recovery") or {}
        for original in inventory["files"]:
            name = original["id"]
            root = publication[f"roots/{name}.root"]
            meta_ref = publication[f"metadata/{name}.kinematics.json"]
            meta, _ = checked_json(meta_ref["path"], meta_ref["sha256"])
            schema = meta["b0_schema"]
            if (
                schema["schema_sha256"] != contract["processor_schema_sha256"]
                or meta["variation"] != "nominal"
            ):
                raise ValueError(f"Wrong feature schema/variation: {name}")
            if (
                schema["jet_features"] != contract["jet_features"]
                or schema["event_features"] != contract["event_features"]
            ):
                raise ValueError(f"Feature allowlist mismatch: {name}")
            source_schema = schema
            files.append(
                {
                    **original,
                    "root": root,
                    "metadata": meta_ref,
                    "processor_commit": recovery.get("processor_commit")
                    if name in recovery.get("files", [])
                    else done["processor_commit"],
                }
            )
        sources[source] = {
            "completion": done_ref,
            "publication": pub_ref,
            "campaign": campaign_ref,
            "inventory": inventory_ref,
            "normalization": norm_ref,
            "b0_schema": source_schema,
            "global_np_nominal": norm["global_np_nominal"],
            "c1_report": report,
        }
    links, histories, evidence = historical_lineage(workspace, files)
    assignments = assign_groups(files, links, contract["split_seed"])
    for f in files:
        f["group_id"], f["split"] = assignments[f["source_lfn"]]
        f["historical_membership"] = histories[f["source_lfn"]]
        f["historical_test_exposure"] = any(
            x["split"] == "test" for x in f["historical_membership"]
        )
    if pilot_groups:
        chosen = set()
        for source in SOURCES:
            for split in SPLITS:
                groups = sorted(
                    {f["group_id"] for f in files if f["sample"] == source and f["split"] == split}
                )
                if not groups:
                    raise ValueError("Pilot cannot cover every source and split")
                chosen.update(groups[:pilot_groups])
        files = [f for f in files if f["group_id"] in chosen]
    files.sort(key=lambda f: (f["sample"], f["source_lfn"]))
    for index, f in enumerate(files):
        f["file_id"] = index
    shards = []
    for source in SOURCES:
        for split in SPLITS:
            ids = [f["file_id"] for f in files if f["sample"] == source and f["split"] == split]
            for start in range(0, len(ids), files_per_shard):
                shards.append(
                    {
                        "id": f"{source}-{split}-{start // files_per_shard:04d}",
                        "sample": source,
                        "split": split,
                        "file_ids": ids[start : start + files_per_shard],
                    }
                )
    manifest = {
        "version": 1,
        "scope": "pilot" if pilot_groups else "full",
        "contract": contract,
        "contract_reference": contract_ref,
        "code_sha256": code_digest(),
        "c1": ready_ref,
        "sources": sources,
        "historical_evidence": evidence,
        "files": files,
        "shards": shards,
        "split_file_counts": dict(Counter(f["sample"] + "/" + f["split"] for f in files)),
        "training_started": False,
    }
    output.mkdir(parents=True)
    write_json(output / "manifest.json", manifest)
    return manifest


def load_manifest(directory):
    path = Path(directory) / "manifest.json"
    manifest = read_json(path)
    if manifest["code_sha256"] != code_digest():
        raise ValueError("Builder changed after manifest freeze; create a new revision")
    group_splits, lfns, uuids = {}, set(), set()
    for i, record in enumerate(manifest["files"]):
        if record["file_id"] != i or record["source_lfn"] in lfns or record["nano_uuid"] in uuids:
            raise ValueError("Duplicate or invalid file identity in manifest")
        lfns.add(record["source_lfn"])
        uuids.add(record["nano_uuid"])
        existing = group_splits.setdefault(record["group_id"], record["split"])
        if existing != record["split"]:
            raise ValueError("Lineage group crosses dataset splits")
    return manifest, digest(path)
