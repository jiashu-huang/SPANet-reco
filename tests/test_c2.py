"""C2 boundary checks: truth meaning, leakage, provenance and native HDF5."""

import json
import runpy
from pathlib import Path
from uuid import UUID

import h5py
import numpy as np
import pytest
import uproot
import yaml

from spanet_reco.c2.columns import (
    add_moments,
    branches,
    convert,
    extra_bins,
    merge_moment,
    standardize,
)
from spanet_reco.c2.common import code_digest, digest, read_json, write_json
from spanet_reco.c2.manifest import assign_groups, load_manifest
from spanet_reco.c2.pipeline import blocks, event_definition, finalize, fit, run_shard, verify

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def contract():
    return read_json(REPO / "configs/grand-network/c2-dataset.json")


def fixture_rows(contract, identifier=1, offset=0):
    n = 6
    record = {
        "nano_uuid": str(UUID(int=identifier)),
        "entries": 6,
        "file_id": identifier - 1,
        "sample": "TTCB",
        "split": "train",
        "historical_test_exposure": False,
    }
    a = {k: np.zeros(n, dtype=np.int32) for k in branches(contract)}
    a["B0SchemaVersion"][:] = 2
    a["B0SourceEntry"] = np.arange(n, dtype=np.uint64)
    a["event"] = np.arange(2**55, 2**55 + n, dtype=np.uint64)
    a["B0SourceUUID3"] = np.full(n, identifier, dtype=np.uint32)
    a["GenWDecay"] = np.array([1, 1, 0, 0, -1, 1], dtype=np.int32)
    a["GenWDecayValid"] = a["GenWDecay"] >= 0
    a["GenNExtraBQuarks"] = np.array([0, 1, 2, 3, 6, -1], dtype=np.int32)
    a["GenNExtraBQuarksValid"] = a["GenNExtraBQuarks"] >= 0
    a["GenNExtraBQuarksStatus"] = np.where(a["GenNExtraBQuarksValid"], 0, 3)
    a["B0AssignmentMask"] = np.array([True, True, False, False, False, False])
    a["GenHadBJetIdx"][:] = 0
    a["GenHadQ1JetIdx"][:] = 2
    a["GenHadQ2JetIdx"][:] = 1
    a["GenLepBJetIdx"] = np.array([3, 3, 0, 0, 3, 0])
    a["GenWLeptonFlavor"][:] = 15
    a["GenNBJets"][:] = 3
    a["RecoNBJets"][:] = 2
    a["GenNBJetsValid"][:] = 1
    a["RecoNBJetsValid"][:] = 1
    a["weight"] = np.array([1.0, -2.0, 0.0, 4.0, 5.0, 1.0])
    a["weight_noxsec"] = a["weight"].copy()
    a["single_weight_genweight"] = a["weight"].copy()
    a["finalWeight"] = a["weight"] / 10.0
    for i in range(10):
        real = i < 4
        a[f"B0JetMask{i}"][:] = real
        a[f"ak4JetNanoIdx{i}"][:] = i if real else -1
        a[f"B0JetIsB{i}"][:] = int(i < 2) if real else 0
        a[f"B0JetIsBValid{i}"][:] = real
        for feature in contract["jet_features"]:
            a[f"B0Jet_{feature}_{i}"] = (
                (np.arange(n, dtype=np.float32) + i + offset)
                if real
                else np.zeros(n, dtype=np.float32)
            )
            a[f"B0Jet_{feature}_valid_{i}"][:] = real
    for feature in contract["event_features"]:
        a[f"B0Event_{feature}"] = np.arange(n, dtype=np.float32) + offset
        a[f"B0Event_{feature}_valid"][:] = 1
    a["B0Event_n_selected_jets"][:] = 4
    # One real missing feature must not influence its mean or reject the event.
    a["B0Jet_Qk05_0"][0] = 0
    a["B0Jet_Qk05_valid_0"][0] = 0
    return a, record


def test_five_bins_and_decay_b_are_not_extra(contract):
    a, record = fixture_rows(contract)
    result = convert(a, contract, record, 10)
    assert contract["extra_b_classes"] == ["0", "1", "2", "3", ">=4"]
    assert result["CLASSIFICATIONS/EVENT/extra_b_bin"].tolist() == [0, 1, 2, 3, 4, -1]
    # TTCB with three total gen b jets still has zero EXTRA quarks in this row.
    assert result["CLASSIFICATIONS/EVENT/w_decay"][0] == 1
    assert result["META/GenNBJets"][0] == 3
    assert result["META/GenNExtraBQuarks"][0] == 0
    assert result["AUX/w_decay_valid"][4] == 0
    assert result["AUX/extra_b_valid"][4] == 1
    assert result["AUX/extra_b_valid"][5] == 0
    assert result["META/GenWLeptonFlavor"].tolist() == [15] * 6
    assert result["META/event"][0] == 2**55


def test_unordered_w_and_shared_full_match_mask(contract):
    a, record = fixture_rows(contract)
    result = convert(a, contract, record, 10)
    a["GenHadQ1JetIdx"], a["GenHadQ2JetIdx"] = a["GenHadQ2JetIdx"], a["GenHadQ1JetIdx"]
    reversed_pair = convert(a, contract, record, 10)
    for key in (
        "had_top/b",
        "had_top/q1",
        "had_top/q2",
        "lep_top/b",
        "had_top/MASK",
        "lep_top/MASK",
    ):
        np.testing.assert_array_equal(result[f"TARGETS/{key}"], reversed_pair[f"TARGETS/{key}"])
    assert result["TARGETS/had_top/q1"].tolist() == [1, 1, -1, -1, -1, -1]
    assert len(result["META/event"]) == 6


@pytest.mark.parametrize(
    "failure", ["uuid", "entry", "mask", "count", "weight", "assignment", "truth_input"]
)
def test_bad_c1_boundary_fails_closed(contract, failure):
    a, record = fixture_rows(contract)
    if failure == "uuid":
        a["B0SourceUUID3"][0] = 99
    elif failure == "entry":
        a["B0SourceEntry"][2] = 1
    elif failure == "mask":
        a["B0Jet_Qk05_valid_9"][0] = 1
    elif failure == "count":
        a["GenNExtraBQuarks"][-1] = 0
    elif failure == "weight":
        a["finalWeight"][0] *= 2
    elif failure == "assignment":
        a["B0AssignmentMask"][2] = True
    else:
        a["B0Jet_Qk05_0"][1] = np.nan
    with pytest.raises(ValueError):
        convert(a, contract, record, 10)


def test_invalid_count_is_not_zero():
    with pytest.raises(ValueError, match="sentinel"):
        extra_bins(np.array([0]), np.array([False]))


def test_unordered_processing_chunks_keep_identity_and_labels(contract):
    a, record = fixture_rows(contract)
    order = np.array([3, 0, 5, 1, 2, 4])
    reordered = {k: v[order] for k, v in a.items()}
    result = convert(reordered, contract, record, 10)
    np.testing.assert_array_equal(result["META/B0SourceEntry"], order)
    np.testing.assert_array_equal(result["CLASSIFICATIONS/EVENT/extra_b_bin"], [3, 0, -1, 1, 2, 4])
    a["GenHadBJetIdx"] = a["GenHadBJetIdx"].astype(float)
    with pytest.raises(ValueError, match="integer dtype"):
        convert(a, contract, record, 10)


def test_valid_only_statistics_and_missing_values(contract):
    a, record = fixture_rows(contract)
    block = convert(a, contract, record, 10)
    moments = {}
    add_moments(moments, block, contract)
    key = "INPUTS/Jets/Qk05"
    values = block[key][block[key + "_valid"]]
    assert moments[key][0] == 23
    assert moments[key][1] == pytest.approx(values.mean())
    normalization = {
        "features": {k: {"mean": m[1], "scale": 2} for k, m in moments.items()},
        "weights": {},
    }
    output = standardize(block, normalization, contract, "TTCB")
    assert output[key][0, 0] == 0
    assert np.all(output[key][:, 4:] == 0)
    assert output["AUX/nominal_signed_weight"][1] < 0
    assert np.all(output["AUX/learning_weight"] >= 0)
    assert not any(
        "Gen" in k or "weight" in k or "source" in k for k in output if k.startswith("INPUTS/")
    )
    a = merge_moment([2, 2.0, 2.0], [2, 6.0, 2.0])
    assert a == [4, 4.0, 20.0]


def test_lineage_connected_splits_are_order_independent():
    files = [{"source_lfn": f"/store/{i}"} for i in range(100)]
    links = [["/store/1", "/store/2"], ["/store/2", "/store/3"]]
    first = assign_groups(files, links, 20261027)
    assert first == assign_groups(files[::-1], links[::-1], 20261027)
    assert first["/store/1"] == first["/store/3"]
    assert {v[1] for v in first.values()} == {"train", "validation", "test"}
    with pytest.raises(ValueError, match="Duplicate"):
        assign_groups(files + files[:1], links, 1)
    with pytest.raises(ValueError, match="Unresolved"):
        assign_groups(files, [["/missing"]], 1)


@pytest.fixture
def campaign(tmp_path, contract):
    manifest = {
        "code_sha256": code_digest(),
        "scope": "pilot",
        "contract": contract,
        "files": [],
        "sources": {},
        "shards": [],
    }
    for source in ("TT2Q", "TTCB", "TTBB"):
        manifest["sources"][source] = {"global_np_nominal": 10}
        for split in ("train", "validation", "test"):
            identifier = len(manifest["files"]) + 1
            a, record = fixture_rows(contract, identifier, 0 if split == "train" else 10000)
            record.update(
                sample=source,
                split=split,
                source_lfn=f"/store/{identifier}",
                group_id=str(identifier),
            )
            path = tmp_path / f"{identifier}.root"
            with uproot.recreate(path) as file:
                file.mktree("Events", {k: v.dtype for k, v in a.items()})
                file["Events"].extend(a)
            record["root"] = {
                "path": str(path),
                "sha256": digest(path),
                "bytes": path.stat().st_size,
            }
            manifest["files"].append(record)
            manifest["shards"].append(
                {
                    "id": str(identifier),
                    "sample": source,
                    "split": split,
                    "file_ids": [identifier - 1],
                }
            )
    write_json(tmp_path / "manifest.json", manifest)
    return tmp_path, manifest


def test_end_to_end_retains_events_and_uses_train_only(campaign, monkeypatch):
    directory, manifest = campaign
    for shard in manifest["shards"]:
        run_shard(directory, shard["id"], "scan", chunk_size=2)
    norm = fit(directory)
    assert norm["features"]["INPUTS/Jets/log1p_pt"]["mean"] == 4.0
    assert norm["features"]["INPUTS/Jets/log1p_pt"]["count"] == 72
    assert len(norm["fit_shards"]) == 3
    for shard in manifest["shards"]:
        run_shard(directory, shard["id"], "write", chunk_size=3)
    done = finalize(directory)
    assert done["state"] == "complete"
    assert done["views"]["train.h5"]["events"] == 18
    assert done["counts"]["TTCB"]["assignment_eligible"] == 6
    with h5py.File(directory / "train.h5") as file:
        assert file["INPUTS/Jets/MASK"].shape == (18, 10)
        assert file["META/event"][0] == 2**55
        assert set(file["CLASSIFICATIONS/EVENT/extra_b_bin"][:]) == {-1, 0, 1, 2, 3, 4}
        assert file["TARGETS/had_top/MASK"][:].sum() == 6
        assert file["INPUTS/Jets/log1p_pt"][0, 4] == 0
    with h5py.File(directory / "validation.h5") as file:
        assert file["INPUTS/Jets/log1p_pt"][0, 0] > 1000
    assert run_shard(directory, "1", "write")["hdf5"] == done["shards"]["1"]
    config = yaml.safe_load((directory / "event-joint.yaml").read_text())
    assert config["PERMUTATIONS"]["had_top"] == [["q1", "q2"]]
    assert config["CLASSIFICATIONS"]["EVENT"] == ["w_decay", "extra_b_bin"]
    assert verify(directory)["state"] == "verified"
    assert (directory / "verification.json").exists()
    monkeypatch.setattr("sys.argv", ["check_c2_readback", str(directory)])
    runpy.run_path(str(REPO / "scripts/check_c2_readback.py"), run_name="__main__")
    readback = read_json(directory / "readback-validation.json")
    assert readback["state"] == "passed"
    assert readback["sampled_rows"] == 54
    assert readback["checked_shards"] == 9
    assert readback["checked_views"] == 12
    # Virtual datasets silently fill missing sources unless consumers verify.
    (directory / "shards/1.h5").unlink()
    with pytest.raises(FileNotFoundError):
        verify(directory)


def test_incomplete_or_changed_input_cannot_pass(campaign):
    directory, manifest = campaign
    with pytest.raises(FileNotFoundError):
        fit(directory)
    path = Path(manifest["files"][0]["root"]["path"])
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Changed certified input"):
        run_shard(directory, "1", "scan")
    assert not (directory / "scan/1.json").exists()
    assert not (directory / "completion.json").exists()


def test_cross_split_lineage_rejected(campaign):
    directory, manifest = campaign
    manifest["files"][1]["group_id"] = manifest["files"][0]["group_id"]
    write_json(directory / "manifest.json", manifest)
    with pytest.raises(ValueError, match="crosses"):
        load_manifest(directory)


@pytest.mark.parametrize("duplicate", [False, True])
def test_cross_chunk_identity_check_accepts_reordering_not_duplicates(campaign, duplicate):
    directory, manifest = campaign
    record = manifest["files"][0]
    a, _ = fixture_rows(manifest["contract"])
    order = np.array([3, 0, 5, 1, 2, 0 if duplicate else 4])
    path = Path(record["root"]["path"])
    with uproot.recreate(path) as file:
        file.mktree("Events", {k: v.dtype for k, v in a.items()})
        file["Events"].extend({k: v[order] for k, v in a.items()})
    record["root"].update(sha256=digest(path), bytes=path.stat().st_size)
    if duplicate:
        with pytest.raises(ValueError, match="Repeated source entry across chunks"):
            list(blocks(record, manifest["contract"], 10, 2))
    else:
        chunks = list(blocks(record, manifest["contract"], 10, 2))
        np.testing.assert_array_equal(
            np.concatenate([b["META/B0SourceEntry"] for b in chunks]), order
        )
        np.testing.assert_array_equal(
            np.concatenate([b["META/root_row"] for b in chunks]), np.arange(6)
        )


def test_yaml_declares_only_observables_and_disables_double_scaling(contract):
    definition = yaml.safe_load(event_definition(contract))
    groups = definition["INPUTS"]
    assert len(groups["SEQUENTIAL"]["Jets"]) == 36
    assert len(groups["GLOBAL"]["Event"]) == 30
    assert set(groups["GLOBAL"]["Event"].values()) == {"false"}
    assert "CLASSIFICATIONS" not in definition
    assert json.loads(json.dumps(contract))["extra_b_logits"] == 5


@pytest.mark.parametrize(
    "key",
    [
        "INPUTS/Jets/Qk05",
        "META/event",
        "CLASSIFICATIONS/EVENT/extra_b_bin",
        "TARGETS/had_top/MASK",
        "AUX/learning_weight",
    ],
)
def test_independent_readback_detects_changed_values(contract, key):
    raw, record = fixture_rows(contract)
    block = convert(raw, contract, record, 10)
    moments = {}
    add_moments(moments, block, contract)
    normalization = {
        "features": {k: {"mean": m[1], "scale": 2.0} for k, m in moments.items()},
        "weights": {},
    }
    saved = standardize(block, normalization, contract, record["sample"])
    check_rows = runpy.run_path(str(REPO / "scripts/check_c2_readback.py"))["check_rows"]
    check_rows(saved, raw, contract, normalization, record)
    saved[key] = saved[key].copy()
    if saved[key].dtype.kind == "b":
        saved[key].flat[0] = not saved[key].flat[0]
    else:
        # Python integers preserve the uint64 event ID above 2**53. NumPy
        # uint64-scalar + Python int can promote to float64 and round it away.
        saved[key].flat[0] = saved[key].flat[0].item() + 1
    with pytest.raises(AssertionError):
        check_rows(saved, raw, contract, normalization, record)
