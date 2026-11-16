"""Stage 1 on synthetic events. No MC, split membership or measured result is fabricated."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
from spanet_reco.c2.common import content_digest, digest, read_json, write_json  # noqa: E402
from spanet_reco.stage1 import convert  # noqa: E402
from spanet_reco.stage1 import trial_common as common  # noqa: E402
from spanet_reco.stage1.layout import (  # noqa: E402
    FORMAT,
    HIDDEN_EVENT,
    HIDDEN_JET,
    SETS,
    SHOWN_EVENT,
    SHOWN_JET,
    check_contract,
    is_holdout,
)

CONTRACT = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/grand-network/c2-dataset.json").read_text()
)
NORMALIZATION_SHA = "b" * 64  # the synthetic specification in conftest.py


def normalization():
    features = {}
    for i, feature in enumerate(SHOWN_JET):
        features[f"INPUTS/Jets/{feature}"] = {"mean": 0.1 * i, "scale": 1.5 + 0.1 * i}
    for i, feature in enumerate(SHOWN_EVENT):
        features[f"INPUTS/Event/{feature}"] = {"mean": -0.05 * i, "scale": 2.0 + 0.1 * i}
    return {"features": features}


def synthetic(source, n=40, seed=1):
    """Events with every branch the converter reads. Even rows are biased, odd rows are not."""
    rng = np.random.default_rng(seed)
    n_jets = 4 + np.arange(n) % 7
    mask = np.arange(10)[None, :] < n_jets[:, None]
    roles = np.stack([rng.permutation(4) for _ in range(n)])  # hadb, wd, wu, lepb
    wd = roles[:, 1]
    score = rng.uniform(0.05, 0.90, size=(n, 10)).astype(np.float32)
    wd_score = np.where(np.arange(n) % 2 == 0, 0.99, 0.40).astype(np.float32)
    score[np.arange(n), wd] = wd_score
    score[~mask] = 0
    a = {name: np.zeros(n, dtype=np.float32) for name in convert.branches(source)}
    for slot in range(10):
        a[f"B0JetMask{slot}"] = mask[:, slot].astype(np.uint8)
        is_b = mask[:, slot] & ((roles[:, 0] == slot) | (roles[:, 3] == slot))
        if source == "TTCB":
            is_b |= wd == slot
        a[f"B0JetIsB{slot}"] = is_b.astype(np.uint8)
        a[f"B0JetIsBValid{slot}"] = mask[:, slot].astype(np.uint8)
        for feature in SHOWN_JET:
            values = rng.normal(size=n).astype(np.float32)
            if feature == "UParTB":
                values = score[:, slot]
            a[f"B0Jet_{feature}_{slot}"] = np.where(mask[:, slot], values, 0).astype(np.float32)
            a[f"B0Jet_{feature}_valid_{slot}"] = mask[:, slot].astype(np.uint8)
    for feature in SHOWN_EVENT:
        a[f"B0Event_{feature}"] = rng.normal(size=n).astype(np.float32)
        a[f"B0Event_{feature}_valid"] = np.ones(n, dtype=np.uint8)
    a["B0Event_n_selected_jets"] = n_jets.astype(np.float32)
    a["B0Event_overflow_max_valid_UParTB"] = np.zeros(n, dtype=np.float32)
    a["B0Event_overflow_max_valid_UParTB_valid"] = np.zeros(n, dtype=np.uint8)
    a["B0Event_lepton_log1p_pt"] = np.full(n, 4.0, dtype=np.float32)
    a["B0Event_MET_log1p_pt"] = np.full(n, 3.5, dtype=np.float32)
    for name, column in zip(convert.ASSIGNMENTS, roles.T, strict=True):
        a[name] = column.astype(np.int32)
    a["B0AssignmentMask"] = np.ones(n, dtype=np.uint8)
    a["GenWDecayValid"] = np.ones(n, dtype=np.uint8)
    a["GenWDecay"] = np.full(n, 1 if source == "TTCB" else 0, dtype=np.int32)
    a["GenQ1PdgId"] = np.full(n, 5 if source == "TTCB" else 3, dtype=np.int32)
    a["GenQ2PdgId"] = np.full(n, -4, dtype=np.int32)
    a["finalWeight"] = (rng.uniform(0.5, 2.0, size=n) * (-1.0) ** (np.arange(n) % 5 == 0)).astype(
        np.float32
    )
    a["run"] = np.ones(n, dtype=np.int32)
    a["luminosityBlock"] = np.arange(n, dtype=np.int32) // 8
    a["event"] = np.arange(n, dtype=np.int64) + 10**10
    a["B0SourceEntry"] = np.arange(n, dtype=np.uint64) + np.uint64(2**54)
    max_other = np.where(mask, score, -np.inf)
    max_other[np.arange(n), wd] = -np.inf
    max_other = max_other.max(axis=1).astype(np.float32)
    if source != "TTCB":
        flag = common.biased(wd_score, max_other)
        if source == "v2":  # version 2 holds biased events only
            a = {name: values[flag] for name, values in a.items()}
            wd, wd_score, max_other, flag = wd[flag], wd_score[flag], max_other[flag], flag[flag]
        m = len(flag)
        a["FakeTTCB_Slot"] = wd.astype(np.int8)
        a["FakeTTCB_DrawnUParTB"] = wd_score
        a["FakeTTCB_MaxOtherUParTB"] = max_other
        a["FakeTTCB_Biased"] = flag.astype(np.uint8)
        a["FakeTTCB_SourceRow"] = np.arange(m, dtype=np.int64)
        if source == "v2":
            a["FakeTTCB_Chance"] = rng.uniform(0.05, 1.0, size=m).astype(np.float32)
    return a


def test_shown_and_hidden_lists_partition_the_c2_contract():
    check_contract(CONTRACT)
    assert "UParTB" in SHOWN_JET and "selected_HT" in SHOWN_EVENT
    hidden = set(HIDDEN_JET) | set(HIDDEN_EVENT)
    assert {"PNetB", "UParTCvL", "UParTCvB", "Qk05", "lepton_charge"} <= hidden
    assert all("charge" not in f and "Qk" not in f and "ParT" not in f for f in SHOWN_JET[:5])
    broken = dict(CONTRACT, jet_features=[*CONTRACT["jet_features"], "new_feature"])
    with pytest.raises(ValueError, match="partition"):
        check_contract(broken)


def test_holdout_is_every_twentieth_file_and_shared_by_both_versions():
    assert [i for i in range(45) if is_holdout(i)] == [0, 20, 40]
    assert SETS["fake-v1-train"]["holdout"] is False and SETS["fake-v2-train"]["holdout"] is False
    assert SETS["fake-holdout"]["holdout"] is True and SETS["fake-holdout"]["source"] == "v2"
    assert [SETS[name]["role"] for name in SETS] == ["train", "train", "validation", "validation"]


def test_version_1_keeps_biased_events_with_the_absolute_weight():
    a = synthetic("v1")
    block = convert.build_block(a, "v1", 7, normalization())
    kept = np.flatnonzero(a["FakeTTCB_Biased"].astype(bool))
    assert len(kept) == 20 and np.array_equal(block["META/root_row"], kept)
    assert np.array_equal(block["AUX/raw_weight"], np.abs(a["finalWeight"][kept].astype(float)))
    assert (block["AUX/chance"] == 1).all() and (block["AUX/nominal_signed_weight"] < 0).any()
    assert (block["META/file_index"] == 7).all()
    # Only the shown inputs exist, with their validity bits.
    inputs = {key.split("/")[-1] for key in block if key.startswith("INPUTS/Jets/")}
    assert inputs == {"MASK", *SHOWN_JET, *(f + "_valid" for f in SHOWN_JET)}
    events = {key.split("/")[-1] for key in block if key.startswith("INPUTS/Event/")}
    assert events == {"MASK", *SHOWN_EVENT, *(f + "_valid" for f in SHOWN_EVENT)}
    # The C2 scaling, with padding left at exactly zero.
    stat = normalization()["features"]["INPUTS/Jets/UParTB"]
    raw = np.column_stack([a[f"B0Jet_UParTB_{slot}"] for slot in range(10)])[kept]
    expected = ((raw.astype(np.float64) - stat["mean"]) / stat["scale"]).astype(np.float32)
    mask = block["INPUTS/Jets/MASK"]
    assert np.array_equal(block["INPUTS/Jets/UParTB"][mask], expected[mask])
    assert (block["INPUTS/Jets/UParTB"][~mask] == 0).all()
    # Targets: unordered W pair stored sorted; the W's b jet is the top-scoring jet.
    assert (block["TARGETS/had_top/q1"] < block["TARGETS/had_top/q2"]).all()
    assert np.array_equal(block["META/wd_slot"], a["GenHadQ1JetIdx"][kept])
    assert np.array_equal(np.where(mask, raw, -1).argmax(axis=1), block["META/wd_slot"])
    assert (block["META/wd_score"] > block["META/max_other_score"]).all()


def test_version_2_keeps_every_event_and_multiplies_by_the_chance():
    a = synthetic("v2")
    block = convert.build_block(a, "v2", 0, normalization())
    assert len(block["AUX/raw_weight"]) == len(a["event"]) == 20
    chance = a["FakeTTCB_Chance"].astype(np.float64)
    assert np.array_equal(block["AUX/chance"], chance)
    assert np.array_equal(block["AUX/raw_weight"], np.abs(a["finalWeight"].astype(float)) * chance)
    a["FakeTTCB_Chance"][3] = 0
    with pytest.raises(ValueError, match="Chance"):
        convert.build_block(a, "v2", 0, normalization())


def test_real_ttcb_is_biased_with_its_own_scores_and_ties_are_dropped():
    a = synthetic("TTCB")
    wd = a["GenHadQ1JetIdx"]
    other = a["GenHadBJetIdx"]
    a[f"B0Jet_UParTB_{other[0]}"][0] = a[f"B0Jet_UParTB_{wd[0]}"][0]  # a tie on row 0
    a["GenQ1PdgId"][2] = 3  # row 2 is not W -> cb
    a[f"B0JetIsB{a['GenLepBJetIdx'][4]}"][4] = 0  # row 4: a b quark without a b-hadron jet
    block = convert.build_block(a, "TTCB", 1, normalization())
    assert block["META/root_row"].tolist() == [r for r in range(0, 40, 2) if r not in (0, 2, 4)]
    assert (block["AUX/chance"] == 1).all()


def test_overflow_jet_with_a_higher_score_removes_the_bias():
    a = synthetic("TTCB")
    a["B0Event_overflow_max_valid_UParTB"][6] = 0.995
    a["B0Event_overflow_max_valid_UParTB_valid"][6] = 1
    rows = convert.build_block(a, "TTCB", 0, normalization())["META/root_row"]
    assert 6 not in rows and 8 in rows


def test_fake_file_that_disagrees_with_its_own_flags_fails():
    a = synthetic("v1")
    a["FakeTTCB_Biased"][1] = 1  # row 1 is not biased
    with pytest.raises(ValueError, match="disagrees"):
        convert.build_block(a, "v1", 0, normalization())
    a = synthetic("v1")
    a["FakeTTCB_Slot"][0] = a["GenHadQ2JetIdx"][0]
    with pytest.raises(ValueError, match="disagrees"):
        convert.build_block(a, "v1", 0, normalization())
    a = synthetic("v1")
    a["GenQ2PdgId"][5] = 2  # not a charm event
    with pytest.raises(ValueError, match="charm"):
        convert.build_block(a, "v1", 0, normalization())


def write_set(directory, name, blocks):
    writer = convert.SetWriter(directory / f"{name}.h5")
    for block in blocks:
        writer.append(block)
    summary = writer.finish(
        {"set": name, "c2_normalization_sha256": NORMALIZATION_SHA, "scope": "synthetic"}
    )
    path = directory / f"{name}.h5"
    return {
        **SETS[name],
        **summary,
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }


@pytest.fixture
def stage1_folder(tmp_path):
    directory = tmp_path / "stage1"
    directory.mkdir()
    sets = {}
    for name, seeds in (
        ("fake-v1-train", (1, 2)),
        ("fake-v2-train", (1, 2)),
        ("fake-holdout", (3,)),
        ("real-ttcb-biased", (4,)),
    ):
        source = SETS[name]["source"]
        blocks = [
            convert.build_block(synthetic(source, seed=seed), source, i, normalization())
            for i, seed in enumerate(seeds)
        ]
        sets[name] = write_set(directory, name, blocks)
    write_json(
        directory / "manifest.json", {"format": FORMAT, "scope": "synthetic", "sets": sets}
    )
    return directory


def test_writer_appends_blocks_and_normalises_the_weight_to_mean_one(stage1_folder):
    manifest = read_json(stage1_folder / "manifest.json")
    assert not list(stage1_folder.glob("*.partial"))
    for name, record in manifest["sets"].items():
        with h5py.File(stage1_folder / record["file"], "r") as file:
            raw = file["AUX/raw_weight"][...]
            learning = file["AUX/learning_weight"][...]
            assert file.attrs["complete"] and file.attrs["set"] == name
            assert len(raw) == record["n_events"] == file.attrs["n_events"]
            assert np.allclose(learning, raw / raw.mean(), rtol=1e-12)
            assert learning.mean() == pytest.approx(1, abs=1e-12)
            for branch in ("had_top", "lep_top"):
                assert np.array_equal(file[f"TARGETS/{branch}/WEIGHT"][...], learning)
            assert np.array_equal(
                raw, file["AUX/absolute_weight"][...] * file["AUX/chance"][...]
            )
            assert not any(feature in file["INPUTS/Jets"] for feature in HIDDEN_JET)
            assert "lepton_charge" not in file["INPUTS/Event"]
    # Versions 1 and 2 were built from the same synthetic events.
    assert manifest["sets"]["fake-v1-train"]["n_events"] == 40
    with pytest.raises(FileExistsError):
        convert.SetWriter(stage1_folder / "fake-holdout.h5")


# --- the reader, sampler, evaluation and training loop need torch and SPANet -----------------


def torch_modules():
    torch = pytest.importorskip("torch")
    pytest.importorskip("spanet")
    from spanet_reco.stage1 import __main__ as cli
    from spanet_reco.stage1 import data, evaluation

    return torch, cli, data, evaluation


def test_reader_gives_hidden_features_as_missing(stage1_folder, c4_specification):
    torch, _, data, _ = torch_modules()
    reader = data.Stage1Data(stage1_folder, c4_specification, "v2")
    refs = reader.references("fake-v2-train")[[5, 0, 5, 17]]
    batch = reader.read(refs)
    jets, event = batch.inputs["Jets"].data.numpy(), batch.inputs["Event"].data.numpy()
    assert jets.shape == (4, 10, 36) and event.shape == (4, 1, 30)
    with h5py.File(stage1_folder / "fake-v2-train.h5", "r") as file:
        for i, feature in enumerate(c4_specification["jet_features"]):
            if feature in HIDDEN_JET:
                assert not jets[:, :, 2 * i : 2 * i + 2].any()
            else:
                stored = file[f"INPUTS/Jets/{feature}"][...][[5, 0, 5, 17]]
                valid = file[f"INPUTS/Jets/{feature}_valid"][...][[5, 0, 5, 17]]
                assert np.array_equal(jets[:, :, 2 * i], stored)
                assert np.array_equal(jets[:, :, 2 * i + 1], valid.astype(np.float32))
        for i, feature in enumerate(c4_specification["event_features"]):
            if feature in HIDDEN_EVENT:
                assert not event[:, 0, 2 * i : 2 * i + 2].any()
            else:
                assert np.array_equal(
                    event[:, 0, 2 * i], file[f"INPUTS/Event/{feature}"][...][[5, 0, 5, 17]]
                )
                valid = file[f"INPUTS/Event/{feature}_valid"][...][[5, 0, 5, 17]]
                assert np.array_equal(event[:, 0, 2 * i + 1], valid.astype(np.float32))
                # The synthetic events have no overflow jet, so that score is missing.
                assert valid.all() == (feature != "overflow_max_valid_UParTB")
        weight = file["AUX/learning_weight"][...][[5, 0, 5, 17]]
        pair = np.column_stack([file["TARGETS/had_top/q1"][...], file["TARGETS/had_top/q2"][...]])
    assert np.array_equal(batch.weights["had_top"].numpy(), weight)
    assert np.array_equal(batch.targets["had_top"].numpy()[:, 1:], pair[[5, 0, 5, 17]])
    assert batch.masks["had_top"].all() and batch.masks["lep_top"].all()
    for task in ("EVENT/w_decay", "EVENT/extra_b_bin"):
        assert not batch.masks[task].any() and (batch.targets[task] == -1).all()
    assert torch.equal(batch.inputs["Jets"].data[0], batch.inputs["Jets"].data[2])


def test_reader_guards_split_scope_and_file_content(stage1_folder, c4_specification):
    _, _, data, _ = torch_modules()
    reader = data.Stage1Data(stage1_folder, c4_specification, "v1")
    assert reader.names == ("fake-v1-train", "fake-holdout", "real-ttcb-biased")
    with pytest.raises(ValueError, match="boundary"):
        reader.read(reader.references("real-ttcb-biased"))
    with pytest.raises(ValueError, match="boundary"):
        reader.read(reader.references("fake-v1-train"), split="validation")
    reader.read(reader.references("real-ttcb-biased"), split="validation")
    with pytest.raises(ValueError, match="outside"):
        reader.read(np.array([10**6], dtype=np.uint64))
    other = dict(c4_specification, provenance={"normalization.json": "c" * 64})
    with pytest.raises(ValueError, match="normalisations"):
        data.Stage1Data(stage1_folder, other, "v1")
    with (stage1_folder / "fake-holdout.h5").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="size"):
        data.Stage1Data(stage1_folder, c4_specification, "v1")


def test_sampler_visits_every_event_once_per_epoch_and_restarts_from_the_step(
    stage1_folder, c4_specification
):
    _, _, data, _ = torch_modules()
    reader = data.Stage1Data(stage1_folder, c4_specification, "v1")
    sampler = data.EpochSampler(reader, 101, effective_batch=8)
    assert sampler.rows == 40
    batches = [sampler.next_batch() for _ in range(12)]
    rows = np.concatenate(batches) & np.uint64(2**32 - 1)
    assert sorted(rows[:40].tolist()) == sorted(rows[40:80].tolist()) == list(range(40))
    assert rows[:40].tolist() != rows[40:80].tolist()
    assert sampler.epochs() == pytest.approx(12 * 8 / 40)
    restarted = data.EpochSampler(reader, 101, effective_batch=8)
    restarted.load_state_dict({**sampler.state_dict(), "step": 7})
    assert np.array_equal(restarted.next_batch(), batches[7])
    assert not np.array_equal(data.EpochSampler(reader, 202, effective_batch=8).next_batch(), batches[0])
    with pytest.raises(ValueError, match="restart"):
        data.EpochSampler(reader, 202, effective_batch=8).load_state_dict(sampler.state_dict())


def test_w_pair_is_scored_without_regard_to_order():
    _, _, _, evaluation = torch_modules()
    target_had = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]])
    target_lep = np.array([[3], [3], [3], [3]])
    predicted_had = np.array([[0, 2, 1], [5, 1, 2], [0, 1, 4], [0, 1, 2]])
    predicted_lep = np.array([[3], [3], [3], [6]])
    good = evaluation.correctness(predicted_had, predicted_lep, target_had, target_lep)
    assert good["w_pair"].tolist() == [True, True, False, True]
    assert good["had_top"].tolist() == [True, False, False, True]
    assert good["full_assignment"].tolist() == [True, False, False, False]


def arguments(folder, run, **changes):
    values = {
        "data": folder,
        "run": run,
        "version": "v1",
        "seed": 101,
        "batches": 6,
        "validation_every": 2,
        "max_seconds": 1e9,
        "precision": "float32",
        "device": "cpu",
        "microbatch": 4,
        "effective_batch": 8,
        "specification": None,
        "c2": None,
        "skip_hash": False,
    }
    return SimpleNamespace(**{**values, **changes})


def test_training_pauses_resumes_exactly_and_selects_on_the_fake_holdout(
    stage1_folder, c4_specification, tmp_path, monkeypatch, capsys
):
    torch, cli, _, _ = torch_modules()
    monkeypatch.setattr(cli, "load_specification", lambda args: c4_specification)
    cli.train(arguments(stage1_folder, tmp_path / "whole"))
    assert "COMPLETE" in capsys.readouterr().out
    paused = tmp_path / "paused"
    for expected in (1, 2, 3, 4, 5):  # max_seconds=0 stops after every batch
        cli.train(arguments(stage1_folder, paused, max_seconds=0))
        assert read_json(paused / "state.json") == {"state": "paused", "batches": expected}
    cli.train(arguments(stage1_folder, paused))
    assert read_json(paused / "state.json") == {"state": "complete", "batches": 6}
    for batch in (2, 4, 6):
        name = f"validation-{batch:08d}.json"
        assert read_json(paused / name) == read_json(tmp_path / "whole" / name)
    first = (tmp_path / "whole/batches.jsonl").read_text()
    assert first == (paused / "batches.jsonl").read_text() and len(first.splitlines()) == 6
    summary = read_json(paused / "summary.json")
    assert summary["run"]["training_set"] == "fake-v1-train" and summary["evaluations"] == 3
    for name in ("fake-holdout", "real-ttcb-biased"):
        assert 0 <= summary["chosen"][name]["w_pair_accuracy"] <= 1
        assert summary["chosen"][name]["events"] == 20
    with pytest.raises(ValueError, match="different run"):
        cli.train(arguments(stage1_folder, paused, batches=8))


def test_checkpoint_choice_uses_the_fake_holdout_and_the_earliest_tie(tmp_path):
    _, cli, _, _ = torch_modules()

    def row(batches, fake, real):
        def accuracy(value):
            pair = {"w_pair": value, "full_assignment": value}
            return {"accuracy": pair, "accuracy_unweighted": pair, "events": 5}

        return {
            "batches": batches,
            "sets": {"fake-holdout": accuracy(fake), "real-ttcb-biased": accuracy(real)},
        }

    write_json(tmp_path / "run.json", {"version": "v1"})
    for batches, fake, real in ((1000, 0.5, 0.9), (2000, 0.7, 0.3), (3000, 0.7, 0.8)):
        write_json(tmp_path / f"validation-{batches:08d}.json", row(batches, fake, real))
    summary = cli.summarize(tmp_path)
    assert summary["chosen"]["batches"] == 2000 and summary["last"]["batches"] == 3000
    assert summary["chosen"]["real-ttcb-biased"]["full_assignment_accuracy"] == 0.3
    assert content_digest(summary) == content_digest(read_json(tmp_path / "summary.json"))
