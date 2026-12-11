"""Stage 2 on synthetic events. No MC, split membership or measured result is fabricated."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
from spanet_reco.stage2 import convert, exam  # noqa: E402
from spanet_reco.stage2.layout import CLASSES, ROLES, SOURCES, STANDARDISED, VALIDATION_EVERY, split  # noqa: E402

SIZES = {"fake-v2-train": 1500, "fake-holdout": 240, "TTCB": 400, "TT2Q": 1200, "TTBB": 1000}
FILES = 44  # per source: 22 per fold, of which 2 or 3 are a fold's validation part


def synthetic_source(directory, source, seed):
    """One source of a stage-2 sample: a single part, labels.npz and source.json."""
    rng = np.random.default_rng(seed)
    n = SIZES[source]
    n_jets = 4 + np.arange(n) % 7
    mask = np.arange(10)[None, :] < n_jets[:, None]
    order = np.stack([rng.permutation(4) for _ in range(n)])  # four different jets among the first four
    top, had_c, lep_c = order[:, 1], order[:, :3], order[:, 3:]
    free = np.arange(n) % 5 != 0  # in every fifth event the free answer leaves the top jet out of the W pair
    had = np.where(free[:, None], had_c, np.stack([order[:, 0], order[:, 2], order[:, 3]], axis=1))
    kind = {"fake-v2-train": 0, "fake-holdout": 0, "TTBB": 5}.get(source)
    kind = np.full(n, kind) if kind is not None else np.where(np.arange(n) % 4 == 0, 1 if source == "TTCB" else 4, 2 if source == "TTCB" else 3)
    shift = {0: 1.0, 1: 1.0, 2: 0.5, 3: -1.0, 4: 0.0, 5: 0.0}
    jets = rng.normal(size=(n, 10, 6)).astype(np.float32)
    jets_valid = np.repeat(mask[..., None], 6, axis=2)
    jets_valid[np.arange(n) % 9 == 0, 3, 5] = False  # a jet without a b score
    jets[~jets_valid] = 0
    event = rng.normal(size=(n, 14)).astype(np.float32)
    event[:, 0] += np.vectorize(shift.get)(kind)  # separable, so a short training lowers the loss
    event[:, 1] += np.where(kind == 5, 1.5, 0.0)
    event_valid = np.ones((n, 14), bool)
    event_valid[np.arange(n) % 3 != 0, -1] = False
    event[~event_valid] = 0
    file_index = np.sort(rng.integers(0, FILES, n)) * 3 + (7 if source == "TTCB" else 0)
    part = {
        "mask": mask, "jets": jets, "jets_valid": jets_valid, "event_inputs": event.astype(np.float32),
        "event_valid": event_valid, "top": top.astype(np.int8), "had": had.astype(np.int8),
        "had_c": had_c.astype(np.int8), "lep_c": lep_c.astype(np.int8),
        "had_c_logp": -rng.exponential(1.0, n).astype(np.float32), "lep_c_logp": -rng.exponential(0.4, n).astype(np.float32),
        "had_logp": -rng.exponential(1.0, n).astype(np.float32), "lep_logp": -rng.exponential(0.3, n).astype(np.float32),
        "p_top_in_pair": rng.uniform(0, 1, n).astype(np.float32), "file_index": file_index.astype(np.int32),
    }
    part["had_c_logp"][0] = -45.0  # below the floor
    labels = {
        "kind": kind.astype(np.int8), "expected": rng.uniform(0.5, 1.5, n) * (0 if kind[0] == 0 else 1),
        "train_weight": rng.uniform(0.2, 3.0, n), "m_w": rng.uniform(20, 300, n).astype(np.float32),
        "m_top": rng.uniform(80, 600, n).astype(np.float32),
        "free_has_top_in_pair": (had[:, 1:3] == top[:, None]).any(1), "w_pair_correct": rng.random(n) < 0.6,
        "stage1_set": rng.random(n) < 0.4, "top_is_w_charm": rng.random(n) < 0.05,
        "p_top_in_pair": part["p_top_in_pair"], "file_index": part["file_index"],
    }
    folder = directory / source
    folder.mkdir(parents=True)
    np.savez(folder / "part-0000.npz", **part)
    np.savez(folder / "labels.npz", **labels)
    (folder / "source.json").write_text(json.dumps({"complete": True, "parts": [{"part": 0}], "checkpoint": "synthetic", "checkpoint_hash": "c" * 64}))
    return part, labels


@pytest.fixture(scope="module")
def stage2_folder(tmp_path_factory, monkeypatch_module):
    root = tmp_path_factory.mktemp("stage2")
    sample, out = root / "sample", root / "data"
    made = {source: synthetic_source(sample, source, seed) for seed, source in enumerate(SOURCES)}
    monkeypatch_module.setattr("sys.argv", ["convert", str(sample), str(out)])
    assert convert.main() == 0
    return out, made


@pytest.fixture(scope="module")
def monkeypatch_module():
    patch = pytest.MonkeyPatch()
    yield patch
    patch.undo()


def test_split_halves_the_files_and_sets_aside_every_tenth_of_a_half():
    file_index = np.repeat(np.arange(0, 400, 4), 3)  # 100 files, any spacing of the index
    fold, validation = split(file_index)
    rank = file_index // 4
    assert np.array_equal(fold, rank % 2)
    assert np.array_equal(validation, (rank // 2) % VALIDATION_EVERY == 0)
    assert abs(validation.mean() - 0.1) < 1e-9


def test_converter_fixes_class_fold_and_inputs(stage2_folder):
    out, made = stage2_folder
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["classes"] == list(CLASSES)
    expected_class = {"fake-v2-train": {0: 0}, "fake-holdout": {0: -1}, "TTCB": {1: -1, 2: -1}, "TT2Q": {3: 1, 4: -1}, "TTBB": {5: 2}}
    balanced = np.zeros(len(STANDARDISED))
    for source in SOURCES:
        part, labels = made[source]
        with h5py.File(out / f"{source}.h5", "r") as file:
            a = {f"{g}/{k}": file[g][k][...] for g in ("inputs", "labels") for k in file[g]}
        for kind, index in expected_class[source].items():
            assert (a["labels/class"][labels["kind"] == kind] == index).all()
        fold, validation = split(labels["file_index"])
        assert np.array_equal(a["labels/fold"], fold) and np.array_equal(a["labels/validation"], validation)
        # no file is in both folds, and both folds hold training and validation events
        for f in (0, 1):
            assert not set(labels["file_index"][fold == f]) & set(labels["file_index"][fold != f])
            assert (validation & (fold == f)).any() and (~validation & (fold == f)).any()
        roles = a["inputs/roles"].astype(int)
        assert np.array_equal(roles[:, 0], part["top"]) and np.array_equal(roles[:, 2], part["had_c"][:, 0])
        assert np.array_equal(roles[:, 3], part["lep_c"][:, 0])
        assert (np.sort(roles, 1) == np.sort(np.concatenate([part["had_c"], part["lep_c"]], 1), 1)).all()
        assert np.array_equal(a["inputs/jets"], part["jets"]) and np.array_equal(a["inputs/score_valid"], part["jets_valid"][..., 5])
        assert np.array_equal(a["inputs/overflow_score_valid"], part["event_valid"][:, -1])
        assert np.array_equal(a["labels/weight"], labels["train_weight"])
        assert np.array_equal(a["inputs/stage1"][:, 7], labels["free_has_top_in_pair"].astype(np.float32))
        if source == "fake-v2-train":
            floor = (-20.0 - manifest["stage1_standardisation"]["had_c_logp"]["mean"]) / manifest["stage1_standardisation"]["had_c_logp"]["scale"]
            assert a["inputs/stage1"][0, 2] == pytest.approx(floor, rel=1e-5)
        trained = a["labels/class"] >= 0
        if trained.any():
            balanced += a["inputs/stage1"][trained, : len(STANDARDISED)].astype(np.float64).mean(0) / len(CLASSES)
    assert np.abs(balanced).max() < 1e-5  # the three classes together have mean zero


def test_signal_option_chooses_the_fake_kinds_that_train_and_the_exam_lists_them(tmp_path, monkeypatch):
    sample = tmp_path / "sample"
    for seed, source in enumerate(SOURCES):
        _, labels = synthetic_source(sample, source, seed)
        if source.startswith("fake"):  # a third fully matched, a third without a top b jet, a third without the charm jet
            labels["kind"] = (np.array([0, 6, 7])[np.arange(SIZES[source]) % 3]).astype(np.int8)
        labels["charm_jet"] = np.arange(SIZES[source]) % 3 != 2
        np.savez(sample / source / "labels.npz", **labels)
    for signal, kinds in (("matched", (0,)), ("w-pair", (0, 6)), ("all", (0, 6, 7))):
        out = tmp_path / signal
        monkeypatch.setattr("sys.argv", ["convert", str(sample), str(out), "--signal", signal])
        assert convert.main() == 0
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["signal"] == signal and manifest["signal_kinds"] == list(kinds)
        with h5py.File(out / "fake-v2-train.h5", "r") as file:
            trained, kind = file["labels/class"][...] == 0, file["labels/kind"][...]
            assert np.array_equal(file["labels/charm_jet"][...], np.arange(SIZES["fake-v2-train"]) % 3 != 2)
        assert np.array_equal(trained, np.isin(kind, kinds))
        with h5py.File(out / "fake-holdout.h5", "r") as file:
            assert (file["labels/class"][...] == -1).all()  # the hold-out trains nothing, whatever its kinds
    # The exam: the fake working points are those of the fully matched fake events alone.
    data = {}
    for source in SOURCES:
        with h5py.File(tmp_path / "w-pair" / f"{source}.h5", "r") as file:
            data[source] = {key: file[f"labels/{key}"][...] for key in ("kind", "expected", "weight", "fully_matched", "w_pair_correct", "top_is_w_charm", "charm_jet")}
    rng = np.random.default_rng(5)
    score = {source: rng.normal(size=SIZES[source]).astype(np.float32) for source in SOURCES}
    held = data["fake-holdout"]
    score["fake-holdout"][held["kind"] != 0] += 100.0  # must not move the fake working points
    result = exam.table(data, score)
    row = result["at_fake_holdout_kept"]["50"]
    matched = held["kind"] == 0
    assert row["threshold"] == exam.threshold_at(score["fake-holdout"][matched], held["weight"][matched], 0.5)
    assert row[exam.FAKE]["raw_events_kept"] < matched.sum() and row["fake TTCB, held out, a top's b jet missing"]["share_kept"] == 1.0
    assert row["fake TTCB, held out, the W's charm jet missing"]["raw_events_kept"] == (held["kind"] == 7).sum()
    t = data["TTCB"]
    target = result["expected_before_any_cut"]
    parts = ("real target TTCB, all four jets matched", "real target TTCB, a jet missing")
    assert target[exam.TARGET] == pytest.approx(sum(target[name] for name in parts))
    assert target["real target TTCB, the W's charm quark has no jet"] == pytest.approx(t["expected"][(t["kind"] == 1) & ~t["charm_jet"]].sum())
    # A sample without these kinds refuses the option instead of training on nothing new.
    plain = tmp_path / "plain"
    for seed, source in enumerate(SOURCES):
        synthetic_source(plain, source, seed)
    monkeypatch.setattr("sys.argv", ["convert", str(plain), str(tmp_path / "refused"), "--signal", "w-pair"])
    with pytest.raises(SystemExit, match="no event of kind 6"):
        convert.main()


def test_inputs_carry_the_role_flags_and_nothing_on_padding(stage2_folder):
    torch = pytest.importorskip("torch")
    pytest.importorskip("spanet")
    from spanet_reco.stage2.data import Stage2Data
    from spanet_reco.stage2.layout import EVENT_CHANNELS, JET_CHANNELS

    out, made = stage2_folder
    data = Stage2Data(out)
    rows = np.arange(50)
    jets, mask, event = data.inputs("TT2Q", rows, "cpu")
    part, _ = made["TT2Q"]
    assert jets.shape == (50, 10, len(JET_CHANNELS)) and event.shape == (50, len(EVENT_CHANNELS))
    assert (jets[~mask] == 0).all()
    flags = jets[..., 7:]
    assert torch.equal(flags.sum(1), torch.ones(50, len(ROLES)))  # each role on exactly one jet
    assert torch.equal(flags.argmax(1)[:, 0], torch.from_numpy(part["top"][:50].astype(np.int64)))
    assert torch.equal(jets[..., 6].bool(), torch.from_numpy(part["jets_valid"][:50, :, 5] & part["mask"][:50]))
    assert torch.equal(event[:, 14].bool(), torch.from_numpy(part["event_valid"][:50, -1]))
    # real TTCB and the fake hold-out are never in a training or validation part
    for source in ("TTCB", "fake-holdout"):
        assert not len(data.rows(source, "train", 0)) and not len(data.rows(source, "validation", 1))
    for source in SOURCES:
        scored = np.concatenate([data.rows(source, "scored", 0), data.rows(source, "scored", 1)])
        assert np.array_equal(np.sort(scored), np.arange(SIZES[source]))
    with pytest.raises(ValueError, match="Changed stage-2 file"):
        manifest = json.loads((out / "manifest.json").read_text())
        manifest["sources"]["TTBB"]["sha256"] = "0" * 64
        broken = out.parent / "broken"
        broken.mkdir()
        for source in SOURCES:
            (broken / f"{source}.h5").symlink_to(out / f"{source}.h5")
        (broken / "manifest.json").write_text(json.dumps(manifest))
        Stage2Data(broken)


def test_sampler_is_class_balanced_and_restarts_from_the_step(stage2_folder):
    pytest.importorskip("torch")
    pytest.importorskip("spanet")
    from spanet_reco.stage2.data import BalancedSampler, Stage2Data

    data = Stage2Data(stage2_folder[0], hash_files=False)
    sampler = BalancedSampler(data, 0, 101, per_class=16)
    assert sampler.sources == ["fake-v2-train", "TT2Q", "TTBB"]
    seen = [[] for _ in CLASSES]
    for _ in range(200):
        for index, rows in enumerate(sampler.next_batch()):
            assert len(rows) == 16
            seen[index].append(rows)
    for index, pool in enumerate(sampler.pools):
        drawn = np.concatenate(seen[index])
        labels = data.sources[sampler.sources[index]].labels
        assert (labels["class"][drawn] == index).all() and (labels["fold"][drawn] == 0).all() and not labels["validation"][drawn].any()
        whole = len(drawn) // len(pool)
        assert whole >= 1
        for number in range(whole):  # every event once per pass
            assert np.array_equal(np.sort(drawn[number * len(pool) : (number + 1) * len(pool)]), pool)
    again = BalancedSampler(data, 0, 101, per_class=16)
    again.load_state_dict({**sampler.state_dict(), "step": 150})
    assert all(np.array_equal(a, b[150]) for a, b in zip(again.next_batch(), seen))
    other = BalancedSampler(data, 1, 101, per_class=16)
    with pytest.raises(ValueError, match="Sampler restart"):
        other.load_state_dict(sampler.state_dict())


def arguments(data, run, **changes):
    values = dict(data=data, run=run, fold=0, seed=101, batches=40, validation_every=10, max_seconds=1e9,
                  precision="float32", device="cpu", per_class=16, skip_hash=True)
    return SimpleNamespace(**{**values, **changes})


def test_training_pauses_resumes_exactly_scores_the_other_half_and_combines(stage2_folder, tmp_path, capsys):
    torch = pytest.importorskip("torch")
    pytest.importorskip("spanet")
    from spanet_reco.stage2 import __main__ as stage2
    from spanet_reco.stage2.data import Stage2Data

    torch.set_num_threads(1)
    out, _ = stage2_folder
    straight, paused = tmp_path / "straight", tmp_path / "paused"
    stage2.train(arguments(out, straight))
    stage2.train(arguments(out, paused, max_seconds=0))  # stops after the first batch
    assert json.loads((paused / "state.json").read_text()) == {"state": "paused", "batches": 1}
    with pytest.raises(ValueError, match="different run definition"):
        stage2.train(arguments(out, paused, seed=202))
    stage2.train(arguments(out, paused))
    assert "resuming at batch 1 of 40" in capsys.readouterr().out
    for name in ("batch-00000010.pt", "batch-00000040.pt"):
        a, b = (torch.load(run / name)["model"] for run in (straight, paused))
        assert all(torch.equal(a[key], b[key]) for key in a)
    assert (straight / "batches.jsonl").read_text() == (paused / "batches.jsonl").read_text()
    summary = json.loads((straight / "summary.json").read_text())
    losses = summary["validation_loss"]
    assert summary["chosen"]["batches"] == int(min(losses, key=lambda k: (losses[k], int(k))))
    assert losses["40"] < losses["10"]  # the synthetic classes are separable
    data = Stage2Data(out, hash_files=False, inputs=False)
    with np.load(straight / "scores.npz") as scores:
        for source in SOURCES:
            assert np.array_equal(scores[f"{source}/rows"], data.rows(source, "scored", 0))
            assert np.allclose(np.exp(scores[f"{source}/log_p"].astype(np.float64)).sum(1), 1, atol=1e-5)
    other = tmp_path / "fold-1"
    stage2.train(arguments(out, other, fold=1))
    stage2.combine(SimpleNamespace(data=out, runs=[straight, other], reference=None, output=tmp_path / "combined.json"))
    combined = json.loads((tmp_path / "combined.json").read_text())
    labels = data.labels_for_exam()
    score = {}
    for source in SOURCES:
        score[source] = np.empty(SIZES[source], np.float32)
        for run in (straight, other):
            with np.load(run / "scores.npz") as scores:
                score[source][scores[f"{source}/rows"]] = exam.discriminant(scores[f"{source}/log_p"], data.shares)
    assert combined["at_target_kept"] == json.loads(json.dumps(exam.table(labels, score)["at_target_kept"]))
    with pytest.raises(ValueError, match="fold 0 and fold 1"):
        stage2.combine(SimpleNamespace(data=out, runs=[straight, paused], reference=None, output=tmp_path / "x.json"))


def test_checkpoint_choice_is_the_lowest_validation_loss_and_the_earliest_tie(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("spanet")
    from spanet_reco.stage2.__main__ import choose

    for batches, loss in ((10, 0.9), (20, 0.7), (30, 0.7), (40, 0.8)):
        (tmp_path / f"validation-{batches:08d}.json").write_text(json.dumps({"batches": batches, "loss": loss}))
    assert choose(tmp_path)["batches"] == 20


def test_exam_counts_what_a_cut_keeps():
    one = lambda n: np.ones(n)  # noqa: E731
    flags = lambda n: {"fully_matched": np.zeros(n, bool), "w_pair_correct": np.ones(n, bool), "top_is_w_charm": np.zeros(n, bool)}  # noqa: E731
    data = {
        "fake-v2-train": {"kind": np.zeros(4, int), "expected": np.zeros(4), "weight": one(4), **flags(4)},
        "fake-holdout": {"kind": np.zeros(4, int), "expected": np.zeros(4), "weight": one(4), **flags(4)},
        "TTCB": {"kind": np.array([1] * 10 + [2] * 2), "expected": one(12), "weight": one(12), **flags(12)},
        "TT2Q": {"kind": np.array([3] * 6 + [4] * 2), "expected": 10 * one(8), "weight": one(8), **flags(8)},
        "TTBB": {"kind": np.full(4, 5), "expected": 2 * one(4), "weight": one(4), **flags(4)},
    }
    score = {
        "fake-v2-train": np.array([9.0, 7, 5, 3]), "fake-holdout": np.array([9.0, 7, 5, 3]),
        "TTCB": np.array([10.0, 9, 8, 7, 6, 5, 4, 3, 2, 1, 9.5, 0]),  # the target, then two other TTCB
        "TT2Q": np.array([8.5, 0, 0, 0, 0, 0, 9.9, 0]), "TTBB": np.array([9.2, 8.1, 0, 0]),
    }
    assert exam.background_shares(data) == (60 / 68, 8 / 68)
    result = exam.table(data, score)
    row = result["at_target_kept"]["30"]  # keeps the three best target events: D >= 8
    assert row["threshold"] == 8.0 and row[exam.TARGET]["expected"] == 3
    assert row["TT2Q, at most 2 b-hadron jets"]["expected"] == 10 and row["TTBB"]["expected"] == 4
    assert row["other TTCB"]["expected"] == 1 and row["left out: TT2Q, 3 or more b-hadron jets"]["expected"] == 10
    assert row["background, each counted once"] == 15 and row["background per target event"] == 5
    assert result["expected_before_any_cut"][exam.TARGET] == 10
    log_p = np.array([[np.log(0.5), np.log(0.25), np.log(0.25)], [0.0, -np.inf, -np.inf]])
    d = exam.discriminant(log_p, (0.9, 0.1))
    assert d[0] == pytest.approx(np.log(0.5 / 0.25)) and d[1] == pytest.approx(np.log(1e12), rel=1e-6)
