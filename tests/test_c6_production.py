import copy
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("spanet")
from spanet_reco.c2.common import content_digest, digest, read_json, write_json  # noqa: E402
from spanet_reco.pilot.runtime import assert_equal  # noqa: E402
from spanet_reco.production import plan as plan_module  # noqa: E402
from spanet_reco.production.campaign import submit  # noqa: E402
from spanet_reco.production.evaluation import (  # noqa: E402
    collect_campaign,
    evaluate_shard,
    full_validation,
    merge_reports,
)
from spanet_reco.production.plan import (  # noqa: E402
    adaptation_batches,
    load_monitor,
    load_plan,
    prepare,
)
from spanet_reco.production.runner import (  # noqa: E402
    StageRun,
    read_progress,
    selected_checkpoint,
    selection_score,
    stage_name,
    stage_sequence,
)
from spanet_reco.training.checkpoint import checkpoint_model  # noqa: E402
from spanet_reco.training.data import PhysicalReader  # noqa: E402
from spanet_reco.training.sampling import StageSampler  # noqa: E402


@pytest.fixture
def campaign(c4_data, c4_specification, tmp_path, monkeypatch):
    rules = read_json(plan_module.rules_path())
    rules.update(
        stage0_cap=4,
        stage0_patience=8,
        stage2_batches=2,
        stage3_batches=3,
        validation_every=1,
        monitor_events_per_source=12,
    )
    rules["runtime"].update(effective_batch=16, microbatch=4, precision="float32")
    rules_file = tmp_path / "rules.json"
    write_json(rules_file, rules)
    monkeypatch.setattr(plan_module, "rules_path", lambda: rules_file)
    monkeypatch.setattr(plan_module, "verify_c2", lambda _: None)
    spec_file = tmp_path / "spec.json"
    write_json(spec_file, c4_specification)
    root = tmp_path / "plan"
    data, index_dir, index = c4_data
    plan = prepare(data, index_dir, spec_file, root)
    monitor = load_monitor(root, plan, index)
    return SimpleNamespace(
        data=data,
        index_dir=index_dir,
        index=index,
        plan=plan,
        spec=c4_specification,
        monitor=monitor,
        root=root,
    )


def stage(c, output, number=0, *, seed=101, control="joint", parent=None):
    return StageRun(
        c.data,
        c.index_dir,
        c.index,
        c.plan,
        c.spec,
        c.monitor,
        output,
        number,
        seed,
        control,
        parent=parent,
    )


def test_plan_cache_split_guards_and_one_signal_exposure(campaign, tmp_path):
    c = campaign
    assert load_plan(c.root, c.index)[0] == c.plan
    sampler = StageSampler(c.index_dir, c.index, 1, 101, effective_batch=16)
    n = adaptation_batches(sampler)
    count = c.index["pools"]["train/matched/TTCB"]["count"]
    assert sampler.draw_counts(n - 1)["train/matched/TTCB"] < count
    assert sampler.draw_counts(n)["train/matched/TTCB"] >= count
    for sample, batch in c.monitor.items():
        assert len(batch) == 12
        assert all(
            c.index["definition"]["catalog"]["shards"][int(r) >> 32]["split"] == "validation"
            for r in batch.metadata["references"]
        )
        assert c.plan["validation_cache"][sample]["rows"] == 12
    copied = tmp_path / "modified"
    shutil.copytree(c.root, copied)
    record = c.plan["validation_cache"]["TT2Q"]
    path = copied / record["file"]
    with np.load(path, allow_pickle=False) as stored:
        arrays = dict(stored)
    arrays["metadata/references"] = np.arange(12, dtype=np.uint64)  # train shard
    np.savez_compressed(path, **arrays)
    altered = copy.deepcopy(c.plan)
    altered["validation_cache"]["TT2Q"].update(
        sha256=digest(path),
        references_sha256=content_digest(arrays["metadata/references"].tolist()),
    )
    with pytest.raises(ValueError, match="protected split"):
        load_monitor(copied, altered, c.index)
    altered = copy.deepcopy(c.plan)
    altered["sampling_policy"] = "old"
    altered["plan_hash"] = content_digest({k: v for k, v in altered.items() if k != "plan_hash"})
    write_json(copied / "plan.json", altered)
    with pytest.raises(ValueError, match="Changed C6"):
        load_plan(copied, c.index)


def test_native_stage_resume_is_exact_including_selection_and_event_stream(campaign, tmp_path):
    reference = stage(campaign, tmp_path / "reference")
    assert reference.run()
    expected = copy.deepcopy(reference.engine.state_dict())
    expected_random = torch.rand(4)
    split = stage(campaign, tmp_path / "split")
    assert not split.run(max_batches=2)
    resumed = stage(campaign, tmp_path / "split")
    assert resumed.run()
    assert_equal(expected, resumed.engine.state_dict())
    assert_equal(expected_random, torch.rand(4))
    for key in (
        "best_score",
        "best_attempt",
        "checks_without_improvement",
        "event_sequence_sha256",
        "attempts",
        "updates",
        "last_validation",
        "complete",
    ):
        assert reference.state[key] == resumed.state[key]
    with pytest.raises(ValueError, match="seed"):
        stage(campaign, tmp_path / "split", seed=202)


def test_interrupted_publication_keeps_prior_optimizer_and_controller(
    campaign, tmp_path, monkeypatch
):
    import spanet_reco.production.runner as module

    directory = tmp_path / "interrupted"
    run = stage(campaign, directory)
    run.run(max_batches=1)
    old, _ = read_progress(directory, campaign.plan)
    original = module.write_json

    def fail_pointer(path, value):
        if Path(path).name == "current.json":
            raise OSError("simulated interruption before commit pointer")
        original(path, value)

    monkeypatch.setattr(module, "write_json", fail_pointer)
    with pytest.raises(OSError, match="simulated interruption"):
        run.run(max_batches=1)
    assert read_progress(directory, campaign.plan)[0] == old
    monkeypatch.setattr(module, "write_json", original)
    recovered = stage(campaign, directory)
    assert recovered.engine.attempts == 1
    assert recovered.run()
    reference = stage(campaign, tmp_path / "reference")
    reference.run()
    assert_equal(recovered.engine.state_dict(), reference.engine.state_dict())


def fake_report(value):
    return {
        "elapsed_seconds": 0.0,
        "sources": {
            s: {"full_assignment": {"accuracy": value}, "EVENT/w_decay": {"loss": 1 - value}}
            for s in ("TT2Q", "TTCB", "TTBB")
        },
    }


def test_early_stop_ties_and_masked_selection_failure(campaign, tmp_path):
    c = campaign
    c.plan["rules"]["stage0_patience"] = 2
    run = stage(c, tmp_path / "patience")
    run._validate = lambda: fake_report(0.25)
    assert run.run()
    assert run.engine.attempts == 2
    assert run.state["stop_reason"] == "validation_patience"
    assert run.state["best_attempt"] == 0
    assert selection_score(fake_report(0.25), 3, "joint") == -0.75
    report = fake_report(0.25)
    report["sources"]["TTCB"]["full_assignment"]["accuracy"] = None
    assert selection_score(report, 0, "joint") == 0.25
    with pytest.raises(ValueError, match="absent"):
        selection_score(report, 3, "reconstruction_only")


def test_full_pipeline_has_paired_parents_events_and_complete_validation(campaign, tmp_path):
    c, root = campaign, tmp_path / "campaign"
    seed_root = root / "seed-101"
    for number, control in stage_sequence():
        parent = (
            None
            if number == 0
            else selected_checkpoint(seed_root / stage_name(number - 1, "joint"), c.plan)
        )
        run = stage(
            c, seed_root / stage_name(number, control), number, control=control, parent=parent
        )
        assert run.run()
    arms = {
        control: read_progress(seed_root / stage_name(3, control), c.plan)[0]
        for control in c.plan["rules"]["controls"]
    }
    assert len({state["parent"] for state in arms.values()}) == 1
    assert len({state["event_sequence_sha256"] for state in arms.values()}) == 1
    assert all(s["attempts"] == s["updates"] == 3 for s in arms.values())
    for control in arms:
        checkpoint = selected_checkpoint(seed_root / stage_name(3, control), c.plan)
        reader = PhysicalReader(c.data, c.index, c.spec)
        output = seed_root / "validation" / control
        assert not full_validation(
            checkpoint, reader, c.plan, output, deadline=time.monotonic() - 1
        )
        assert full_validation(checkpoint, reader, c.plan, output)
        report = read_json(output / "summary.json")
        assert report["rows"] == 81 and report["shards"] == 3
        assert report["reserved_test_events_read"] == 0
        assert set(report["weightings"]) == {"learning", "absolute_nominal", "unweighted"}
        if control != "reconstruction_only":
            for source, n in (("TT2Q", 24), ("TTCB", 27), ("TTBB", 30)):
                cm = report["weightings"]["unweighted"]["confusion"][source]
                assert np.sum(cm["EVENT/w_decay"]) == n
                assert np.sum(cm["EVENT/extra_b_bin"]) == n - (n + 5) // 6
        # Finished pieces can resume without rereading event data.
        reader.read = lambda *a, **kw: pytest.fail("Completed evaluation reread events")
        assert full_validation(checkpoint, reader, c.plan, output)
    write_json(seed_root / "complete.json", {"plan_hash": c.plan["plan_hash"], "arms": arms})
    assert collect_campaign(root, c.plan) is None  # Other seeds are required.
    single_seed = copy.deepcopy(c.plan)
    single_seed["rules"]["seeds"] = [101]
    result = collect_campaign(root, single_seed)
    assert result["B0_candidate"]["seed"] == 101
    assert result["physics_acceptance"].startswith("Not claimed")
    # A changed training event stream is not a paired comparison.
    arms["joint"]["event_sequence_sha256"] = "changed"
    write_json(seed_root / "complete.json", {"plan_hash": c.plan["plan_hash"], "arms": arms})
    with pytest.raises(ValueError, match="committed stage"):
        collect_campaign(root, single_seed)


def test_piece_evaluation_merges_raw_weights_and_preserves_model(campaign, tmp_path):
    c = campaign
    run = stage(c, tmp_path / "stage")
    run.run()
    model, _ = checkpoint_model(selected_checkpoint(tmp_path / "stage", c.plan))
    before = copy.deepcopy(model.state_dict())
    reader = PhysicalReader(c.data, c.index, c.spec)
    sid = 3  # TT2Q validation
    whole, _ = evaluate_shard(model, reader, sid, 24, "cpu", 4)
    first, a = evaluate_shard(model, reader, sid, 7, "cpu", 4)
    second, b = evaluate_shard(model, reader, sid, 17, "cpu", 4, start_row=7)
    assert len(set(np.r_[a["references"], b["references"]])) == 24
    for w in whole["metrics"]:
        merged = merge_reports([first["metrics"][w], second["metrics"][w]])
        for task in merged:
            for field, value in merged[task].items():
                expected = whole["metrics"][w][task][field]
                assert (
                    value is expected
                    if value is None
                    else value == pytest.approx(expected, abs=1e-5)
                )
    assert_equal(before, model.state_dict())


def execution_file(tmp_path):
    plan_dir = tmp_path / "plan"
    write_json(plan_dir / "plan.json", {"plan_hash": "plan", "rules": {"seeds": [101, 202, 303]}})
    execution = {
        "format": "grand-network-c6-execution-v1",
        "plan_hash": "plan",
        "plan": str(plan_dir),
        "output": str(tmp_path / "runs"),
        "code": str(tmp_path),
        "python": "/python",
        "partition": "l40s-gcondo",
        "qos": "lgouskos-l40s-gcondo",
        "gpus": 1,
        "cpus": 4,
        "memory_gib": 16,
        "segment_seconds": 12600,
    }
    execution["execution_hash"] = content_digest(execution)
    path = tmp_path / "execution.json"
    write_json(path, execution)
    return path, execution


def test_slurm_submission_is_idempotent_and_only_chains_saved_success(tmp_path, monkeypatch):
    path, ex = execution_file(tmp_path)
    commands = []

    def sbatch(command, **kwargs):
        commands.append(command)
        assert kwargs["cwd"] == ex["code"]
        return SimpleNamespace(stdout=str(42 + len(commands)) + "\n", stderr="")

    monkeypatch.setattr("spanet_reco.production.campaign.subprocess.run", sbatch)
    first = submit(path, 101)
    assert first["job_id"] == "43"
    assert submit(path, 101) == first and len(commands) == 1
    segment = Path(ex["output"]) / "seed-101/segments/43.json"
    write_json(segment, {"status": "failed", "plan_hash": "plan"})
    with pytest.raises(ValueError, match="successful saved"):
        submit(path, 101, continuation="43")
    write_json(segment, {"status": "paused", "plan_hash": "plan"})
    assert submit(path, 101, continuation="43")["job_id"] == "44"
    assert "afterok:43" in commands[-1]
    assert submit(path, 101, continuation="43")["job_id"] == "44" and len(commands) == 2


def test_ambiguous_submission_stops_instead_of_duplicating_jobs(tmp_path, monkeypatch):
    path, _ = execution_file(tmp_path)

    def timeout(*args, **kwargs):
        raise TimeoutError("scheduler response lost")

    monkeypatch.setattr("spanet_reco.production.campaign.subprocess.run", timeout)
    with pytest.raises(TimeoutError):
        submit(path, 101)
    with pytest.raises(RuntimeError, match="Unresolved Slurm submission"):
        submit(path, 101)
