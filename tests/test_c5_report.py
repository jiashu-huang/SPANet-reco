import json
import runpy
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("spanet")

from spanet_reco.c2.common import content_digest, digest  # noqa: E402

REPORT = runpy.run_path(Path(__file__).parents[1] / "scripts/summarize_c5_pilot.py")


def history():
    return [
        {
            "attempts": attempt,
            "updates": updates,
            "skipped_empty": 0,
            "skipped_nonfinite": attempt - updates,
            "elapsed_seconds": 0.2,
            "tasks": {
                "EVENT/w_decay": {"weight_sum": 12, "loss": 0.5},
                "EVENT/extra_b_bin": {"weight_sum": 0, "loss": None},
                "full_assignment": {"weight_sum": 0, "loss": None},
            },
        }
        for attempt, updates in ((1, 1), (2, 1), (3, 2))
    ]


def write_history(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_report_accepts_recorded_amp_skip_and_independently_empty_task(tmp_path):
    path = tmp_path / "updates.jsonl"
    write_history(path, history())
    assert len(REPORT["check_updates"](path, updates=2, attempts=3)) == 3


@pytest.mark.parametrize("damage", ["truncated", "missing_attempt", "nonfinite_loss"])
def test_report_rejects_incomplete_or_nonfinite_learning_evidence(tmp_path, damage):
    path = tmp_path / "updates.jsonl"
    rows = history()
    if damage == "truncated":
        rows.pop()
    elif damage == "missing_attempt":
        rows[1]["attempts"] = 3
    else:
        rows[1]["tasks"]["EVENT/w_decay"]["loss"] = float("nan")
    write_history(path, rows)
    with pytest.raises(ValueError):
        REPORT["check_updates"](path, updates=2, attempts=3)


@pytest.mark.parametrize("damage", ["plan", "specification"])
def test_report_rejects_changed_inputs_before_accepting_phase_reports(tmp_path, damage):
    spec = tmp_path / "specification.json"
    spec.write_text('{"synthetic": true}\n')
    plan = {"specification_sha256": digest(spec), "seed": 101}
    plan["plan_hash"] = content_digest(plan)
    if damage == "plan":
        plan["seed"] = 202
    else:
        spec.write_text('{"synthetic": false}\n')
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Changed pilot"):
        REPORT["summarize"](tmp_path / "runs", tmp_path)
