"""Stage-2 sample of 2026-12-11: the sample of 2026-11-30 plus fake TTCB with a jet missing.

    cd <stage-1 worktree>
    PYTHONPATH=src <torch env>/bin/python outputs/stage2-sample-20261211/add_missing.py CHECKPOINT [--threads 8]

The five sources keep their names and the events of 2026-11-30 keep their order:

    fake-v2-train   the parts of 2026-11-30 (links), then the fake events with a jet missing
                    from the training files (outputs/fake-ttcb-missing-jet-20261211/train)
    fake-holdout    the same for the held-out files (.../holdout)
    TTCB, TT2Q, TTBB  the parts of 2026-11-30 (links), unchanged

The new fake events get the reconstruction of make_sample.py (its `reconstruct`, imported, not
copied): stage 1's free assignment, its assignment with the top-scoring jet in the W pair, and
its probability for that. CHECKPOINT must be the stage-1 checkpoint of 2026-11-30; the hash is
compared. Every new event passes the stage-1 selection by construction (the drawn score is
strictly the highest of the event and above XXT); that is checked again here from the scores.

New parts are numbered from 100 and carry `fully_matched` = False. Writes
<source>/part-*.npz and <source>/source.json here. summarize.py of this folder comes next.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "stage2-sample-20261130"
MISSING = HERE.parent / "fake-ttcb-missing-jet-20261211"
sys.path.insert(0, str(OLD))
import make_sample as old  # noqa: E402  (the reconstruction of 2026-11-30)
from spanet_reco.stage1.layout import C2_DIR  # noqa: E402
from spanet_reco.training.checkpoint import checkpoint_model  # noqa: E402

FAKE = {"fake-v2-train": "train", "fake-holdout": "holdout"}
UNCHANGED = ("TTCB", "TT2Q", "TTBB")
FIRST_NEW_PART = 100


def link_old_parts(source: str) -> dict:
    """Relative links to the parts of 2026-11-30; returns that source's record."""
    target = HERE / source
    target.mkdir(parents=True, exist_ok=True)
    record = json.loads((OLD / source / "source.json").read_text())
    paths = sorted((OLD / source).glob("part-*.npz"))
    if not record["complete"] or len(paths) != len(record["parts"]):
        raise ValueError(f"{source}: the sample of 2026-11-30 is not complete")
    for path in paths:
        link = target / path.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(path, target))
    return record


def new_chunks(directory: Path):
    """Parts of the missing-jet production in the layout make_sample.py reconstructs."""
    for path in sorted(directory.glob("part-*.npz")):
        with np.load(path) as a:
            d = {k: a[k] for k in a.files if not k.startswith("id_")}
            d["run"], d["luminosityBlock"], d["event"] = a["id_run"], a["id_luminosityBlock"], a["id_event"]
        n = len(d["weight"])
        d["source_part"] = np.full(n, int(path.stem.split("-")[1]), dtype=np.int16)
        d["fully_matched"] = np.zeros(n, dtype=bool)
        # The stage-1 selection again, from the scores alone (as make_sample.chunks_from_parts).
        usable = d["mask"] & d["score_valid"]
        s = np.where(usable, d["score"], -np.inf).astype(np.float32)
        rows = np.arange(n)
        top = s.argmax(1)
        top_score = s[rows, top]
        rest = s.copy()
        rest[rows, top] = -np.inf
        other = np.maximum(rest.max(1), d["overflow_score"])
        if not (np.array_equal(top, d["top"]) and np.array_equal(top_score, d["top_score"])
                and np.array_equal(other.astype(np.float32), d["max_other_score"])
                and ((top_score > other) & (top_score > old.XXT)).all()):
            raise ValueError(f"{path}: a fake event does not pass the stage-1 selection with its fake jet")
        if not (d["roles"][:, 1] == d["top"]).all() or not ((d["chance"] > 0) & (d["chance"] <= 1)).all():
            raise ValueError(f"{path}: the fake jet is not the W's down-type jet, or a chance is outside (0, 1]")
        yield path.name, d


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    produced = json.loads((MISSING / "produce.json").read_text())
    if not produced["complete"] or produced["mode"] != "missing":
        raise ValueError("The missing-jet production is not complete")
    model, manifest = checkpoint_model(args.checkpoint)  # verifies hashes, runtime and source
    specification = json.loads((args.checkpoint / "specification.json").read_text())
    if old.sha256(C2_DIR / "normalization.json") != specification["provenance"]["normalization.json"]:
        raise ValueError("Data and model use different normalisations")
    for source in UNCHANGED:
        record = link_old_parts(source)
        (HERE / source / "source.json").write_text(json.dumps(record, indent=1))
        print(f"  {source}: {len(record['parts'])} parts linked", flush=True)
    for source, name in FAKE.items():
        record = link_old_parts(source)
        if record["checkpoint_hash"] != manifest["checkpoint_hash"]:
            raise ValueError("This is not the stage-1 checkpoint of the sample of 2026-11-30")
        started, added, parts = time.time(), 0, list(record["parts"])
        for number, (label, d) in enumerate(new_chunks(MISSING / name), FIRST_NEW_PART):
            d.update(old.reconstruct(model, specification, d))
            np.savez_compressed(HERE / source / f"part-{number:04d}.npz", **d)
            n = len(d["weight"])
            added += n
            parts.append({"part": number, "source": f"{MISSING.name}/{name}/{label}", "rows_read": n, "selected": n})
            print(f"  {source}: {label}, {added:,} added, {time.time() - started:.0f} s", flush=True)
        if added != produced["sets"][name]["events"]:
            raise ValueError(f"{source}: {added} events added, {produced['sets'][name]['events']} produced")
        record.update({
            "from": [record["from"], str(MISSING / name)],
            "rows_read": record["rows_read"] + added, "selected": record["selected"] + added,
            "added_with_a_jet_missing": added, "first_new_part": FIRST_NEW_PART,
            "checkpoint": str(args.checkpoint), "make_sample_sha256": record["script_sha256"],
            "script_sha256": old.sha256(Path(__file__)), "parts": parts, "complete": True,
        })
        (HERE / source / "source.json").write_text(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
