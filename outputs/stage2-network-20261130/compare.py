"""Stage-2 network against the boosted-tree baseline, on BRUX, after the runs are copied back.

    PYTHONPATH=../../src <torch env python> compare.py RUNS [--data DATA] [--out OUT.json]

RUNS holds the run folders seed-<S>-fold-<F> (each with run.json, summary.json, scores.npz).
For every seed that has both folds, each event takes its score from the run that did not train
on its file, and the baseline's table is rebuilt (spanet_reco.stage2.exam, the same code as
`python -m spanet_reco.stage2 combine`). Also built: the average of D over the seeds.

Writes OUT.json (default RUNS/comparison.json) and prints the background per target event of
every seed, their mean and spread, and the trees' value. numpy and h5py only (through
spanet_reco.stage2.data, which also imports torch).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spanet_reco.stage2 import exam
from spanet_reco.stage2.data import Stage2Data
from spanet_reco.stage2.layout import SOURCES

DATA = Path("/isilon/export/home/jhuan166/Vcb/SPANet-reco/data/datasets/stage2-handover-20261130-v1")
POINTS = ("2", "5", "10", "15", "20", "25", "30", "50")
BPT = "background per target event"


def scores_of(runs: list[Path], data: Stage2Data) -> dict:
    score = {s: np.full(data.sources[s].rows, np.nan, np.float32) for s in SOURCES}
    for run in runs:
        with np.load(run / "scores.npz") as a:
            for source in SOURCES:
                rows = a[f"{source}/rows"]
                if not np.isnan(score[source][rows]).all():
                    raise ValueError(f"{run}: {source} has an event scored twice")
                score[source][rows] = exam.discriminant(a[f"{source}/log_p"], data.shares)
    if any(np.isnan(v).any() for v in score.values()):
        raise ValueError("An event has no score")
    return score


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = Stage2Data(args.data, hash_files=False, inputs=False)
    labels = data.labels_for_exam()
    trees = json.loads((args.data / "baseline-reference.json").read_text())
    by_seed: dict = {}
    for folder in sorted(args.runs.glob("seed-*-fold-*")):
        if not (folder / "scores.npz").exists():
            print(f"skipped, not complete: {folder.name}")
            continue
        record = json.loads((folder / "run.json").read_text())
        if record["index_hash"] != data.index_hash:
            raise ValueError(f"{folder}: trained on other data")
        by_seed.setdefault(record["seed"], {})[record["fold"]] = folder
    seeds = sorted(seed for seed, folds in by_seed.items() if set(folds) == {0, 1})
    if not seeds:
        raise SystemExit("No seed has both folds complete")
    out: dict = {"data": str(args.data), "seeds": {}, "trees": {k: trees["at_target_kept"][k] for k in POINTS}}
    scores = {}
    for seed in seeds:
        runs = [by_seed[seed][0], by_seed[seed][1]]
        scores[seed] = scores_of(runs, data)
        table = exam.table(labels, scores[seed])
        summaries = [json.loads((run / "summary.json").read_text()) for run in runs]
        out["seeds"][str(seed)] = {
            "runs": [str(run) for run in runs],
            "chosen": [s["chosen"]["checkpoint"] for s in summaries],
            "validation_loss": [s["chosen"]["loss"] for s in summaries],
            "batches": [s["run"]["batches"] for s in summaries],
            **table,
        }
    if len(seeds) > 1:
        mean = {s: np.mean([scores[seed][s] for seed in seeds], axis=0).astype(np.float32) for s in SOURCES}
        out["average_of_D_over_seeds"] = exam.table(labels, mean)
    values = {k: [out["seeds"][str(seed)]["at_target_kept"][k][BPT] for seed in seeds] for k in POINTS}
    out["summary"] = {
        k: {
            "network_mean": float(np.mean(v)), "network_spread": float(np.std(v, ddof=1)) if len(v) > 1 else None,
            "network_by_seed": v, "trees": trees["at_target_kept"][k][BPT],
            "trees_over_network": trees["at_target_kept"][k][BPT] / float(np.mean(v)),
        }
        for k, v in values.items()
    }
    path = args.out or args.runs / "comparison.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("Background events per target event (109.82/fb); target kept = share of the real target TTCB above the cut")
    print("kept  " + "  ".join(f"seed {seed:>4}" for seed in seeds) + "       mean    trees   trees/network")
    for k in POINTS:
        s = out["summary"][k]
        print(f"{k:>3}%  " + "  ".join(f"{v:9.2f}" for v in s["network_by_seed"]) + f"  {s['network_mean']:9.2f}  {s['trees']:7.2f}  {s['trees_over_network']:8.2f}")
    first = out["seeds"][str(seeds[0])]
    print(f"\nseed {seeds[0]}, expected events:")
    print("kept  target    TT2Q (raw)       TTBB   other TTCB   left-out TT2Q   fully matched share")
    for k in POINTS:
        r = first["at_target_kept"][k]
        q = r["TT2Q, at most 2 b-hadron jets"]
        print(f"{k:>3}%  {r[exam.TARGET]['expected']:6.1f}  {q['expected']:8.1f} ({q['raw_events_kept']:>6})  {r['TTBB']['expected']:8.1f}  "
              f"{r['other TTCB']['expected']:8.1f}  {r['left out: TT2Q, 3 or more b-hadron jets']['expected']:10.1f}  "
              f"{r['real target TTCB, all four jets matched']['expected'] / max(r[exam.TARGET]['expected'], 1e-12):10.3f}")
    print(f"\nseed {seeds[0]}, share of real target kept at the cuts that keep a share of the fake hold-out (trees in brackets):")
    for k, r in first["at_fake_holdout_kept"].items():
        t = trees["at_fake_holdout_kept"][k]
        print(f"fake {k:>2}%: all four matched {100 * r['real target TTCB, all four jets matched']['share_kept']:5.1f}% "
              f"({100 * t['real target TTCB, all four jets matched']['share_kept']:.1f}), a jet missing "
              f"{100 * r['real target TTCB, a jet missing']['share_kept']:5.1f}% ({100 * t['real target TTCB, a jet missing']['share_kept']:.1f}), "
              f"fake training files {100 * r['fake TTCB, training files']['share_kept']:5.1f}%")
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
