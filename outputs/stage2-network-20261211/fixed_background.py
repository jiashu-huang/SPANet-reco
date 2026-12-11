"""Stage-2 trainings compared at the same expected background.

    PYTHONPATH=src <torch env python> outputs/stage2-network-20261211/fixed_background.py \
        NAME=DATA:RUNS [NAME=DATA:RUNS ...] [--charm-labels DATA] [--out OUT.json]

The exam of spanet_reco.stage2 sets its working points on the share of the real target TTCB
that a cut keeps. Trainings that aim at different target events (fully matched only, or also
events with a jet missing) are compared more directly at the same background: the cut on D is
placed where the expected background (TT2Q with at most 2 b-hadron jets, TTBB and other real
TTCB, as in the exam) falls to B events, and what is left of the real target is listed:

    target            real target TTCB (the top-scoring jet is the W's b jet)
    matched           ... all four jets matched
    b jet missing     ... a jet missing, the W's charm quark has a jet
    charm missing     ... the W's charm quark has no jet
    right charm       ... the charm candidate is the W's charm jet (what the sample is for)

RUNS holds seed-<S>-fold-<F> run folders trained on DATA. D of an event is the average over
the seeds, each seed scoring the event with the run that did not train on its file (as
outputs/stage2-network-20261130/compare.py). `charm_jet` is read from DATA, or from
--charm-labels for a DATA written before 2026-12-11; real TTCB has the same rows in both.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spanet_reco.stage2 import exam
from spanet_reco.stage2.data import Stage2Data
from spanet_reco.stage2.layout import SOURCES

BACKGROUND = (30, 100, 200, 300, 600, 1000, 2000, 3500)
PARTS = ("TT2Q, at most 2 b-hadron jets", "TTBB", "other TTCB")


def average_d(data: Stage2Data, runs: Path) -> tuple[dict, list[int]]:
    by_seed: dict = {}
    for folder in sorted(runs.glob("seed-*-fold-*")):
        if not (folder / "scores.npz").exists():
            continue
        record = json.loads((folder / "run.json").read_text())
        if record["index_hash"] != data.index_hash:
            raise ValueError(f"{folder}: trained on other data")
        by_seed.setdefault(record["seed"], {})[record["fold"]] = folder
    seeds = sorted(seed for seed, folds in by_seed.items() if set(folds) == {0, 1})
    if not seeds:
        raise SystemExit(f"{runs}: no seed has both folds complete")
    total = {s: np.zeros(data.sources[s].rows, np.float64) for s in SOURCES}
    for seed in seeds:
        score = {s: np.full(data.sources[s].rows, np.nan, np.float32) for s in SOURCES}
        for fold in (0, 1):
            with np.load(by_seed[seed][fold] / "scores.npz") as a:
                for s in SOURCES:
                    score[s][a[f"{s}/rows"]] = exam.discriminant(a[f"{s}/log_p"], data.shares)
        if any(np.isnan(v).any() for v in score.values()):
            raise ValueError(f"{runs}: seed {seed} leaves an event without a score")
        for s in SOURCES:
            total[s] += score[s]
    return {s: (total[s] / len(seeds)).astype(np.float32) for s in SOURCES}, seeds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("entries", nargs="+", help="NAME=DATA:RUNS")
    parser.add_argument("--charm-labels", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out: dict = {"background": list(BACKGROUND), "entries": {}}
    for entry in args.entries:
        name, rest = entry.split("=", 1)
        directory, runs = (Path(x) for x in rest.split(":", 1))
        data = Stage2Data(directory, hash_files=False, inputs=False)
        labels = data.labels_for_exam()
        t = labels["TTCB"]
        if "charm_jet" not in t:
            other = Stage2Data(args.charm_labels, hash_files=False, inputs=False, sources=("TTCB",)).sources["TTCB"].labels
            if not (np.array_equal(other["kind"], t["kind"]) and np.array_equal(other["expected"], t["expected"])):
                raise ValueError("--charm-labels holds other real TTCB events")
            t = {**t, "charm_jet": other["charm_jet"]}
        d, seeds = average_d(data, runs)
        sets = exam.groups(labels)
        scores = np.concatenate([d[sets[p][0]][sets[p][1]] for p in PARTS])
        weights = np.concatenate([labels[sets[p][0]]["expected"][sets[p][1]] for p in PARTS])
        order = np.argsort(-scores, kind="stable")
        scores, running = scores[order], np.cumsum(weights[order])
        target = t["kind"] == 1
        groups = {
            "target": target, "matched": target & t["fully_matched"],
            "b jet missing": target & ~t["fully_matched"] & t["charm_jet"], "charm missing": target & ~t["charm_jet"],
            "right charm": target & t["w_pair_correct"],
        }
        rows = {}
        for b in BACKGROUND:
            kept = int(np.searchsorted(running, b, side="right"))  # background events with the highest D that sum to at most b
            threshold = float(scores[kept - 1]) if kept else float("inf")
            above = d["TTCB"] >= threshold
            row = {"threshold": threshold, "background": float(running[kept - 1]) if kept else 0.0}
            for p in PARTS:
                source, sel, _ = sets[p]
                row[p] = float(labels[source]["expected"][sel & (d[source] >= threshold)].sum())
            for key, sel in groups.items():
                row[key] = float(t["expected"][sel & above].sum())
            row["target kept"] = row["target"] / float(t["expected"][target].sum())
            row["background per target event"] = row["background"] / max(row["target"], 1e-12)
            rows[str(b)] = row
        out["entries"][name] = {"data": str(directory), "runs": str(runs), "seeds": seeds, "rows": rows,
                                "before_any_cut": {key: float(t["expected"][sel].sum()) for key, sel in groups.items()}}
        print(f"\n{name}: average of D over seeds {seeds}; expected events at 109.82/fb")
        print("background   target  (kept)  matched  b jet missing  charm missing  right charm   TT2Q   TTBB  other TTCB")
        for b, r in rows.items():
            print(f"{b:>10}  {r['target']:7.1f}  {100 * r['target kept']:5.1f}%  {r['matched']:7.1f}  {r['b jet missing']:13.1f}  "
                  f"{r['charm missing']:13.1f}  {r['right charm']:11.1f}  {r[PARTS[0]]:5.0f}  {r[PARTS[1]]:5.0f}  {r[PARTS[2]]:10.1f}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
