"""Read the stage-2 training files back and compare them with the stage-2 sample.

    python scripts/check_stage2_readback.py SAMPLE DATA [--baseline BASELINE.json] [--output OUT.json]

Shares no code with the converter (src/spanet_reco/stage2/convert.py): the class, the fold,
the validation flag, the role of every jet and the stage-1 values are derived again here from
the sample's parts and labels, and compared with every row of every file. numpy and h5py only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

SOURCES = ("fake-v2-train", "fake-holdout", "TTCB", "TT2Q", "TTBB")
SIGNALS = {"matched": (0,), "w-pair": (0, 6), "all": (0, 6, 7)}  # kinds of fake TTCB that train the TTCB output
XXT = np.float32(0.9739)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAILED: {message}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sample", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    stats = manifest["stage1_standardisation"]
    signal = manifest.get("signal", "matched")  # files written before 2026-12-11 have no entry
    check(list(SIGNALS[signal]) == manifest.get("signal_kinds", [0]), "signal kinds")
    trains = {"fake-v2-train": {kind: 0 for kind in SIGNALS[signal]}, "TT2Q": {3: 1}, "TTBB": {5: 2}}  # source -> kind -> class
    report = {"sources": {}, "checks": []}
    raw, classes = {}, {}
    for source in SOURCES:
        record = manifest["sources"][source]
        path = args.data / record["file"]
        check(path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"], f"{source}: size or sha256")
        labels = dict(np.load(args.sample / source / "labels.npz"))
        n = len(labels["kind"])
        with h5py.File(path, "r") as file:
            check(bool(file.attrs["complete"]) and int(file.attrs["n_events"]) == n == record["n_events"], f"{source}: row count")
            names = sorted(f"{g}/{k}" for g in file for k in file[g])
            optional = ["labels/charm_jet"] if "charm_jet" in labels else []
            check(names == sorted(optional + [
                "inputs/jets", "inputs/mask", "inputs/score_valid", "inputs/roles", "inputs/event",
                "inputs/overflow_score_valid", "inputs/stage1", "labels/class", "labels/kind", "labels/weight",
                "labels/expected", "labels/fold", "labels/validation", "labels/file_index", "labels/fully_matched",
                "labels/w_pair_correct", "labels/top_is_w_charm"]), f"{source}: stored columns {names}")
            h = {name: file[name][...] for name in names}
        # Labels: copied columns, then the class, fold and validation flag derived here.
        for stored, key in (("kind", "kind"), ("weight", "train_weight"), ("expected", "expected"), ("file_index", "file_index"),
                            ("fully_matched", "stage1_set"), ("w_pair_correct", "w_pair_correct"), ("top_is_w_charm", "top_is_w_charm"),
                            *((name.split("/")[1],) * 2 for name in optional)):
            check(np.array_equal(h[f"labels/{stored}"], labels[key]), f"{source}: labels/{stored}")
        wanted = np.full(n, -1)
        for kind, index in trains.get(source, {}).items():
            wanted[labels["kind"] == kind] = index
        check(np.array_equal(h["labels/class"], wanted), f"{source}: class")
        files = np.unique(labels["file_index"])
        rank = {f: i for i, f in enumerate(files.tolist())}
        ranks = np.array([rank[f] for f in files.tolist()])[np.searchsorted(files, labels["file_index"])]
        check(np.array_equal(h["labels/fold"], ranks % 2), f"{source}: fold")
        check(np.array_equal(h["labels/validation"], (ranks // 2) % 10 == 0), f"{source}: validation flag")
        fold_of_file = {}
        for f, fold in zip(labels["file_index"].tolist(), h["labels/fold"].tolist()):
            check(fold_of_file.setdefault(f, fold) == fold, f"{source}: file {f} is in both folds")
        # Inputs, part by part.
        start, margin, values = 0, np.inf, np.empty((n, 8))
        for part_path in sorted((args.sample / source).glob("part-*.npz")):
            with np.load(part_path) as part:
                p = {k: part[k] for k in ("mask", "score", "score_valid", "jets", "jets_valid", "event_inputs", "event_valid", "top",
                                          "top_score", "max_other_score", "had", "had_c", "lep_c", "had_c_logp", "lep_c_logp",
                                          "had_logp", "lep_logp", "p_top_in_pair", "file_index")}
            s = slice(start, start + len(p["top"]))
            check(np.array_equal(p["file_index"], labels["file_index"][s]), f"{part_path}: row order")
            check(np.array_equal(h["inputs/jets"][s], p["jets"]) and np.array_equal(h["inputs/mask"][s], p["mask"]), f"{part_path}: jets or mask")
            check(np.array_equal(h["inputs/score_valid"][s], p["jets_valid"][..., 5]), f"{part_path}: score validity")
            check(np.array_equal(h["inputs/event"][s], p["event_inputs"]), f"{part_path}: event inputs")
            check(np.array_equal(h["inputs/overflow_score_valid"][s], p["event_valid"][:, -1]), f"{part_path}: overflow validity")
            check(bool(p["event_valid"][:, :-1].all()) and bool(p["jets_valid"][..., :5][p["mask"]].all()), f"{part_path}: a missing input")
            roles = h["inputs/roles"][s].astype(np.int64)
            pair = np.sort(p["had_c"][:, 1:3].astype(np.int64), axis=1)
            check(np.array_equal(roles[:, 0], p["top"]), f"{part_path}: the W's b is not the top-scoring jet")
            check(np.array_equal(np.sort(roles[:, :2], axis=1), pair), f"{part_path}: W pair")
            check(np.array_equal(roles[:, 2], p["had_c"][:, 0]) and np.array_equal(roles[:, 3], p["lep_c"][:, 0]), f"{part_path}: top b jets")
            check(bool(np.take_along_axis(p["mask"], roles, axis=1).all()) and all(len(set(r)) == 4 for r in roles[:2000].tolist()), f"{part_path}: roles")
            # The selection: the role-0 jet has strictly the highest valid score, above XXT.
            rows = np.arange(len(roles))
            score = np.where(p["mask"] & p["score_valid"], p["score"], -1.0)
            best = score[rows, roles[:, 0]]
            score[rows, roles[:, 0]] = -1.0
            others = np.maximum(score.max(1), np.nan_to_num(p["max_other_score"], nan=-1.0))
            check(bool((best > XXT).all()) and bool((best > others).all()) and np.array_equal(best, p["top_score"]), f"{part_path}: selection")
            margin = min(margin, float((best - others).min()))
            prob = np.clip(p["p_top_in_pair"].astype(np.float64), 1e-9, 1 - 1e-9)
            values[s] = np.stack([
                np.log1p(labels["m_w"][s].astype(np.float64)), np.log1p(labels["m_top"][s].astype(np.float64)),
                *(np.clip(p[k].astype(np.float64), -20.0, 0.0) for k in ("had_c_logp", "lep_c_logp", "had_logp", "lep_logp")),
                np.log(prob) - np.log1p(-prob), (p["had"][:, 1:3] == p["top"][:, None]).any(1).astype(np.float64)], axis=1)
            start = s.stop
        check(start == n, f"{source}: the parts hold {start} of {n} rows")
        raw[source], classes[source] = values, wanted
        scaled = values.copy()
        for i, name in enumerate(manifest["stage1_values"][:7]):
            scaled[:, i] = (scaled[:, i] - stats[name]["mean"]) / stats[name]["scale"]
        worst = float(np.abs(h["inputs/stage1"] - scaled.astype(np.float32)).max())
        check(worst < 1e-5, f"{source}: stage-1 values differ by {worst}")
        report["sources"][source] = {
            "events": n, "files": int(len(files)), "smallest_top_score_margin": margin,
            "kinds": {str(int(k)): int((labels["kind"] == k).sum()) for k in np.unique(labels["kind"])},
            "train_events_fold_0_1": [int(((wanted >= 0) & (h["labels/fold"] == f) & ~h["labels/validation"]).sum()) for f in (0, 1)],
            "validation_events_fold_0_1": [int(((wanted >= 0) & (h["labels/fold"] == f) & h["labels/validation"]).sum()) for f in (0, 1)],
            "expected": float(labels["expected"].sum()),
        }
        print(f"{source}: {n:,} events read back", flush=True)
    # Standardisation: the three training classes together have mean 0 and variance 1.
    mean, square = np.zeros(7), np.zeros(7)
    for source in SOURCES:
        for index in range(3):
            rows = classes[source] == index
            if rows.any():
                scaled = (raw[source][rows, :7] - [stats[k]["mean"] for k in manifest["stage1_values"][:7]]) / [stats[k]["scale"] for k in manifest["stage1_values"][:7]]
                mean += scaled.mean(0) / 3
                square += (scaled**2).mean(0) / 3
    check(float(np.abs(mean).max()) < 1e-9 and float(np.abs(square - 1).max()) < 1e-9, "standardisation is not class-balanced mean 0, variance 1")
    report["checks"].append("every stored column equals the sample; class, fold, validation flag, roles and stage-1 values re-derived")
    report["checks"].append("no file is in both folds; real TTCB and the fake hold-out have no class")
    report["checks"].append("the W's b jet of every event has strictly the highest valid score, above XXT")
    summary = args.sample / "summary.json"
    if summary.exists():
        totals = json.loads(summary.read_text())
        report["sample_summary_keys"] = sorted(totals)[:12]
    if args.baseline:
        expected = json.loads(args.baseline.read_text())["expected_after_selection"]
        sample_labels = {s: dict(np.load(args.sample / s / "labels.npz")) for s in ("TTCB", "TT2Q", "TTBB")}
        mine = {
            "real target TTCB": float(sample_labels["TTCB"]["expected"][sample_labels["TTCB"]["kind"] == 1].sum()),
            "other TTCB": float(sample_labels["TTCB"]["expected"][sample_labels["TTCB"]["kind"] == 2].sum()),
            "TT2Q, at most 2 b-hadron jets": float(sample_labels["TT2Q"]["expected"][sample_labels["TT2Q"]["kind"] == 3].sum()),
            "TTBB": float(sample_labels["TTBB"]["expected"][sample_labels["TTBB"]["kind"] == 5].sum()),
        }
        for name, value in mine.items():
            check(abs(value - expected[name]) < 1e-6 * max(1.0, expected[name]), f"expected {name}: {value} against the baseline's {expected[name]}")
        shares = manifest["background_shares_in_D"]
        total = mine["TT2Q, at most 2 b-hadron jets"] + mine["TTBB"]
        check(abs(shares["TT2Q"] - mine["TT2Q, at most 2 b-hadron jets"] / total) < 1e-12, "background shares")
        report["checks"].append("expected yields and the background shares in D equal the boosted-tree baseline's")
    report["signal"] = signal
    report["passed"] = True
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
