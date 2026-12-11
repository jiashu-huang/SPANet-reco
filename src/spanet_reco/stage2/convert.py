"""Write the stage-2 training files from the stage-2 sample (BRUX).

    python -m spanet_reco.stage2.convert SAMPLE OUT [--signal matched|w-pair|all]

SAMPLE is outputs/stage2-sample-20261130 (make_sample.py and summarize.py): per source the
parts part-*.npz with the stage-1 inputs and stage 1's answer, and labels.npz. OUT receives
one HDF5 file per source and manifest.json. Rows keep the order of labels.npz.

Every event that passes stage 1 is written, also the kinds that are never trained on, because
all of them are scored. The class, the fold and the validation flag of every event are fixed
here (layout.train_class, layout.split), not at training time.

--signal says which kinds of fake TTCB train the TTCB output (layout.SIGNALS): `matched`, the
default, is fully matched fake TTCB only; `w-pair` adds the fake events in which a top's b jet
is missing; `all` also adds those in which the W's charm jet is missing. The last two need a
sample that holds these kinds (outputs/stage2-sample-20261211). If the sample's labels carry
`charm_jet` (the W's charm quark has a retained jet), it is written as a label for the exam.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np

from .layout import (
    CLASSES,
    FORMAT,
    KINDS,
    MAX_JETS,
    ROLES,
    SIGNALS,
    SOURCES,
    SPLIT_RULE,
    STAGE1_VALUES,
    STANDARDISED,
    split,
    stage1_values,
    train_class,
)

OPTIONAL_LABELS = ("charm_jet",)  # written only if the sample's labels hold them

CHUNK = 32768


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parts_of(sample: Path, source: str) -> list[Path]:
    record = json.loads((sample / source / "source.json").read_text())
    if not record.get("complete"):
        raise ValueError(f"{source}: the sample is not complete")
    paths = sorted((sample / source).glob("part-*.npz"))
    if len(paths) != len(record["parts"]):
        raise ValueError(f"{source}: {len(paths)} part files for {len(record['parts'])} recorded parts")
    return paths


def first_pass(sample: Path, source: str, trains: dict) -> dict:
    """Labels of one source and the eight stage-1 values before standardising."""
    labels = dict(np.load(sample / source / "labels.npz"))
    n = len(labels["kind"])
    logp = {key: np.empty(n, np.float32) for key in ("had_c_logp", "lep_c_logp", "had_logp", "lep_logp")}
    free = np.empty(n, bool)
    start = 0
    for path in parts_of(sample, source):
        with np.load(path) as part:
            stop = start + len(part["top"])
            for key in ("file_index", "p_top_in_pair"):
                if not np.array_equal(part[key], labels[key][start:stop]):
                    raise ValueError(f"{path}: {key} differs from labels.npz, or the rows are in another order")
            for key in logp:
                logp[key][start:stop] = part[key]
            free[start:stop] = (part["had"][:, 1:3] == part["top"][:, None]).any(1)
        start = stop
    if start != n or not np.array_equal(free, labels["free_has_top_in_pair"]):
        raise ValueError(f"{source}: the parts do not reproduce labels.npz")
    values = stage1_values(
        labels["m_w"], labels["m_top"], logp["had_c_logp"], logp["lep_c_logp"], logp["had_logp"], logp["lep_logp"],
        labels["p_top_in_pair"], free,
    )
    if not np.isfinite(values).all():
        raise ValueError(f"{source}: a stage-1 value is not finite")
    fold, validation = split(labels["file_index"])
    classes = np.full(n, -1, np.int8)
    for (name, kind), index in trains.items():
        if name == source:
            classes[labels["kind"] == kind] = index
    return {"labels": labels, "values": values, "fold": fold, "validation": validation, "class": classes, "n": n}


def standardisation(first: dict) -> dict:
    """Mean and scale of the standardised stage-1 values: the three training classes count equally."""
    k = len(STANDARDISED)
    mean, square = np.zeros(k), np.zeros(k)
    for source, record in first.items():
        for index in range(len(CLASSES)):
            rows = record["class"] == index
            if rows.any():
                v = record["values"][rows, :k]
                mean += v.mean(0) / len(CLASSES)
                square += (v**2).mean(0) / len(CLASSES)
    scale = np.sqrt(square - mean**2)
    if not (scale > 1e-6).all():
        raise ValueError("A stage-1 value does not vary")
    return {name: {"mean": float(m), "scale": float(s)} for name, m, s in zip(STANDARDISED, mean, scale)}


def write_source(sample: Path, out: Path, source: str, record: dict, stats: dict) -> dict:
    labels, n = record["labels"], record["n"]
    k = len(STANDARDISED)
    values = record["values"].copy()
    values[:, :k] = (values[:, :k] - [stats[s]["mean"] for s in STANDARDISED]) / [stats[s]["scale"] for s in STANDARDISED]
    path = out / f"{source}.h5"
    with h5py.File(path, "w") as file:
        file.attrs.update(format=FORMAT, source=source, n_events=n, complete=False)

        def create(name, shape, dtype):
            return file.create_dataset(
                name, shape=(n, *shape), dtype=dtype, chunks=(min(CHUNK, n), *shape), compression="gzip",
                compression_opts=4, shuffle=True,
            )

        jets, mask = create("inputs/jets", (MAX_JETS, 6), "f4"), create("inputs/mask", (MAX_JETS,), bool)
        score_valid, roles = create("inputs/score_valid", (MAX_JETS,), bool), create("inputs/roles", (len(ROLES),), "i1")
        event, overflow_valid = create("inputs/event", (14,), "f4"), create("inputs/overflow_score_valid", (), bool)
        start = 0
        for part_path in parts_of(sample, source):
            with np.load(part_path) as part:
                a = {key: part[key] for key in ("mask", "jets", "jets_valid", "event_inputs", "event_valid", "top", "had_c", "lep_c")}
            stop = start + len(a["top"])
            m, top, had, lep = a["mask"], a["top"].astype(np.int64), a["had_c"].astype(np.int64), a["lep_c"][:, 0].astype(np.int64)
            in_pair = had[:, 1:3] == top[:, None]
            if not (in_pair.sum(1) == 1).all():
                raise ValueError(f"{part_path}: the top-scoring jet is not one jet of the constrained W pair")
            charm = np.where(in_pair[:, 0], had[:, 2], had[:, 1])
            role = np.stack([top, charm, had[:, 0], lep], axis=1)
            taken = np.take_along_axis(m, role, axis=1)
            if (role < 0).any() or not taken.all() or (np.sort(role, 1)[:, 1:] == np.sort(role, 1)[:, :-1]).any():
                raise ValueError(f"{part_path}: the constrained assignment is not four different jets of the event")
            if not a["jets_valid"][..., :5][m].all() or not a["event_valid"][:, :-1].all():
                raise ValueError(f"{part_path}: a kinematic or event input is missing")
            if (a["jets"][~a["jets_valid"]] != 0).any() or (a["event_inputs"][~a["event_valid"]] != 0).any():
                raise ValueError(f"{part_path}: a missing input is not zero")
            if (a["jets_valid"][~m]).any() or (m.sum(1) < 4).any():
                raise ValueError(f"{part_path}: padding is marked valid, or an event has fewer than four jets")
            jets[start:stop], mask[start:stop] = a["jets"], m
            score_valid[start:stop], roles[start:stop] = a["jets_valid"][..., 5], role
            event[start:stop], overflow_valid[start:stop] = a["event_inputs"], a["event_valid"][:, -1]
            start = stop
        if start != n:
            raise ValueError(f"{source}: wrote {start} of {n} events")
        for name, array in (
            ("inputs/stage1", values.astype(np.float32)),
            ("labels/class", record["class"]),
            ("labels/kind", labels["kind"].astype(np.int8)),
            ("labels/weight", labels["train_weight"].astype(np.float64)),
            ("labels/expected", labels["expected"].astype(np.float64)),
            ("labels/fold", record["fold"]),
            ("labels/validation", record["validation"]),
            ("labels/file_index", labels["file_index"].astype(np.int32)),
            ("labels/fully_matched", labels["stage1_set"].astype(bool)),
            ("labels/w_pair_correct", labels["w_pair_correct"].astype(bool)),
            ("labels/top_is_w_charm", labels["top_is_w_charm"].astype(bool)),
            *((f"labels/{key}", labels[key].astype(bool)) for key in OPTIONAL_LABELS if key in labels),
        ):
            file.create_dataset(name, data=array, chunks=(min(CHUNK, n), *array.shape[1:]), compression="gzip", compression_opts=4, shuffle=True)
        file.attrs["complete"] = True
    counts = {}
    for kind in np.unique(labels["kind"]):
        s = labels["kind"] == kind
        entry = {"name": KINDS[int(kind)], "events": int(s.sum()), "expected": float(labels["expected"][s].sum()),
                 "sum_weight": float(labels["train_weight"][s].sum())}
        for fold in (0, 1):
            f = s & (record["fold"] == fold)
            entry[f"fold_{fold}"] = {"events": int(f.sum()), "validation_events": int((f & record["validation"]).sum())}
        trained = np.unique(record["class"][s])
        entry["class"] = None if trained[0] < 0 else CLASSES[int(trained[0])]
        counts[str(int(kind))] = entry
    weight = labels["train_weight"]
    if (weight <= 0).any() or not np.isfinite(weight).all():
        raise ValueError(f"{source}: a training weight is not positive")
    return {
        "file": path.name, "bytes": path.stat().st_size, "sha256": digest(path), "n_events": n,
        "files": int(len(np.unique(labels["file_index"]))), "kinds": counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sample", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--signal", choices=tuple(SIGNALS), default="matched", help="kinds of fake TTCB that train the TTCB output")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("*.h5")) or (args.out / "manifest.json").exists():
        raise SystemExit(f"{args.out} already holds stage-2 files")
    started = time.time()
    trains = train_class(args.signal)
    first = {source: first_pass(args.sample, source, trains) for source in SOURCES}
    for source, kind in trains:
        if not (first[source]["labels"]["kind"] == kind).any():
            raise SystemExit(f"--signal {args.signal}: the sample has no event of kind {kind} ({KINDS[kind]}) in {source}")
    stats = standardisation(first)
    print(f"first pass, {time.time() - started:.0f} s; standardisation: {json.dumps(stats)}", flush=True)
    records = {}
    for source in SOURCES:
        records[source] = write_source(args.sample, args.out, source, first[source], stats)
        print(f"{source}: {records[source]['n_events']:,} events, {records[source]['bytes'] / 1e6:.0f} MB, {time.time() - started:.0f} s", flush=True)
    tt2q = records["TT2Q"]["kinds"]["3"]["expected"]
    ttbb = records["TTBB"]["kinds"]["5"]["expected"]
    summary = json.loads((args.sample / "summary.json").read_text()) if (args.sample / "summary.json").exists() else {}
    source_record = json.loads((args.sample / "TTCB" / "source.json").read_text())
    manifest = {
        "format": FORMAT,
        "classes": list(CLASSES),
        "signal": args.signal,
        "signal_kinds": list(SIGNALS[args.signal]),
        "sources": records,
        "stage1_standardisation": stats,
        "stage1_values": list(STAGE1_VALUES),
        "background_shares_in_D": {"TT2Q": tt2q / (tt2q + ttbb), "TTBB": ttbb / (tt2q + ttbb)},
        "split_rule": SPLIT_RULE,
        "stage1_checkpoint": source_record.get("checkpoint"),
        "stage1_checkpoint_hash": source_record.get("checkpoint_hash"),
        "sample": str(args.sample.resolve()),
        "sample_summary_present": bool(summary),
        "converter_sha256": digest(Path(__file__)),
        "layout_sha256": digest(Path(__file__).with_name("layout.py")),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"done, {time.time() - started:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
