"""Turn fake TTCB (versions 1 and 2) and real biased TTCB into the stage-1 HDF5 sets.

Runs with numpy, uproot and h5py only (BRUX `spanet-reco` environment); no torch.

    python -m spanet_reco.stage1.convert OUT [--sets NAME ...] [--workers 8] [--limit-files N]

Sets (see layout.SETS):

    fake-v1-train     version 1, train files, events flagged FakeTTCB_Biased, weight |finalWeight|
    fake-v2-train     version 2, train files, every event, weight |finalWeight| x FakeTTCB_Chance
    fake-holdout      version 2, held-out files (1 in 20, same files for both versions)
    real-ttcb-biased  odd-indexed id-sorted TTCB files among those C2 sets aside for training
                      (the validation half of the fake-TTCB trial), fully matched with the
                      b-hadron rule and biased with the real scores; ties are not biased

C2 validation and test files are never opened, and neither is the donor half of TTCB.
Inputs are scaled with the frozen C2 normalisation. Only the shown features are written.
Each set's training weight is its raw weight divided by the set's mean raw weight.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

from spanet_reco.c2.common import content_digest, digest, read_json, write_json

from . import trial_common as common
from .layout import (
    ASSIGNMENTS,
    C2_DIR,
    FAKE,
    FORMAT,
    HOLDOUT_EVERY,
    MAX_JETS,
    SETS,
    SHOWN_EVENT,
    SHOWN_JET,
    check_contract,
    is_holdout,
)

FLUSH_ROWS = 200_000
CHUNK_ROWS = 65_536
_STATE: dict = {}


def load_c2() -> tuple[dict, dict]:
    manifest = read_json(C2_DIR / "manifest.json")
    normalization = read_json(C2_DIR / "normalization.json")
    check_contract(manifest["contract"])
    if normalization["fit_split"] != "train":
        raise ValueError("C2 normalisation must have been fitted on its training files")
    return manifest, normalization


def source_files(name: str, c2_manifest: dict) -> list[dict]:
    """Files of one set, with their position in the id-sorted source list."""
    definition = SETS[name]
    if definition["source"] == "TTCB":
        files = sorted(
            (f for f in c2_manifest["files"] if f["sample"] == "TTCB" and f["split"] == "train"),
            key=lambda f: f["id"],
        )
        if not files or any(f["split"] != "train" for f in files):
            raise ValueError("Only files that C2 sets aside for training may be read")
        # Odd positions are the validation half; even positions gave the template's donor jets.
        return [
            {"index": i, "id": f["id"], "path": f["root"]["path"], "expected": None}
            for i, f in enumerate(files)
            if i % 2 == 1
        ]
    ids = {}
    for version, directory in FAKE.items():
        ids[version] = sorted(f["id"] for f in read_json(directory / "manifest.json")["files"])
    if ids["v1"] != ids["v2"]:
        raise ValueError("Versions 1 and 2 must come from the same source files")
    manifest = read_json(FAKE[definition["source"]] / "manifest.json")
    files = sorted(manifest["files"], key=lambda f: f["id"])
    count = "biased" if definition["source"] == "v1" else "fake"
    return [
        {"index": i, "id": f["id"], "path": f["path"], "expected": f[count]}
        for i, f in enumerate(files)
        if is_holdout(i) == definition["holdout"]
    ]


def branches(source: str) -> list[str]:
    names = set(common.needed_branches()) | {"B0SourceEntry", "B0AssignmentMask", *ASSIGNMENTS}
    for slot in range(MAX_JETS):
        for feature in SHOWN_JET:
            names |= {f"B0Jet_{feature}_{slot}", f"B0Jet_{feature}_valid_{slot}"}
    for feature in SHOWN_EVENT:
        names |= {f"B0Event_{feature}", f"B0Event_{feature}_valid"}
    if source != "TTCB":
        names |= {
            "FakeTTCB_Slot",
            "FakeTTCB_DrawnUParTB",
            "FakeTTCB_MaxOtherUParTB",
            "FakeTTCB_Biased",
            "FakeTTCB_SourceRow",
        }
    if source == "v2":
        names.add("FakeTTCB_Chance")
    return sorted(names)


def boolean(values: np.ndarray, name: str) -> np.ndarray:
    if not np.isin(values, (0, 1)).all():
        raise ValueError(f"Non-boolean flag: {name}")
    return values.astype(bool)


def scale(values: np.ndarray, valid: np.ndarray, stat: dict) -> np.ndarray:
    """The C2 standardisation: invalid entries become exactly zero."""
    scaled = (values.astype(np.float64) - stat["mean"]) / stat["scale"]
    scaled = np.where(valid, scaled, 0).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("Non-finite scaled input")
    return scaled


def select_rows(a: dict, source: str) -> tuple[np.ndarray, dict, np.ndarray]:
    """Rows to keep, their per-event quantities, and the chance (1 where there is none)."""
    if source == "TTCB":
        matched, _ = common.select(a, "TTCB")
        ev = common.compact(a, matched)
        pick = common.biased(ev["wd_score"], ev["max_other_score"])
        chance = np.ones(int(pick.sum()), dtype=np.float64)
    else:
        matched, _ = common.select(a, "TT2Q")
        if not matched.all():
            raise ValueError("A fake file holds an event that is not fully matched charm TT2Q")
        ev = common.compact(a, matched)
        flag = boolean(a["FakeTTCB_Biased"], "FakeTTCB_Biased")
        if not (
            np.array_equal(a["FakeTTCB_Slot"], ev["wd_slot"])
            and np.array_equal(a["FakeTTCB_DrawnUParTB"], ev["wd_score"])
            and np.array_equal(a["FakeTTCB_MaxOtherUParTB"], ev["max_other_score"])
            and np.array_equal(common.biased(ev["wd_score"], ev["max_other_score"]), flag)
        ):
            raise ValueError("Fake jet, drawn score or biased flag disagrees with the event")
        if source == "v2":
            if not flag.all():
                raise ValueError("Every version-2 event must be biased")
            pick = np.ones(len(flag), dtype=bool)
            chance = a["FakeTTCB_Chance"].astype(np.float64)
            if not ((chance > 0) & (chance <= 1) & np.isfinite(chance)).all():
                raise ValueError("Chance outside (0, 1]")
        else:
            pick = flag
            chance = np.ones(int(pick.sum()), dtype=np.float64)
    picked = {key: values[pick] for key, values in ev.items()}
    return picked["row"], picked, chance


def build_block(a: dict, source: str, file_index: int, normalization: dict) -> dict:
    rows, ev, chance = select_rows(a, source)
    n = len(rows)
    out: dict[str, np.ndarray] = {}
    mask = np.column_stack(
        [boolean(a[f"B0JetMask{slot}"], "jet mask") for slot in range(MAX_JETS)]
    )[rows]
    if np.any(mask.sum(1) < 4) or np.any(np.diff(mask.astype(np.int8), axis=1) > 0):
        raise ValueError("Non-contiguous or insufficient real jets")
    out["INPUTS/Jets/MASK"] = mask
    for feature in SHOWN_JET:
        values = np.column_stack([a[f"B0Jet_{feature}_{slot}"] for slot in range(MAX_JETS)])[rows]
        valid = np.column_stack(
            [boolean(a[f"B0Jet_{feature}_valid_{slot}"], feature) for slot in range(MAX_JETS)]
        )[rows]
        if (
            np.any(valid & ~mask)
            or not np.isfinite(values[valid]).all()
            or np.any(values[~valid] != 0)
        ):
            raise ValueError(f"Invalid observable or validity: Jets/{feature}")
        key = f"INPUTS/Jets/{feature}"
        out[key] = scale(values, valid, normalization["features"][key])
        out[key + "_valid"] = valid
    out["INPUTS/Event/MASK"] = np.ones(n, dtype=bool)
    for feature in SHOWN_EVENT:
        values = a[f"B0Event_{feature}"][rows]
        valid = boolean(a[f"B0Event_{feature}_valid"], feature)[rows]
        if not np.isfinite(values[valid]).all() or np.any(values[~valid] != 0):
            raise ValueError(f"Invalid observable or validity: Event/{feature}")
        key = f"INPUTS/Event/{feature}"
        out[key] = scale(values, valid, normalization["features"][key])
        out[key + "_valid"] = valid
    if not np.array_equal(mask.sum(1), np.minimum(a["B0Event_n_selected_jets"][rows], MAX_JETS)):
        raise ValueError("Retained jet count disagrees with the jet mask")

    roles = np.column_stack([a[name] for name in ASSIGNMENTS]).astype(np.int64)[rows]
    if (
        np.any(roles < 0)
        or np.any(roles >= mask.sum(1)[:, None])
        or np.any(np.diff(np.sort(roles, axis=1), axis=1) == 0)
        or not boolean(a["B0AssignmentMask"], "assignment")[rows].all()
    ):
        raise ValueError("Kept events must have four distinct retained jets")
    pair = np.sort(roles[:, 1:3], axis=1)  # the W pair is unordered
    out["TARGETS/had_top/b"] = roles[:, 0]
    out["TARGETS/had_top/q1"] = pair[:, 0]
    out["TARGETS/had_top/q2"] = pair[:, 1]
    out["TARGETS/lep_top/b"] = roles[:, 3]
    for branch in ("had_top", "lep_top"):
        out[f"TARGETS/{branch}/MASK"] = np.ones(n, dtype=bool)

    signed = a["finalWeight"][rows].astype(np.float64)
    if not np.isfinite(signed).all():
        raise ValueError("Non-finite finalWeight")
    out["AUX/nominal_signed_weight"] = signed
    out["AUX/absolute_weight"] = np.abs(signed)
    out["AUX/chance"] = chance
    out["AUX/raw_weight"] = np.abs(signed) * chance

    for name in ("run", "luminosityBlock", "event", "B0SourceEntry"):
        if a[name].dtype.kind not in "iu":
            raise ValueError(f"Non-integer identity: {name}")
        out[f"META/{name}"] = a[name][rows]
    out["META/file_index"] = np.full(n, file_index, dtype=np.int32)
    out["META/root_row"] = rows.astype(np.int64)
    out["META/raw_assignment"] = roles.astype(np.int8)
    out["META/wd_slot"] = roles[:, 1].astype(np.int8)
    out["META/wd_score"] = ev["wd_score"].astype(np.float32)
    out["META/max_other_score"] = ev["max_other_score"].astype(np.float32)
    if not np.array_equal(ev["wd_slot"], roles[:, 1]) or not common.biased(
        out["META/wd_score"], out["META/max_other_score"]
    ).all():
        raise ValueError("Every kept event must be biased: the W's b jet has the top score")
    return out


def _init(normalization: dict) -> None:
    _STATE["normalization"] = normalization


def read_file(job: tuple[str, dict]) -> tuple[dict, dict]:
    import uproot  # only the ROOT reading needs it; the rest runs wherever numpy and h5py do

    name, record = job
    source = SETS[name]["source"]
    with uproot.open(record["path"]) as handle:
        a = handle["Events"].arrays(branches(source), library="np")
    block = build_block(a, source, record["index"], _STATE["normalization"])
    kept = len(block["AUX/raw_weight"])
    return block, {
        "index": record["index"],
        "id": record["id"],
        "rows_in_file": len(a["event"]),
        "kept": kept,
        "sum_raw_weight": float(block["AUX/raw_weight"].sum()),
    }


class SetWriter:
    """Append blocks to resizable, compressed datasets; publish the file only when complete."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.partial = self.path.with_name(self.path.name + ".partial")
        if self.path.exists() or self.partial.exists():
            raise FileExistsError(self.path)
        self.file = h5py.File(self.partial, "w")
        self.buffer: list[dict] = []
        self.buffered = 0
        self.rows = 0

    def append(self, block: dict) -> None:
        self.buffer.append(block)
        self.buffered += len(block["AUX/raw_weight"])
        if self.buffered >= FLUSH_ROWS:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        for key in self.buffer[0]:
            values = np.concatenate([block[key] for block in self.buffer])
            if key not in self.file:
                self.file.create_dataset(
                    key,
                    shape=(0, *values.shape[1:]),
                    maxshape=(None, *values.shape[1:]),
                    dtype=values.dtype,
                    chunks=(CHUNK_ROWS, *values.shape[1:]),
                    compression="gzip",
                    compression_opts=4,
                    shuffle=True,
                )
            dataset = self.file[key]
            if dataset.dtype != values.dtype or dataset.shape[1:] != values.shape[1:]:
                raise ValueError(f"Column changed type or shape between files: {key}")
            dataset.resize(self.rows + len(values), axis=0)
            dataset[self.rows :] = values
        self.rows += self.buffered
        self.buffer, self.buffered = [], 0

    def finish(self, attributes: dict) -> dict:
        self.flush()
        if not self.rows:
            raise ValueError("Empty set")
        raw = self.file["AUX/raw_weight"][...]
        if not (np.isfinite(raw).all() and (raw > 0).all()):
            raise ValueError("Raw weights must be finite and positive")
        mean = float(raw.mean())
        learning = raw / mean
        for key in ("AUX/learning_weight", "TARGETS/had_top/WEIGHT", "TARGETS/lep_top/WEIGHT"):
            self.file.create_dataset(
                key, data=learning, chunks=(min(CHUNK_ROWS, self.rows),), compression="gzip",
                compression_opts=4, shuffle=True,
            )
        summary = {
            "n_events": self.rows,
            "raw_weight_sum": float(raw.sum()),
            "raw_weight_mean": mean,
            "learning_weight_mean": float(learning.mean()),
            "learning_weight_max": float(learning.max()),
            "effective_events": float(raw.sum() ** 2 / (raw**2).sum()),
        }
        for key, value in {**attributes, **summary, "format": FORMAT, "complete": True}.items():
            self.file.attrs[key] = value
        self.file.close()
        os.rename(self.partial, self.path)
        return summary


def converter_digest() -> str:
    here = Path(__file__).parent
    return content_digest(
        {name: digest(here / name) for name in ("convert.py", "layout.py", "trial_common.py")}
    )


def convert_set(name, out_dir, files, normalization, provenance, workers, progress=print):
    definition = SETS[name]
    writer = SetWriter(Path(out_dir) / f"{name}.h5")
    records = []
    started = time.time()
    with Pool(workers, initializer=_init, initargs=(normalization,)) as pool:
        jobs = [(name, record) for record in files]
        for done, (block, record) in enumerate(pool.imap(read_file, jobs, chunksize=4), 1):
            expected = files[done - 1]["expected"]
            if expected is not None and record["kept"] != expected:
                raise ValueError(f"{record['id']}: kept {record['kept']}, manifest says {expected}")
            writer.append(block)
            records.append(record)
            if done % 500 == 0 or done == len(files):
                progress(f"  {name}: {done}/{len(files)} files, {time.time() - started:.0f} s")
    file_ids = [record["id"] for record in records]
    summary = writer.finish(
        {
            "set": name,
            "source": definition["source"],
            "events": definition["events"],
            "weight": definition["weight"],
            "shown_jet_features": json.dumps(SHOWN_JET),
            "shown_event_features": json.dumps(SHOWN_EVENT),
            "files_sha256": content_digest(file_ids),
            **provenance,
        }
    )
    path = Path(out_dir) / f"{name}.h5"
    return {
        **definition,
        **summary,
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": digest(path),
        "n_files": len(records),
        "files_sha256": content_digest(file_ids),
        "files": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--limit-files", type=int, help="software test: only the first N files of each set"
    )
    args = parser.parse_args()
    c2_manifest, normalization = load_c2()
    provenance = {
        "c2_manifest_sha256": digest(C2_DIR / "manifest.json"),
        "c2_normalization_sha256": digest(C2_DIR / "normalization.json"),
        "converter_sha256": converter_digest(),
        "scope": "full" if args.limit_files is None else f"test: first {args.limit_files} files",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = (
        read_json(manifest_path)
        if manifest_path.exists()
        else {"format": FORMAT, "sets": {}, **provenance}
    )
    if any(manifest.get(key) != value for key, value in provenance.items()):
        raise ValueError("The output folder belongs to a different conversion")
    manifest["holdout_rule"] = (
        f"fake source files sorted by id; position % {HOLDOUT_EVERY} == 0 is held out, "
        "the same files in versions 1 and 2"
    )
    manifest["real_ttcb_rule"] = (
        "TTCB files C2 sets aside for training, sorted by id; odd positions (validation half)"
    )
    manifest["xxt"] = common.XXT
    for name in args.sets:
        files = source_files(name, c2_manifest)
        if args.limit_files is not None:
            files = files[: args.limit_files]
        print(f"{name}: {len(files)} files", flush=True)
        manifest["sets"][name] = convert_set(
            name, args.out, files, normalization, provenance, args.workers
        )
        write_json(manifest_path, manifest)
        s = manifest["sets"][name]
        print(
            f"  {name}: {s['n_events']:,} events, raw weight sum {s['raw_weight_sum']:.6g}, "
            f"effective {s['effective_events']:,.0f}, {s['bytes'] / 1e6:.1f} MB",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
