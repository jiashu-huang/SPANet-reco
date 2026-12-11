"""Stage-1 inputs and truth for every selected event of one sample. No truth selection.

    PYTHONPATH=src micromamba run -n spanet-reco python extract.py SAMPLE OUT [--every N] [--workers 8]

Samples and the events read:

    TT2Q  files C2 sets aside for training, sorted by id, every N-th; odd `event` numbers
          only (the pool never used to build fake TTCB)
    TTBB  files C2 sets aside for training, sorted by id, every N-th; all events
    TTCB  files C2 sets aside for training, sorted by id, odd positions (the validation
          half; the donor half is never read); all events

C2 validation and test files are never opened. Inputs are scaled exactly as the stage-1
converter does (same functions, frozen C2 normalisation). Writes OUT/part-XXXX.npz and
OUT/extract.json. Needs numpy and uproot.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spanet_reco.stage1 import trial_common as common
from spanet_reco.stage1.convert import boolean, load_c2, scale
from spanet_reco.stage1.layout import ASSIGNMENTS, MAX_JETS, SHOWN_EVENT, SHOWN_JET

RAW_KIN = ("log1p_pt", "log1p_mass", "eta", "sin_phi", "cos_phi")
PART_ROWS = 400_000
_STATE: dict = {}


def file_list(sample: str, every: int) -> list[dict]:
    files = common.training_files(sample)  # asserts split == "train"
    if sample == "TTCB":
        picked = [(i, f) for i, f in enumerate(files) if i % 2 == 1]
    else:
        picked = [(i, f) for i, f in enumerate(files) if i % every == 0]
    return [{"index": i, "id": f["id"], "path": f["root"]["path"]} for i, f in picked]


def branches() -> list[str]:
    names = {
        "run", "luminosityBlock", "event", "finalWeight", "GenWDecay", "GenWDecayValid",
        "GenQ1PdgId", "GenQ2PdgId", "B0AssignmentMask", *ASSIGNMENTS,
    }
    for slot in range(MAX_JETS):
        names |= {f"B0JetMask{slot}", f"B0JetIsB{slot}", f"B0JetIsBValid{slot}", f"ak4JetHadronFlavour{slot}"}
        for feature in SHOWN_JET:
            names |= {f"B0Jet_{feature}_{slot}", f"B0Jet_{feature}_valid_{slot}"}
    for feature in SHOWN_EVENT:
        names |= {f"B0Event_{feature}", f"B0Event_{feature}_valid"}
    return sorted(names)


def columns(a: dict, pattern: str) -> np.ndarray:
    return np.column_stack([a[pattern.format(slot=slot)] for slot in range(MAX_JETS)])


def read_file(record: dict) -> tuple[dict, dict]:
    import uproot

    sample, normalization = _STATE["sample"], _STATE["normalization"]
    with uproot.open(record["path"]) as handle:
        a = handle["Events"].arrays(branches(), library="np")
    total = len(a["event"])
    keep = np.ones(total, dtype=bool)
    if sample == "TT2Q":
        keep = a["event"] % 2 == 1
    rows = np.flatnonzero(keep)
    n = len(rows)
    out: dict[str, np.ndarray] = {}

    mask = boolean(columns(a, "B0JetMask{slot}"), "jet mask")[rows]
    if np.any(np.diff(mask.astype(np.int8), axis=1) > 0):
        raise ValueError("Non-contiguous real jets")
    out["mask"] = mask
    jets = np.zeros((n, MAX_JETS, len(SHOWN_JET)), dtype=np.float32)
    jets_valid = np.zeros((n, MAX_JETS, len(SHOWN_JET)), dtype=bool)
    raw = np.zeros((n, MAX_JETS, len(RAW_KIN)), dtype=np.float32)
    for i, feature in enumerate(SHOWN_JET):
        values = columns(a, "B0Jet_" + feature + "_{slot}")[rows]
        valid = boolean(columns(a, "B0Jet_" + feature + "_valid_{slot}"), feature)[rows]
        if np.any(valid & ~mask) or not np.isfinite(values[valid]).all() or np.any(values[~valid] != 0):
            raise ValueError(f"Invalid observable or validity: Jets/{feature}")
        jets[:, :, i] = scale(values, valid, normalization["features"][f"INPUTS/Jets/{feature}"])
        jets_valid[:, :, i] = valid
        if feature in RAW_KIN:
            raw[:, :, RAW_KIN.index(feature)] = values
        if feature == "UParTB":
            out["score"] = np.where(valid, values, -1).astype(np.float32)
            out["score_valid"] = valid
    out["jets"], out["jets_valid"], out["raw_kin"] = jets, jets_valid, raw

    event = np.zeros((n, len(SHOWN_EVENT)), dtype=np.float32)
    event_valid = np.zeros((n, len(SHOWN_EVENT)), dtype=bool)
    for i, feature in enumerate(SHOWN_EVENT):
        values = a[f"B0Event_{feature}"][rows]
        valid = boolean(a[f"B0Event_{feature}_valid"], feature)[rows]
        if not np.isfinite(values[valid]).all() or np.any(values[~valid] != 0):
            raise ValueError(f"Invalid observable or validity: Event/{feature}")
        event[:, i] = scale(values, valid, normalization["features"][f"INPUTS/Event/{feature}"])
        event_valid[:, i] = valid
    out["event_inputs"], out["event_valid"] = event, event_valid
    overflow_valid = boolean(a["B0Event_overflow_max_valid_UParTB_valid"], "overflow")[rows]
    out["overflow_score"] = np.where(
        overflow_valid, a["B0Event_overflow_max_valid_UParTB"][rows], -np.inf
    ).astype(np.float32)

    is_b = (boolean(columns(a, "B0JetIsB{slot}"), "is b") & boolean(columns(a, "B0JetIsBValid{slot}"), "is b valid"))[rows]
    flavour = columns(a, "ak4JetHadronFlavour{slot}")[rows]
    known = boolean(columns(a, "B0JetIsBValid{slot}"), "is b valid")[rows] & mask
    if not np.array_equal(is_b[known], flavour[known] == 5):
        raise ValueError("B0 slot order and ak4 jet order disagree on b-hadron jets")
    out["is_b"] = is_b
    out["flavour"] = np.where(mask, flavour, -1).astype(np.int8)

    out["roles"] = np.column_stack([a[name] for name in ASSIGNMENTS])[rows].astype(np.int8)
    out["assignment_mask"] = boolean(a["B0AssignmentMask"], "assignment")[rows]
    out["w_decay"] = np.where(boolean(a["GenWDecayValid"], "w valid"), a["GenWDecay"], -1)[rows].astype(np.int8)
    out["q1"] = np.abs(a["GenQ1PdgId"][rows]).astype(np.int8)
    out["q2"] = np.abs(a["GenQ2PdgId"][rows]).astype(np.int8)
    weight = a["finalWeight"][rows].astype(np.float64)
    if not np.isfinite(weight).all():
        raise ValueError("Non-finite finalWeight")
    out["weight"] = weight
    for name in ("run", "luminosityBlock", "event"):
        out[f"id_{name}"] = a[name][rows].astype(np.int64)
    out["file_index"] = np.full(n, record["index"], dtype=np.int32)
    return out, {
        "index": record["index"],
        "id": record["id"],
        "rows_in_file": total,
        "kept": n,
        "sum_weight_all_rows": float(a["finalWeight"].astype(np.float64).sum()),
        "sum_weight_kept": float(weight.sum()),
    }


def _init(sample: str, normalization: dict) -> None:
    _STATE["sample"], _STATE["normalization"] = sample, normalization


def write_part(out_dir: Path, number: int, blocks: list[dict]) -> int:
    merged = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    np.savez(out_dir / f"part-{number:04d}.npz", **merged)
    return len(merged["weight"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sample", choices=("TT2Q", "TTBB", "TTCB"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--every", type=int, default=1, help="TT2Q, TTBB: every N-th id-sorted file")
    parser.add_argument("--limit-files", type=int)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    _, normalization = load_c2()
    files = file_list(args.sample, args.every)
    if args.limit_files:
        files = files[: args.limit_files]
    args.out.mkdir(parents=True, exist_ok=False)
    records, blocks, buffered, parts, rows = [], [], 0, 0, 0
    started = time.time()
    with Pool(args.workers, initializer=_init, initargs=(args.sample, normalization)) as pool:
        for done, (block, record) in enumerate(pool.imap(read_file, files, chunksize=4), 1):
            blocks.append(block)
            buffered += record["kept"]
            records.append(record)
            if buffered >= PART_ROWS:
                rows += write_part(args.out, parts, blocks)
                parts, blocks, buffered = parts + 1, [], 0
            if done % 200 == 0 or done == len(files):
                print(f"  {args.sample}: {done}/{len(files)} files, {time.time() - started:.0f} s", flush=True)
    if blocks:
        rows += write_part(args.out, parts, blocks)
        parts += 1
    summary = {
        "sample": args.sample,
        "events": "odd event numbers" if args.sample == "TT2Q" else "all",
        "file_rule": "odd positions of the id-sorted training-portion files"
        if args.sample == "TTCB"
        else f"every {args.every}-th id-sorted training-portion file",
        "n_files": len(records),
        "n_parts": parts,
        "n_events": rows,
        "rows_in_files": sum(r["rows_in_file"] for r in records),
        "sum_weight_all_rows": sum(r["sum_weight_all_rows"] for r in records),
        "sum_weight_kept": sum(r["sum_weight_kept"] for r in records),
        "files": records,
    }
    with open(args.out / "extract.json", "w") as handle:
        json.dump(summary, handle, indent=1)
    print(f"{args.sample}: {rows:,} events from {len(records)} files in {parts} parts", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
