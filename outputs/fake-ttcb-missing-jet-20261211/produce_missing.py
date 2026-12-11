"""Fake TTCB with a jet missing: the pool events that version 2 leaves out, as stage-1 inputs.

    cd <stage-1 worktree>
    PYTHONPATH=src micromamba run -n spanet-reco python \
        outputs/fake-ttcb-missing-jet-20261211/produce_missing.py OUT [--mode missing] [--workers 8]

Fake TTCB version 2 (fake-ttcb-20261114-v2) keeps the pool events with a charm W daughter
that are fully matched: all four quarks have a jet and both top b jets carry a b hadron. Real
target TTCB (the top-scoring jet is the W's b jet) is not fully matched in 57% of its expected
events, and no training event looks like those. This script makes the fake events for them.

Source and pool   as version 2: the TT2Q files that C2 sets aside for training, sorted by id;
                  even `event` numbers; W -> c s or W -> c d. C2 validation and test files
                  are never opened.
Kept (missing)    the jet of the W's down-type quark is one of the ten retained jets (it is
                  the jet that receives the drawn b score), and the event is NOT fully
                  matched: the W's charm jet, a top's b jet, or more than one of them has no
                  retained jet, or a jet matched to a top's b quark carries no b hadron.
Kept (matched)    version 2's own events. Used only to check this script against version 2.
Draw              version 2's, imported from its production script: the threshold is the
                  highest valid UParT b score of the other jets (retained and overflow) or
                  XXT, the chance is the template's share above the threshold in the cell of
                  the jet's pT and |eta|, and the score is drawn from that part of the
                  template. Zero-chance events are dropped. Every event comes out with the
                  W down-type jet strictly top-scoring and above XXT.
Random stream     depends on --seed and the file's id only. With --mode matched and
                  --seed 20261114 the draws are version 2's.

Nothing is written as ROOT. The output has the layout of the stage-1 survival extraction
(outputs/stage1-background-survival-20261117/extract.py): scaled stage-1 inputs with the
frozen C2 normalisation (the drawn score in the place of the jet's own), raw kinematics and
truth, plus `chance`, `raw_weight` = |finalWeight| x chance, `top` (the slot of the fake b
jet), `top_score` (the drawn score), `original_score` and `max_other_score`.

Writes OUT/train/part-XXXX.npz and OUT/holdout/part-XXXX.npz (hold-out: every 20th file, the
files version 2 holds out; `file_index` is the position in the id-sorted list, as in the
stage-1 files) and OUT/produce.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from spanet_reco.stage1.convert import boolean, load_c2, scale
from spanet_reco.stage1.layout import ASSIGNMENTS, MAX_JETS, SHOWN_EVENT, SHOWN_JET, is_holdout

V2_DIR = "/isilon/export/home/jhuan166/Vcb/worktrees/grand-network-c6-20261109/outputs/fake-ttcb-production-v2-20261114"
sys.path.insert(0, V2_DIR)
import common  # noqa: E402  (version 2's selection helpers)
import produce as v2  # noqa: E402  (version 2's draw)
from sampler import Template  # noqa: E402  (on the path through version 2's imports)

VERSION = "fake-ttcb-missing-jet-20261211"
SEED = 20261211
RAW_KIN = ("log1p_pt", "log1p_mass", "eta", "sin_phi", "cos_phi")
PART_ROWS = 400_000
_STATE: dict = {}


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


def candidates(a: dict, mode: str) -> tuple[np.ndarray, dict]:
    """Rows of the pool that this mode fakes, and the counts that lead to them."""
    flavour = common.select_flavour(a)
    fully, _ = common.select(a, "TT2Q")
    pool = v2.in_pool(a["event"])
    roles = np.column_stack([a[name] for name in ASSIGNMENTS]).astype(np.int64)  # had b, W down, W up, lep b
    wd = roles[:, 1]
    mask = boolean(columns(a, "B0JetMask{slot}"), "jet mask")
    present = (wd >= 0) & (wd < MAX_JETS)
    present &= np.take_along_axis(mask, np.clip(wd, 0, MAX_JETS - 1)[:, None], axis=1)[:, 0]
    # A retained jet may hold one role only; an event in which the fake jet shares its slot is left out.
    others = roles[:, [0, 2, 3]]
    shared = present & (others == wd[:, None]).any(1)
    base = pool & flavour
    keep = base & (fully if mode == "matched" else ~fully & present & ~shared)
    counts = {
        "rows": int(len(pool)), "pool": int(pool.sum()), "pool_w_flavour": int(base.sum()),
        "pool_fully_matched": int((base & fully).sum()),
        "pool_not_fully_matched": int((base & ~fully).sum()),
        "not_fully_matched_without_w_down_jet": int((base & ~fully & ~present).sum()),
        "not_fully_matched_fake_jet_shares_a_slot": int((base & ~fully & shared).sum()),
        "candidates": int(keep.sum()),
    }
    return keep, counts


def read_file(record: dict) -> tuple[dict, dict]:
    import uproot

    mode, seed, normalization, template = (_STATE[k] for k in ("mode", "seed", "normalization", "template"))
    with uproot.open(record["path"]) as handle:
        a = handle["Events"].arrays(branches(), library="np")
    keep, counts = candidates(a, mode)
    rows = np.flatnonzero(keep)
    n = len(rows)
    index = np.arange(n)

    mask = boolean(columns(a, "B0JetMask{slot}"), "jet mask")[rows]
    if np.any(mask.sum(1) < 4) or np.any(np.diff(mask.astype(np.int8), axis=1) > 0):
        raise ValueError("Non-contiguous or insufficient real jets")
    roles = np.column_stack([a[name] for name in ASSIGNMENTS])[rows].astype(np.int64)
    wd = roles[:, 1]

    # The draw, with the quantities and the precision of version 2 (its common.compact).
    score = columns(a, "B0Jet_UParTB_{slot}")[rows].astype(np.float32)
    score_ok = boolean(columns(a, "B0Jet_UParTB_valid_{slot}"), "score valid")[rows]
    pt = np.expm1(columns(a, "B0Jet_log1p_pt_{slot}")[rows].astype(np.float64))
    eta = columns(a, "B0Jet_eta_{slot}")[rows].astype(np.float64)
    wd_pt = pt[index, wd].astype(np.float32).astype(np.float64)
    wd_abs_eta = np.abs(eta[index, wd].astype(np.float32)).astype(np.float64)
    competing = mask & score_ok
    competing[index, wd] = False
    max_other = np.where(competing, score, -np.inf).max(axis=1) if n else np.zeros(0, dtype=np.float32)
    overflow_ok = boolean(a["B0Event_overflow_max_valid_UParTB_valid"], "overflow")[rows]
    overflow = np.where(overflow_ok, a["B0Event_overflow_max_valid_UParTB"][rows].astype(np.float32), -np.inf)
    max_other = np.maximum(max_other, overflow).astype(np.float32)
    threshold = v2.bias_threshold(max_other)
    rng = np.random.default_rng(v2.file_seed(seed, record["id"]))
    chance, drawn = v2.draw_above(template, wd_pt, wd_abs_eta, threshold, rng)
    use = chance > 0
    if not (np.isfinite(drawn[use]).all() and (drawn[use] > threshold[use]).all()):
        raise ValueError("A drawn score is not above its threshold")
    original = score[index, wd]

    # From here on: the kept events only.
    rows, mask, roles, wd = rows[use], mask[use], roles[use], wd[use]
    chance, drawn, max_other, original = chance[use], drawn[use], max_other[use], original[use]
    n = len(rows)
    index = np.arange(n)
    if not common.biased(drawn, max_other).all():
        raise ValueError("A kept event is not biased")

    out: dict[str, np.ndarray] = {"mask": mask}
    jets = np.zeros((n, MAX_JETS, len(SHOWN_JET)), dtype=np.float32)
    jets_valid = np.zeros((n, MAX_JETS, len(SHOWN_JET)), dtype=bool)
    raw = np.zeros((n, MAX_JETS, len(RAW_KIN)), dtype=np.float32)
    for i, feature in enumerate(SHOWN_JET):
        values = columns(a, "B0Jet_" + feature + "_{slot}")[rows]
        valid = boolean(columns(a, "B0Jet_" + feature + "_valid_{slot}"), feature)[rows]
        if np.any(valid & ~mask) or not np.isfinite(values[valid]).all() or np.any(values[~valid] != 0):
            raise ValueError(f"Invalid observable or validity: Jets/{feature}")
        if feature == "UParTB":  # the fake b jet takes the drawn score, as in version 2's ROOT files
            values, valid = values.copy(), valid.copy()
            values[index, wd] = drawn
            valid[index, wd] = True
            out["score"] = np.where(valid, values, -1).astype(np.float32)
            out["score_valid"] = valid
        jets[:, :, i] = scale(values, valid, normalization["features"][f"INPUTS/Jets/{feature}"])
        jets_valid[:, :, i] = valid
        if feature in RAW_KIN:
            raw[:, :, RAW_KIN.index(feature)] = values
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
    if not np.array_equal(mask.sum(1), np.minimum(a["B0Event_n_selected_jets"][rows], MAX_JETS)):
        raise ValueError("Retained jet count disagrees with the jet mask")
    overflow_valid = boolean(a["B0Event_overflow_max_valid_UParTB_valid"], "overflow")[rows]
    out["overflow_score"] = np.where(overflow_valid, a["B0Event_overflow_max_valid_UParTB"][rows], -np.inf).astype(np.float32)

    is_b = (boolean(columns(a, "B0JetIsB{slot}"), "is b") & boolean(columns(a, "B0JetIsBValid{slot}"), "is b valid"))[rows]
    flavour = columns(a, "ak4JetHadronFlavour{slot}")[rows]
    known = boolean(columns(a, "B0JetIsBValid{slot}"), "is b valid")[rows] & mask
    if not np.array_equal(is_b[known], flavour[known] == 5):
        raise ValueError("B0 slot order and ak4 jet order disagree on b-hadron jets")
    out["is_b"] = is_b
    out["flavour"] = np.where(mask, flavour, -1).astype(np.int8)
    if np.any(roles >= mask.sum(1)[:, None]):
        raise ValueError("A role points at a padded slot")
    out["roles"] = roles.astype(np.int8)
    out["assignment_mask"] = boolean(a["B0AssignmentMask"], "assignment")[rows]
    out["w_decay"] = np.where(boolean(a["GenWDecayValid"], "w valid"), a["GenWDecay"], -1)[rows].astype(np.int8)
    out["q1"] = np.abs(a["GenQ1PdgId"][rows]).astype(np.int8)
    out["q2"] = np.abs(a["GenQ2PdgId"][rows]).astype(np.int8)
    weight = a["finalWeight"][rows].astype(np.float64)
    if not np.isfinite(weight).all():
        raise ValueError("Non-finite finalWeight")
    out["weight"] = weight
    out["chance"] = chance
    out["raw_weight"] = np.abs(weight) * chance
    out["top"] = wd.astype(np.int8)
    out["top_score"] = drawn
    out["original_score"] = original
    out["max_other_score"] = max_other
    for name in ("run", "luminosityBlock", "event"):
        out[f"id_{name}"] = a[name][rows].astype(np.int64)
    out["file_index"] = np.full(n, record["index"], dtype=np.int32)
    out["source_row"] = rows.astype(np.int64)

    had_b, w_up, lep_b = roles[:, 0], roles[:, 2], roles[:, 3]
    counts.update({
        "zero_chance": int((~use).sum()), "fake": n,
        "sum_chance": float(chance.sum()), "sum_absw_chance": float(out["raw_weight"].sum()),
        "fake_w_charm_jet_missing": int((w_up < 0).sum()),
        "fake_w_pair_present_a_top_b_jet_missing": int(((w_up >= 0) & ((had_b < 0) | (lep_b < 0))).sum()),
        "fake_four_jets_present": int(((w_up >= 0) & (had_b >= 0) & (lep_b >= 0)).sum()),
    })
    return out, {"index": record["index"], "id": record["id"], **counts}


def _init(mode: str, seed: int, normalization: dict) -> None:
    _STATE.update(mode=mode, seed=seed, normalization=normalization, template=Template.from_root(common.TEMPLATE))


def write_part(directory: Path, number: int, blocks: list[dict]) -> int:
    merged = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    np.savez(directory / f"part-{number:04d}.npz", **merged)
    return len(merged["weight"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=("missing", "matched"), default="missing")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    _, normalization = load_c2()
    files = common.training_files("TT2Q")  # asserts split == "train"
    todo = [{"index": i, "id": f["id"], "path": f["root"]["path"]} for i, f in enumerate(files)][args.first : args.last]
    sets = {name: {"blocks": [], "buffered": 0, "parts": 0, "rows": 0} for name in ("train", "holdout")}
    for name in sets:
        (args.out / name).mkdir(parents=True, exist_ok=False)
    records, started = [], time.time()
    with Pool(args.workers, initializer=_init, initargs=(args.mode, args.seed, normalization)) as pool:
        for done, (block, record) in enumerate(pool.imap(read_file, todo, chunksize=4), 1):
            s = sets["holdout" if is_holdout(record["index"]) else "train"]
            s["blocks"].append(block)
            s["buffered"] += record["fake"]
            records.append(record)
            if s["buffered"] >= PART_ROWS:
                s["rows"] += write_part(args.out / ("holdout" if is_holdout(record["index"]) else "train"), s["parts"], s["blocks"])
                s["parts"], s["blocks"], s["buffered"] = s["parts"] + 1, [], 0
            if done % 500 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} files, {sum(r['fake'] for r in records):,} fake events, {time.time() - started:.0f} s", flush=True)
    for name, s in sets.items():
        if s["blocks"]:
            s["rows"] += write_part(args.out / name, s["parts"], s["blocks"])
            s["parts"] += 1
    keys = [k for k in records[0] if k not in ("index", "id")]
    summary = {
        "version": VERSION, "mode": args.mode, "seed": args.seed, "template": common.TEMPLATE,
        "files": [args.first, args.first + len(todo)], "n_source_files": len(files),
        "complete": len(todo) == len(files),
        "sets": {name: {"parts": s["parts"], "events": s["rows"]} for name, s in sets.items()},
        "total": {k: type(records[0][k])(sum(r[k] for r in records)) for k in keys},
        "records": records,
    }
    with open(args.out / "produce.json", "w") as handle:
        json.dump(summary, handle, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
