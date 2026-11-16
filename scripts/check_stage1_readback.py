#!/usr/bin/env python
"""Independent read-back of the stage-1 HDF5 sets. Shares no code with the converter.

    python scripts/check_stage1_readback.py DATA --report DATA/readback.json [--files 150]

For every set it reads every column of the HDF5 file and checks structure,
masks, targets, weights and that the W's b jet has the top UParT b score in
every event. For a seeded sample of source files per set it re-derives the
selection, the scaled inputs, the targets and the weights from the ROOT files
with its own code and compares them event by event. It also compares the
summed weights of the version 1 and version 2 training sets and checks the
split. Needs numpy, uproot and h5py (BRUX `spanet-reco` environment).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import uproot

DATASETS = Path("/isilon/export/home/jhuan166/Vcb/SPANet-reco/data/datasets")
C2 = DATASETS / "c2-b0-20261107-v3"
FAKE = {"v1": DATASETS / "fake-ttcb-20261113-v1", "v2": DATASETS / "fake-ttcb-20261114-v2"}
XXT = np.float32(0.9739)
JET = ("log1p_pt", "log1p_mass", "eta", "sin_phi", "cos_phi", "UParTB")
EVENT = (
    "lepton_log1p_pt", "lepton_eta", "lepton_sin_phi", "lepton_cos_phi", "lepton_is_electron",
    "lepton_is_muon", "MET_log1p_pt", "MET_sin_phi", "MET_cos_phi", "n_selected_jets",
    "selected_HT", "n_overflow", "overflow_sum_pt", "overflow_max_valid_UParTB",
)
FORBIDDEN = ("PNet", "ParT", "CvL", "CvB", "Qk", "charge")  # "UParTB" is the one allowed tag
ROLE_BRANCHES = ("GenHadBJetIdx", "GenHadQ1JetIdx", "GenHadQ2JetIdx", "GenLepBJetIdx")
SETS = {
    "fake-v1-train": ("v1", False),
    "fake-v2-train": ("v2", False),
    "fake-holdout": ("v2", True),
    "real-ttcb-biased": ("TTCB", None),
}
FAILURES: list[str] = []


def check(condition, message):
    if not bool(condition):
        FAILURES.append(message)
        print("FAIL:", message, flush=True)
    return bool(condition)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_set(path):
    columns = {}
    with h5py.File(path, "r") as file:
        attributes = dict(file.attrs)
        file.visititems(
            lambda name, node: columns.__setitem__(name, node[...])
            if isinstance(node, h5py.Dataset)
            else None
        )
    return columns, attributes


def source_list(source):
    """(position in the id-sorted list, id, path) for every file of a source."""
    if source == "TTCB":
        manifest = json.loads((C2 / "manifest.json").read_text())
        files = sorted(
            (f for f in manifest["files"] if f["sample"] == "TTCB" and f["split"] == "train"),
            key=lambda f: f["id"],
        )
        return [(i, f["id"], f["root"]["path"]) for i, f in enumerate(files)]
    ids = sorted(f["id"] for f in json.loads((FAKE[source] / "manifest.json").read_text())["files"])
    return [
        (i, name, str(FAKE[source] / "roots" / f"FakeTTCB_{name.removeprefix('TT2Q_')}.root"))
        for i, name in enumerate(ids)
    ]


def structure(name, c, attributes, record, normalization):
    """Checks that need the HDF5 file alone."""
    n = record["n_events"]
    check(attributes["format"] == "stage1-fake-ttcb-v1" and attributes["complete"], f"{name}: attrs")
    check(attributes["set"] == name and int(attributes["n_events"]) == n, f"{name}: size attrs")
    check(all(len(v) == n for v in c.values()), f"{name}: column lengths")
    inputs = sorted(k for k in c if k.startswith("INPUTS/"))
    expected = sorted(
        ["INPUTS/Jets/MASK", "INPUTS/Event/MASK"]
        + [f"INPUTS/Jets/{f}{s}" for f in JET for s in ("", "_valid")]
        + [f"INPUTS/Event/{f}{s}" for f in EVENT for s in ("", "_valid")]
    )
    check(inputs == expected, f"{name}: the input columns are exactly the shown features")
    hidden = [k for k in c if any(t in k.replace("UParTB", "") for t in FORBIDDEN)]
    check(not hidden, f"{name}: no hidden tagger or charge column anywhere ({hidden})")
    mask = c["INPUTS/Jets/MASK"]
    check(mask.dtype == bool and mask.shape == (n, 10), f"{name}: jet mask shape")
    count = mask.sum(1)
    check((count >= 4).all() and not (np.diff(mask.astype(np.int8), axis=1) > 0).any(), f"{name}: jets")
    for f in JET:
        v, ok = c[f"INPUTS/Jets/{f}"], c[f"INPUTS/Jets/{f}_valid"]
        check(v.dtype == np.float32 and ok.dtype == bool, f"{name}: dtype {f}")
        check(np.isfinite(v).all() and not (ok & ~mask).any() and (v[~ok] == 0).all(), f"{name}: {f}")
        if f != "UParTB":
            check(np.array_equal(ok, mask), f"{name}: kinematics valid on every real jet ({f})")
    for f in EVENT:
        v, ok = c[f"INPUTS/Event/{f}"], c[f"INPUTS/Event/{f}_valid"]
        check(np.isfinite(v).all() and (v[~ok] == 0).all(), f"{name}: event {f}")
    check(c["INPUTS/Event/MASK"].all(), f"{name}: event mask")
    roles = np.column_stack(
        [c[f"TARGETS/{r}"] for r in ("had_top/b", "had_top/q1", "had_top/q2", "lep_top/b")]
    )
    check(roles.dtype == np.int64 and (roles >= 0).all() and (roles < count[:, None]).all(), f"{name}: targets in range")
    check((np.diff(np.sort(roles, 1), axis=1) != 0).all(), f"{name}: four distinct jets")
    check((roles[:, 1] < roles[:, 2]).all(), f"{name}: W pair stored in ascending order")
    raw = c["META/raw_assignment"].astype(np.int64)
    check(
        np.array_equal(raw[:, 0], roles[:, 0]) and np.array_equal(raw[:, 3], roles[:, 3])
        and np.array_equal(np.sort(raw[:, 1:3], 1), roles[:, 1:3]),
        f"{name}: targets agree with the raw assignment",
    )
    check(c["TARGETS/had_top/MASK"].all() and c["TARGETS/lep_top/MASK"].all(), f"{name}: target masks")

    absolute, chance, raw_w = c["AUX/absolute_weight"], c["AUX/chance"], c["AUX/raw_weight"]
    check(np.array_equal(absolute, np.abs(c["AUX/nominal_signed_weight"])), f"{name}: |finalWeight|")
    check(np.array_equal(raw_w, absolute * chance) and (raw_w > 0).all(), f"{name}: raw weight")
    if SETS[name][0] == "v2":
        check(((chance > 0) & (chance <= 1)).all(), f"{name}: chance in (0, 1]")
    else:
        check((chance == 1).all(), f"{name}: no chance factor")
    mean = raw_w.mean()
    learning = c["AUX/learning_weight"]
    check(np.allclose(learning, raw_w / mean, rtol=1e-12, atol=0), f"{name}: weight = raw / mean")
    check(abs(learning.mean() - 1) < 1e-9, f"{name}: weights have mean 1")
    for branch in ("had_top", "lep_top"):
        check(np.array_equal(c[f"TARGETS/{branch}/WEIGHT"], learning), f"{name}: {branch} weight")

    # The W's b jet (down-type slot) must have the strictly highest valid score, above XXT.
    stat = normalization["features"]["INPUTS/Jets/UParTB"]
    score = c["INPUTS/Jets/UParTB"].astype(np.float64) * stat["scale"] + stat["mean"]
    ok = c["INPUTS/Jets/UParTB_valid"]
    wd = c["META/wd_slot"].astype(np.int64)
    rows = np.arange(n)
    check(np.array_equal(wd, raw[:, 1]), f"{name}: W b slot is the down-type W daughter")
    check(ok[rows, wd].all(), f"{name}: W b score is valid")
    wd_score = c["META/wd_score"]
    check(np.abs(score[rows, wd] - wd_score).max() < 1e-6, f"{name}: stored input is the W b score")
    others = ok.copy()
    others[rows, wd] = False
    best_other = np.where(others, score, -np.inf).max(1)
    stat_o = normalization["features"]["INPUTS/Event/overflow_max_valid_UParTB"]
    overflow = np.where(
        c["INPUTS/Event/overflow_max_valid_UParTB_valid"],
        c["INPUTS/Event/overflow_max_valid_UParTB"].astype(np.float64) * stat_o["scale"] + stat_o["mean"],
        -np.inf,
    )
    best_other = np.maximum(best_other, overflow)
    finite = np.isfinite(best_other)
    check(
        np.abs(best_other[finite] - c["META/max_other_score"][finite]).max() < 1e-6
        and np.array_equal(finite, np.isfinite(c["META/max_other_score"])),
        f"{name}: highest other score as stored",
    )
    check((wd_score > c["META/max_other_score"]).all(), f"{name}: W b jet strictly top-scoring")
    check((score[rows, wd] > best_other + 1e-6).all(), f"{name}: top-scoring in the network inputs")
    scaled = c["INPUTS/Jets/UParTB"]
    top_input = np.where(ok, scaled, -np.inf).argmax(1)
    check(np.array_equal(top_input, wd), f"{name}: argmax of the score input is the W b jet")
    check((wd_score > XXT).all(), f"{name}: W b score above XXT")
    return {
        "events": n,
        "raw_weight_sum": float(raw_w.sum()),
        "raw_weight_mean": float(mean),
        "effective_events": float(raw_w.sum() ** 2 / (raw_w**2).sum()),
        "min_margin_over_other_jets": float((wd_score - c["META/max_other_score"]).min()),
        "events_with_an_invalid_score_on_another_jet": int((mask & ~ok).any(1).sum()),
    }


def rederive(job):
    """Selection, inputs, targets and weights of one source file, straight from ROOT."""
    source, path, normalization = job
    wanted = ["run", "luminosityBlock", "event", "B0SourceEntry", "finalWeight", *ROLE_BRANCHES]
    wanted += ["GenWDecay", "GenWDecayValid", "GenQ1PdgId", "GenQ2PdgId"]
    wanted += ["B0Event_overflow_max_valid_UParTB", "B0Event_overflow_max_valid_UParTB_valid"]
    for i in range(10):
        wanted += [f"B0JetMask{i}", f"B0JetIsB{i}", f"B0JetIsBValid{i}"]
        wanted += [f"B0Jet_{f}_{i}" for f in JET] + [f"B0Jet_{f}_valid_{i}" for f in JET]
    wanted += [f"B0Event_{f}" for f in EVENT] + [f"B0Event_{f}_valid" for f in EVENT]
    if source != "TTCB":
        wanted += ["FakeTTCB_Biased"] + (["FakeTTCB_Chance"] if source == "v2" else [])
    with uproot.open(path) as handle:
        a = handle["Events"].arrays(sorted(set(wanted)), library="np")
    n = len(a["event"])
    every = np.arange(n)

    def jets(pattern):
        return np.column_stack([a[pattern.format(i)] for i in range(10)])

    mask = jets("B0JetMask{}").astype(bool)
    score, score_ok = jets("B0Jet_UParTB_{}").astype(np.float32), jets("B0Jet_UParTB_valid_{}").astype(bool)
    roles = np.column_stack([a[b] for b in ROLE_BRANCHES]).astype(np.int64)
    matched = (roles >= 0).all(1)
    safe = np.clip(roles, 0, 9)
    has_b = jets("B0JetIsB{}").astype(bool) & jets("B0JetIsBValid{}").astype(bool)
    q1, q2 = np.abs(a["GenQ1PdgId"]), np.abs(a["GenQ2PdgId"])
    truth = a["GenWDecayValid"].astype(bool)
    wd = safe[:, 1]
    other = mask & score_ok
    other[every, wd] = False
    best = np.where(other, score, -np.inf).max(1)
    best = np.maximum(
        best,
        np.where(
            a["B0Event_overflow_max_valid_UParTB_valid"].astype(bool),
            a["B0Event_overflow_max_valid_UParTB"].astype(np.float32),
            -np.inf,
        ),
    ).astype(np.float32)
    top = (score[every, wd] > best) & (score[every, wd] > XXT)
    if source == "TTCB":
        keep = truth & (a["GenWDecay"] == 1) & (q1 == 5) & (q2 == 4) & matched
        keep &= has_b[every, safe[:, 0]] & has_b[every, wd] & has_b[every, safe[:, 3]] & top
        chance = np.ones(n)
    else:
        charm = truth & (a["GenWDecay"] == 0) & (q2 == 4) & ((q1 == 1) | (q1 == 3)) & matched
        charm &= has_b[every, safe[:, 0]] & has_b[every, safe[:, 3]]
        flag = a["FakeTTCB_Biased"].astype(bool)
        problems = int((~charm).sum()) + int((flag != top).sum())
        keep = flag if source == "v1" else np.ones(n, dtype=bool)
        chance = a["FakeTTCB_Chance"].astype(np.float64) if source == "v2" else np.ones(n)
        if problems or (source == "v2" and not flag.all()):
            return {"error": f"{path}: {problems} events fail the fake-TTCB definition"}
    out = {"rows": np.flatnonzero(keep)}
    rows = out["rows"]
    for f in JET:
        stat = normalization["features"][f"INPUTS/Jets/{f}"]
        values, ok = jets(f"B0Jet_{f}_{{}}")[rows], jets(f"B0Jet_{f}_valid_{{}}")[rows].astype(bool)
        z = (values.astype(np.float64) - stat["mean"]) / stat["scale"]
        out[f"INPUTS/Jets/{f}"] = np.where(ok, z, 0.0).astype(np.float32)
        out[f"INPUTS/Jets/{f}_valid"] = ok
    for f in EVENT:
        stat = normalization["features"][f"INPUTS/Event/{f}"]
        values, ok = a[f"B0Event_{f}"][rows], a[f"B0Event_{f}_valid"][rows].astype(bool)
        z = (values.astype(np.float64) - stat["mean"]) / stat["scale"]
        out[f"INPUTS/Event/{f}"] = np.where(ok, z, 0.0).astype(np.float32)
        out[f"INPUTS/Event/{f}_valid"] = ok
    out["INPUTS/Jets/MASK"] = mask[rows]
    picked = roles[rows]
    out["TARGETS/had_top/b"], out["TARGETS/lep_top/b"] = picked[:, 0], picked[:, 3]
    out["TARGETS/had_top/q1"] = picked[:, 1:3].min(1)
    out["TARGETS/had_top/q2"] = picked[:, 1:3].max(1)
    out["META/wd_slot"] = picked[:, 1]
    out["AUX/raw_weight"] = np.abs(a["finalWeight"][rows].astype(np.float64)) * chance[rows]
    out["AUX/nominal_signed_weight"] = a["finalWeight"][rows].astype(np.float64)
    for field in ("run", "luminosityBlock", "event", "B0SourceEntry"):
        out[f"META/{field}"] = a[field][rows]
    return out


def compare_with_root(name, c, record, files, normalization, n_files, seed, workers):
    source = SETS[name][0]
    by_index = {index: path for index, _, path in files}
    present = [f["index"] for f in record["files"]]
    rng = np.random.default_rng([seed, sorted(SETS).index(name)])
    chosen = sorted(rng.choice(present, size=min(n_files, len(present)), replace=False).tolist())
    order = np.argsort(c["META/file_index"], kind="stable")
    sorted_index = c["META/file_index"][order]
    events = mismatched = 0
    with Pool(workers) as pool:
        jobs = [(source, by_index[index], normalization) for index in chosen]
        for index, truth in zip(chosen, pool.imap(rederive, jobs, chunksize=2), strict=True):
            if "error" in truth:
                check(False, f"{name}: {truth['error']}")
                continue
            lo, hi = np.searchsorted(sorted_index, [index, index + 1])
            mine = order[lo:hi]
            if not check(
                np.array_equal(c["META/root_row"][mine], truth["rows"]),
                f"{name}: file {index} holds exactly the re-selected events in file order",
            ):
                continue
            events += len(mine)
            for key, values in truth.items():
                if key == "rows":
                    continue
                same = np.array_equal(np.asarray(c[key][mine]), values)
                if not same:
                    mismatched += 1
                    check(False, f"{name}: file {index} column {key} differs from ROOT")
    return {"files_compared": len(chosen), "events_compared": events, "columns_mismatched": mismatched}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--files", type=int, default=150, help="source files re-derived per set")
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    normalization = json.loads((C2 / "normalization.json").read_text())
    check(
        manifest["c2_normalization_sha256"] == sha256(C2 / "normalization.json"),
        "the sets use the frozen C2 normalisation",
    )
    report = {"scope": manifest["scope"], "seed": args.seed, "sets": {}}
    keep = {}
    for name, (source, holdout) in SETS.items():
        record = manifest["sets"][name]
        path = args.data / record["file"]
        check(path.stat().st_size == record["bytes"] and sha256(path) == record["sha256"], f"{name}: file hash")
        c, attributes = load_set(path)
        result = structure(name, c, attributes, record, normalization)
        files = source_list(source)
        positions = np.unique(c["META/file_index"])
        listed = sorted(f["index"] for f in record["files"])
        check(set(positions.tolist()) <= set(listed), f"{name}: events only from listed files")
        if source == "TTCB":
            check(all(i % 2 == 1 for i in listed), f"{name}: only the validation half (odd positions)")
            if manifest["scope"] == "full":
                check(listed == [i for i, _, _ in files if i % 2 == 1], f"{name}: the whole validation half")
        else:
            check(all((i % 20 == 0) == holdout for i in listed), f"{name}: hold-out rule")
            if manifest["scope"] == "full":
                check(listed == [i for i, _, _ in files if (i % 20 == 0) == holdout], f"{name}: every file of the split")
        check(sum(f["kept"] for f in record["files"]) == record["n_events"], f"{name}: per-file counts")
        result.update(compare_with_root(name, c, record, files, normalization, args.files, args.seed, args.workers))
        result["files"] = len(listed)
        report["sets"][name] = result
        keep[name] = {
            "raw": c["AUX/raw_weight"], "absolute": c["AUX/absolute_weight"], "chance": c["AUX/chance"],
            "key": c["META/file_index"].astype(np.int64) << 32 | c["META/B0SourceEntry"].astype(np.int64),
            "files": set(listed),
        }
        print(f"{name}: {json.dumps(result)}", flush=True)
        del c

    v1, v2, held = keep["fake-v1-train"], keep["fake-v2-train"], keep["fake-holdout"]
    check(not (v1["files"] & held["files"]) and not (v2["files"] & held["files"]), "hold-out files are in no training set")
    check(v1["files"] <= v2["files"], "version 1 and version 2 train on the same files")
    check(len(np.unique(v2["key"])) == len(v2["key"]), "version 2 events are unique")
    check(np.isin(v1["key"], v2["key"]).all(), "every version 1 training event is also in version 2")
    # Version 1 keeps an event with probability `chance`; version 2 keeps all, weighted by it.
    spread = float(np.sqrt((v2["absolute"] ** 2 * v2["chance"] * (1 - v2["chance"])).sum()))
    difference = float(v1["raw"].sum() - v2["raw"].sum())
    count_spread = float(np.sqrt((v2["chance"] * (1 - v2["chance"])).sum()))
    count_difference = float(len(v1["raw"]) - v2["chance"].sum())
    report["version_1_against_version_2"] = {
        "v1_sum_weight": float(v1["raw"].sum()),
        "v2_sum_weight": float(v2["raw"].sum()),
        "difference": difference,
        "expected_spread": spread,
        "pull": difference / spread,
        "v1_events": len(v1["raw"]),
        "v2_sum_chance": float(v2["chance"].sum()),
        "count_pull": count_difference / count_spread,
    }
    check(abs(difference / spread) < 4 and abs(count_difference / count_spread) < 4, "version 1 and 2 summed weights agree within statistics")
    report["failures"] = FAILURES
    report["passed"] = not FAILURES
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["version_1_against_version_2"], indent=2))
    print("PASSED" if not FAILURES else f"FAILED: {len(FAILURES)} problems")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    sys.exit(main())
