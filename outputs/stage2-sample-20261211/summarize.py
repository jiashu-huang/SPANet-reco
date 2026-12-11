"""Labels, reconstructed quantities and the summary of the stage-2 sample of 2026-12-11.

    micromamba run -n spanet-reco python summarize.py [DIR]

The script of 2026-11-30 (../stage2-sample-20261130/summarize.py) with three changes: fake
TTCB with a jet missing gets its own kinds (6 and 7), every event gets the label `charm_jet`,
and the summary's keys say 109.82/fb. For the events of 2026-11-30 every other label is
unchanged.

Reads DIR/<source>/part-*.npz and source.json (add_missing.py). For each source writes
DIR/<source>/labels.npz, one row per selected event in part order:
    kind        0 fake TTCB, fully matched (version 2)
                1 real TTCB, the top-scoring jet is the W's b (matched, with a b hadron)
                2 real TTCB, other
                3 TT2Q with at most 2 jets carrying a b hadron
                4 TT2Q with 3 or more such jets (the part that overlaps the TTBB sample)
                5 TTBB
                6 fake TTCB, the W pair has its jets and a top's b jet is missing (no
                  retained jet, or the matched jet carries no b hadron)
                7 fake TTCB, the W's charm jet is missing
    charm_jet   the W's up-type quark has a retained jet
    expected    expected events at 109.82/fb carried by the row (finalWeight scaled to the
                whole selected sample); 0 for fake events, which are not a physical sample
    train_weight  fake: |finalWeight| x chance, for every kind; others: |finalWeight|
    m_w, m_top  W-pair and hadronic-top mass from the constrained assignment
    cand        slot of the charm candidate, the top-scoring jet's partner in the W pair
    free_has_top_in_pair, w_pair_correct, full_correct (constrained), w_pair_correct_free,
    full_correct_free, stage1_set (real TTCB: the fully matched biased events stage 1 was
    validated on), top_is_w_charm (TT2Q: the top-scoring jet is the W's own charm jet),
    n_b_hadron_jets (-1 where the source does not store it)
and DIR/summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SOURCES = ("fake-v2-train", "fake-holdout", "TTCB", "TT2Q", "TTBB")
# Selected events over all splits, from docs/grand-network/c2-dataset.md (as analyze.py).
TOTAL_SELECTED = {"TT2Q": 71_941_485, "TTCB": 2_779_586, "TTBB": 8_013_027}
KINDS = {
    0: "fake TTCB", 1: "real TTCB, top-scoring jet is the W's b", 2: "real TTCB, other",
    3: "TT2Q, at most 2 b-hadron jets", 4: "TT2Q, 3 or more b-hadron jets", 5: "TTBB",
    6: "fake TTCB, a top's b jet missing", 7: "fake TTCB, the W's charm jet missing",
}
# Stage-1 record of the checkpoint used (v2, seed 101, batch 29,000), free decoding.
RECORDED = {"fake-holdout": {"w_pair": 0.8883459140919089, "full": 0.8077873906592163},
            "real stage-1 set": {"w_pair": 0.8918285976782072, "full": 0.8126364255996567}}
SMALL = ("top", "had", "lep", "had_c", "lep_c", "had_logp", "had_c_logp", "lep_c_logp", "p_top_in_pair", "roles",
         "weight", "raw_weight", "chance", "is_b", "flavour", "q1", "q2", "w_decay", "raw_kin", "mask", "file_index",
         "fully_matched")


def four_vectors(kin: np.ndarray) -> np.ndarray:
    pt, mass = np.expm1(kin[..., 0].astype(np.float64)), np.expm1(kin[..., 1].astype(np.float64))
    eta, phi = kin[..., 2].astype(np.float64), np.arctan2(kin[..., 3], kin[..., 4]).astype(np.float64)
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    return np.stack([np.sqrt(px**2 + py**2 + pz**2 + mass**2), px, py, pz], axis=-1)


def inv_mass(p4: np.ndarray, *indices: np.ndarray) -> np.ndarray:
    rows = np.arange(len(p4))
    total = sum(p4[rows, i] for i in indices)
    return np.sqrt(np.clip(total[:, 0] ** 2 - (total[:, 1:] ** 2).sum(1), 0, None))


def pick(matrix: np.ndarray, index: np.ndarray) -> np.ndarray:
    return np.take_along_axis(matrix, np.clip(index, 0, matrix.shape[1] - 1)[:, None], axis=1)[:, 0]


def label_part(source: str, a: dict, scale: float) -> dict:
    n = len(a["weight"])
    rows = np.arange(n)
    top = a["top"].astype(np.int64)
    roles = a["roles"].astype(np.int64)  # hadronic top b, W down-type (the b in W->cb), W up-type, leptonic top b
    hadb, wd, wu, lepb = roles.T
    out = {}
    for tag, had, lep in (("", a["had_c"], a["lep_c"]), ("_free", a["had"], a["lep"])):
        had, lep = had.astype(np.int64), lep.astype(np.int64)
        pair_ok = (np.sort(had[:, 1:3], axis=1) == np.sort(roles[:, 1:3], axis=1)).all(1) & (roles[:, 1:3] >= 0).all(1)
        out[f"w_pair_correct{tag}"] = pair_ok
        out[f"full_correct{tag}"] = pair_ok & (had[:, 0] == hadb) & (lep[:, 0] == lepb) & (hadb >= 0) & (lepb >= 0)
    had = a["had_c"].astype(np.int64)
    if (had < 0).any() or not (had[:, 1:3] == top[:, None]).any(1).all():
        raise ValueError(f"{source}: a constrained assignment is missing or lacks the top-scoring jet")
    out["free_has_top_in_pair"] = (a["had"][:, 1:3].astype(np.int64) == top[:, None]).any(1)
    out["cand"] = np.where(had[:, 1] == top, had[:, 2], had[:, 1]).astype(np.int8)
    p4 = four_vectors(a["raw_kin"])
    out["m_w"] = inv_mass(p4, had[:, 1], had[:, 2]).astype(np.float32)
    out["m_top"] = inv_mass(p4, had[:, 0], had[:, 1], had[:, 2]).astype(np.float32)
    out["stage1_set"] = np.zeros(n, dtype=bool)
    out["top_is_w_charm"] = np.zeros(n, dtype=bool)
    out["n_b_hadron_jets"] = np.full(n, -1, dtype=np.int8)
    out["charm_jet"] = wu >= 0
    if source.startswith("fake"):
        if not (top == wd).all():
            raise ValueError("A fake event whose top-scoring jet is not the faked W jet")
        if "fully_matched" in a:  # the parts added on 2026-12-11: no event is fully matched
            if a["fully_matched"].any():
                raise ValueError("A part of the missing-jet production holds a fully matched event")
            out["kind"] = np.where(wu >= 0, 6, 7).astype(np.int8)
        else:  # version 2: every event is fully matched
            if not (roles >= 0).all():
                raise ValueError("A version-2 fake event lacks a jet")
            out["kind"] = np.zeros(n, dtype=np.int8)
        out["expected"] = np.zeros(n)
        out["train_weight"] = a["raw_weight"]
    else:
        out["n_b_hadron_jets"] = a["is_b"].sum(1).astype(np.int8)
        out["expected"] = a["weight"] * scale
        out["train_weight"] = np.abs(a["weight"])
        if source == "TTCB":
            target = (wd >= 0) & (top == wd) & (a["q1"] == 5) & a["is_b"][rows, top]
            out["kind"] = np.where(target, 1, 2).astype(np.int8)
            four = (roles >= 0).all(1)
            b_ok = pick(a["is_b"], wd) & pick(a["is_b"], hadb) & pick(a["is_b"], lepb)
            out["stage1_set"] = (a["w_decay"] == 1) & (a["q1"] == 5) & (a["q2"] == 4) & four & b_ok & target
        elif source == "TT2Q":
            out["kind"] = np.where(out["n_b_hadron_jets"] >= 3, 4, 3).astype(np.int8)
            out["top_is_w_charm"] = (a["q2"] == 4) & (wu >= 0) & (top == wu) & (a["flavour"][rows, top] == 4)
        else:
            out["kind"] = np.full(n, 5, dtype=np.int8)
    for key in ("p_top_in_pair", "had_logp", "had_c_logp", "file_index"):
        out[key] = a[key]
    return out


def rate(flag: np.ndarray, weight: np.ndarray) -> dict:
    """Weighted share of flagged rows with its uncertainty."""
    if not len(flag) or weight.sum() == 0:
        return {"value": None, "error": None}
    p = float((weight * flag).sum() / weight.sum())
    return {"value": p, "error": float(np.sqrt((weight**2 * (flag - p) ** 2).sum()) / weight.sum())}


def wquantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    c = np.cumsum(weights[order])
    return float(values[order][min(np.searchsorted(c, q * c[-1]), len(order) - 1)])


def main() -> int:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    summary: dict = {"kinds": KINDS, "sources": {}, "by_kind": {}, "signal_reconstruction": {}}
    labels: dict = {}
    for source in SOURCES:
        directory = base / source
        if not (directory / "source.json").exists():
            continue
        with open(directory / "source.json") as handle:
            info = json.load(handle)
        scale = TOTAL_SELECTED[source] / info["rows_read"] if source in TOTAL_SELECTED else 0.0
        parts = []
        for path in sorted(directory.glob("part-*.npz")):
            with np.load(path) as loaded:
                a = {k: loaded[k] for k in SMALL if k in loaded.files}
            parts.append(label_part(source, a, scale))
            print(f"  {source}/{path.name}", flush=True)
        lab = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        if len(lab["kind"]) != info["selected"]:
            raise ValueError(f"{source}: {len(lab['kind'])} labelled rows, {info['selected']} selected")
        np.savez_compressed(directory / "labels.npz", **{k: v for k, v in lab.items() if k not in ("had_logp", "had_c_logp")})
        labels[source] = lab
        summary["sources"][source] = {
            "rows_read": info["rows_read"], "selected": info["selected"], "complete": info["complete"],
            "checkpoint": info["checkpoint"], "checkpoint_hash": info["checkpoint_hash"], "checks": info["checks"],
            "expected_selected_at_109p82fb": float(lab["expected"].sum()) if scale else None,
        }

    # What each kind looks like.
    for source, lab in labels.items():
        for kind in np.unique(lab["kind"]):
            s = lab["kind"] == kind
            w = lab["train_weight"][s]
            name = KINDS[int(kind)] + ("" if not source.startswith("fake") else f" ({source})")
            entry = {
                "source": source, "raw_events": int(s.sum()), "expected_at_109p82fb": float(lab["expected"][s].sum()),
                "sum_train_weight": float(w.sum()), "charm_jet": rate(lab["charm_jet"][s], w),
                "free_has_top_in_pair": rate(lab["free_has_top_in_pair"][s], w),
                "p_top_in_pair_median": wquantile(lab["p_top_in_pair"][s], w, 0.5),
                "m_w_median": wquantile(lab["m_w"][s], w, 0.5), "m_top_median": wquantile(lab["m_top"][s], w, 0.5),
                "m_w_in_62_95": rate((lab["m_w"][s] > 62) & (lab["m_w"][s] < 95), w),
                "charm_candidate_is_w_partner": rate(lab["w_pair_correct"][s], w),
            }
            if source == "TT2Q":
                entry["top_is_w_charm"] = {"raw_events": int((s & lab["top_is_w_charm"]).sum()),
                                           "expected_at_109p82fb": float(lab["expected"][s & lab["top_is_w_charm"]].sum())}
            summary["by_kind"][name] = entry

    # Signal reconstruction: free against constrained, and seen against unseen fake events.
    sets = {}
    for source in ("fake-v2-train", "fake-holdout"):
        if source in labels:
            sets[source] = (labels[source], labels[source]["kind"] == 0)  # the fully matched fake events, as on 2026-11-30
            for kind in (6, 7):
                sets[f"{source}: {KINDS[kind]}"] = (labels[source], labels[source]["kind"] == kind)
    if "TTCB" in labels:
        sets["real stage-1 set"] = (labels["TTCB"], labels["TTCB"]["stage1_set"])
        sets["real TTCB, top-scoring jet is the W's b"] = (labels["TTCB"], labels["TTCB"]["kind"] == 1)
        target = (labels["TTCB"]["kind"] == 1) & ~labels["TTCB"]["stage1_set"]
        sets["real target, a jet missing, the W's charm quark has a jet"] = (labels["TTCB"], target & labels["TTCB"]["charm_jet"])
        sets["real target, the W's charm quark has no jet"] = (labels["TTCB"], target & ~labels["TTCB"]["charm_jet"])
    for name, (lab, s) in sets.items():
        w = lab["train_weight"][s]
        summary["signal_reconstruction"][name] = {
            "events": int(s.sum()),
            "free": {"w_pair": rate(lab["w_pair_correct_free"][s], w), "full": rate(lab["full_correct_free"][s], w)},
            "constrained": {"w_pair": rate(lab["w_pair_correct"][s], w), "full": rate(lab["full_correct"][s], w)},
            "free_has_top_in_pair": rate(lab["free_has_top_in_pair"][s], w),
            "mean_had_logp_free": float((w * lab["had_logp"][s]).sum() / w.sum()),
            "recorded_by_stage1": RECORDED.get(name),
        }
    r = summary["signal_reconstruction"]
    if "fake-v2-train" in r and "fake-holdout" in r:
        summary["seen_minus_unseen_fake"] = {}
        for decoding in ("free", "constrained"):
            for quantity in ("w_pair", "full"):
                a, b = r["fake-v2-train"][decoding][quantity], r["fake-holdout"][decoding][quantity]
                summary["seen_minus_unseen_fake"][f"{decoding} {quantity}"] = {
                    "difference_points": 100 * (a["value"] - b["value"]),
                    "error_points": 100 * float(np.hypot(a["error"], b["error"])),
                }
        summary["seen_minus_unseen_fake"]["mean_had_logp_free"] = (
            r["fake-v2-train"]["mean_had_logp_free"] - r["fake-holdout"]["mean_had_logp_free"])

    with open(base / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=1)
    for source, s in summary["sources"].items():
        print(f"{source:14s} read {s['rows_read']:>9,}  selected {s['selected']:>9,} ({100 * s['selected'] / s['rows_read']:.1f}%)"
              + (f"  expected at 109.82/fb {s['expected_selected_at_109p82fb']:,.0f}" if s["expected_selected_at_109p82fb"] is not None else ""))
    for name, e in summary["by_kind"].items():
        print(f"{name:52s} {e['raw_events']:>9,} raw  {e['expected_at_109p82fb']:>12,.0f} expected  train weight {e['sum_train_weight']:>12,.1f}  free has top in pair "
              f"{100 * e['free_has_top_in_pair']['value']:.1f}%  m_W median {e['m_w_median']:.1f}  in 62-95 {100 * e['m_w_in_62_95']['value']:.1f}%")
    for name, e in r.items():
        print(f"{name:62s} {e['events']:>9,}  free W pair {100 * e['free']['w_pair']['value']:.2f} all four {100 * e['free']['full']['value']:.2f}"
              f"  | constrained W pair {100 * e['constrained']['w_pair']['value']:.2f} all four {100 * e['constrained']['full']['value']:.2f}"
              + (f"  | recorded {100 * e['recorded_by_stage1']['w_pair']:.2f} {100 * e['recorded_by_stage1']['full']:.2f}" if e["recorded_by_stage1"] else ""))
    for name, e in summary.get("seen_minus_unseen_fake", {}).items():
        print("seen - unseen fake,", name, e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
