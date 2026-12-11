"""Boosted-tree baseline for stage 2: how well do reconstructed quantities separate TTCB?

    micromamba run -n ttbar python baseline.py

Reads features-<source>.npz (features.py). Setting, as decided on 2026-11-30: events whose
top-scoring jet is above XXT, that jet taken to be one of the W pair (constrained stage-1
assignment), fake TTCB (version 2) as the signal in training, real TTCB only for testing.

Classifier: boosted trees with three outputs, one per sample that exists today:
    0  TTCB   fake TTCB, training files
    1  TT2Q   TT2Q events with at most 2 jets carrying a b hadron
    2  TTBB   the dedicated TTBB sample
TT2Q events with 3 or more b-hadron jets overlap the TTBB sample: they are left out of the
training and of the background sums, and reported on their own. There is no "Other" class.
Each class gets the same total weight; inside a class events keep their sample weights.

Split: each source's files are halved (every other file); one half trains model 0, the other
model 1, and every event is scored by the model that did not see its file, so all events are
test events.
(The fake events come from even event numbers of TT2Q, the TT2Q background from odd ones,
so no collision appears on both sides.) Real TTCB, the fake hold-out and the left-out TT2Q
events are never trained on; they are scored the same way.

One number per event:  D = log p(TTCB) - log( f_TT2Q p(TT2Q) + f_TTBB p(TTBB) ),
with f the expected shares of the two backgrounds after the selection, so that a cut on D
is a cut on signal against the summed background.

Features are added in four steps (features.GROUPS): masses, + stage-1 confidence,
+ kinematics, + b scores. Working points are set on the real target TTCB (the top-scoring
jet is the W's b): the cut on D that keeps a given share of it.

Writes baseline.json, and scores-<source>.npz (D and the three outputs of the last step).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

from features import GROUPS, NAMES, SOURCES

HERE = Path(__file__).parent
STEPS = [
    ("1 masses", ["masses"]),
    ("2 + stage-1 confidence", ["masses", "confidence"]),
    ("3 + kinematics", ["masses", "confidence", "kinematics"]),
    ("4 + b scores", ["masses", "confidence", "kinematics", "scores"]),
]
CLASSES = ("TTCB", "TT2Q", "TTBB")
CLASS_OF_KIND = {0: 0, 3: 1, 5: 2}
TRAIN_SOURCES = ("fake-v2-train", "TT2Q", "TTBB")
MAX_FAKE = 1_200_000  # fake events per model; the backgrounds are used in full
TARGET_KEPT = (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
FAKE_KEPT = (0.10, 0.30, 0.50, 0.70, 0.90)
PARAMETERS = dict(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.9,
                  tree_method="hist", n_jobs=12, verbosity=0, objective="multi:softprob")


def load() -> dict:
    data = {}
    for source in SOURCES:
        with np.load(HERE / f"features-{source}.npz") as a:
            d = {k: a[k] for k in a.files if k != "names"}
            if list(a["names"]) != NAMES:
                raise ValueError(f"{source}: the feature table is not the one features.py describes")
        # Halves by the position of the file among the source's files (the hold-out and the real
        # TTCB half use only even or only odd file indices, so the index itself would not halve them).
        d["fold"] = (np.searchsorted(np.unique(d["file_index"]), d["file_index"]) % 2).astype(np.int8)
        if min((d["fold"] == 0).mean(), (d["fold"] == 1).mean()) < 0.4:
            raise ValueError(f"{source}: the two halves are unequal")
        d["class"] = np.array([CLASS_OF_KIND.get(int(k), -1) for k in range(6)], dtype=np.int8)[d["kind"]]
        if source != "fake-v2-train":
            d["class"] = np.where(d["kind"] == 0, -1, d["class"])  # the fake hold-out is never trained on
        data[source] = d
    return data


def groups(data: dict) -> dict:
    """Named sets of test events: (source, rows, weight used for shares and yields)."""
    t, q = data["TTCB"], data["TT2Q"]
    return {
        "fake TTCB, held out": ("fake-holdout", np.ones(len(data["fake-holdout"]["kind"]), bool), "train_weight"),
        "fake TTCB, training files": ("fake-v2-train", np.ones(len(data["fake-v2-train"]["kind"]), bool), "train_weight"),
        "real target TTCB": ("TTCB", t["kind"] == 1, "expected"),
        "real target TTCB, all four jets matched": ("TTCB", (t["kind"] == 1) & t["stage1_set"], "expected"),
        "real target TTCB, a jet missing": ("TTCB", (t["kind"] == 1) & ~t["stage1_set"], "expected"),
        "other TTCB": ("TTCB", t["kind"] == 2, "expected"),
        "TT2Q, at most 2 b-hadron jets": ("TT2Q", q["kind"] == 3, "expected"),
        "TTBB": ("TTBB", data["TTBB"]["kind"] == 5, "expected"),
        "left out: TT2Q, 3 or more b-hadron jets": ("TT2Q", q["kind"] == 4, "expected"),
        "part of TT2Q: top-scoring jet is the W's charm jet": ("TT2Q", (q["kind"] == 3) & q["top_is_w_charm"], "expected"),
    }


BACKGROUNDS = ("TT2Q, at most 2 b-hadron jets", "TTBB", "other TTCB")


def fit(data: dict, columns: list[int], fold: int, seed: int):
    rng = np.random.default_rng(seed)
    xs, ys, ws = [], [], []
    for source in TRAIN_SOURCES:
        d = data[source]
        rows = np.flatnonzero((d["class"] >= 0) & (d["fold"] == fold))
        if source.startswith("fake") and len(rows) > MAX_FAKE:
            rows = np.sort(rng.choice(rows, MAX_FAKE, replace=False))
        xs.append(d["x"][rows][:, columns])
        ys.append(d["class"][rows])
        ws.append(d["train_weight"][rows].astype(np.float64))
    x, y, w = np.vstack(xs), np.concatenate(ys), np.concatenate(ws)
    for c in range(len(CLASSES)):
        w[y == c] *= len(y) / len(CLASSES) / w[y == c].sum()
    model = xgb.XGBClassifier(random_state=seed, **PARAMETERS)
    model.fit(x, y, sample_weight=w)
    sample = rng.choice(len(y), min(len(y), 600_000), replace=False)
    return model, {"rows": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
                   "loss_on_training_events": log_loss(model.predict_proba(x[sample]), y[sample], w[sample])}


def log_loss(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Class-balanced mean of -log p(true class)."""
    out = 0.0
    for c in range(len(CLASSES)):
        s = y == c
        out += float((w[s] * -np.log(np.clip(p[s, c], 1e-12, None))).sum() / w[s].sum()) / len(CLASSES)
    return out


def discriminant(p: np.ndarray, shares: tuple[float, float]) -> np.ndarray:
    return (np.log(np.clip(p[:, 0], 1e-12, None)) - np.log(np.clip(shares[0] * p[:, 1] + shares[1] * p[:, 2], 1e-12, None))).astype(np.float32)


def threshold_at(score: np.ndarray, weight: np.ndarray, kept: float) -> float:
    order = np.argsort(-score)
    cumulative = np.cumsum(weight[order]) / weight.sum()
    return float(score[order][min(np.searchsorted(cumulative, kept), len(order) - 1)])


def evaluate(data: dict, sets: dict, score: dict) -> dict:
    """Yields of every set at the cuts that keep given shares of the real target, and of the fake hold-out."""

    def point(threshold: float) -> dict:
        out = {}
        for name, (source, rows, weight_key) in sets.items():
            d = data[source]
            keep = rows & (score[source] >= threshold)
            w = d[weight_key]
            entry = {"share_kept": float(w[keep].sum() / w[rows].sum()), "raw_events_kept": int(keep.sum())}
            if weight_key == "expected":
                entry["expected"] = float(w[keep].sum())
                entry["expected_error"] = float(np.sqrt((w[keep] ** 2).sum()))
            if name == "real target TTCB":
                entry["charm_candidate_is_the_w_charm_jet"] = float((w * d["w_pair_correct"])[keep].sum() / max(w[keep].sum(), 1e-12))
            out[name] = entry
        background = sum(out[b]["expected"] for b in BACKGROUNDS)
        out["background, each counted once"] = background
        out["background per target event"] = background / max(out["real target TTCB"]["expected"], 1e-12)
        out["threshold"] = threshold
        return out

    source, rows, key = sets["real target TTCB"]
    target = {f"{int(round(100 * k))}": point(threshold_at(score[source][rows], data[source][key][rows], k)) for k in TARGET_KEPT}
    source, rows, key = sets["fake TTCB, held out"]
    fake = {f"{int(round(100 * k))}": point(threshold_at(score[source][rows], data[source][key][rows], k)) for k in FAKE_KEPT}
    return {"at_target_kept": target, "at_fake_holdout_kept": fake}


def reference(data: dict, sets: dict) -> dict:
    """Cut-based reference points on the same events: no classifier."""
    m_w = NAMES.index("m_w")
    cuts = {
        "no further cut": lambda d: np.ones(len(d["kind"]), bool),
        "three tags (both top b jets above XT)": lambda d: d["three_tags"],
        "three tags and W mass in 62-95 GeV": lambda d: d["three_tags"] & (d["x"][:, m_w] > 62) & (d["x"][:, m_w] < 95),
    }
    out = {}
    for label, cut in cuts.items():
        entry = {}
        for name, (source, rows, weight_key) in sets.items():
            d = data[source]
            keep = rows & cut(d)
            w = d[weight_key]
            entry[name] = {"share_kept": float(w[keep].sum() / w[rows].sum()), "raw_events_kept": int(keep.sum())}
            if weight_key == "expected":
                entry[name]["expected"] = float(w[keep].sum())
        entry["background, each counted once"] = sum(entry[b]["expected"] for b in BACKGROUNDS)
        entry["background per target event"] = entry["background, each counted once"] / entry["real target TTCB"]["expected"]
        out[label] = entry
    return out


def main() -> int:
    started = time.time()
    data = load()
    sets = groups(data)
    expected = {name: float(data[s]["expected"][rows].sum()) for name, (s, rows, key) in sets.items() if key == "expected"}
    total = expected["TT2Q, at most 2 b-hadron jets"] + expected["TTBB"]
    shares = (expected["TT2Q, at most 2 b-hadron jets"] / total, expected["TTBB"] / total)
    out: dict = {
        "parameters": {k: v for k, v in PARAMETERS.items()}, "max_fake_per_model": MAX_FAKE, "classes": CLASSES,
        "background_shares_in_D": {"TT2Q": shares[0], "TTBB": shares[1]}, "expected_after_selection": expected,
        "reference": reference(data, sets), "steps": {},
    }
    print(f"loaded, {time.time() - started:.0f} s; expected after the selection:", {k: round(v, 1) for k, v in expected.items()}, flush=True)
    for label, names in STEPS:
        columns = [NAMES.index(n) for g in names for n in GROUPS[g]]
        score = {s: np.zeros(len(data[s]["kind"]), np.float32) for s in SOURCES}
        proba = {s: np.zeros((len(data[s]["kind"]), len(CLASSES)), np.float32) for s in SOURCES}
        models = []
        for fold in (0, 1):
            model, info = fit(data, columns, fold, seed=7 + fold)
            losses = []
            for s in SOURCES:
                d = data[s]
                rows = np.flatnonzero(d["fold"] != fold)
                p = model.predict_proba(d["x"][rows][:, columns])
                proba[s][rows], score[s][rows] = p, discriminant(p, shares)
                if s in TRAIN_SOURCES:
                    seen = d["class"][rows] >= 0
                    losses.append((p[seen], d["class"][rows][seen], d["train_weight"][rows][seen].astype(np.float64)))
            p, y, w = (np.concatenate(v) for v in zip(*losses))
            info["loss_on_unseen_events"] = log_loss(p, y, w)
            gain = model.get_booster().get_score(importance_type="total_gain")
            norm = sum(gain.values())
            used = [NAMES[c] for c in columns]
            info["importance"] = {used[int(k[1:])]: v / norm for k, v in sorted(gain.items(), key=lambda kv: -kv[1])[:10]}
            models.append(info)
            print(f"{label}, model {fold}: rows {info['rows']}, loss seen {info['loss_on_training_events']:.4f} "
                  f"unseen {info['loss_on_unseen_events']:.4f}, {time.time() - started:.0f} s", flush=True)
        result = evaluate(data, sets, score)
        result["models"] = models
        out["steps"][label] = result
        for kept in ("10", "20", "30", "50"):
            p = result["at_target_kept"][kept]
            print(f"  target kept {kept}%: target {p['real target TTCB']['expected']:.0f}, "
                  + ", ".join(f"{b} {p[b]['expected']:.0f} ({p[b]['raw_events_kept']:,} raw)" for b in BACKGROUNDS)
                  + f"  ->  {p['background per target event']:.2f} per target event; fake hold-out kept "
                  f"{100 * p['fake TTCB, held out']['share_kept']:.1f}%", flush=True)
        with open(HERE / "baseline.json", "w") as handle:
            json.dump(out, handle, indent=1)
    for s in SOURCES:  # the last step holds all features
        np.savez(HERE / f"scores-{s}.npz", d=score[s], p=proba[s], fold=data[s]["fold"], kind=data[s]["kind"])
    print(f"done, {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
