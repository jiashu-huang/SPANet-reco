"""The exam: what is left of every sample at a cut on the stage-2 number D.

Same definitions as the boosted-tree baseline (outputs/stage2-baseline-20261130/baseline.py),
so a network and the trees are compared on the same events at the same working points:

    D = log p(TTCB) - log(share_TT2Q * p(TT2Q) + share_TTBB * p(TTBB))

with the expected shares of TT2Q (at most 2 b-hadron jets) and TTBB after the selection. The
working points are the cuts on D that keep given shares of the real target TTCB (the
top-scoring jet is the W's b jet). TT2Q with 3 or more b-hadron jets is listed but left out of
the background sum, and other real TTCB counts as background.

"Fake TTCB" in the two fake sets means the fully matched fake TTCB (kind 0), whatever else the
files hold, so the fake working points do not move when fake events with a missing jet are
added. Those events (kinds 6 and 7) and the split of the real target by whether the W's charm
quark has a jet are listed when the files hold them.

numpy only.
"""

from __future__ import annotations

import numpy as np

TARGET_KEPT = (0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
FAKE_KEPT = (0.10, 0.30, 0.50, 0.70, 0.90)
BACKGROUNDS = ("TT2Q, at most 2 b-hadron jets", "TTBB", "other TTCB")
TARGET, FAKE = "real target TTCB", "fake TTCB, held out"


def discriminant(log_p: np.ndarray, shares: tuple[float, float]) -> np.ndarray:
    """D from the three log-probabilities (TTCB, TT2Q, TTBB), with the baseline's floor of 1e-12."""
    p = np.exp(np.asarray(log_p, np.float64))
    signal = np.log(np.clip(p[:, 0], 1e-12, None))
    background = np.log(np.clip(shares[0] * p[:, 1] + shares[1] * p[:, 2], 1e-12, None))
    return (signal - background).astype(np.float32)


def groups(data: dict) -> dict:
    """Named sets of events: (source, rows, weight used for shares and yields).

    `data[source]` holds kind, expected, weight, fully_matched, w_pair_correct and
    top_is_w_charm, one entry per event, and charm_jet if the files have it.
    """
    t, q, held, train = data["TTCB"], data["TT2Q"], data["fake-holdout"], data["fake-v2-train"]
    extra = {}
    for kind, name in ((6, "a top's b jet missing"), (7, "the W's charm jet missing")):
        if (held["kind"] == kind).any():
            extra[f"fake TTCB, held out, {name}"] = ("fake-holdout", held["kind"] == kind, "weight")
        if (train["kind"] == kind).any():
            extra[f"fake TTCB, training files, {name}"] = ("fake-v2-train", train["kind"] == kind, "weight")
    if "charm_jet" in t:
        target = t["kind"] == 1
        extra["real target TTCB, a jet missing, the W's charm quark has a jet"] = ("TTCB", target & ~t["fully_matched"] & t["charm_jet"], "expected")
        extra["real target TTCB, the W's charm quark has no jet"] = ("TTCB", target & ~t["charm_jet"], "expected")
    return {
        FAKE: ("fake-holdout", held["kind"] == 0, "weight"),
        "fake TTCB, training files": ("fake-v2-train", train["kind"] == 0, "weight"),
        TARGET: ("TTCB", t["kind"] == 1, "expected"),
        "real target TTCB, all four jets matched": ("TTCB", (t["kind"] == 1) & t["fully_matched"], "expected"),
        "real target TTCB, a jet missing": ("TTCB", (t["kind"] == 1) & ~t["fully_matched"], "expected"),
        "other TTCB": ("TTCB", t["kind"] == 2, "expected"),
        "TT2Q, at most 2 b-hadron jets": ("TT2Q", q["kind"] == 3, "expected"),
        "TTBB": ("TTBB", data["TTBB"]["kind"] == 5, "expected"),
        "left out: TT2Q, 3 or more b-hadron jets": ("TT2Q", q["kind"] == 4, "expected"),
        "part of TT2Q: top-scoring jet is the W's charm jet": ("TT2Q", (q["kind"] == 3) & q["top_is_w_charm"], "expected"),
        **extra,
    }


def background_shares(data: dict) -> tuple[float, float]:
    """Expected shares of TT2Q (at most 2 b-hadron jets) and TTBB after the selection."""
    tt2q = float(data["TT2Q"]["expected"][data["TT2Q"]["kind"] == 3].sum())
    ttbb = float(data["TTBB"]["expected"][data["TTBB"]["kind"] == 5].sum())
    return tt2q / (tt2q + ttbb), ttbb / (tt2q + ttbb)


def threshold_at(score: np.ndarray, weight: np.ndarray, kept: float) -> float:
    order = np.argsort(-score)
    cumulative = np.cumsum(weight[order]) / weight.sum()
    return float(score[order][min(np.searchsorted(cumulative, kept), len(order) - 1)])


def table(data: dict, score: dict, *, scored: dict | None = None) -> dict:
    """Yields of every set at the cuts that keep given shares of the real target and of the fake hold-out.

    `score[source]` is D per event. `scored[source]` marks the events that have a score (all
    of them by default); shares and yields are then those of the scored events only.
    """
    sets = groups(data)
    if scored is not None:
        sets = {name: (source, rows & scored[source], key) for name, (source, rows, key) in sets.items()}

    def point(threshold: float) -> dict:
        out = {}
        for name, (source, rows, key) in sets.items():
            d = data[source]
            keep = rows & (score[source] >= threshold)
            w = d[key]
            total = float(w[rows].sum())
            entry = {"share_kept": float(w[keep].sum()) / total if total > 0 else 0.0, "raw_events_kept": int(keep.sum())}
            if key == "expected":
                entry["expected"] = float(w[keep].sum())
                entry["expected_error"] = float(np.sqrt((w[keep] ** 2).sum()))
            if name == TARGET:
                entry["charm_candidate_is_the_w_charm_jet"] = float(
                    (w * d["w_pair_correct"])[keep].sum() / max(w[keep].sum(), 1e-12)
                )
            out[name] = entry
        background = sum(out[b]["expected"] for b in BACKGROUNDS)
        out["background, each counted once"] = background
        out["background per target event"] = background / max(out[TARGET]["expected"], 1e-12)
        out["threshold"] = threshold
        return out

    def points(name, shares):
        source, rows, key = sets[name]
        return {
            f"{int(round(100 * k))}": point(threshold_at(score[source][rows], data[source][key][rows], k))
            for k in shares
        }

    return {
        "expected_before_any_cut": {
            name: float(data[source][key][rows].sum()) for name, (source, rows, key) in sets.items() if key == "expected"
        },
        "at_target_kept": points(TARGET, TARGET_KEPT),
        "at_fake_holdout_kept": points(FAKE, FAKE_KEPT),
    }
