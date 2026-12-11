"""Reconstructed quantities of the stage-2 sample, one table per source, for the boosted-tree baseline.

    micromamba run -n ttbar python features.py [SOURCE ...]

Reads ../stage2-sample-20261130/<source>/part-*.npz and labels.npz. Everything is built from
what stage 2 is allowed to see (the stage-1 inputs and the stage-1 answer); truth is copied
only into the bookkeeping columns. Jets are named by their role in the constrained stage-1
assignment, in which the top-scoring jet is one of the W pair:

    wb  the top-scoring jet, taken to be the W's b      hb  b of the hadronic top
    wc  its partner in the W pair, the charm candidate   lb  b of the leptonic top

Feature groups (GROUPS below), in the order the baseline adds them:
    masses      W-pair and hadronic-top mass
    confidence  stage-1 log-probabilities, free and constrained, and its probability that
                the top-scoring jet is in the W pair
    kinematics  pT, eta, mass of the four jets, lepton, MET, jet count, HT, and a few angles
                and masses built from them
    scores      UParT b scores: of the four jets, the second to fourth highest of the event,
                the overflow summary, and the number of jets above XT and above XXT

Writes features-<source>.npz here: x (float32, NaN = not available), names, and per event
kind, expected, train_weight, file_index, stage1_set, top_is_w_charm, n_b_hadron_jets,
w_pair_correct (the charm candidate is the W's other jet), three_tags (hb and lb above XT).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SAMPLE = HERE.parent / "stage2-sample-20261130"
sys.path.insert(0, str(HERE.parents[1] / "src"))
from spanet_reco.stage1.layout import C2_DIR, SHOWN_EVENT  # noqa: E402

SOURCES = ("fake-v2-train", "fake-holdout", "TTCB", "TT2Q", "TTBB")
XXT, XT = np.float32(0.9739), np.float32(0.6298)
ROLES = ("wb", "wc", "hb", "lb")
GROUPS = {
    "masses": ["m_w", "m_top"],
    "confidence": ["had_c_logp", "lep_c_logp", "had_logp", "lep_logp", "logit_p_top_in_pair", "free_has_top_in_pair"],
    "kinematics": [f"{r}_{q}" for r in ROLES for q in ("pt", "eta", "mass")]
    + ["lep_pt", "lep_eta", "lep_is_electron", "met_pt", "n_jets", "ht", "n_overflow", "overflow_sum_pt",
       "pt_w", "pt_top", "dr_wb_wc", "dr_w_hb", "m_lep_lb", "dr_lep_lb", "mt_lep_met", "m_hb_lb", "dr_hb_lb"],
    "scores": ["wb_score", "wc_score", "hb_score", "lb_score", "score_2nd", "score_3rd", "score_4th",
               "overflow_score", "n_xt", "n_xxt"],
}
NAMES = [name for group in GROUPS.values() for name in group]
KEEP = ("kind", "expected", "train_weight", "file_index", "stage1_set", "top_is_w_charm", "n_b_hadron_jets",
        "w_pair_correct")


def mass(p4: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip(p4[..., 0] ** 2 - (p4[..., 1:] ** 2).sum(-1), 0, None))


def pt_eta_phi(p4: np.ndarray):
    pt = np.hypot(p4[..., 1], p4[..., 2])
    return pt, np.arcsinh(p4[..., 3] / np.maximum(pt, 1e-9)), np.arctan2(p4[..., 2], p4[..., 1])


def delta_r(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    _, eta_a, phi_a = pt_eta_phi(a)
    _, eta_b, phi_b = pt_eta_phi(b)
    dphi = np.angle(np.exp(1j * (phi_a - phi_b)))
    return np.hypot(eta_a - eta_b, dphi)


def build(a: dict, stats: dict) -> dict:
    """Feature columns of one part."""
    n = len(a["weight"])
    rows = np.arange(n)
    top = a["top"].astype(np.int64)
    had, lep = a["had_c"].astype(np.int64), a["lep_c"][:, 0].astype(np.int64)
    if (had < 0).any() or (lep < 0).any() or not (had[:, 1:3] == top[:, None]).any(1).all():
        raise ValueError("A constrained assignment is incomplete or lacks the top-scoring jet")
    index = {"wb": top, "wc": np.where(had[:, 1] == top, had[:, 2], had[:, 1]), "hb": had[:, 0], "lb": lep}
    kin = a["raw_kin"].astype(np.float64)
    pt, m = np.expm1(kin[..., 0]), np.expm1(kin[..., 1])
    eta, phi = kin[..., 2], np.arctan2(kin[..., 3], kin[..., 4])
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    p4 = np.stack([np.sqrt(px**2 + py**2 + pz**2 + m**2), px, py, pz], axis=-1)
    usable = a["mask"] & a["score_valid"]
    score = np.where(usable, a["score"], np.nan)

    f: dict = {}
    jet = {}
    for role, i in index.items():
        jet[role] = p4[rows, i]
        f[f"{role}_pt"], f[f"{role}_eta"], f[f"{role}_mass"] = pt[rows, i], eta[rows, i], m[rows, i]
        f[f"{role}_score"] = score[rows, i]
    w = jet["wb"] + jet["wc"]
    top_had = w + jet["hb"]
    f["m_w"], f["m_top"] = mass(w), mass(top_had)
    f["pt_w"], f["pt_top"] = pt_eta_phi(w)[0], pt_eta_phi(top_had)[0]
    f["dr_wb_wc"], f["dr_w_hb"] = delta_r(jet["wb"], jet["wc"]), delta_r(w, jet["hb"])
    f["m_hb_lb"], f["dr_hb_lb"] = mass(jet["hb"] + jet["lb"]), delta_r(jet["hb"], jet["lb"])

    def event(name: str) -> np.ndarray:
        j = SHOWN_EVENT.index(name)
        s = stats[f"INPUTS/Event/{name}"]
        return np.where(a["event_valid"][:, j], a["event_inputs"][:, j].astype(np.float64) * s["scale"] + s["mean"], np.nan)

    lep_pt, lep_eta = np.expm1(event("lepton_log1p_pt")), event("lepton_eta")
    lep_phi = np.arctan2(event("lepton_sin_phi"), event("lepton_cos_phi"))
    met_pt, met_phi = np.expm1(event("MET_log1p_pt")), np.arctan2(event("MET_sin_phi"), event("MET_cos_phi"))
    lepton = np.stack([lep_pt * np.cosh(lep_eta), lep_pt * np.cos(lep_phi), lep_pt * np.sin(lep_phi), lep_pt * np.sinh(lep_eta)], axis=-1)
    f["lep_pt"], f["lep_eta"], f["lep_is_electron"], f["met_pt"] = lep_pt, lep_eta, np.round(event("lepton_is_electron")), met_pt
    f["n_jets"], f["ht"] = np.round(event("n_selected_jets")), event("selected_HT")
    f["n_overflow"], f["overflow_sum_pt"] = np.round(event("n_overflow")), event("overflow_sum_pt")
    f["m_lep_lb"], f["dr_lep_lb"] = mass(lepton + jet["lb"]), delta_r(lepton, jet["lb"])
    f["mt_lep_met"] = np.sqrt(np.clip(2 * lep_pt * met_pt * (1 - np.cos(lep_phi - met_phi)), 0, None))

    ranked = -np.sort(-np.where(usable, a["score"], -1.0), axis=1)  # descending, -1 where there is no jet
    for label, k in (("2nd", 1), ("3rd", 2), ("4th", 3)):
        f[f"score_{label}"] = np.where(ranked[:, k] >= 0, ranked[:, k], np.nan)
    if not np.array_equal(ranked[:, 0], a["top_score"]):
        raise ValueError("The top score is not the highest retained score")
    f["overflow_score"] = np.where(np.isfinite(a["overflow_score"]), a["overflow_score"], np.nan)
    f["n_xt"], f["n_xxt"] = (np.where(usable, a["score"], -1) > XT).sum(1), (np.where(usable, a["score"], -1) > XXT).sum(1)

    for key in ("had_c_logp", "lep_c_logp", "had_logp", "lep_logp"):
        f[key] = a[key]
    p = np.clip(a["p_top_in_pair"].astype(np.float64), 1e-9, 1 - 1e-9)
    f["logit_p_top_in_pair"] = np.log(p) - np.log1p(-p)
    f["free_has_top_in_pair"] = (a["had"][:, 1:3].astype(np.int64) == top[:, None]).any(1)
    f["_three_tags"] = (score[rows, index["hb"]] > XT) & (score[rows, index["lb"]] > XT)
    f["_n_jets_mask"] = a["mask"].sum(1)
    return f


def main() -> int:
    with open(C2_DIR / "normalization.json") as handle:
        stats = json.load(handle)["features"]
    for source in sys.argv[1:] or SOURCES:
        started = time.time()
        labels = dict(np.load(SAMPLE / source / "labels.npz"))
        columns: dict = {name: [] for name in NAMES + ["_three_tags"]}
        for path in sorted((SAMPLE / source).glob("part-*.npz")):
            with np.load(path) as part:
                f = build({k: part[k] for k in part.files}, stats)
            if not np.array_equal(f["n_jets"], f["_n_jets_mask"] + f["n_overflow"]):  # also checks the unscaling
                raise ValueError(f"{path}: the jet count input is not retained jets + overflow jets")
            for name in columns:
                columns[name].append(np.asarray(f[name]))
        x = np.column_stack([np.concatenate(columns[name]).astype(np.float32) for name in NAMES])
        if len(x) != len(labels["kind"]):
            raise ValueError(f"{source}: {len(x)} feature rows for {len(labels['kind'])} labelled rows")
        for name, reference in (("m_w", labels["m_w"]), ("m_top", labels["m_top"])):
            worst = float(np.abs(x[:, NAMES.index(name)] - reference).max())
            if worst > 0.01:
                raise ValueError(f"{source}: {name} differs from the labels by {worst}")
        np.savez(HERE / f"features-{source}.npz", x=x, names=np.array(NAMES),
                 three_tags=np.concatenate(columns["_three_tags"]), **{k: labels[k] for k in KEEP})
        missing = {name: float(np.isnan(x[:, i]).mean()) for i, name in enumerate(NAMES) if np.isnan(x[:, i]).any()}
        print(f"{source}: {len(x):,} rows, {x.shape[1]} features, {time.time() - started:.0f} s; share missing: {missing}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
