"""Shared reading, selection and per-event quantities for the fake-TTCB trial.

Jet roles (slot indices into the ten retained jets):
    wd    W's down-type daughter  -- the b in W -> cb; the s/d in W -> cs/cd,
                                     which is the jet that receives a drawn b score
    wu    W's up-type daughter    -- the charm
    hadb  hadronic top's b
    lepb  leptonic top's b

"Fully matched" here = all four quarks have a jet, and every jet matched to a
bottom quark carries a b hadron (matching rule of 2026-11-12, applied to these
older skims as a veto through B0JetIsB).

A "biased" event = the wd jet's UParT b score is strictly the highest of all
jets in the event (retained and overflow) and above the XXT working point.
"""

from __future__ import annotations

import json

import numpy as np

MANIFEST = "/isilon/export/home/jhuan166/Vcb/SPANet-reco/data/datasets/c2-b0-20261107-v3/manifest.json"
TEMPLATE_DIR = "/isilon/export/home/jhuan166/Vcb/worktrees/grand-network-c6-20261109/outputs/wcb-btag-template-20261112"
TEMPLATE = f"{TEMPLATE_DIR}/template-recommended.root"
XXT = 0.9739
SLOTS = range(10)
ROLES = {"wd": "GenHadQ1JetIdx", "wu": "GenHadQ2JetIdx", "hadb": "GenHadBJetIdx", "lepb": "GenLepBJetIdx"}
KIN = ("log1p_pt", "eta", "sin_phi", "cos_phi", "log1p_mass")
EVENT = (
    "run", "luminosityBlock", "event", "finalWeight", "nPV",
    "GenWDecay", "GenWDecayValid", "GenQ1PdgId", "GenQ2PdgId",
    "GenQ1Pt", "GenQ1Eta", "GenQ2Pt", "GenQ2Eta",
    "GenHadQ1JetIdx", "GenHadQ2JetIdx", "GenHadBJetIdx", "GenLepBJetIdx",
    "B0Event_n_selected_jets", "B0Event_n_overflow", "B0Event_selected_HT",
    "B0Event_overflow_max_valid_UParTB", "B0Event_overflow_max_valid_UParTB_valid",
    "B0Event_lepton_log1p_pt", "B0Event_lepton_eta", "B0Event_lepton_is_muon",
    "B0Event_MET_log1p_pt",
)


def needed_branches() -> list[str]:
    names = list(EVENT)
    for slot in SLOTS:
        names += [f"B0JetMask{slot}", f"B0JetIsB{slot}", f"B0JetIsBValid{slot}"]
        names += [f"B0Jet_{v}_{slot}" for v in KIN]
        names += [f"B0Jet_UParTB_{slot}", f"B0Jet_UParTB_valid_{slot}"]
    return names


def training_files(sample: str) -> list[dict]:
    """Frozen C2 training-split files of one source, sorted by id."""
    with open(MANIFEST) as handle:
        manifest = json.load(handle)
    files = sorted(
        (f for f in manifest["files"] if f["sample"] == sample and f["split"] == "train"),
        key=lambda f: f["id"],
    )
    assert files and all(f["split"] == "train" for f in files)
    return files


def stack(a: dict, pattern: str) -> np.ndarray:
    return np.stack([a[pattern.format(slot=s)] for s in SLOTS], axis=1)


def pick(matrix: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Value at each row's jet slot. Rows with index < 0 must be masked by the caller."""
    safe = np.clip(index, 0, matrix.shape[1] - 1)
    return np.take_along_axis(matrix, safe[:, None], axis=1)[:, 0]


def select(a: dict, sample: str) -> tuple[np.ndarray, dict]:
    """Rows to keep and the cut flow (event counts and summed finalWeight)."""
    weight = a["finalWeight"].astype(np.float64)
    valid = a["GenWDecayValid"].astype(bool)
    q1, q2 = np.abs(a["GenQ1PdgId"]), np.abs(a["GenQ2PdgId"])
    if sample == "TTCB":
        flavour = valid & (a["GenWDecay"] == 1) & (q1 == 5) & (q2 == 4)
        b_roles = ("wd", "hadb", "lepb")
    elif sample == "TT2Q":
        flavour = valid & (a["GenWDecay"] == 0) & (q2 == 4) & ((q1 == 1) | (q1 == 3))
        b_roles = ("hadb", "lepb")
    else:
        raise ValueError(sample)

    idx = {role: a[name].astype(np.int64) for role, name in ROLES.items()}
    four = np.all([idx[role] >= 0 for role in ROLES], axis=0)
    is_b = stack(a, "B0JetIsB{slot}").astype(bool) & stack(a, "B0JetIsBValid{slot}").astype(bool)
    b_ok = np.all([pick(is_b, idx[role]) for role in b_roles], axis=0)
    keep = flavour & four & b_ok

    flow = {}
    for name, sel in (
        ("selected", np.ones(len(weight), dtype=bool)),
        ("w_flavour", flavour),
        ("four_jets_matched", flavour & four),
        ("fully_matched", keep),
    ):
        flow[name] = int(sel.sum())
        flow[name + "_sumw"] = float(weight[sel].sum())
    if sample == "TT2Q":
        flow["w_flavour_cs"] = int((flavour & (q1 == 3)).sum())
        flow["w_flavour_cd"] = int((flavour & (q1 == 1)).sum())
        flow["wd_jet_has_b_hadron"] = int((keep & pick(is_b, idx["wd"])).sum())
    return keep, flow


def compact(a: dict, keep: np.ndarray) -> dict[str, np.ndarray]:
    """Per-event quantities of the kept rows, by jet role."""
    n = int(keep.sum())
    rows = np.arange(n)
    out: dict[str, np.ndarray] = {"row": np.flatnonzero(keep).astype(np.int64)}
    for name in ("run", "luminosityBlock", "event"):
        out[name] = a[name][keep].astype(np.int64)
    out["weight"] = a["finalWeight"][keep].astype(np.float64)
    out["nPV"] = a["nPV"][keep].astype(np.float32)
    out["n_jets"] = a["B0Event_n_selected_jets"][keep].astype(np.int16)
    out["n_overflow"] = a["B0Event_n_overflow"][keep].astype(np.int16)
    out["ht"] = a["B0Event_selected_HT"][keep].astype(np.float32)
    out["lepton_pt"] = np.expm1(a["B0Event_lepton_log1p_pt"][keep].astype(np.float64)).astype(np.float32)
    out["lepton_eta"] = a["B0Event_lepton_eta"][keep].astype(np.float32)
    out["lepton_is_muon"] = a["B0Event_lepton_is_muon"][keep].astype(bool)
    out["met_pt"] = np.expm1(a["B0Event_MET_log1p_pt"][keep].astype(np.float64)).astype(np.float32)
    out["q1_abs_id"] = np.abs(a["GenQ1PdgId"][keep]).astype(np.int8)
    for q in ("Q1", "Q2"):
        out[f"{q.lower()}_pt"] = a[f"Gen{q}Pt"][keep].astype(np.float32)
        out[f"{q.lower()}_eta"] = a[f"Gen{q}Eta"][keep].astype(np.float32)

    mask = stack(a, "B0JetMask{slot}")[keep].astype(bool)
    score = stack(a, "B0Jet_UParTB_{slot}")[keep].astype(np.float32)
    score_ok = stack(a, "B0Jet_UParTB_valid_{slot}")[keep].astype(bool)
    is_b = (stack(a, "B0JetIsB{slot}") .astype(bool) & stack(a, "B0JetIsBValid{slot}").astype(bool))[keep]
    kin = {v: stack(a, "B0Jet_" + v + "_{slot}")[keep].astype(np.float64) for v in KIN}
    pt = np.expm1(kin["log1p_pt"])
    mass = np.expm1(kin["log1p_mass"])
    eta = kin["eta"]
    phi = np.arctan2(kin["sin_phi"], kin["cos_phi"])

    idx = {role: a[name][keep].astype(np.int64) for role, name in ROLES.items()}
    slots = np.stack([idx[role] for role in ROLES], axis=1)
    assert (slots >= 0).all() and all(len(set(r)) == 4 for r in slots.tolist()), "jet roles must be distinct real slots"
    p4 = {}
    for role, j in idx.items():
        assert pick(mask, j).all()
        out[f"{role}_slot"] = j.astype(np.int8)
        out[f"{role}_pt"] = pick(pt, j).astype(np.float32)
        out[f"{role}_eta"] = pick(eta, j).astype(np.float32)
        out[f"{role}_phi"] = pick(phi, j).astype(np.float32)
        out[f"{role}_mass"] = pick(mass, j).astype(np.float32)
        out[f"{role}_score"] = pick(score, j)
        out[f"{role}_score_valid"] = pick(score_ok, j)
        out[f"{role}_is_b"] = pick(is_b, j)
        jpt, jeta, jphi, jm = pick(pt, j), pick(eta, j), pick(phi, j), pick(mass, j)
        px, py, pz = jpt * np.cos(jphi), jpt * np.sin(jphi), jpt * np.sinh(jeta)
        p4[role] = np.stack([np.sqrt(px**2 + py**2 + pz**2 + jm**2), px, py, pz], axis=1)

    def inv_mass(*roles: str) -> np.ndarray:
        total = sum(p4[r] for r in roles)
        m2 = total[:, 0] ** 2 - (total[:, 1:] ** 2).sum(axis=1)
        return np.sqrt(np.clip(m2, 0.0, None)).astype(np.float32)

    out["m_w"] = inv_mass("wd", "wu")
    out["m_top"] = inv_mass("wd", "wu", "hadb")

    # Highest valid b score among every other jet: retained slots and the overflow summary.
    wd = idx["wd"]
    others = mask & score_ok
    others[rows, wd] = False
    max_other = np.where(others, score, -np.inf).max(axis=1) if n else np.zeros(0, dtype=np.float32)
    overflow_ok = a["B0Event_overflow_max_valid_UParTB_valid"][keep].astype(bool)
    overflow = np.where(overflow_ok, a["B0Event_overflow_max_valid_UParTB"][keep].astype(np.float32), -np.inf)
    out["max_other_score"] = np.maximum(max_other, overflow).astype(np.float32)

    # Distances from the wd jet.
    dphi = np.angle(np.exp(1j * (phi - pick(phi, wd)[:, None])))
    dr = np.hypot(eta - pick(eta, wd)[:, None], dphi)
    out["dr_w"] = pick(dr, idx["wu"]).astype(np.float32)
    near = mask.copy()
    near[rows, wd] = False
    dr[~near] = np.inf
    out["min_dr_other"] = (dr.min(axis=1) if n else np.zeros(0)).astype(np.float32)
    return out


def biased(wd_score: np.ndarray, max_other: np.ndarray) -> np.ndarray:
    """W's down-type jet is strictly the top-scoring jet and passes XXT."""
    return (wd_score > max_other) & (wd_score > XXT)


def merge(parts: list[dict]) -> dict[str, np.ndarray]:
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def sum_flows(flows: list[dict]) -> dict:
    return {key: type(flows[0][key])(sum(f[key] for f in flows)) for key in flows[0]}
