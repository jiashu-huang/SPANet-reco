"""Observable allowlist, independent truth masks and stable training statistics."""

from __future__ import annotations

from uuid import UUID

import numpy as np

ASSIGNMENTS = ("GenHadBJetIdx", "GenHadQ1JetIdx", "GenHadQ2JetIdx", "GenLepBJetIdx")
SCALARS = (
    "B0SchemaVersion",
    "B0SourceEntry",
    "run",
    "luminosityBlock",
    "event",
    "GenWDecay",
    "GenWDecayValid",
    "GenNExtraBQuarks",
    "GenNExtraBQuarksValid",
    "GenNExtraBQuarksStatus",
    "GenWLeptonFlavor",
    "B0AssignmentMask",
    "RecoNBJets",
    "RecoNBJetsValid",
    "GenNBJets",
    "GenNBJetsValid",
    "finalWeight",
    "weight",
    "weight_noxsec",
    "single_weight_genweight",
)


def branches(contract):
    keys = list(SCALARS) + list(ASSIGNMENTS)
    keys += [f"B0SourceUUID{i}" for i in range(4)]
    for i in range(contract["max_jets"]):
        keys += [
            f"{prefix}{i}" for prefix in ("B0JetMask", "ak4JetNanoIdx", "B0JetIsB", "B0JetIsBValid")
        ]
        for feature in contract["jet_features"]:
            keys += [f"B0Jet_{feature}_{i}", f"B0Jet_{feature}_valid_{i}"]
    for feature in contract["event_features"]:
        keys += [f"B0Event_{feature}", f"B0Event_{feature}_valid"]
    return keys


def boolean(value, name):
    if not np.isin(value, (0, 1)).all():
        raise ValueError(f"Non-boolean mask: {name}")
    return value.astype(bool)


def extra_bins(count, valid):
    """Five fixed classes, including unsupported odd bins; unknown stays -1."""
    if (
        count.dtype.kind not in "iu"
        or np.any(valid & (count < 0))
        or np.any(~valid & (count != -1))
    ):
        raise ValueError("Invalid exact extra-quark count or unknown sentinel")
    return np.where(valid, np.minimum(count, 4), -1).astype(np.int64)


def stratum_ids(w, extra):
    # Source is an independent part of the normalization key.
    return np.select(
        (w == 1, (w == 0) & (extra == 0), (w == 0) & (extra > 0), (w == 0) & (extra == -1)),
        (0, 1, 2, 3),
        default=4,
    ).astype(np.int8)


def convert(arrays, contract, record, denominator, row_start=0):
    """Validate a C1 block and return unscaled native-SPANet columns."""
    a = arrays
    n = len(a["event"])
    if any(np.asarray(a[k]).shape != (n,) for k in branches(contract)):
        raise ValueError("Non-scalar or unequal C1 columns")
    if not np.all(a["B0SchemaVersion"] == contract["processor_schema_version"]):
        raise ValueError("Wrong processor schema version")
    expected = np.array(
        [(UUID(record["nano_uuid"]).int >> shift) & 0xFFFFFFFF for shift in (96, 64, 32, 0)],
        dtype=np.uint32,
    )
    uuids = np.column_stack([a[f"B0SourceUUID{i}"] for i in range(4)])
    if not np.all(uuids == expected):
        raise ValueError("NanoAOD UUID differs from certified lineage")
    entry = a["B0SourceEntry"]
    if entry.dtype.kind not in "iu" or np.any(entry < 0) or np.any(entry >= record["entries"]):
        raise ValueError("Source entry out of range")
    if len(np.unique(entry)) != len(entry):
        raise ValueError("Duplicate source entries")
    mask = np.column_stack(
        [boolean(a[f"B0JetMask{i}"], "jet") for i in range(contract["max_jets"])]
    )
    if np.any(mask.sum(1) < 4) or np.any(np.diff(mask.astype(np.int8), axis=1) > 0):
        raise ValueError("Non-contiguous or insufficient real jets")
    out = {"INPUTS/Jets/MASK": mask, "INPUTS/Event/MASK": np.ones(n, dtype=bool)}
    for feature in contract["jet_features"]:
        values = np.column_stack([a[f"B0Jet_{feature}_{i}"] for i in range(contract["max_jets"])])
        valid = np.column_stack(
            [boolean(a[f"B0Jet_{feature}_valid_{i}"], feature) for i in range(contract["max_jets"])]
        )
        if (
            np.any(valid & ~mask)
            or not np.isfinite(values[valid]).all()
            or np.any(values[~valid] != 0)
        ):
            raise ValueError(f"Invalid observable/mask: Jets/{feature}")
        out[f"INPUTS/Jets/{feature}"] = values.astype(np.float32)
        out[f"INPUTS/Jets/{feature}_valid"] = valid
    for feature in contract["event_features"]:
        values = a[f"B0Event_{feature}"]
        valid = boolean(a[f"B0Event_{feature}_valid"], feature)
        if not np.isfinite(values[valid]).all() or np.any(values[~valid] != 0):
            raise ValueError(f"Invalid observable/mask: Event/{feature}")
        out[f"INPUTS/Event/{feature}"] = values.astype(np.float32)
        out[f"INPUTS/Event/{feature}_valid"] = valid
    selected_jets = a["B0Event_n_selected_jets"]
    if not np.array_equal(mask.sum(1), np.minimum(selected_jets, contract["max_jets"])):
        raise ValueError("Retained jet count disagrees with object mask")
    w_valid = boolean(a["GenWDecayValid"], "W truth")
    w = a["GenWDecay"]
    if np.any(w_valid & ~np.isin(w, (0, 1))) or np.any(~w_valid & (w != -1)):
        raise ValueError("Invalid W label/sentinel")
    extra_valid = boolean(a["GenNExtraBQuarksValid"], "extra truth")
    extra = extra_bins(a["GenNExtraBQuarks"], extra_valid)
    if not np.array_equal(extra_valid, a["GenNExtraBQuarksStatus"] == 0):
        raise ValueError("Extra-quark status and validity disagree")
    if any(a[k].dtype.kind not in "iu" for k in ASSIGNMENTS):
        raise ValueError("Assignment indices must have integer dtype")
    roles = np.column_stack([a[k] for k in ASSIGNMENTS]).astype(np.int64)
    full = ((roles >= 0) & (roles < mask.sum(1)[:, None])).all(1)
    full &= (np.diff(np.sort(roles, axis=1), axis=1) != 0).all(1)
    assignment_mask = boolean(a["B0AssignmentMask"], "assignment")
    if not np.array_equal(assignment_mask, full & w_valid):
        raise ValueError("Assignment eligibility is inconsistent")
    targets = np.where(assignment_mask[:, None], roles, -1)
    targets[:, 1:3] = np.sort(targets[:, 1:3], axis=1)
    for i, name in enumerate(("had_top/b", "had_top/q1", "had_top/q2", "lep_top/b")):
        out[f"TARGETS/{name}"] = targets[:, i]
    for name in ("had_top", "lep_top"):
        out[f"TARGETS/{name}/MASK"] = assignment_mask
    out["CLASSIFICATIONS/EVENT/w_decay"] = w.astype(np.int64)
    out["CLASSIFICATIONS/EVENT/extra_b_bin"] = extra
    out["AUX/w_decay_valid"] = w_valid
    out["AUX/extra_b_valid"] = extra_valid
    out["AUX/stratum"] = stratum_ids(w, extra)
    out["AUX/nominal_signed_weight"] = a["finalWeight"].astype(np.float64)
    out["AUX/absolute_weight"] = np.abs(out["AUX/nominal_signed_weight"])
    if not np.isfinite(denominator) or denominator == 0:
        raise ValueError("Invalid all-input normalization denominator")
    if not np.allclose(a["finalWeight"], a["weight"] / denominator, rtol=1e-12, atol=0):
        raise ValueError("finalWeight does not use the certified all-input denominator")
    for field in ("weight", "weight_noxsec", "single_weight_genweight", "finalWeight"):
        if not np.isfinite(a[field]).all():
            raise ValueError(f"Non-finite weight: {field}")
        out[f"META/{field}"] = a[field].astype(np.float64)
    for field in (
        "GenWDecay",
        "GenNExtraBQuarks",
        "GenNExtraBQuarksStatus",
        "GenWLeptonFlavor",
        "RecoNBJets",
        "GenNBJets",
    ):
        out[f"META/{field}"] = a[field].astype(np.int32)
    for field in ("RecoNBJets", "GenNBJets"):
        valid = boolean(a[field + "Valid"], field)
        count = a[field]
        if np.any(valid & (count < 0)) or np.any(~valid & (count != -1)):
            raise ValueError(f"Invalid total b-jet truth: {field}")
        out[f"META/{field}Valid"] = valid
    b = np.column_stack([a[f"B0JetIsB{i}"] for i in range(contract["max_jets"])])
    bv = np.column_stack(
        [boolean(a[f"B0JetIsBValid{i}"], "b-jet") for i in range(contract["max_jets"])]
    )
    if np.any(bv & ~mask) or not np.isin(b, (0, 1)).all() or np.any(~bv & (b != 0)):
        raise ValueError("Invalid per-jet b truth")
    out["META/jet_is_b"], out["META/jet_is_b_valid"] = b.astype(bool), bv
    out["META/original_jet_index"] = np.column_stack(
        [a[f"ak4JetNanoIdx{i}"] for i in range(contract["max_jets"])]
    ).astype(np.int32)
    out["META/raw_assignment"] = roles
    out["META/source_uuid"] = uuids
    for field in ("run", "luminosityBlock", "event", "B0SourceEntry"):
        if a[field].dtype.kind not in "iu":
            raise ValueError(f"Non-integer identity: {field}")
        out[f"META/{field}"] = a[field]
    out["META/root_row"] = np.arange(row_start, row_start + n, dtype=np.uint64)
    out["META/file_id"] = np.full(n, record["file_id"], dtype=np.int32)
    out["META/source_id"] = np.full(n, contract["source_ids"][record["sample"]], dtype=np.int8)
    out["META/historical_test_exposure"] = np.full(
        n, record["historical_test_exposure"], dtype=bool
    )
    out["META/primary_test_eligible"] = np.full(
        n, record["split"] == "test" and not record["historical_test_exposure"], dtype=bool
    )
    return out


def feature_keys(contract):
    return [f"INPUTS/Jets/{f}" for f in contract["jet_features"]] + [
        f"INPUTS/Event/{f}" for f in contract["event_features"]
    ]


def merge_moment(a, b):
    """Parallel Welford merge: count, mean, sum of squared deviations."""
    na, ma, sa = a
    nb, mb, sb = b
    if not na:
        return list(b)
    if not nb:
        return list(a)
    delta = mb - ma
    return [na + nb, ma + delta * nb / (na + nb), sa + sb + delta**2 * na * nb / (na + nb)]


def add_moments(moments, block, contract):
    for key in feature_keys(contract):
        values = block[key][block[key + "_valid"]].astype(np.float64)
        mean = float(values.mean()) if len(values) else 0.0
        part = [len(values), mean, float(np.sum((values - mean) ** 2))]
        moments[key] = merge_moment(moments.get(key, [0, 0.0, 0.0]), part)


def standardize(block, normalization, contract, source):
    out = dict(block)
    for key in feature_keys(contract):
        stat = normalization["features"][key]
        valid = block[key + "_valid"]
        values = (block[key].astype(np.float64) - stat["mean"]) / stat["scale"]
        out[key] = np.where(valid, values, 0).astype(np.float32)
        if not np.isfinite(out[key]).all():
            raise ValueError(f"Non-finite normalized input: {key}")
    learning = np.zeros(len(block["AUX/stratum"]), dtype=np.float64)
    for stratum in np.unique(block["AUX/stratum"]):
        selected = block["AUX/stratum"] == stratum
        ref = normalization["weights"].get(f"{source}/{stratum}")
        # A stratum absent in training has no learnt scale; retain absolute
        # weights for diagnostics, and explicitly record fallback in the norm.
        scale = ref["mean_abs"] if ref and ref["mean_abs"] > 0 else 1.0
        learning[selected] = block["AUX/absolute_weight"][selected] / scale
    out["AUX/learning_weight"] = learning
    for name in ("had_top", "lep_top"):
        out[f"TARGETS/{name}/WEIGHT"] = learning
    return out
