"""Stage-2 sample: events that pass the stage-1 selection, with the stage-1 reconstruction.

    cd <stage-1 worktree>
    PYTHONPATH=src <torch env>/bin/python outputs/stage2-sample-20261130/make_sample.py \
        CHECKPOINT SOURCE [SOURCE ...] [--threads 8]

Decisions of 2026-11-30 (user): signal = fake TTCB version 2; stage 2 runs after stage 1;
an event passes if the jet with the leading UParT b score is above XXT, and that jet is
taken to be one of the W pair.

Selection, the same code for every source: one retained jet has strictly the highest valid
UParT b score of the event (retained jets and the overflow summary; a tie fails) and that
score is above XXT (0.9739). No cut on masses, on other b-tags or on the network's answer.

Reconstruction, for every selected event, from the unchanged stage-1 checkpoint:
    free         the network's own best assignment (as predict.py)
    constrained  its best assignment with the top-scoring jet in the W pair: entries of the
                 hadronic-top table without that jet as q1 or q2 are removed, and that jet
                 is removed as the leptonic-top b, then the same decoding is run
    p_top_in_pair  the probability the network gives to "the top-scoring jet is in the W
                 pair" (sum of its hadronic-top probabilities over the allowed entries)

Sources (nothing here reads C2 validation or test files):
    fake-v2-train   stage1-handover fake-v2-train.h5     signal, seen by stage-1 training
    fake-holdout    stage1-handover fake-holdout.h5      signal, not trained on by stage 1
    TTCB            survival extraction, validation half  real TTCB, all selected events
    TT2Q            survival extraction, odd events of every 9th file
    TTBB            survival extraction, every 3rd file
The HDF5 files hold scaled inputs only. Raw kinematics and scores of fake events are the
scaled values times the C2 scale plus the C2 mean (float32 rounding); the faked score and
the highest other score are taken exactly from META, and so are the selection and the
top-scoring jet of those events.

Writes OUT/<source>/part-XXXX.npz (selected events only) and OUT/<source>/source.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from spanet.dataset.types import Source
from spanet.network.prediction_selection import extract_predictions

from spanet_reco.stage1.layout import C2_DIR, DATASETS, MAX_JETS, SHOWN_EVENT, SHOWN_JET
from spanet_reco.training.checkpoint import checkpoint_model

HERE = Path(__file__).parent
SURVIVAL = HERE.parent / "stage1-background-survival-20261117"
HANDOVER = DATASETS / "stage1-handover-20261116-v1"
XXT = np.float32(0.9739)
RAW_KIN = ("log1p_pt", "log1p_mass", "eta", "sin_phi", "cos_phi")
BATCH = 4096
CHUNK = 400_000
SOURCES = {
    "fake-v2-train": {"h5": HANDOVER / "fake-v2-train.h5"},
    "fake-holdout": {"h5": HANDOVER / "fake-holdout.h5"},
    "TTCB": {"parts": SURVIVAL / "TTCB"},
    "TT2Q": {"parts": SURVIVAL / "TT2Q"},
    "TTBB": {"parts": SURVIVAL / "TTBB"},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chunks_from_parts(directory: Path):
    """Chunks of one survival extraction, in the layout used below."""
    for path in sorted(directory.glob("part-*.npz")):
        with np.load(path) as a:
            d = {k: a[k] for k in a.files if k not in ("id_run", "id_luminosityBlock", "id_event")}
            d["run"], d["luminosityBlock"], d["event"] = a["id_run"], a["id_luminosityBlock"], a["id_event"]
        n = len(d["weight"])
        d["source_row"] = np.arange(n, dtype=np.int64)
        d["source_part"] = np.full(n, int(path.stem.split("-")[1]), dtype=np.int16)
        d["chance"] = np.ones(n)
        usable = d["mask"] & d["score_valid"]
        s = np.where(usable, d["score"], -np.inf).astype(np.float32)
        rows = np.arange(n)
        top = s.argmax(1)
        top_score = s[rows, top]
        rest = s.copy()
        rest[rows, top] = -np.inf
        other = np.maximum(rest.max(1), d["overflow_score"])
        d["top"], d["top_score"], d["max_other_score"] = top.astype(np.int8), top_score, other.astype(np.float32)
        d["selected"] = (top_score > other) & (top_score > XXT)
        yield path.name, d


def chunks_from_h5(path: Path, normalization: dict):
    """Chunks of one stage-1 HDF5 file, with raw values recovered from the scaled inputs."""
    stat = lambda group, f: normalization["features"][f"INPUTS/{group}/{f}"]
    with h5py.File(path, "r") as f:
        n_all = len(f["AUX/raw_weight"])
        for index, start in enumerate(range(0, n_all, CHUNK)):
            sl = slice(start, min(start + CHUNK, n_all))
            n = sl.stop - sl.start
            d = {"mask": f["INPUTS/Jets/MASK"][sl]}
            d["jets"] = np.stack([f[f"INPUTS/Jets/{x}"][sl] for x in SHOWN_JET], axis=-1)
            d["jets_valid"] = np.stack([f[f"INPUTS/Jets/{x}_valid"][sl] for x in SHOWN_JET], axis=-1)
            d["event_inputs"] = np.stack([f[f"INPUTS/Event/{x}"][sl] for x in SHOWN_EVENT], axis=-1)
            d["event_valid"] = np.stack([f[f"INPUTS/Event/{x}_valid"][sl] for x in SHOWN_EVENT], axis=-1)
            raw = np.zeros((n, MAX_JETS, len(RAW_KIN)), dtype=np.float32)
            for i, x in enumerate(RAW_KIN):
                j = SHOWN_JET.index(x)
                value = d["jets"][:, :, j].astype(np.float64) * stat("Jets", x)["scale"] + stat("Jets", x)["mean"]
                raw[:, :, i] = np.where(d["jets_valid"][:, :, j], value, 0)
            d["raw_kin"] = raw
            j = SHOWN_JET.index("UParTB")
            d["score_valid"] = d["jets_valid"][:, :, j]
            score = d["jets"][:, :, j].astype(np.float64) * stat("Jets", "UParTB")["scale"] + stat("Jets", "UParTB")["mean"]
            score = np.where(d["score_valid"], score, -1).astype(np.float32)
            j = SHOWN_EVENT.index("overflow_max_valid_UParTB")
            overflow = (d["event_inputs"][:, j].astype(np.float64) * stat("Event", "overflow_max_valid_UParTB")["scale"]
                        + stat("Event", "overflow_max_valid_UParTB")["mean"])
            d["overflow_score"] = np.where(d["event_valid"][:, j], overflow, -np.inf).astype(np.float32)
            # Exact values from META for what the selection rests on.
            rows = np.arange(n)
            top = f["META/wd_slot"][sl].astype(np.int64)
            wd_score, max_other = f["META/wd_score"][sl], f["META/max_other_score"][sl]
            recovered = score[rows, top]
            score[rows, top] = wd_score
            usable = d["mask"] & d["score_valid"]
            d["score"] = score
            d["top"], d["top_score"], d["max_other_score"] = top.astype(np.int8), wd_score, max_other
            d["selected"] = (wd_score > max_other) & (wd_score > XXT)
            d["check_argmax_is_top"] = np.where(usable, score, -np.inf).argmax(1) == top
            d["check_score_recovery"] = np.abs(recovered.astype(np.float64) - wd_score)
            d["roles"] = f["META/raw_assignment"][sl]
            d["assignment_mask"] = f["TARGETS/had_top/MASK"][sl] & f["TARGETS/lep_top/MASK"][sl]
            d["weight"] = f["AUX/nominal_signed_weight"][sl]
            d["raw_weight"] = f["AUX/raw_weight"][sl]
            d["chance"] = f["AUX/chance"][sl]
            for key in ("run", "luminosityBlock", "event", "file_index"):
                d[key] = f[f"META/{key}"][sl].astype(np.int64)
            d["source_row"] = np.arange(sl.start, sl.stop, dtype=np.int64)
            d["source_part"] = np.zeros(n, dtype=np.int16)
            yield f"rows {sl.start:,}-{sl.stop:,}", d


@torch.no_grad()
def reconstruct(model, specification: dict, d: dict) -> dict:
    """Free and constrained stage-1 assignments for the rows of d (already cut to selected rows)."""
    jet_channels = [2 * specification["jet_features"].index(f) for f in SHOWN_JET]
    event_channels = [2 * specification["event_features"].index(f) for f in SHOWN_EVENT]
    jet_width, event_width = 2 * len(specification["jet_features"]), 2 * len(specification["event_features"])
    n = len(d["weight"])
    out = {
        "had": np.zeros((n, 3), np.int8), "lep": np.zeros((n, 1), np.int8),
        "had_logp": np.zeros(n, np.float32), "lep_logp": np.zeros(n, np.float32),
        "had_c": np.zeros((n, 3), np.int8), "lep_c": np.zeros((n, 1), np.int8),
        "had_c_logp": np.zeros(n, np.float32), "lep_c_logp": np.zeros(n, np.float32),
        "p_top_in_pair": np.zeros(n, np.float32),
    }
    jet = np.arange(MAX_JETS)
    for start in range(0, n, BATCH):
        rows = slice(start, min(start + BATCH, n))
        m = rows.stop - rows.start
        jets = np.zeros((m, MAX_JETS, jet_width), dtype=np.float32)
        event = np.zeros((m, 1, event_width), dtype=np.float32)
        for i, channel in enumerate(jet_channels):
            jets[:, :, channel] = d["jets"][rows, :, i]
            jets[:, :, channel + 1] = d["jets_valid"][rows, :, i]
        for i, channel in enumerate(event_channels):
            event[:, 0, channel] = d["event_inputs"][rows, i]
            event[:, 0, channel + 1] = d["event_valid"][rows, i]
        inputs = {
            "Jets": Source(torch.from_numpy(jets), torch.from_numpy(d["mask"][rows])),
            "Event": Source(torch.from_numpy(event), torch.ones((m, 1), dtype=torch.bool)),
        }
        outputs = model(model.validate_observables(inputs))
        had, lep = (outputs.assignment_log_probabilities[task].float().cpu().numpy() for task in ("had_top", "lep_top"))
        index = np.arange(m)
        h, l = extract_predictions([had, lep])
        out["had"][rows], out["lep"][rows] = h, l
        out["had_logp"][rows] = had[index, h[:, 0], h[:, 1], h[:, 2]]
        out["lep_logp"][rows] = lep[index, l[:, 0]]
        # The top-scoring jet must be q1 or q2 of the hadronic top, and not a top's b.
        top = d["top"][rows].astype(np.int64)
        is_top = jet[None, :] == top[:, None]  # (m, jets)
        allowed = (is_top[:, None, :, None] | is_top[:, None, None, :]) & ~is_top[:, :, None, None]
        had_c = np.where(allowed, had, -np.inf).astype(np.float32)
        lep_c = np.where(is_top, -np.inf, lep).astype(np.float32)
        with np.errstate(over="ignore"):
            out["p_top_in_pair"][rows] = np.exp(had_c.astype(np.float64)).sum((1, 2, 3)) / np.exp(had.astype(np.float64)).sum((1, 2, 3))
        hc, lc = extract_predictions([had_c, lep_c])
        out["had_c"][rows], out["lep_c"][rows] = hc, lc
        ok = (hc >= 0).all(1)
        safe = np.where(hc >= 0, hc, 0)
        out["had_c_logp"][rows] = np.where(ok, had[index, safe[:, 0], safe[:, 1], safe[:, 2]], -np.inf)
        out["lep_c_logp"][rows] = np.where(lc[:, 0] >= 0, lep[index, np.where(lc[:, 0] >= 0, lc[:, 0], 0)], -np.inf)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sources", nargs="+", choices=tuple(SOURCES))
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="stop each source after this many chunks (tests)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, manifest = checkpoint_model(args.checkpoint)  # verifies hashes, runtime and source
    with open(args.checkpoint / "specification.json") as handle:
        specification = json.load(handle)
    if sha256(C2_DIR / "normalization.json") != specification["provenance"]["normalization.json"]:
        raise ValueError("Data and model use different normalisations")
    with open(C2_DIR / "normalization.json") as handle:
        normalization = json.load(handle)
    for name in args.sources:
        spec = SOURCES[name]
        target = args.out / name
        target.mkdir(parents=True, exist_ok=True)
        chunks = chunks_from_h5(spec["h5"], normalization) if "h5" in spec else chunks_from_parts(spec["parts"])
        started, read, kept, parts = time.time(), 0, 0, []
        checks = {"argmax_is_not_top": 0, "largest_score_recovery_error": 0.0}
        for number, (label, d) in enumerate(chunks):
            if args.limit and number >= args.limit:
                break
            selected = d.pop("selected")
            n = len(selected)
            if "check_argmax_is_top" in d:
                checks["argmax_is_not_top"] += int((~d.pop("check_argmax_is_top")).sum())
                checks["largest_score_recovery_error"] = max(checks["largest_score_recovery_error"], float(d.pop("check_score_recovery").max()))
            d = {k: v[selected] for k, v in d.items() if isinstance(v, np.ndarray) and len(v) == n}
            d.update(reconstruct(model, specification, d))
            np.savez_compressed(target / f"part-{number:04d}.npz", **d)
            read, kept = read + n, kept + int(selected.sum())
            parts.append({"part": number, "source": label, "rows_read": n, "selected": int(selected.sum())})
            print(f"  {name}: {label}, {kept:,} of {read:,} selected, {time.time() - started:.0f} s", flush=True)
        with open(target / "source.json", "w") as handle:
            json.dump(
                {
                    "source": name, "from": str(spec.get("h5", spec.get("parts"))), "rows_read": read, "selected": kept,
                    "checkpoint": str(args.checkpoint), "checkpoint_hash": manifest["checkpoint_hash"],
                    "mode": manifest["mode"], "seed": manifest["seed"], "precision": "float32, CPU",
                    "script_sha256": sha256(Path(__file__)), "checks": checks, "parts": parts,
                    "complete": not args.limit,
                },
                handle, indent=1,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
