"""Synthetic C4 fixtures. No MC, split membership, or measured labels are fabricated."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="session")
def c4_specification():
    torch = pytest.importorskip("torch")
    pytest.importorskip("spanet")
    import yaml
    from spanet.options import Options

    from spanet_reco.grand.schema import (
        C2_CHECKPOINT_SHA256,
        CLASS_COUNTS,
        UPSTREAM_COMMIT,
        upstream_fingerprint,
        wrapper_fingerprint,
    )

    torch.set_num_threads(1)
    root = Path(__file__).resolve().parents[1] / "configs/grand-network"
    contract = json.loads((root / "c2-dataset.json").read_text())
    definition = {
        "INPUTS": {
            kind: {
                name: {
                    channel: "false"
                    for feature in contract[key]
                    for channel in (feature, feature + "_valid")
                }
            }
            for kind, name, key in (
                ("SEQUENTIAL", "Jets", "jet_features"),
                ("GLOBAL", "Event", "event_features"),
            )
        },
        **yaml.safe_load((root / "b0-native-joint.outputs.yaml").read_text()),
    }
    event = yaml.safe_dump(definition, sort_keys=False)
    options = Options()
    vars(options).update(json.loads((root / "b0-native-joint.options.json").read_text()))
    return {
        "format": "grand-network-model-v1",
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_python_sha256": upstream_fingerprint(),
        "wrapper_python_sha256": wrapper_fingerprint(),
        "input_format": "c2-standardized-observables-v1",
        "max_jets": 10,
        "jet_features": contract["jet_features"],
        "event_features": contract["event_features"],
        "class_counts": CLASS_COUNTS.copy(),
        "w_decay_classes": ["TT2Q", "TTCB"],
        "extra_b_classes": ["0", "1", "2", "3", ">=4"],
        "event_yaml": event,
        "options": vars(options),
        "normalization": {"fit_split": "train"},
        "provenance": {
            "c2_checkpoint_sha256": C2_CHECKPOINT_SHA256,
            "event-joint.yaml": hashlib.sha256(event.encode()).hexdigest(),
            "manifest.json": "a" * 64,
            "normalization.json": "b" * 64,
            "synthetic_unit_test": True,
        },
    }


@pytest.fixture
def c4_data(tmp_path, c4_specification):
    import h5py

    from spanet_reco.c2.common import digest
    from spanet_reco.training.data import build_index

    root = tmp_path / "data"
    (root / "shards").mkdir(parents=True)
    catalog = {
        "format": "c4-physical-catalog-v1",
        "provenance": c4_specification["provenance"],
        "contract": {"source_ids": {"TT2Q": 0, "TTCB": 1, "TTBB": 2}},
        "split_counts": {},
        "shards": [],
    }
    generator = np.random.default_rng(7)
    for split in ("train", "validation", "test"):
        total = matched = 0
        for source, sid in [("TT2Q", 0), ("TTCB", 1), ("TTBB", 2)]:
            n = 24 + sid * 3
            full = np.arange(n) % 3 != 0
            weight = (np.arange(n) % 5).astype(float)
            w = np.full(n, 1 if source == "TTCB" else 0, dtype=np.int64)
            nb = np.resize(np.array([-1, 0, 1, 2, 3, 4], dtype=np.int64), n)
            strata = np.select(
                (w == 1, (w == 0) & (nb == 0), (w == 0) & (nb > 0), (w == 0) & (nb == -1)),
                (0, 1, 2, 3),
                default=4,
            ).astype(np.int8)
            mask = np.arange(10)[None, :] < (4 + np.arange(n) % 7)[:, None]
            name = f"{source}-{split}-0000"
            path = root / "shards" / f"{name}.h5"
            with h5py.File(path, "w") as f:
                f.attrs.update(
                    complete=True, manifest_sha256="a" * 64, normalization_sha256="b" * 64
                )
                for group, field in (("Jets", "jet_features"), ("Event", "event_features")):
                    real = mask if group == "Jets" else np.ones(n, dtype=bool)
                    f[f"INPUTS/{group}/MASK"] = real
                    for feature in c4_specification[field]:
                        valid = real.copy()
                        values = generator.normal(size=real.shape).astype(np.float32)
                        values[~valid] = 0
                        f[f"INPUTS/{group}/{feature}"] = values
                        f[f"INPUTS/{group}/{feature}_valid"] = valid
                for i, key in enumerate(("had_top/b", "had_top/q1", "had_top/q2", "lep_top/b")):
                    f[f"TARGETS/{key}"] = np.where(full, i, -1).astype(np.int64)
                for branch in ("had_top", "lep_top"):
                    f[f"TARGETS/{branch}/MASK"] = full
                    f[f"TARGETS/{branch}/WEIGHT"] = weight
                for field, value in {
                    "CLASSIFICATIONS/EVENT/w_decay": w,
                    "CLASSIFICATIONS/EVENT/extra_b_bin": nb,
                    "AUX/w_decay_valid": w >= 0,
                    "AUX/extra_b_valid": nb >= 0,
                    "AUX/stratum": strata,
                    "AUX/learning_weight": weight,
                    "AUX/nominal_signed_weight": weight * (-1.0) ** np.arange(n),
                    "META/source_id": np.full(n, sid, dtype=np.int8),
                    "META/file_id": np.full(n, sid + len(catalog["shards"]) * 100, dtype=np.int32),
                    "META/B0SourceEntry": np.arange(n, dtype=np.uint64) + np.uint64(2**54),
                }.items():
                    f[field] = value
            catalog["shards"].append(
                {
                    "id": name,
                    "sample": source,
                    "split": split,
                    "relative_path": f"shards/{name}.h5",
                    "bytes": path.stat().st_size,
                    "sha256": digest(path),
                }
            )
            total += n
            matched += int(full.sum())
        catalog["split_counts"][split] = {"selected": total, "assignment_eligible": matched}
    index_dir = tmp_path / "index"
    index = build_index(root, index_dir, catalog=catalog, progress=lambda _: None)
    return root, index_dir, index
