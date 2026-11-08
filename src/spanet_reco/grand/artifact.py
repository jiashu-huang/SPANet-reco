"""Self-contained model smoke artifacts; not resumable training checkpoints."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
from pathlib import Path

import torch

from spanet_reco.c2.common import content_digest, digest, read_json, write_json

from .model import GrandNetwork
from .schema import UPSTREAM_COMMIT, validate_specification


def runtime_versions():
    return {
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "pytorch-lightning",
                "numpy",
                "h5py",
                "numba",
                "PyYAML",
                "rich",
                "spanet",
            )
        },
        "torch_cuda_build": torch.version.cuda,
    }


def save_model(directory: Path, model: GrandNetwork, *, seed: int, evidence: dict) -> dict:
    """Publish atomically. Never overwrite another model or claim optimizer resume."""
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    validate_specification(model.specification)
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = directory.with_name(f".{directory.name}.{os.getpid()}.tmp")
    temporary.mkdir()
    try:
        write_json(temporary / "specification.json", model.specification)
        torch.save(
            {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
            temporary / "weights.pt",
        )
        record = {
            "format": "grand-network-model-artifact-v1",
            "mode": model.mode,
            "seed": seed,
            "upstream_commit": UPSTREAM_COMMIT,
            "runtime": runtime_versions(),
            "stage": "untrained_C3_smoke",
            "optimizer_updates": 0,
            "training_resume_supported": False,
            "files": {
                name: digest(temporary / name) for name in ("specification.json", "weights.pt")
            },
            "evidence": evidence,
        }
        record["model_hash"] = content_digest(record)
        write_json(temporary / "manifest.json", record)
        os.rename(temporary, directory)
        model.artifact_hash = record["model_hash"]
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return record


def load_model(directory: Path) -> tuple[GrandNetwork, dict]:
    directory = Path(directory)
    record = read_json(directory / "manifest.json")
    unsigned = {name: value for name, value in record.items() if name != "model_hash"}
    if record["model_hash"] != content_digest(unsigned):
        raise ValueError("Changed model manifest")
    if record["format"] != "grand-network-model-artifact-v1":
        raise ValueError("Unsupported artifact format")
    if record["upstream_commit"] != UPSTREAM_COMMIT:
        raise ValueError("Changed upstream revision")
    if record["runtime"] != runtime_versions():
        raise ValueError("Runtime differs from the validated model environment")
    if set(record["files"]) != {"specification.json", "weights.pt"}:
        raise ValueError("Unexpected model files")
    for name, expected in record["files"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Changed model file: {name}")
    spec = read_json(directory / "specification.json")
    validate_specification(spec)
    with torch.random.fork_rng(devices=[]):
        model = GrandNetwork(spec, record["mode"])
    model.load_state_dict(
        torch.load(directory / "weights.pt", map_location="cpu", weights_only=True), strict=True
    )
    model.eval()
    model.artifact_hash = record["model_hash"]
    return model, record
