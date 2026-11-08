"""Small, deterministic provenance and publication helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def content_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def checked_json(path, expected=None):
    path = Path(path).resolve()
    actual = digest(path)
    if expected is not None and actual != expected:
        raise ValueError(f"Changed provenance: {path}")
    return read_json(path), {"path": str(path), "sha256": actual}


def check_file(record):
    path = Path(record["path"])
    if ("bytes" in record and path.stat().st_size != record["bytes"]) or (
        digest(path) != record["sha256"]
    ):
        raise ValueError(f"Changed certified input: {path}")


def code_digest():
    return content_digest({p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
