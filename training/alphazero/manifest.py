"""Atomic experiment manifests with hashes instead of Git assumptions."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import SCHEMA_VERSION
from .config import HardwareBudget, partition_payload


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_fingerprints(paths: Iterable[str | Path], root: str | Path) -> dict[str, str]:
    base = Path(root).resolve()
    return {
        Path(path).resolve().relative_to(base).as_posix(): sha256_file(path)
        for path in sorted(map(Path, paths), key=lambda item: str(item))
    }


def write_json_atomic(path: str | Path, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def experiment_manifest(
    *,
    name: str,
    config: dict[str, Any],
    fingerprints: dict[str, str],
    python_version: str,
    platform_string: str | None = None,
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    budget = HardwareBudget()
    budget.validate()
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment": name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_control_revision": None,
        "source_control_note": "No .git directory is present; source fingerprints are authoritative.",
        "source_sha256": dict(sorted(fingerprints.items())),
        "python": python_version,
        "platform": platform_string or platform.platform(),
        "hardware": hardware or {},
        "config": config,
        "seed_partitions": partition_payload(),
        "market_order_protocol": {
            "training_and_development": "seeded shuffled market order",
            "standard_order": "separate named evaluation stratum",
            "paired_seats_share_market_seed": True,
        },
        "compute_budget": {
            **budget.__dict__,
            "job_wall_hours": min(6.0, budget.job_wall_hours),
        },
    }


def create_immutable_manifest(path: str | Path, payload: dict[str, Any]) -> None:
    """Create a manifest once; existing provenance is never overwritten."""

    target = Path(path)
    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        prior = {key: value for key, value in existing.items() if key != "created_at_utc"}
        requested = {key: value for key, value in payload.items() if key != "created_at_utc"}
        if prior != requested:
            raise FileExistsError(f"immutable experiment manifest already exists: {target}")
        return
    write_json_atomic(target, payload)
