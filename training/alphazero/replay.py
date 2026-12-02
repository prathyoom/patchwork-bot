"""Crash-safe, per-game compressed replay and byte-bounded recent sampling."""

from __future__ import annotations

import gzip
import json
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator

from . import SCHEMA_VERSION
from .manifest import write_json_atomic


class ReplayStore:
    """Write each completed game atomically so interruption loses no games."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.games = self.root / "games"
        self.games.mkdir(parents=True, exist_ok=True)
        write_json_atomic(
            self.root / "replay_schema.json",
            {
                "schema_version": SCHEMA_VERSION,
                "format": "one-gzip-json-file-per-completed-game",
                "policy": "sparse action IDs and visit counts",
                "state": "lossless actor-relative versioned state payload",
            },
        )

    def write_game(self, game_id: str, record: dict[str, Any]) -> Path:
        if not game_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                              for character in game_id):
            raise ValueError("game_id may contain only letters, digits, hyphen, and underscore")
        if record.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("game record schema version is missing or incompatible")
        payload = json.dumps(record, separators=(",", ":"), allow_nan=False).encode("utf-8")
        shard = self.games / game_id[:2]
        shard.mkdir(parents=True, exist_ok=True)
        destination = shard / f"{game_id}.json.gz"
        if destination.exists():
            raise FileExistsError(f"replay game already exists: {destination}")
        fd, temporary = tempfile.mkstemp(prefix=f".{game_id}.", suffix=".tmp", dir=shard)
        try:
            with os.fdopen(fd, "wb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
                    compressed.write(payload)
                raw.flush()
                os.fsync(raw.fileno())
            os.replace(temporary, destination)
        except BaseException:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        return destination

    def iter_games(self) -> Iterator[dict[str, Any]]:
        for path in sorted(self.games.glob("*/*.json.gz")):
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                record = json.load(stream)
            if record.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(f"unsupported replay schema in {path}")
            yield record

    def completed_game_ids(self) -> set[str]:
        return {path.name.removesuffix(".json.gz") for path in self.games.glob("*/*.json.gz")}


class BoundedReplayCache:
    """A FIFO window whose serialized example bytes cannot exceed a budget."""

    def __init__(self, max_bytes: int = 2 * 1024**3, *, seed: int = 0):
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = int(max_bytes)
        self._items: list[bytes | None] = []
        self._head = 0
        self._bytes = 0
        self._rng = random.Random(seed)

    @property
    def bytes_used(self) -> int:
        return self._bytes

    def add(self, example: dict[str, Any]) -> None:
        encoded = json.dumps(example, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(encoded) > self.max_bytes:
            raise ValueError("one replay example exceeds the entire sampling-cache budget")
        self._items.append(encoded)
        self._bytes += len(encoded)
        while self._bytes > self.max_bytes and self._head < len(self._items):
            removed = self._items[self._head]
            self._items[self._head] = None
            self._head += 1
            if removed is not None:
                self._bytes -= len(removed)
        if self._head >= 10000 and self._head >= len(self._items) // 2:
            self._items = self._items[self._head :]
            self._head = 0

    def add_completed_games(self, records: Iterable[dict[str, Any]]) -> None:
        for record in records:
            for example in record.get("examples", ()):
                self.add(example)

    def sample(self, count: int) -> list[dict[str, Any]]:
        if count <= 0 or count > len(self._items):
            raise ValueError("sample count must fit the current replay cache")
        indices = self._rng.sample(range(self._head, len(self._items)), count)
        selected = [self._items[index] for index in indices]
        return [json.loads(item.decode("utf-8")) for item in selected if item is not None]

    def __len__(self) -> int:
        return len(self._items) - self._head
