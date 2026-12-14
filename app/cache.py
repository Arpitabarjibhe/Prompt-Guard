"""Thread-safe in-memory LRU cache keyed on text, source, and config hash."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from threading import Lock
from typing import Any


def sha256_text(text: str) -> str:
    """Return hex SHA-256 hash of a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_cache_key(text: str, source: str, config_fingerprint: str) -> str:
    """Create a deterministic cache key combining text, source, and config fingerprint."""
    payload = json.dumps(
        {"text": text, "source": source, "config": config_fingerprint},
        sort_keys=True,
        ensure_ascii=False,
    )
    return sha256_text(payload)


class LRUCache:
    """Bounded in-memory LRU cache."""

    def __init__(self, max_size: int = 1024) -> None:
        self.max_size = max(0, int(max_size))
        self._store: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> dict[str, Any] | None:
        """Return cached entry and mark it most-recently-used, or None on miss."""
        if self.max_size == 0:
            return None
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            self._store.move_to_end(key)
            return dict(item)

    def put(self, key: str, value: dict[str, Any]) -> None:
        """Insert or update entry and evict least-recently-used item if over capacity."""
        if self.max_size == 0:
            return
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = dict(value)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        """Remove all cached entries."""
        with self._lock:
            self._store.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)
