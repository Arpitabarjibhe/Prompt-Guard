"""Tests for in-memory LRU cache and config-aware cache keys."""

from __future__ import annotations

from app.cache import LRUCache, make_cache_key


def test_cache_evicts_least_recently_used() -> None:
    cache = LRUCache(max_size=2)
    cache.put("k1", {"decision": "allow"})
    cache.put("k2", {"decision": "block"})
    # Touch k1 so k2 becomes least-recently-used
    assert cache.get("k1") == {"decision": "allow"}
    cache.put("k3", {"decision": "flag"})

    assert cache.get("k2") is None
    assert cache.get("k1") == {"decision": "allow"}
    assert cache.get("k3") == {"decision": "flag"}


def test_cache_key_changes_with_text_source_and_config() -> None:
    base = make_cache_key("hello", "user", "cfg1")
    assert base == make_cache_key("hello", "user", "cfg1")
    assert base != make_cache_key("hello!", "user", "cfg1")
    assert base != make_cache_key("hello", "document", "cfg1")
    assert base != make_cache_key("hello", "user", "cfg2")
