"""Pythonic wrapper around the Praxis C++ cache."""

from __future__ import annotations

from collections.abc import Sequence

from praxis._praxis import PraxisCache as _NativeCache
from praxis._praxis import Stats as _NativeStats
from praxis.types import CacheStats

__all__ = ["PraxisCache"]


def _to_cache_stats(raw: _NativeStats) -> CacheStats:
    return CacheStats(
        entries=raw.entries,
        bytes_used=raw.bytes_used,
        capacity_bytes=raw.capacity_bytes,
        capacity_entries=raw.capacity_entries,
        hits=raw.hits,
        misses=raw.misses,
        evictions=raw.evictions,
    )


class PraxisCache:
    """In-memory byte cache backed by the Praxis C++ engine.

    Keys are unsigned 64-bit integers. Values are opaque byte blobs suitable
    for storing serialized tensors, encoded images, or other preprocessed data.

    Args:
        capacity_bytes: Maximum approximate memory for stored values.
        capacity_entries: Optional cap on the number of distinct keys.
    """

    __slots__ = ("_cache",)

    def __init__(
        self,
        capacity_bytes: int,
        capacity_entries: int | None = None,
    ) -> None:
        if capacity_bytes <= 0:
            raise ValueError("capacity_bytes must be positive")
        if capacity_entries is not None and capacity_entries <= 0:
            raise ValueError("capacity_entries must be positive when set")

        max_entries = capacity_entries if capacity_entries is not None else (1 << 63)
        self._cache = _NativeCache(capacity_bytes, max_entries)

    def get(self, key: int) -> bytes | None:
        """Return the cached value for ``key``, or ``None`` on miss."""
        return self._cache.get(key)

    def put(self, key: int, value: bytes | bytearray | memoryview) -> bool:
        """Store ``value`` under ``key``.

        Returns ``False`` if the entry cannot fit even after LRU eviction.
        """
        return self._cache.put(key, bytes(value))

    def batch_put(self, items: Sequence[tuple[int, bytes | bytearray | memoryview]]) -> int:
        """Store multiple key-value pairs.

        Returns the number of successful writes.
        """
        pairs = [(key, bytes(value)) for key, value in items]
        return self._cache.batch_put(pairs)

    def batch_get(self, keys: Sequence[int]) -> list[bytes | None]:
        """Fetch multiple keys. Result order matches ``keys``; misses are ``None``."""
        return self._cache.batch_get(list(keys))

    def stats(self) -> CacheStats:
        """Return a snapshot of cache statistics."""
        return _to_cache_stats(self._cache.stats())

    def memory_usage(self) -> int:
        """Return approximate bytes used by live cache entries."""
        return self._cache.memory_usage()

    def __repr__(self) -> str:
        s = self.stats()
        return (
            f"PraxisCache(entries={s.entries}, "
            f"bytes={s.bytes_used}/{s.capacity_bytes}, "
            f"hit_rate={s.hit_rate:.1%})"
        )
