"""Typed views of Praxis cache statistics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Snapshot of cache occupancy and access counters."""

    entries: int
    bytes_used: int
    capacity_bytes: int
    capacity_entries: int
    hits: int
    misses: int
    evictions: int

    @property
    def hit_rate(self) -> float:
        """Fraction of get operations that found a cached value."""
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total

    def __str__(self) -> str:
        return (
            f"entries={self.entries}, "
            f"bytes={self.bytes_used}/{self.capacity_bytes}, "
            f"hits={self.hits}, misses={self.misses}, "
            f"hit_rate={self.hit_rate:.1%}, evictions={self.evictions}"
        )
