# Python API

## Installation

```bash
pip install -e ".[torch]"   # from repository root
```

Requires Python 3.11+ and a C++20 compiler. PyBind11 is fetched at build time via scikit-build-core.

## Public surface

```python
from praxis import PraxisCache, CacheStats
```

No other symbols are part of the stable public API in this phase.

## PraxisCache

```python
class PraxisCache:
    def __init__(
        self,
        capacity_bytes: int,
        capacity_entries: int | None = None,
    ) -> None: ...

    def get(self, key: int) -> bytes | None: ...
    def put(self, key: int, value: bytes | bytearray | memoryview) -> bool: ...
    def batch_put(
        self,
        items: Sequence[tuple[int, bytes | bytearray | memoryview]],
    ) -> int: ...
    def batch_get(self, keys: Sequence[int]) -> list[bytes | None]: ...
    def stats(self) -> CacheStats: ...
    def memory_usage(self) -> int: ...
```

### Constructor

- **capacity_bytes** (required): Soft memory budget. Eviction begins when tracked usage exceeds this value.
- **capacity_entries** (optional): Maximum number of keys. Defaults to a very large internal limit when omitted.

Raises `ValueError` if either capacity argument is non-positive.

### get(key) → bytes | None

Returns cached bytes on hit and promotes the entry to MRU. Returns `None` on miss; increments miss counter.

### put(key, value) → bool

Inserts or updates. Accepts any buffer protocol object; content is copied into C++ storage.

Returns `False` if the value cannot be stored even after evicting all other entries. Returns `True` on success.

### batch_put(items) → int

`items` is a sequence of `(key, value)` pairs. Internally calls `put` for each pair. Returns the count of successful writes.

### batch_get(keys) → list[bytes | None]

Fetches each key in order. Output length equals input length. Missing keys yield `None`.

### stats() → CacheStats

Returns an immutable snapshot:

| Field              | Meaning                          |
|--------------------|----------------------------------|
| `entries`          | Current number of live keys      |
| `bytes_used`       | Tracked memory                   |
| `capacity_bytes`   | Configured byte limit            |
| `capacity_entries` | Configured entry limit           |
| `hits`             | Successful get operations        |
| `misses`           | Failed get operations            |
| `evictions`        | LRU evictions since construction |

`CacheStats.hit_rate` is `hits / (hits + misses)`, or `0.0` if no lookups occurred.

### memory_usage() → int

Same as `stats().bytes_used` — approximate bytes for live entries including metadata.

## CacheStats

Frozen dataclass with `__str__` formatting for logging:

```python
print(cache.stats())
# entries=1024, bytes=524288/1048576, hits=4096, misses=1024, hit_rate=80.0%, evictions=0
```

## Example

```python
from praxis import PraxisCache

cache = PraxisCache(capacity_bytes=1_000_000, capacity_entries=10_000)

cache.put(1, b"hello")
assert cache.get(1) == b"hello"
assert cache.get(2) is None

written = cache.batch_put([(10, b"a"), (11, b"b")])
values = cache.batch_get([10, 11, 99])
# [b"a", b"b", None]

print(cache.memory_usage())
print(cache.stats().hit_rate)
```

## Native module

Advanced users may import `praxis._praxis` directly. Prefer `praxis.PraxisCache` for validation, docstrings, and stable typing. The native module mirrors C++ names (`memory_usage` is bound to `memory_used_bytes()`).

## Thread safety

Not thread-safe. Use one cache per thread, guard with a lock, or keep `num_workers=0` in DataLoader when wrapping cached datasets.

## Error behavior

- Invalid constructor arguments raise Python `ValueError`.
- Keys must be representable as unsigned 64-bit integers.
- Oversized values that cannot fit return `False` from `put` rather than raising.
