# Architecture

## Overview

Praxis is a single-threaded, in-memory key-value cache implemented in C++20. Keys are 64-bit unsigned integers; values are opaque byte blobs (`std::vector<std::uint8_t>`). The Python layer adds a thin wrapper and ML-oriented helpers; it does not change cache semantics.

```
┌─────────────────────────────────────────────────────────────┐
│  Application (PyTorch DataLoader, benchmarks, notebooks)    │
└───────────────────────────┬─────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────┐
│  Python: praxis.PraxisCache, CachedDataset                  │
│  Serialization (pickle), type hints, stats helpers          │
└───────────────────────────┬─────────────────────────────────┘
                            │ PyBind11 (_praxis module)
┌───────────────────────────▼─────────────────────────────────┐
│  C++: praxis::PraxisCache                                   │
│  unordered_map<Key, index> + vector<Entry> + index-based LRU│
└─────────────────────────────────────────────────────────────┘
```

## Storage layout

Each live entry occupies a slot in a contiguous `std::vector<Entry>`:

| Field       | Purpose                                      |
|-------------|----------------------------------------------|
| `key`       | 64-bit identifier                            |
| `value`     | Owned byte buffer                            |
| `prev/next` | Index into the same vector for LRU links     |
| `occupied`  | Slot lifecycle flag                          |

A separate `std::unordered_map<Key, size_t>` maps keys to slot indices. The LRU list is a doubly-linked list of indices; `head_` is most-recently-used, `tail_` is least-recently-used. No per-entry heap nodes are allocated for LRU bookkeeping.

## Capacity and eviction

Two independent limits apply:

1. **capacity_bytes** — approximate tracked memory (value sizes + per-entry metadata).
2. **capacity_entries** — maximum number of distinct keys.

When either limit would be exceeded after an insert or update, the cache evicts from the LRU tail until both constraints hold. A single `put` that cannot fit even after evicting all other entries returns `false` and does not retain the value.

## Data flow (ML preprocessing)

1. `DataLoader` requests sample index `i`.
2. `CachedDataset` forms cache key `key_offset + i`.
3. On **miss**: underlying dataset returns raw sample → `preprocess_fn` runs → result serialized with `pickle` → `PraxisCache.put`.
4. On **hit**: `PraxisCache.get` returns bytes → `pickle.loads` → tensor (or other object) returned to the loader.

First epoch pays full preprocessing cost plus serialization overhead. Later epochs pay cache lookup, deserialization, and Python/C++ boundary copies.

## Memory ownership

| Layer            | Owns                                    |
|------------------|-----------------------------------------|
| C++ `Entry`      | `std::vector<uint8_t>` value buffer     |
| PyBind11 `get`   | Returns new Python `bytes` (copy)       |
| PyBind11 `put`   | Copies from Python buffer into C++ vec |
| `CachedDataset`  | Does not retain references to tensors   |

Values passed to `put` are moved or copied into C++ storage. `get` always materializes a new Python `bytes` object. There is no shared-memory view across the language boundary in this phase.

## Python/C++ boundary

The extension module `_praxis` exposes `PraxisCache` and `Stats` directly. The public `praxis.PraxisCache` class delegates to the native object and converts `Stats` into a frozen `CacheStats` dataclass.

Type conversions:

- `uint64_t` ↔ Python `int` (callers must use non-negative keys within range).
- `std::vector<uint8_t>` ↔ Python `bytes`.
- `std::optional<Value>` ↔ `bytes | None`.
- Batch APIs accept/return Python lists aligned with C++ vectors.

The GIL is held during bound method calls. The C++ core is not thread-safe; concurrent access from multiple Python threads requires external synchronization.

## What is intentionally out of scope

This phase does not include persistence, networking, concurrency inside the cache, mmap, LSM structures, or async execution. The design targets single-process training loops where preprocessing dominates I/O-bound work.

## Limitations

- **Copying at boundaries**: Both C++ `get` and PyBind11 conversion copy value bytes. Large tensors serialized as blobs incur allocation cost on every hit.
- **Pickle overhead**: `CachedDataset` uses pickle for generality, not minimum latency. Production systems often prefer fixed-layout binary formats (e.g. raw tensor bytes + shape metadata).
- **Single-threaded core**: Parallel `DataLoader` workers would each need a cache instance or a lock; this build assumes `num_workers=0` in demos.
- **LRU granularity**: Eviction is per key, not per byte of partial entries. Oversized single entries may fail to insert even when total capacity is large.

## Build artifacts

| Target    | Output                         |
|-----------|--------------------------------|
| `Praxis`  | Static library (`libPraxis.a`) |
| `bench`   | C++ microbenchmark executable  |
| `_praxis` | Python extension module        |

CMake option `BUILD_PYTHON=ON` (set automatically by scikit-build) builds the extension and installs it into the `praxis` package directory.
