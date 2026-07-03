# ML Integration

## Motivation

Training pipelines often repeat identical preprocessing every epoch: decoding, resizing, normalization, tokenization, or feature extraction. When preprocessing is CPU-bound and samples are reused across epochs, an in-memory cache between the dataset and the model can remove redundant work.

Praxis targets this pattern with a small `CachedDataset` wrapper and a byte-oriented cache that survives across epoch boundaries within a single process.

## Components

| Module                         | Role                                      |
|--------------------------------|-------------------------------------------|
| `praxis.PraxisCache`           | Stores serialized preprocessed outputs    |
| `examples/cached_dataset.py`   | `CachedDataset`, synthetic data, helpers  |
| `examples/pytorch_demo.ipynb`  | Interactive walkthrough                   |
| `benchmarks/ml_pipeline_benchmark.py` | With/without cache comparison      |

## CachedDataset

```python
from praxis import PraxisCache
from examples.cached_dataset import CachedDataset, SyntheticRawDataset, expensive_preprocess

raw = SyntheticRawDataset(size=4096)
cache = PraxisCache(
    capacity_bytes=32 * 1024 * 1024,
    capacity_entries=4096,
)
dataset = CachedDataset(raw, expensive_preprocess, cache)
```

### Lifecycle

1. **Construction** — Holds references to the base dataset, preprocess callable, and shared cache. No preprocessing yet.
2. **First epoch** — Each index miss runs `preprocess_fn`, serializes with pickle, stores under `key_offset + index`.
3. **Later epochs** — Hits dominate; preprocessing is skipped.

Cache keys are `key_offset + index`. Use distinct offsets if multiple cached views share one physical cache.

### Serialization choice

Pickle is used for demo portability: any preprocess output (tensors, dicts, tuples) can be cached without schema definitions. Tradeoffs:

- **Pros**: Simple, works with arbitrary Python objects.
- **Cons**: Slower and larger than a custom tensor layout; not cross-language.

For interview discussion: production systems often cache `torch.save` bytes, numpy `.tobytes()` plus shape, or Arrow tables depending on the pipeline.

### expensive_preprocess

The demo preprocess function performs deterministic floating-point work in a loop to simulate CPU cost. Parameters:

- `work_units` — scales loop iterations; increase for clearer benchmark separation.

This is not representative of real image pipelines but makes cache benefit visible without external datasets.

## DataLoader usage

```python
import torch

loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,       # cache keyed by index; shuffle only affects order
    num_workers=0,      # required: cache is not shared across workers
)
```

With `num_workers > 0`, each worker is a separate process without shared memory to the parent cache. Extending Praxis for multiprocess caching would require shared memory or a central service — out of scope here.

## Sizing the cache

Estimate per-sample serialized size and multiply by dataset cardinality:

```python
import pickle
sample = expensive_preprocess(raw[0])
bytes_per_sample = len(pickle.dumps(sample))
capacity_bytes = bytes_per_sample * len(raw) * 1.1  # 10% headroom
```

If `capacity_bytes` or `capacity_entries` is too small, LRU evictions during the first epoch cause re-preprocessing on later epochs. Monitor `cache.stats().evictions`.

## Expected hit rates

For a stationary dataset and sufficient capacity:

| Epoch   | Expected behavior                          |
|---------|--------------------------------------------|
| 1       | 100% misses (cold cache)                   |
| 2+      | ~100% hits if no evictions                 |

Hit rate is `(hits) / (hits + misses)` over all `get` calls issued by `CachedDataset` (including internal cache lookups).

## Integration patterns

**Single training job** — One `PraxisCache` shared by train (and optionally val) cached datasets with different `key_offset` values.

**Hyperparameter sweeps** — Reuse cache when preprocessing does not depend on the hyperparameter. Invalidate or use a fresh cache when it does.

**Partial caching** — Cache only expensive stages by splitting preprocess into cacheable and cheap steps outside this wrapper.

## When not to use Praxis

- Preprocessing is cheaper than deserialization.
- Dataset exceeds RAM even after compression.
- Samples are never revisited (single-pass inference).
- Multi-process loading is required without a shared cache backend.

## Files

- `examples/cached_dataset.py` — dataset wrapper and synthetic workload
- `examples/pytorch_demo.ipynb` — step-by-step demo
- `docs/benchmarks.md` — measurement methodology
