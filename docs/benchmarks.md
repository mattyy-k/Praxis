# Benchmarks

## Overview

Two benchmark layers exist:

1. **C++ microbenchmark** (`bench/bench.cpp`) — compares Praxis single/batch operations against `std::unordered_map` at high throughput.
2. **ML pipeline benchmark** (`benchmarks/ml_pipeline_benchmark.py`) — compares multi-epoch PyTorch data loading with and without `CachedDataset`.

This document covers the ML pipeline benchmark and how to interpret results.

## Running

```bash
# Install package with torch
pip install -e ".[torch]"

# Default configuration
python benchmarks/ml_pipeline_benchmark.py

# Smaller/faster run
python benchmarks/ml_pipeline_benchmark.py --samples 512 --epochs 3 --work-units 10000
```

### CLI parameters

| Flag           | Default | Description                          |
|----------------|---------|--------------------------------------|
| `--samples`    | 2048    | Synthetic dataset size               |
| `--epochs`     | 5       | Epochs per configuration             |
| `--batch-size` | 64      | DataLoader batch size                |
| `--work-units` | 30000   | Preprocess CPU loop iterations       |
| `--seed`       | 7       | RNG seed for reproducibility         |

## Methodology

### Configurations

**Without Praxis**

- `UncachedDataset` calls `expensive_preprocess` on every `__getitem__` every epoch.
- Represents a naive training loop with no cross-epoch memoization.

**With Praxis**

- `CachedDataset` backed by `PraxisCache` sized to hold all samples without eviction.
- Epoch 1 fills the cache; epochs 2–N should be dominated by cache hits.

Both paths use:

- `SyntheticRawDataset` — fixed `(feature, label)` pairs
- `torch.utils.data.DataLoader` with `shuffle=False`, `num_workers=0`
- Identical batch size and sample count

### Metrics

| Metric            | Definition                                                |
|-------------------|-----------------------------------------------------------|
| Epoch time        | Wall clock for one full pass via DataLoader               |
| Throughput        | `num_samples / epoch_time`                                |
| Cache hit rate    | `stats.hits / (stats.hits + stats.misses)` after all runs |
| Memory usage      | `cache.memory_usage()` after final epoch                  |

Timing uses `time.perf_counter()` around the DataLoader iteration only (not import or cache construction).

### Synthetic workload

Preprocessing cost is controlled by `work_units` in a tight Python loop. This models CPU-bound transforms without depending on image libraries or disk I/O. Absolute times are environment-specific; relative speedup between configurations is the primary signal.

## Interpreting output

Typical pattern on a modern CPU:

```
WITHOUT PRAXIS:  epoch times roughly constant across epochs
WITH PRAXIS:     epoch 1 ≈ uncached; epochs 2+ significantly faster
SUMMARY:         overall speedup between 2x and 5x for 5 epochs (depends on work_units)
```

The benchmark prints:

- Per-epoch times and throughput for both paths
- Total time and overall speedup
- Cold (epoch 1) vs warm (epochs 2+) cached times
- Final hit rate, hits/misses, evictions, memory

### Sanity checks

- **misses == num_samples** after a full run with sufficient capacity → each sample missed exactly once.
- **evictions == 0** → cache large enough; later epochs are pure hits.
- **hit_rate → (epochs - 1) / epochs** fraction of total lookups in the ideal case.

If evictions > 0, increase `capacity_bytes` or reduce `--samples`.

## What this benchmark does not claim

- End-to-end training speedup including backward pass and optimizer step.
- GPU pipeline overlap or I/O-bound dataloading.
- Optimal serialization format (pickle adds overhead).
- Multi-worker DataLoader scaling.

Report numbers from your machine without extrapolation. The script avoids marketing-style multipliers; speedup depends linearly on preprocessing cost relative to cache lookup + pickle load.

## C++ benchmark (reference)

Build and run from repository root:

```bash
cmake --build build --target bench
./build/bench
```

Exercises:

- 200k sequential puts vs `unordered_map`
- Batch get (batch size 64) with 50% working set in cache
- Reports hits, misses, evictions, memory

Useful for validating C++ performance independent of Python overhead.

## Reproducibility notes

- Fixed seeds for synthetic data and PyTorch RNG.
- First run after install may include JIT warmup; for strict comparison, discard a warmup epoch or run twice.
- CPU frequency scaling and background load affect absolute times; compare configurations in the same session.

## Tradeoffs highlighted by benchmarks

| Factor                  | Effect on "with Praxis" path                          |
|-------------------------|-------------------------------------------------------|
| Higher `work_units`     | Larger speedup after epoch 1                          |
| Pickle serialize/load   | Reduces speedup vs raw tensor bytes                   |
| Insufficient capacity   | Evictions cause repeated preprocessing                |
| Small datasets          | Fixed overhead dominates; speedup less dramatic       |

Use the benchmark to justify cache sizing and to verify hit-rate assumptions before integrating into a real pipeline.
