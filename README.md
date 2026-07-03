# Praxis

In-memory key-value cache with index-based LRU eviction, PyBind11 bindings, and PyTorch dataset integration for batch-oriented ML preprocessing workloads.

## Build

```bash
# C++ library and native benchmark
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .
./bench

# Python package (editable install)
pip install -e ".[torch,dev]"
```

## Python usage

```python
from praxis import PraxisCache
from examples.cached_dataset import CachedDataset, SyntheticRawDataset, expensive_preprocess

cache = PraxisCache(capacity_bytes=64 * 1024 * 1024, capacity_entries=10_000)
dataset = CachedDataset(SyntheticRawDataset(1000), expensive_preprocess, cache)
```

## Benchmarks

```bash
python benchmarks/ml_pipeline_benchmark.py
```

## Documentation

See `docs/` for architecture, Python API, ML integration, and benchmark methodology.
