"""PyTorch Dataset wrapper that caches expensive preprocessing in Praxis."""

from __future__ import annotations

import pickle
import time
from collections.abc import Callable
from typing import Any

import torch
from torch.utils.data import Dataset

from praxis import PraxisCache

__all__ = ["CachedDataset"]


def _serialize(value: Any) -> bytes:
    return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)


def _deserialize(data: bytes) -> Any:
    return pickle.loads(data)


class CachedDataset(Dataset):
    """Wrap a dataset and cache preprocessed samples in Praxis.

    On the first access to an index, ``preprocess_fn`` runs and the result is
    stored in the cache. Subsequent accesses (including later epochs) return
    the cached value without re-running preprocessing.

    Args:
        dataset: Underlying dataset indexed by integers.
        preprocess_fn: Callable applied to each raw sample before caching.
        cache: PraxisCache instance shared across epochs.
        key_offset: Added to sample indices when forming cache keys.
    """

    def __init__(
        self,
        dataset: Dataset,
        preprocess_fn: Callable[[Any], Any],
        cache: PraxisCache,
        *,
        key_offset: int = 0,
    ) -> None:
        self._dataset = dataset
        self._preprocess_fn = preprocess_fn
        self._cache = cache
        self._key_offset = key_offset

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> Any:
        key = self._key_offset + index
        cached = self._cache.get(key)
        if cached is not None:
            return _deserialize(cached)

        raw = self._dataset[index]
        processed = self._preprocess_fn(raw)
        self._cache.put(key, _serialize(processed))
        return processed


def expensive_preprocess(
    sample: tuple[float, ...],
    *,
    work_units: int = 50_000,
) -> torch.Tensor:
    """Simulate CPU-heavy preprocessing (resize, normalize, augmentation).

    Intentionally burns CPU cycles so cache speedups are measurable in
    benchmarks and demos. ``work_units`` controls how much work is done.
    """
    x = float(sample[0])
    # Deterministic but non-trivial computation — not optimizable away easily.
    for _ in range(work_units):
        x = (x * 1.000001 + 0.000003) % 1.0
    tensor = torch.tensor([x, float(sample[1])], dtype=torch.float32)
    return tensor * 2.0 - 1.0


class SyntheticRawDataset(Dataset):
    """Minimal dataset of (feature, label) pairs for demos and benchmarks."""

    def __init__(self, size: int, seed: int = 42) -> None:
        generator = torch.Generator().manual_seed(seed)
        self._features = torch.rand(size, generator=generator)
        self._labels = (self._features > 0.5).float()

    def __len__(self) -> int:
        return self._features.shape[0]

    def __getitem__(self, index: int) -> tuple[float, float]:
        return (
            float(self._features[index].item()),
            float(self._labels[index].item()),
        )


def run_epoch(
    dataset: Dataset,
    *,
    batch_size: int = 32,
) -> float:
    """Iterate one epoch with a DataLoader and return wall-clock seconds."""
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    start = time.perf_counter()
    for batch in loader:
        _ = batch  # simulate consumption
    return time.perf_counter() - start
