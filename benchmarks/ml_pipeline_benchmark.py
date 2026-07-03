#!/usr/bin/env python3
"""Benchmark ML preprocessing with and without Praxis caching."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow running from repo root without install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from examples.cached_dataset import (
    CachedDataset,
    SyntheticRawDataset,
    expensive_preprocess,
    run_epoch,
)
from praxis import PraxisCache


def _estimate_value_bytes(num_samples: int) -> int:
    """Rough serialized size per preprocessed sample."""
    sample = expensive_preprocess((0.5, 1.0), work_units=100)
    return len(__import__("pickle").dumps(sample))


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.3f}s"


def _format_throughput(samples: int, seconds: float) -> str:
    if seconds <= 0:
        return "n/a"
    return f"{samples / seconds:,.0f} samples/s"


def run_benchmark(
    *,
    num_samples: int = 2_048,
    num_epochs: int = 5,
    batch_size: int = 64,
    work_units: int = 30_000,
    seed: int = 7,
) -> None:
    """Compare epoch time, throughput, hit rate, and memory with/without cache."""
    torch.manual_seed(seed)

    raw = SyntheticRawDataset(num_samples, seed=seed)
    preprocess = lambda s: expensive_preprocess(s, work_units=work_units)

    value_bytes = _estimate_value_bytes(num_samples)
    capacity_bytes = value_bytes * num_samples + 64 * num_samples  # headroom
    capacity_entries = num_samples

    print("=" * 60)
    print("Praxis ML Pipeline Benchmark")
    print("=" * 60)
    print(f"Samples:      {num_samples:,}")
    print(f"Epochs:       {num_epochs}")
    print(f"Batch size:   {batch_size}")
    print(f"Work units:   {work_units:,} (preprocess cost per sample)")
    print(f"Est. value:   ~{value_bytes} bytes/sample serialized")
    print()

    # --- Without Praxis: preprocess every sample every epoch ---
    class UncachedDataset(torch.utils.data.Dataset):
        def __init__(self, base: SyntheticRawDataset) -> None:
            self._base = base

        def __len__(self) -> int:
            return len(self._base)

        def __getitem__(self, index: int):
            return preprocess(self._base[index])

    uncached = UncachedDataset(raw)
    uncached_times: list[float] = []
    print("WITHOUT PRAXIS (preprocess every sample, every epoch)")
    print("-" * 60)
    for epoch in range(num_epochs):
        t = run_epoch(uncached, batch_size=batch_size)
        uncached_times.append(t)
        print(f"  epoch {epoch + 1}: {_format_seconds(t)}  "
              f"({_format_throughput(num_samples, t)})")
    uncached_total = sum(uncached_times)
    print(f"  total: {_format_seconds(uncached_total)}")
    print()

    # --- With Praxis: preprocess once, reuse cached outputs ---
    cache = PraxisCache(capacity_bytes=capacity_bytes, capacity_entries=capacity_entries)
    cached = CachedDataset(raw, preprocess, cache)

    cached_times: list[float] = []
    print("WITH PRAXIS (preprocess once, cache reuse)")
    print("-" * 60)
    for epoch in range(num_epochs):
        t = run_epoch(cached, batch_size=batch_size)
        cached_times.append(t)
        stats = cache.stats()
        print(
            f"  epoch {epoch + 1}: {_format_seconds(t)}  "
            f"({_format_throughput(num_samples, t)})  "
            f"hit_rate={stats.hit_rate:.1%}"
        )
    cached_total = sum(cached_times)
    stats = cache.stats()
    print(f"  total: {_format_seconds(cached_total)}")
    print()

    # --- Summary ---
    speedup = uncached_total / cached_total if cached_total > 0 else float("inf")
    first_epoch = cached_times[0] if cached_times else 0.0
    later_epochs = cached_times[1:] if len(cached_times) > 1 else []
    avg_later = sum(later_epochs) / len(later_epochs) if later_epochs else 0.0

    print("SUMMARY")
    print("-" * 60)
    print(f"  Uncached total ({num_epochs} epochs):  {_format_seconds(uncached_total)}")
    print(f"  Cached total ({num_epochs} epochs):    {_format_seconds(cached_total)}")
    print(f"  Overall speedup:                       {speedup:.2f}x")
    print()
    print(f"  Cached epoch 1 (cold):                 {_format_seconds(first_epoch)}")
    if later_epochs:
        print(f"  Cached epochs 2-{num_epochs} (warm avg): {_format_seconds(avg_later)}")
        if first_epoch > 0:
            warm_speedup = first_epoch / avg_later if avg_later > 0 else float("inf")
            print(f"  Warm vs cold speedup:                  {warm_speedup:.2f}x")
    print()
    print(f"  Final cache hit rate:  {stats.hit_rate:.1%}")
    print(f"  Cache hits / misses:   {stats.hits:,} / {stats.misses:,}")
    print(f"  Evictions:             {stats.evictions:,}")
    print(f"  Memory usage:          {cache.memory_usage():,} bytes "
          f"({cache.memory_usage() / (1024 * 1024):.2f} MiB)")
    print(f"  Live entries:          {stats.entries:,} / {stats.capacity_entries:,}")
    print()

    # Sanity check: after first epoch all samples should be cached (no evictions).
    if stats.evictions == 0 and stats.misses == num_samples:
        print("  Note: First epoch filled cache; later epochs were pure hits.")
    elif stats.evictions > 0:
        print("  Note: Evictions occurred — capacity may be tight for this workload.")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=2_048)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--work-units", type=int, default=30_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    run_benchmark(
        num_samples=args.samples,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        work_units=args.work_units,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
