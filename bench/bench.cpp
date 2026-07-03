#include "praxiscache/cache.hpp"

#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>
#include <algorithm>

namespace {

using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;
using Key = std::uint64_t;
using Value = std::vector<std::uint8_t>;

struct Timing {
    double ms = 0.0;
    double ops_per_sec = 0.0;
};

template <typename Fn>
Timing time_ops(std::size_t ops, Fn&& fn) {
    const auto t0 = Clock::now();
    fn();
    const auto t1 = Clock::now();

    const double ms = Ms(t1 - t0).count();
    const double sec = ms / 1000.0;
    return Timing{ms, sec > 0.0 ? (static_cast<double>(ops) / sec) : 0.0};
}

Value make_blob(std::size_t sz, std::uint32_t seed) {
    Value v(sz);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    for (auto& b : v) {
        b = static_cast<std::uint8_t>(dist(rng));
    }
    return v;
}

void print_timing(const std::string& name, const Timing& t) {
    std::cout << std::left << std::setw(28) << name
              << "  time(ms): " << std::setw(10) << std::fixed << std::setprecision(3) << t.ms
              << "  ops/s: " << std::setw(12) << std::fixed << std::setprecision(0) << t.ops_per_sec
              << '\n';
}

} // namespace

int main() {
    constexpr std::size_t N = 200'000;
    constexpr std::size_t VALUE_SIZE = 512;   // Bigger = more realistic ML blobs
    constexpr std::size_t BATCH = 64;

    const std::size_t cache_capacity_bytes = (N / 2) * VALUE_SIZE;
    const std::size_t cache_capacity_entries = N / 2;

    std::vector<Key> keys;
    keys.reserve(N);

    std::vector<Value> values;
    values.reserve(N);

    for (std::size_t i = 0; i < N; ++i) {
        keys.push_back(static_cast<Key>(i));
        values.push_back(make_blob(VALUE_SIZE, static_cast<std::uint32_t>(i + 17)));
    }

    std::mt19937 rng(42);
    std::shuffle(keys.begin(), keys.end(), rng);

    std::cout << "\n==============================\n";
    std::cout << "BatchCache Benchmark (ML-style workload)\n";
    std::cout << "==============================\n";
    std::cout << "N=" << N
              << ", value_size=" << VALUE_SIZE
              << ", batch=" << BATCH << "\n\n";

    // -------------------------------------------------------------------------
    // Warm-up (IMPORTANT)
    // -------------------------------------------------------------------------
    {
        praxis::PraxisCache warmup(cache_capacity_bytes, cache_capacity_entries);
        for (std::size_t i = 0; i < 10000; ++i) {
            warmup.put(keys[i], values[i]);
        }
    }

    // -------------------------------------------------------------------------
    // Single operations
    // -------------------------------------------------------------------------
    praxis::PraxisCache praxis_single(cache_capacity_bytes, cache_capacity_entries);

    auto t_praxis_single_put = time_ops(N, [&]() {
        for (std::size_t i = 0; i < N; ++i) {
            praxis_single.put(keys[i], values[i]);
        }
    });

    std::unordered_map<Key, Value> map_single;
    map_single.reserve(N);

    auto t_map_single_put = time_ops(N, [&]() {
        for (std::size_t i = 0; i < N; ++i) {
            map_single[keys[i]] = values[i];
        }
    });

    // -------------------------------------------------------------------------
    // ML-style sequential batch access (IMPORTANT)
    // -------------------------------------------------------------------------
    praxis::PraxisCache praxis_batch(cache_capacity_bytes, cache_capacity_entries);

    // preload half dataset (simulate cached dataset)
    for (std::size_t i = 0; i < N / 2; ++i) {
        praxis_batch.put(keys[i], values[i]);
    }

    std::size_t praxis_hits = 0;

    auto t_praxis_batch_get = time_ops(N, [&]() {
        for (std::size_t i = 0; i < N; i += BATCH) {
            std::vector<Key> batch;
            for (std::size_t j = i; j < i + BATCH && j < N; ++j) {
                batch.push_back(keys[j]);
            }

            auto res = praxis_batch.batch_get(batch);

            for (const auto& v : res) {
                praxis_hits += v.has_value();
            }
        }
    });

    std::unordered_map<Key, Value> map_batch;
    map_batch.reserve(N);

    for (std::size_t i = 0; i < N / 2; ++i) {
        map_batch[keys[i]] = values[i];
    }

    std::size_t map_hits = 0;

    auto t_map_batch_get = time_ops(N, [&]() {
        for (std::size_t i = 0; i < N; i += BATCH) {
            for (std::size_t j = i; j < i + BATCH && j < N; ++j) {
                auto it = map_batch.find(keys[j]);
                map_hits += (it != map_batch.end());
            }
        }
    });

    // -------------------------------------------------------------------------
    // Output
    // -------------------------------------------------------------------------
    std::cout << "Single operations\n";
    print_timing("Praxis put", t_praxis_single_put);
    print_timing("unordered_map put", t_map_single_put);

    std::cout << "\nML-style batch reads\n";
    print_timing("Praxis batch_get", t_praxis_batch_get);
    print_timing("unordered_map get loop", t_map_batch_get);

    const auto st = praxis_batch.stats();

    std::cout << "\nCache Stats\n";
    std::cout << "------------------\n";
    std::cout << "Entries: " << st.entries << "\n";
    std::cout << "Memory:  " << st.bytes_used / (1024.0 * 1024.0) << " MB\n";
    std::cout << "Hits:    " << st.hits << "\n";
    std::cout << "Misses:  " << st.misses << "\n";
    std::cout << "Evict:   " << st.evictions << "\n";

    std::cout << "\nHit Rate: Praxis="
              << (100.0 * praxis_hits / N)
              << "% vs unordered_map="
              << (100.0 * map_hits / N)
              << "%\n";

    std::cout << "\nNOTE:\n";
    std::cout << "- unordered_map has no eviction or batching support\n";
    std::cout << "- PraxisCache simulates ML data reuse patterns\n";

    return 0;
}