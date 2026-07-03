#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace praxis {

/**
 * PraxisCache
 *
 * Single-threaded in-memory KV cache for uint64_t -> blob (vector<uint8_t>).
 *
 * Design:
 * Contiguous entry storage in std::vector<Entry> for predictable layout.
 * key -> index lookup via std::unordered_map<Key, size_t>.
 * LRU maintained with index-based doubly-linked list (no per-node heap allocs).
 *
 * Capacity:
 * Enforced by both max bytes and max entries.
 * If either limit is exceeded, least-recently-used entries are evicted.
 *
 * Memory tracking:
 * Approximate bytes used = sum(value sizes) + metadata overhead per live entry.
 */
class PraxisCache {
public:
    using Key = std::uint64_t;
    using Value = std::vector<std::uint8_t>;
    using KVPair = std::pair<Key, Value>;

    struct Stats {
        std::size_t entries = 0;
        std::size_t bytes_used = 0;
        std::size_t capacity_bytes = 0;
        std::size_t capacity_entries = 0;
        std::size_t hits = 0;
        std::size_t misses = 0;
        std::size_t evictions = 0;
    };

    explicit PraxisCache(
        std::size_t capacity_bytes,
        std::size_t capacity_entries = std::numeric_limits<std::size_t>::max()
    );

    // O(1) average lookup + O(1) LRU update, except evictions.
    std::optional<Value> get(Key key);

    // O(1) average insert/update + potential O(k) evictions.
    // Returns false only if value cannot fit even after evicting everything else.
    bool put(Key key, Value value);

    // Batch operations. Internally loops over single operations to keep API simple.
    // batch_put returns number of successful writes.
    std::size_t batch_put(const std::vector<KVPair>& items);

    // Result vector aligns with input keys. Missing keys return std::nullopt.
    std::vector<std::optional<Value>> batch_get(const std::vector<Key>& keys);

    bool erase(Key key);   // O(1) average.
    void clear();          // O(n) live entries.
    bool contains(Key key) const;

    std::size_t size() const noexcept;
    std::size_t memory_used_bytes() const noexcept;
    Stats stats() const noexcept;

private:
    static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

    struct Entry {
        Key key = 0;
        Value value;
        std::size_t prev = npos; // LRU older direction
        std::size_t next = npos; // LRU newer direction
        bool occupied = false;
    };

    // LRU helpers: head_ = most recently used, tail_ = least recently used.
    void lru_attach_front(std::size_t idx);
    void lru_detach(std::size_t idx);
    void lru_move_to_front(std::size_t idx);

    // Entry lifecycle.
    std::size_t allocate_slot();
    void free_slot(std::size_t idx);
    void evict_one_lru();

    // Evict until both byte and entry constraints are satisfied.
    // protected_idx (optional) is used to avoid immediately evicting the just-updated entry.
    void evict_while_needed(std::size_t protected_idx = npos);

    static constexpr std::size_t entry_overhead_bytes() {
        return sizeof(Entry);
    }

    std::unordered_map<Key, std::size_t> index_by_key_;
    std::vector<Entry> entries_;
    std::vector<std::size_t> free_list_;

    std::size_t head_ = npos;
    std::size_t tail_ = npos;

    std::size_t capacity_bytes_;
    std::size_t capacity_entries_;

    std::size_t live_entries_ = 0;
    std::size_t bytes_used_ = 0; // includes value bytes + metadata approximation

    std::size_t hits_ = 0;
    std::size_t misses_ = 0;
    std::size_t evictions_ = 0;
};

} // namespace praxis