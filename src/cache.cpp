#include "praxiscache/cache.hpp"

#include <cassert>

namespace praxis {

PraxisCache::PraxisCache(std::size_t capacity_bytes, std::size_t capacity_entries)
    : capacity_bytes_(capacity_bytes),
      capacity_entries_(capacity_entries) {}

std::size_t PraxisCache::size() const noexcept {
    return live_entries_;
}

std::size_t PraxisCache::memory_used_bytes() const noexcept {
    return bytes_used_;
}

PraxisCache::Stats PraxisCache::stats() const noexcept {
    Stats s;
    s.entries = live_entries_;
    s.bytes_used = bytes_used_;
    s.capacity_bytes = capacity_bytes_;
    s.capacity_entries = capacity_entries_;
    s.hits = hits_;
    s.misses = misses_;
    s.evictions = evictions_;
    return s;
}

bool PraxisCache::contains(Key key) const {
    return index_by_key_.find(key) != index_by_key_.end();
}

void PraxisCache::lru_attach_front(std::size_t idx) {
    Entry& e = entries_[idx];
    e.prev = npos;
    e.next = head_;

    if (head_ != npos) {
        entries_[head_].prev = idx;
    }
    head_ = idx;

    if (tail_ == npos) {
        tail_ = idx;
    }
}

void PraxisCache::lru_detach(std::size_t idx) {
    Entry& e = entries_[idx];

    if (e.prev != npos) {
        entries_[e.prev].next = e.next;
    } else {
        head_ = e.next;
    }

    if (e.next != npos) {
        entries_[e.next].prev = e.prev;
    } else {
        tail_ = e.prev;
    }

    e.prev = npos;
    e.next = npos;
}

void PraxisCache::lru_move_to_front(std::size_t idx) {
    if (head_ == idx) {
        return;
    }
    lru_detach(idx);
    lru_attach_front(idx);
}

std::size_t PraxisCache::allocate_slot() {
    if (!free_list_.empty()) {
        const std::size_t idx = free_list_.back();
        free_list_.pop_back();
        return idx;
    }
    entries_.emplace_back();
    return entries_.size() - 1;
}

void PraxisCache::free_slot(std::size_t idx) {
    Entry& e = entries_[idx];
    e = Entry{}; // reset and release blob memory
    free_list_.push_back(idx);
}

void PraxisCache::evict_one_lru() {
    if (tail_ == npos) {
        return;
    }
    const std::size_t idx = tail_;
    Entry& e = entries_[idx];

    // Remove from map first (key still valid here).
    index_by_key_.erase(e.key);

    lru_detach(idx);

    // Account for memory usage approximation.
    bytes_used_ -= (e.value.size() + entry_overhead_bytes());
    --live_entries_;
    ++evictions_;

    free_slot(idx);
}

void PraxisCache::evict_while_needed(std::size_t protected_idx) {
    // Continue until both constraints are satisfied.
    while ((live_entries_ > capacity_entries_) || (bytes_used_ > capacity_bytes_)) {
        if (tail_ == npos) {
            break;
        }

        if (tail_ == protected_idx) {
            // Protected entry is LRU. If it's the only entry left and still too large, stop.
            if (live_entries_ <= 1) {
                break;
            }
            // Evict next LRU first by temporarily moving protected to front.
            lru_move_to_front(protected_idx);
            continue;
        }

        evict_one_lru();
    }
}

std::optional<PraxisCache::Value> PraxisCache::get(Key key) {
    const auto it = index_by_key_.find(key);
    if (it == index_by_key_.end()) {
        ++misses_;
        return std::nullopt;
    }

    ++hits_;
    const std::size_t idx = it->second;
    lru_move_to_front(idx);

    // Return a copy to keep ownership clear and API simple.
    return entries_[idx].value;
}

bool PraxisCache::put(Key key, Value value) {
    if (capacity_entries_ == 0) {
        return false;
    }

    const std::size_t incoming_value_bytes = value.size();
    const auto it = index_by_key_.find(key);

    if (it != index_by_key_.end()) {
        // Update existing entry.
        const std::size_t idx = it->second;
        Entry& e = entries_[idx];

        const std::size_t old_value_bytes = e.value.size();
        bytes_used_ -= old_value_bytes;
        e.value = std::move(value);
        bytes_used_ += incoming_value_bytes;

        lru_move_to_front(idx);
        evict_while_needed(idx);

        // If still over bytes with only this entry, remove it and report failure.
        if (bytes_used_ > capacity_bytes_) {
            erase(key);
            return false;
        }
        return true;
    }

    // Insert new entry.
    const std::size_t idx = allocate_slot();
    Entry& e = entries_[idx];
    e.occupied = true;
    e.key = key;
    e.value = std::move(value);

    index_by_key_[key] = idx;
    lru_attach_front(idx);

    ++live_entries_;
    bytes_used_ += incoming_value_bytes + entry_overhead_bytes();

    evict_while_needed(idx);

    // Could not fit even after evicting everything else.
    if (bytes_used_ > capacity_bytes_) {
        erase(key);
        return false;
    }

    return true;
}

std::size_t PraxisCache::batch_put(const std::vector<KVPair>& items) {
    std::size_t ok = 0;
    for (const auto& [k, v] : items) {
        // Copy each input value once into put() value parameter.
        if (put(k, v)) {
            ++ok;
        }
    }
    return ok;
}

std::vector<std::optional<PraxisCache::Value>> PraxisCache::batch_get(const std::vector<Key>& keys) {
    std::vector<std::optional<Value>> out;
    out.reserve(keys.size());

    for (Key k : keys) {
        out.push_back(get(k));
    }
    return out;
}

bool PraxisCache::erase(Key key) {
    const auto it = index_by_key_.find(key);
    if (it == index_by_key_.end()) {
        return false;
    }

    const std::size_t idx = it->second;
    Entry& e = entries_[idx];

    index_by_key_.erase(it);
    lru_detach(idx);

    bytes_used_ -= (e.value.size() + entry_overhead_bytes());
    --live_entries_;

    free_slot(idx);
    return true;
}

void PraxisCache::clear() {
    index_by_key_.clear();
    entries_.clear();
    free_list_.clear();

    head_ = npos;
    tail_ = npos;

    live_entries_ = 0;
    bytes_used_ = 0;
    hits_ = 0;
    misses_ = 0;
    evictions_ = 0;
}

} // namespace praxis