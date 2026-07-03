#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <limits>
#include <string>

#include "praxiscache/cache.hpp"

namespace py = pybind11;

using Cache = praxis::PraxisCache;
using Key = Cache::Key;
using Value = Cache::Value;
using KVPair = Cache::KVPair;

static Value bytes_to_value(const py::bytes& data) {
    std::string raw = data;
    return Value(raw.begin(), raw.end());
}

static py::object value_to_py(const std::optional<Value>& value) {
    if (!value) {
        return py::none();
    }
    return py::bytes(reinterpret_cast<const char*>(value->data()), value->size());
}

PYBIND11_MODULE(_praxis, m) {
    m.doc() = "Praxis in-memory KV cache (C++ core bindings)";

    py::class_<Cache::Stats>(m, "Stats")
        .def_readonly("entries", &Cache::Stats::entries)
        .def_readonly("bytes_used", &Cache::Stats::bytes_used)
        .def_readonly("capacity_bytes", &Cache::Stats::capacity_bytes)
        .def_readonly("capacity_entries", &Cache::Stats::capacity_entries)
        .def_readonly("hits", &Cache::Stats::hits)
        .def_readonly("misses", &Cache::Stats::misses)
        .def_readonly("evictions", &Cache::Stats::evictions)
        .def("__repr__", [](const Cache::Stats& s) {
            return "<Stats entries=" + std::to_string(s.entries) +
                   " bytes_used=" + std::to_string(s.bytes_used) +
                   " hits=" + std::to_string(s.hits) +
                   " misses=" + std::to_string(s.misses) + ">";
        });

    py::class_<Cache>(m, "PraxisCache")
        .def(py::init<std::size_t, std::size_t>(),
             py::arg("capacity_bytes"),
             py::arg("capacity_entries") = std::numeric_limits<std::size_t>::max())
        .def(
            "get",
            [](Cache& self, Key key) -> py::object {
                return value_to_py(self.get(key));
            },
            py::arg("key"),
            "Return cached value for key, or None on miss.")
        .def(
            "put",
            [](Cache& self, Key key, const py::bytes& value) {
                return self.put(key, bytes_to_value(value));
            },
            py::arg("key"),
            py::arg("value"),
            "Insert or update key. Returns False if value cannot fit.")
        .def(
            "batch_put",
            [](Cache& self, const std::vector<std::pair<Key, py::bytes>>& items) {
                std::vector<KVPair> pairs;
                pairs.reserve(items.size());
                for (const auto& [key, value] : items) {
                    pairs.emplace_back(key, bytes_to_value(value));
                }
                return self.batch_put(pairs);
            },
            py::arg("items"),
            "Insert multiple (key, value) pairs. Returns count of successful writes.")
        .def(
            "batch_get",
            [](Cache& self, const std::vector<Key>& keys) {
                auto results = self.batch_get(keys);
                py::list out;
                for (const auto& value : results) {
                    out.append(value_to_py(value));
                }
                return out;
            },
            py::arg("keys"),
            "Fetch multiple keys. Result aligns with input; misses are None.")
        .def("stats", &Cache::stats, "Return a snapshot of cache statistics.")
        .def("memory_usage", &Cache::memory_used_bytes,
             "Return approximate bytes used by live entries.");
}
