#pragma once
// Intentionally empty.
//
// LRU is implemented directly inside PraxisCache using index-based links
// in contiguous Entry storage. This keeps pointer chasing low and avoids
// extra heap allocations.
