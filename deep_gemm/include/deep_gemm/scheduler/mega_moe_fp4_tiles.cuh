#pragma once

#include <cstdint>

namespace deep_gemm::sched {

// One plan is captured per geometry. A routed plan publishes a fresh decision
// from dispatch counts on each replay, before either L1 grid touches its queue.
enum class Fp4L1Grid { Single, Wide, Compact, FixedCompact };

struct Fp4L1Rows {
    static constexpr uint32_t kCompact = 128;
    static constexpr uint32_t kWide = 2 * kCompact;
    static constexpr uint32_t kTail = 32;  // One atom per M warp.

    // Each warp in the standalone selector handles a destination rank.
    // The final dispatch CTA can poll at most one warp of source ranks.
    static constexpr int kSelectorThreads = 256;
    static constexpr int kWarpSize = 32;
#if defined(__HGGC__)
    __host__ __device__
#endif
    static constexpr bool select_in_dispatch(int ranks) {
        return ranks > kSelectorThreads / kWarpSize && ranks <= kWarpSize;
    }

    uint32_t compact = 0, wide = 0;

#if defined(__HGGC__)
    __host__ __device__
#endif
    constexpr void add(uint32_t rows) {
        compact += rows / kCompact + (rows % kCompact != 0);
        wide += rows / kWide + (rows % kWide != 0);
    }

#if defined(__HGGC__)
    __host__ __device__
#endif
    constexpr bool prefer_compact() const {
        // Reserve 10% for extra queue tickets and the shorter K pipeline.
        return 10ull * compact * kCompact < 9ull * wide * kWide;
    }

    // A short final ticket remains in the copy queue. The preceding
    // compute ticket consumes both inputs and publishes both outputs.
    enum class Work { Independent, Pair, Covered };
#if defined(__HGGC__)
    __host__ __device__
#endif
    static constexpr Work work(uint32_t block, uint32_t rows) {
        const uint32_t left = rows - block * kCompact;
        if (block != 0 && left <= kTail) return Work::Covered;
        if (left > kCompact && left <= kCompact + kTail) return Work::Pair;
        return Work::Independent;
    }
};

}  // namespace deep_gemm::sched
