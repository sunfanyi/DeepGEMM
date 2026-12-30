#pragma once

#ifndef DG_MEGAMOE_OWNER_MODE
#define DG_MEGAMOE_OWNER_MODE 0
#endif

#ifndef DG_MEGAMOE_SPLIT_SYNC
#define DG_MEGAMOE_SPLIT_SYNC 0
#endif

#include <cstdint>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/mega_moe_fp4_tiles.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/tix/ld_st.cuh>

namespace deep_gemm::comm {

// A rank with a second-boundary load can vote to skip remote count reads.
// Arrival generations occupy 27 bits. Scatter notifications use a different slot.
constexpr uint32_t kWideVote = kFusedRoundGenerationLimit + 1;
constexpr uint32_t kSecondBoundary = kWideVote << 1;
// No fingerprint is sent at the first boundary, so bit 29 can advertise participation.
constexpr uint32_t kFirstBoundary = kSecondBoundary << 1;
// Only an exact zero count can issue kEmpty. Regular fingerprints
// occupy [0, kModulus), so neither shortcut can be a hash collision.
constexpr uint32_t kModulus = 251u;
constexpr uint32_t kLight = 253u;
constexpr uint32_t kEmpty = 255u;
constexpr uint32_t kUnselectedGrid = 2u;
constexpr uint32_t kEmptyGrid = 3u;
static_assert(kSecondBoundary < kPreprocessMetadataReadyBit);

template <uint32_t Ranks, uint32_t Experts, bool FixedL1>
__device__ __forceinline__ uint32_t sender_hint(
        uint32_t* counts, uint32_t routes, uint32_t& residue) {
    constexpr uint32_t groups = Experts / Ranks;
    const uint32_t expected = routes / groups;
    constexpr uint32_t wide = sched::Fp4L1Rows::kWide;
    if (expected < wide)
        return !FixedL1 && expected >= sched::Fp4L1Rows::kCompact ? kFirstBoundary : 0;
    if (expected >= wide + wide / 2) return 0;
    const uint32_t lane = threadIdx.x % 32;
    const uint32_t warp = threadIdx.x / 32;
    __shared__ uint32_t peaks[32], sums[32], moments[32], vote, summary;
    uint32_t peak = 0, sum = 0, moment = 0;
    const auto accumulate = [&](uint32_t e, uint32_t value) __attribute__((always_inline)) {
        peak = max(peak, value % wide);
        sum += value;
        // The sum of these linear fingerprints vanishes modulo the prime
        // for an exactly balanced wide panel, independent of the senders.
        const uint32_t coeff = ((e * 2654435761u) ^ (e * 2246822519u >> 11)) >> 24;
        moment += coeff * (value + kModulus - wide / Ranks);
    };
    // Only the last CTA accesses these retired slots. Each thread clears its
    // own vector after reading, leaving the staging counts for L1 untouched.
    auto* vectors = reinterpret_cast<uint4*>(counts);
    for (uint32_t part = threadIdx.x; part < Experts / 4; part += blockDim.x) {
        const auto x = __ldbl(vectors + part);
        vectors[part] = make_uint4(0, 0, 0, 0);
        accumulate(part * 4, x.x);
        accumulate(part * 4 + 1, x.y);
        accumulate(part * 4 + 2, x.z);
        accumulate(part * 4 + 3, x.w);
    }
    if constexpr (Experts % 4 != 0) {
        const uint32_t e = (Experts / 4) * 4 + threadIdx.x;
        if (e < Experts) {
            auto value = __ldbl(counts + e);
            counts[e] = 0u;
            accumulate(e, value);
        }
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        peak = max(peak, __shfl_down_sync(0xffffffffu, peak, delta));
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
        moment += __shfl_down_sync(0xffffffffu, moment, delta);
    }
    if (lane == 0) {
        peaks[warp] = peak;
        sums[warp] = sum;
        moments[warp] = moment;
    }
    __syncthreads();
    if (warp == 0) {
        peak = lane < blockDim.x / 32 ? peaks[lane] : 0;
        sum = lane < blockDim.x / 32 ? sums[lane] : 0;
        moment = lane < blockDim.x / 32 ? moments[lane] : 0;
        #pragma unroll
        for (int delta = 16; delta; delta >>= 1) {
            peak = max(peak, __shfl_down_sync(0xffffffffu, peak, delta));
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
            moment += __shfl_down_sync(0xffffffffu, moment, delta);
        }
        // Complete wide panels add no tail. Bound each source remainder separately.
        // For masked inputs apply a conservative slack cutoff on effective mass.
        // A fingerprint collision can select a slower tile, but cannot
        // produce the exact empty marker. Only an exact count can do that.
        // A quarter of a compact panel leaves room for routing variance.
        // Limit peak fan-in so a small active set cannot force compact.
        const bool light = sum > 0 && 8ull * sum <= 3ull * groups * wide &&
                           peak * Ranks <= 2 * wide;
        if (!lane) summary = sum == 0 ? kEmpty : light ? kLight : moment % kModulus;
        if (!lane) vote = peak <= wide / Ranks || (16ull * sum >= 9ull * groups * wide &&
                10ull * sum <= 9ull * groups * wide);
    }
    __syncthreads();
    residue = summary;
    return kSecondBoundary | (summary << 29) | (vote ? kWideVote : 0);
}

__device__ __forceinline__ uint32_t resolve_fused_round_generation(
    const volatile layout::MegaMoESignals& signals) {
    // Stream order makes one cached load enough to read Quant's generation.
    return signals.preprocess_ready[0] & ~kPreprocessMetadataReadyBit;
}

// Tags contain a generation and three stripe bits; accept a completed stripe
// only from this generation. The caller controls producer warps and async joins.
__device__ __forceinline__ void wait_copy_stripe(
        const volatile uint32_t* flags, uint32_t generation, uint32_t stripe) {
    const uint32_t tagged_ready = (generation << 3) | stripe;
    constexpr uint32_t kLastStripe = 7u;
    while (tix::ld_ready_flag_uncached(flags) - tagged_ready > kLastStripe - stripe) { }
}

__device__ __forceinline__ void grid_sync(
        layout::MegaMoESignals& signals,
        uint32_t num_blocks, uint32_t block_idx, uint32_t thread_idx) {
    constexpr uint32_t kFinishTag = 0x80000000u;
    __syncthreads();
    if (thread_idx == 0) {
        auto* counter = &signals.grid_sync_count;
        const uint32_t old_value = tix::atomic_add_rel(
            counter, block_idx == 0 ? kFinishTag - (num_blocks - 1) : 1);
        uint32_t new_value;
        do {
            new_value = tix::ld_acq(counter);
        } while (((new_value ^ old_value) & kFinishTag) == 0);
    }
    __syncthreads();
}

// Call after all local writers have released their stores.
template <uint32_t kWorldSize>
__device__ __forceinline__ void rank_arrive(
        const layout::SymBuffer<kWorldSize>& sym_buffer,
        uint32_t* arrivals, uint32_t notification) {
    if (threadIdx.x < kWorldSize)
        __stbl(sym_buffer.map(arrivals, threadIdx.x) + sym_buffer.rank_idx, notification);
}

// All CTA threads participate; writer_warp identifies the warps that published
// payload, scales or route counts. The last CTA notifies peers after every release.
template <uint32_t kWorldSize, uint32_t kNumExperts, bool Fp4, bool FixedL1>
__device__ __forceinline__ bool pre_dispatch_release(
        layout::MegaMoESignals& signals, const layout::SymBuffer<>& sym_buffer,
        uint32_t generation, bool writer_warp, uint32_t routes) {
    __shared__ uint32_t last_cta;
    __syncwarp();
    if ((threadIdx.x & 31u) == 0 && writer_warp)
        __ppu_threadfence_system_uncache();
    __syncthreads();

    if (threadIdx.x == 0) {
        const uint32_t ticket = atomicInc(signals.dispatch_retire + (generation & 1u), gridDim.x - 1);
        last_cta = ticket == gridDim.x - 1;
        if (last_cta) {
            if constexpr (Fp4 && sched::Fp4L1Rows::select_in_dispatch(kWorldSize))
                __stbl(&signals.fp4_compact_l1, kUnselectedGrid);
            __stbl(signals.preprocess_ready, generation);
        }
    }
    __syncthreads();
    if (last_cta) {
        // Clear slot counters before reusing this parity.
        auto* counts = signals.dispatch_counts[generation & 1u];
        uint32_t arrival = generation;
        if constexpr (Fp4 && sched::Fp4L1Rows::select_in_dispatch(kWorldSize)) {
            static_assert(kWorldSize * 2 <= layout::kNumMaxRanks);
            uint32_t residue = 0;
            arrival |= sender_hint<kWorldSize, kNumExperts, FixedL1>(counts, routes, residue);
            // A rank can skip the second boundary for an entire generation
            // cycle. Refresh every auxiliary slot on wrap, even if unused.
            // Receivers ignore these optional hints on generation two.
            if (((arrival & kSecondBoundary) || generation == 2u) && threadIdx.x < kWorldSize)
                __stbl(sym_buffer.map(signals.dispatch_arrivals, threadIdx.x) +
                           kWorldSize + sym_buffer.rank_idx, generation | ((residue >> 3) << 27));
        }
        if (!(arrival & kSecondBoundary)) {
            for (uint32_t expert = threadIdx.x; expert < kNumExperts; expert += blockDim.x)
                counts[expert] = 0u;
        }
        if (threadIdx.x < kWorldSize)
            __stbl(sym_buffer.map(signals.dispatch_arrivals, threadIdx.x) + sym_buffer.rank_idx, arrival);
    }
    return last_cta != 0;
}

// Each rank owns one slot. All threads in the CTA participate in the wait.
template <uint32_t kWorldSize, bool kWithWriterMask = false>
__device__ __forceinline__ void rank_barrier(
        const volatile uint32_t* arrivals, uint32_t generation,
        uint32_t* writer_mask = nullptr) {
    uint32_t observed = 0;
    if (threadIdx.x < kWorldSize && generation != 0) {
        do {
            if constexpr (kWithWriterMask) {
                observed = tix::ld_ready_flag_uncached(arrivals + threadIdx.x);
            } else {
                observed = arrivals[threadIdx.x];
                if constexpr (sched::Fp4L1Rows::select_in_dispatch(kWorldSize)) observed &= kFusedRoundGenerationLimit;
            }
        } while ((kWithWriterMask ? observed >> 1 : observed) != generation);
    }
    if constexpr (kWithWriterMask) {
        if (threadIdx.x < 64) {
            const uint32_t mask = __ballot_sync(0xffffffffu,
                threadIdx.x >= kWorldSize || (observed & 1u));
            if ((threadIdx.x & 31u) == 0)
                writer_mask[threadIdx.x / 32] = mask;
        }
    }
    __syncthreads();
}

// Release all local P2P stores before notifying every peer.
template <uint32_t kWorldSize>
__device__ __forceinline__ void scatter_release(
        layout::MegaMoESignals& signals,
        const layout::SymBuffer<kWorldSize>& sym_buffer,
        uint32_t num_blocks, uint32_t block_idx, uint32_t thread_idx,
        uint32_t generation, bool bulk_writer) {
    // PPU fences drain only the calling warp; each warp leader releases its stores.
    // The following grid sync joins these releases before peer notification.
    __syncwarp();
    if ((thread_idx & 31u) == 0) {
        __ppu_threadfence_system_uncache();
    }

    grid_sync(
        signals, num_blocks, block_idx, thread_idx);

    if (block_idx == 0) {
        const uint32_t notification = (generation << 1) | uint32_t(bulk_writer);
        rank_arrive(sym_buffer, signals.scatter_arrivals, notification);
    }
}

}  // namespace deep_gemm::comm
