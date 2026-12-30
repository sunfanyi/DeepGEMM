#pragma once

#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/scheduler/mega_moe_fp4_tiles.cuh>

namespace deep_gemm {

// The last dispatch CTA releases all destination counts before notifying
// any peer. The staging bank stays live until scatter joins the EP group.
// Generation two must reset stale copy and scale tags even on empty input.
template <uint32_t Ranks, bool FixedL1 = false>
__device__ __forceinline__ void select_fp4_grid(layout::MegaMoESignals* signals, layout::SymBuffer<> peers,
                                       const uint32_t* even, const uint32_t* odd, uint32_t groups, uint32_t generation) {
    bool cost_tails = false;
    bool exchange_scores = false;
    static_assert(sched::Fp4L1Rows::select_in_dispatch(Ranks));
    {
        // Gather hints from the same volatile loads that observe the release.
        __shared__ uint32_t hints;
        if (threadIdx.x < 32) {
            uint32_t tag = 0;
            if (threadIdx.x < Ranks && generation) {
                const volatile uint32_t* arrivals = signals->dispatch_arrivals;
                do { tag = arrivals[threadIdx.x]; }
                while ((tag & kFusedRoundGenerationLimit) != generation);
            }
            const auto wide = __ballot_sync(0xffffffffu, threadIdx.x >= Ranks || (tag & comm::kWideVote));
            const auto second = __ballot_sync(0xffffffffu, threadIdx.x >= Ranks || (tag & comm::kSecondBoundary));
            const bool first = __ballot_sync(0xffffffffu, threadIdx.x >= Ranks ||
                (tag & (comm::kFirstBoundary | comm::kSecondBoundary)) == comm::kFirstBoundary) == 0xffffffffu;
            // A wrapped generation can match a retired auxiliary tag.
            // Use exact counts on that round whenever the primary vote
            // alone cannot decide. The reset is ordered before scatter.
            uint32_t moment = generation == 2u ? 1u : 0u;
            const bool maybe_empty = (__ballot_sync(0xffffffffu, threadIdx.x >= Ranks || (tag >> 29) == 7) == 0xffffffffu);
            const bool maybe_light = (__ballot_sync(0xffffffffu, threadIdx.x >= Ranks || (tag >> 29) == 5) == 0xffffffffu);
            bool light = false;
            bool empty = false;
            if (generation != 2u && second == 0xffffffffu && (wide != 0xffffffffu || maybe_empty || maybe_light)) {
                if (threadIdx.x < Ranks) {
                    const volatile uint32_t* arrivals = signals->dispatch_arrivals;
                    uint32_t extra;
                    do { extra = arrivals[Ranks + threadIdx.x]; }
                    while ((extra & kFusedRoundGenerationLimit) != generation);
                    moment = (tag >> 29) | ((extra >> 27) << 3);
                }
                light = (__ballot_sync(0xffffffffu, threadIdx.x >= Ranks || moment == comm::kLight) == 0xffffffffu);
                empty = (__ballot_sync(0xffffffffu, threadIdx.x >= Ranks || moment == comm::kEmpty) == 0xffffffffu);
                #pragma unroll
                for (int i = 16; i; i >>= 1)
                    moment += __shfl_down_sync(0xffffffffu, moment, i);
            }
            if (!threadIdx.x) {
                const bool balanced = second == 0xffffffffu && moment % comm::kModulus == 0;
                hints = light ? 2u : ((wide == 0xffffffffu || balanced ? comm::kWideVote : 0) |
                        (second == 0xffffffffu ? comm::kSecondBoundary : 0) | uint32_t(empty));
                if (first) hints |= comm::kFirstBoundary;
            }
        }
        __syncthreads();
        if (hints == 2u) {
            if (!threadIdx.x) __stbl(&signals->fp4_compact_l1, 1u);
            return;
        }
        if (hints & comm::kWideVote) {
            if (!threadIdx.x) __stbl(&signals->fp4_compact_l1, (hints & 1u) ? comm::kEmptyGrid : 0u);
            return;
        }
        cost_tails = hints & comm::kSecondBoundary;
        exchange_scores = hints & (comm::kFirstBoundary | comm::kSecondBoundary);
    }
    // Preserve the arrival protocol and exact empty-grid decision above.
    // A single grid treats both nonempty scores identically.
    if constexpr (FixedL1) {
        if (!threadIdx.x) __stbl(&signals->fp4_compact_l1, 0u);
        return;
    }
    auto account = [&](sched::Fp4L1Rows& tiles, uint32_t rows) {
        if (!cost_tails) {
            tiles.add(rows);
            return;
        }
        using Row = sched::Fp4L1Rows;
        constexpr auto group = Row::kWide / 4;
        const auto cm = rows / Row::kCompact + (rows % Row::kCompact != 0);
        const auto wm = rows / Row::kWide + (rows % Row::kWide != 0);
        const auto tail = rows % Row::kCompact;
        const auto paired = rows > Row::kCompact && tail && tail <= Row::kTail;
        // Charge full panels equally. Credit one unit per clipped group
        // on wide and two for a shared B panel on a compact pair.
        tiles.compact += 8 * cm - 2 * paired;
        tiles.wide += 12 * wm + rows / group + (rows % group != 0);
    };
    const auto* bank = (generation & 1u) ? odd : even;
    __shared__ uint32_t compact[Ranks], wide[Ranks];
    const uint32_t lane = threadIdx.x % 32;
    // A unanimous boundary implies every sender runs this selector with
    // the same cost model. With more experts than the maximum TopK, the
    // capacity clamp cannot move a sender below its advertised boundary.
    if (exchange_scores && generation != 2u && groups * Ranks > 32u) {
        static_assert(Ranks <= sizeof(signals->fp4_l1_scores) / sizeof(uint32_t));
        static_assert(layout::MegaMoESignals::kNumMaxExperts <= 2048);
        if (threadIdx.x < 32) {
            sched::Fp4L1Rows local;
            for (uint32_t expert = lane; expert < groups; expert += 32) {
                uint32_t rows = 0;
                #pragma unroll
                for (uint32_t sender = 0; sender < Ranks; ++sender)
                    rows += __ldbl(bank + sender * groups + expert);
                account(local, rows);
            }
            #pragma unroll
            for (int step = 16; step; step >>= 1) {
                local.compact += __shfl_down_sync(0xffffffffu, local.compact, step);
                local.wide += __shfl_down_sync(0xffffffffu, local.wide, step);
            }
            // Fewer than 384*2048 routes and at most 128 experts per owner
            // bound the two scores by 50176 and 50816. Zero marks a free slot.
            const uint32_t score = __shfl_sync(0xffffffffu, (local.compact << 16) | local.wide, 0);
            auto* slots = signals->fp4_l1_scores;
            if (lane < Ranks)
                __stbl(peers.map(slots, lane) + peers.rank_idx, score + 1u);
            __syncwarp();
            if (lane < Ranks) {
                uint32_t value;
                do { value = tix::ld_ready_flag_uncached(slots + lane); } while (!value);
                // The scatter join retires all readers before the next publication.
                __stbl(slots + lane, 0u);
                compact[lane] = (value - 1u) >> 16;
                wide[lane] = (value - 1u) & 0xffffu;
            }
        }
    } else if (groups % 4 == 0 && groups <= 64 && Ranks > blockDim.x / 32) {
        // Pack two destination ranks into one warp when a half warp
        // covers all expert counters. Issue the remote loads concurrently.
        const uint32_t column = threadIdx.x & 15u;
        const uint32_t stride = groups / 4;
        for (uint32_t first = 0; first < Ranks; first += blockDim.x / 16) {
            const uint32_t owner = first + threadIdx.x / 16;
            sched::Fp4L1Rows tiles;
            if (owner < Ranks && column < stride) {
                const auto* counts = reinterpret_cast<const uint4*>(peers.map(bank, owner));
                uint4 v{};
                #pragma unroll
                for (uint32_t sender = 0; sender < Ranks; ++sender) {
                    const auto x = __ldbl(counts + sender * stride + column);
                    v.x += x.x;
                    v.y += x.y;
                    v.z += x.z;
                    v.w += x.w;
                }
                account(tiles, v.x);
                account(tiles, v.y);
                account(tiles, v.z);
                account(tiles, v.w);
            }
            #pragma unroll
            for (int step = 8; step; step >>= 1) {
                tiles.compact += __shfl_down_sync(0xffffffffu, tiles.compact, step);
                tiles.wide += __shfl_down_sync(0xffffffffu, tiles.wide, step);
            }
            if (!column && owner < Ranks) {
                compact[owner] = tiles.compact;
                wide[owner] = tiles.wide;
            }
        }
    } else {
        for (uint32_t owner = threadIdx.x / 32; owner < Ranks; owner += blockDim.x / 32) {
            const auto* counts = peers.map(bank, owner);
            sched::Fp4L1Rows tiles;
            if (groups % 4 == 0) {
                const uint32_t stride = groups / 4;
                for (uint32_t e = lane; e < stride; e += 32) {
                    uint4 v{};
                    #pragma unroll
                    for (uint32_t sender = 0; sender < Ranks; ++sender) {
                        const auto x = __ldbl(reinterpret_cast<const uint4*>(counts) + sender * stride + e);
                        v.x += x.x;
                        v.y += x.y;
                        v.z += x.z;
                        v.w += x.w;
                    }
                    account(tiles, v.x);
                    account(tiles, v.y);
                    account(tiles, v.z);
                    account(tiles, v.w);
                }
            } else {
                for (uint32_t expert = lane; expert < groups; expert += 32) {
                    uint32_t rows = 0;
                    for (uint32_t sender = 0; sender < Ranks; ++sender)
                        rows += __ldbl(counts + sender * groups + expert);
                    account(tiles, rows);
                }
            }
            #pragma unroll
            for (int step = 16; step; step >>= 1) {
                tiles.compact += __shfl_down_sync(0xffffffffu, tiles.compact, step);
                tiles.wide += __shfl_down_sync(0xffffffffu, tiles.wide, step);
            }
            if (lane == 0) {
                compact[owner] = tiles.compact;
                wide[owner] = tiles.wide;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        sched::Fp4L1Rows peak;
        for (uint32_t owner = lane; owner < Ranks; owner += 32) {
            peak.compact = max(peak.compact, compact[owner]);
            peak.wide = max(peak.wide, wide[owner]);
        }
        #pragma unroll
        for (int step = 16; step; step >>= 1) {
            peak.compact = max(peak.compact, __shfl_down_sync(0xffffffffu, peak.compact, step));
            peak.wide = max(peak.wide, __shfl_down_sync(0xffffffffu, peak.wide, step));
        }
        if (lane == 0)
            __stbl(&signals->fp4_compact_l1, uint32_t(cost_tails ? 20ull * peak.compact < 19ull * peak.wide : peak.prefer_compact()));
    }
}

}  // namespace deep_gemm
