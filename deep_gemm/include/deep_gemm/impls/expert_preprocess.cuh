#pragma once

#include <cstdint>
#include <deep_gemm/scheduler/mega_moe_fp4_tiles.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <cute/algorithm/tuple_algorithms.hpp>
#include <cute/numeric/math.hpp>
#include <deep_gemm/layout/dispatch_layout.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/common/math.cuh>

namespace deep_gemm {

struct Fp4PanelOffsets {
    uint32_t copy;
    uint32_t compute;
};

__device__ __forceinline__ Fp4PanelOffsets paired_panel_offsets(
    uint32_t lane, uint32_t panels, uint32_t rows, uint32_t first) {
    using Rows = sched::Fp4L1Rows;
    const bool paired = panels > 1 && Rows::work(panels - 1, rows) == Rows::Work::Covered;
    const uint32_t pairs = __ballot_sync(0xffffffffu, paired);
    if (!pairs) return {first, first};
    const uint32_t regular = __ballot_sync(0xffffffffu, panels && !paired);
    const uint32_t prior = pairs & ((1u << lane) - 1u);
    const Fp4PanelOffsets linear{first, first - __popc(prior)};
    if (!regular) return linear;
    const uint32_t tail = rows % Rows::kCompact;
    const uint32_t half = __ballot_sync(0xffffffffu,
        !paired && tail && tail <= Rows::kCompact / 2);
    // A one-hot bit later in the mask dominates all earlier bits. If the
    // last occupied lane is already a light tail, keep the original order.
    const uint32_t cheap = half ? half : regular;
    if (cheap > ((regular ^ cheap) | pairs)) return linear;
    const uint32_t pivot = uint32_t(__ffs(cheap) - 1);
    const uint32_t span = __shfl_sync(0xffffffffu, panels, pivot);
    const uint32_t end = __shfl_sync(0xffffffffu, first + panels, 31);
    const uint32_t copy = lane == pivot ? end - span : first - (lane > pivot ? span : 0u);
    return {copy, copy - __popc(lane == pivot ? pairs : prior)};
}

// CTA0 builds and publishes rank prefixes and expert layouts for copy and compute.
template <uint32_t BlockM, uint32_t NumRanks, uint32_t NumLocalExperts,
          uint32_t NumThreads, bool ReshapeSfa, bool PairFirst, class SchedulerArguments>
__device__ __forceinline__ void prepare_expert_metadata(
    const SchedulerArguments& sched, layout::MegaMoESignals* signals,
    uint32_t generation, uint32_t* smem_workspace,
    const uint32_t* __restrict__ local_pushed_counts,
    uint32_t num_compute_ctas = 0) {

    const auto* arrival_slots = signals->dispatch_arrivals;
    auto* __restrict__ copy_grouped_layout = sched.copy_grouped_layout;
    auto* __restrict__ expert_rank_prefix = const_cast<uint32_t*>(sched.expert_rank_prefix);
    auto* __restrict__ expert_base = sched.expert_base;
    auto* __restrict__ masked_m = reinterpret_cast<uint32_t*>(sched.grouped_layout);
    auto* cumulative_local_expert_recv_stats = sched.cumulative_local_expert_recv_stats;
    auto* sfa_ready_flags = signals->preprocess_ready + 1;

    // Generation tags avoid clearing every round. Reset all allocation aliases
    // before the first metadata publication, including FP4's K-partition flags.
    if (generation == 2u) {
        const uint32_t num_copy_ready_flags = sched.staging.tokens / (16 * sizeof(uint32_t));
        for (uint32_t i = threadIdx.x; i < num_copy_ready_flags; i += NumThreads)
            __stbl(const_cast<uint32_t*>(sched.copy_ready_flags + i), 0u);
        constexpr uint32_t kNumPreprocessReadyFlags =
            layout::MegaMoESignals::kNumMaxExperts * FusedSfaPartitionLayout::kNumPartitions;
        for (uint32_t i = threadIdx.x; i < kNumPreprocessReadyFlags; i += NumThreads)
            __stbl(sfa_ready_flags + i, 0u);
    }

    constexpr uint32_t total_pairs = NumLocalExperts * NumRanks;
    constexpr uint32_t kSfaPartitions = FusedSfaPartitionLayout::kNumPartitions;
    uint32_t* pair_counts = smem_workspace;
    uint32_t* expert_m_blocks = pair_counts + total_pairs;
    uint32_t* expert_block_offsets = expert_m_blocks + NumLocalExperts;
    uint32_t* expert_row_offsets = expert_block_offsets + NumLocalExperts;
    uint32_t* expert_counts = expert_row_offsets + NumLocalExperts;

    if constexpr (!DG_MEGAMOE_SPLIT_SYNC)
        comm::rank_barrier<NumRanks>(arrival_slots, generation);
    else
        __syncthreads();

    // Small groups scan independent experts. Keep all lanes participating in shuffles.
    constexpr unsigned width = 16;
    static_assert(NumThreads % 32 == 0 && width <= 32 && (width & (width - 1)) == 0);
    constexpr uint32_t group_count = NumThreads / width;
    constexpr uint32_t items = (NumRanks + width - 1) / width;
    const uint32_t lane = threadIdx.x % width;

    #pragma unroll
    for (uint32_t base = 0; base < NumLocalExperts; base += group_count) {
        const uint32_t expert = base + threadIdx.x / width;
        const uint32_t src = lane * items;
        uint32_t prefix[items];
        uint32_t local = 0;
        #pragma unroll
        for (uint32_t j = 0; j < items; ++j) {
            if (expert < NumLocalExperts && src + j < NumRanks)
                local += __ldbl(local_pushed_counts + uint64_t(src + j) * NumLocalExperts + expert);
            prefix[j] = local;
        }
        uint32_t inclusive = local;
        #pragma unroll
        for (uint32_t delta = 1; delta < width; delta *= 2) {
            const auto prev = __shfl_up_sync(0xffffffffu, inclusive, delta);
            if (lane >= delta) inclusive += prev;
        }
        if (expert < NumLocalExperts) {
            #pragma unroll
            for (uint32_t j = 0; j < items; ++j)
                if (src + j < NumRanks)
                    expert_rank_prefix[uint64_t(expert) * NumRanks + src + j] =
                        inclusive - local + prefix[j];
            if (lane == width - 1) {
                masked_m[expert] = inclusive;
                expert_counts[expert] = inclusive;
                expert_m_blocks[expert] = inclusive / BlockM + (inclusive % BlockM != 0);
                if (cumulative_local_expert_recv_stats != nullptr)
                    atomicAdd(cumulative_local_expert_recv_stats + expert, static_cast<int32_t>(inclusive));
            }
        }
    }
    __syncthreads();
    uint32_t& share_rows = smem_workspace[0];
    // Scan experts a warp at a time, keeping both block and row offsets.
    if (threadIdx.x < 32) {
        uint32_t lane = threadIdx.x;
        uint32_t block_prefix = 0;
        uint32_t row_prefix = 0;
        uint32_t max_rows = 0;
        for (uint32_t base = 0; base < NumLocalExperts; base += 32) {
            uint32_t e = base + lane;
            uint32_t blocks = (e < NumLocalExperts)
                ? expert_m_blocks[e] : 0u;
            uint32_t rows = (e < NumLocalExperts)
                ? expert_counts[e] : 0u;
            if constexpr (ReshapeSfa) max_rows = max(max_rows, rows);
            uint32_t block_scan = blocks;
            uint32_t row_scan = rows;
            #pragma unroll
            for (uint32_t offset = 1; offset < 32; offset <<= 1) {
                uint32_t prior_blocks = __shfl_up_sync(0xffffffff, block_scan, offset);
                uint32_t prior_rows = __shfl_up_sync(0xffffffff, row_scan, offset);
                if (lane >= offset) {
                    block_scan += prior_blocks;
                    row_scan += prior_rows;
                }
            }
            uint32_t first = block_scan - blocks;
            if constexpr (PairFirst) {
                static_assert(ReshapeSfa && NumLocalExperts <= 32 && BlockM == deep_gemm::sched::Fp4L1Rows::kCompact);
                first = paired_panel_offsets(lane, blocks, rows, first).copy;
            }
            if (e < NumLocalExperts) {
                expert_block_offsets[e] = block_prefix + first;
                expert_row_offsets[e] = row_prefix + row_scan - rows;
            }
            block_prefix += __shfl_sync(0xffffffff, block_scan, 31);
            row_prefix += __shfl_sync(0xffffffff, row_scan, 31);
        }
        const bool multiple_m_blocks = block_prefix > NumLocalExperts;
        if (ReshapeSfa && multiple_m_blocks) {
            #pragma unroll
            for (uint32_t delta = 16; delta > 0; delta >>= 1)
                max_rows = max(max_rows, __shfl_down_sync(0xffffffffu, max_rows, delta));
        }
        if (lane == 0) {
            // Share rows only when a K partition exceeds twice the ideal work per CTA.
            share_rows = ReshapeSfa && multiple_m_blocks &&
                uint64_t(max_rows) * num_compute_ctas > uint64_t(2) * kSfaPartitions * row_prefix;
            copy_grouped_layout[0] = block_prefix;
            if constexpr (ReshapeSfa) copy_grouped_layout[2] = share_rows;
        }
    }
    __syncthreads();

    if (ReshapeSfa && share_rows) {
        // The last completed row chunk brings the first partition tag to generation.
        for (uint32_t work = threadIdx.x; work < NumLocalExperts * kSfaPartitions; work += NumThreads)
            __stbl(sfa_ready_flags + work, generation - expert_m_blocks[work / kSfaPartitions]);
    }

    for (uint32_t e = threadIdx.x; e < NumLocalExperts;
         e += NumThreads) {
        // Entry: expert, token count, first M-block, first row.
        uint4 entry = {e, expert_counts[e], expert_block_offsets[e], expert_row_offsets[e]};
        expert_base[e] = entry.w;
        if (e + 1 == NumLocalExperts)
            expert_base[NumLocalExperts] = entry.w + entry.y;
        for (uint32_t mb = 0; mb < expert_m_blocks[e]; ++mb)
            reinterpret_cast<uint4*>(copy_grouped_layout + 4)[entry.z + mb] = entry;
    }

    // FP4 compute CTAs consume a shared tile queue; INT8 traverses expert rows.
    if constexpr (ReshapeSfa)
        if (threadIdx.x == 0) copy_grouped_layout[1] = 0;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        __stbl(signals->preprocess_ready, kPreprocessMetadataReadyBit | generation);
}

// Put each expert's scales in GEMM order after metadata is ready.
template <uint32_t NumRanks, uint32_t TopK, uint32_t SourceCapacity,
          uint32_t Hidden, uint32_t NumThreads, bool WholeK = false, uint32_t ChunkRows = 0>
__device__ __forceinline__ void reshape_sfa(
    const uint16_t* __restrict__ staging,
    const uint32_t* __restrict__ token_base,
    const uint32_t* __restrict__ expert_rank_prefix,
    uint32_t expert_local,
    uint32_t partition_idx,
    uint16_t* __restrict__ local_sfa_buf,
    uint32_t* smem_rank_prefix,
    layout::TokenSrcMetadata* __restrict__ src_info,
    uint32_t row_begin = 0,
    uint32_t row_count = 0xffffffffu)
{
    constexpr uint32_t kScaleBlocks = Hidden / 64;
    static_assert(FusedSfaPartitionLayout::kNumPartitions == 3,
                  "preprocess readiness is three K partitions per expert");
    // The caller stages the expert's first row just after the rank prefixes.
    if (threadIdx.x < NumRanks)
        smem_rank_prefix[threadIdx.x] = __ldbl(
            expert_rank_prefix + expert_local * NumRanks + threadIdx.x);
    __syncthreads();

    uint32_t compact_base_m = smem_rank_prefix[NumRanks];
    // The three CTAs split K; they do not split source ranks.
    constexpr uint32_t kWarpThreads = 32;
    constexpr uint32_t kWarps = NumThreads / kWarpThreads;
    uint32_t partition_begin = WholeK ? 0u :
        FusedSfaPartitionLayout::partition_begin_vector(
            kScaleBlocks, partition_idx);
    uint32_t partition_end = WholeK ? kScaleBlocks / 8 :
        FusedSfaPartitionLayout::partition_begin_vector(
            kScaleBlocks, partition_idx + 1);
    uint32_t total_count = smem_rank_prefix[NumRanks - 1];
    const uint32_t rows_in_chunk = min(row_count, total_count - row_begin);
    const uint32_t row_end = row_begin + rows_in_chunk;

    const auto sfa_stride = FusedSfaPartitionLayout::align_rows(total_count);
    const auto sfa_base_m = FusedSfaPartitionLayout::row_offset(compact_base_m, expert_local);
    uint16_t* dst_expert = local_sfa_buf +
        static_cast<uint64_t>(sfa_base_m) * kScaleBlocks;

    if constexpr (ChunkRows != 0) {
        static_assert(WholeK && NumThreads % kWarpThreads == 0);
        constexpr unsigned vectors = kScaleBlocks / 8;
        auto* row_rank = smem_rank_prefix + NumRanks + 1;
        auto* row_token = row_rank + ChunkRows;
        for (uint32_t local = threadIdx.x; local < rows_in_chunk; local += NumThreads) {
            const uint32_t row = row_begin + local;
            // Empty source intervals have equal ends. Find the first strict upper bound.
            uint32_t owner = 0, first = 0;
            #pragma unroll
            for (uint32_t step = math::next_power_of_two(NumRanks) / 2; step; step /= 2) {
                const uint32_t r = owner + step;
                if (r < NumRanks) {
                    const auto end = smem_rank_prefix[r - 1];
                    if (row >= end) {
                        owner = r;
                        first = end;
                    }
                }
            }
            const uint64_t source = uint64_t(expert_local) * NumRanks + owner;
            const auto slot = __ldbl(token_base + source * SourceCapacity + (row - first));
            const uint32_t token = slot / TopK;
            src_info[uint64_t(compact_base_m) + row] = {owner, token, slot % TopK};
            row_rank[local] = owner;
            row_token[local] = token;
        }
        __syncthreads();
        // Warps split the scale vectors of each row across the entire CTA.
        const uint32_t warp = threadIdx.x / kWarpThreads;
        const uint32_t lane = threadIdx.x % kWarpThreads;
        for (uint32_t local = lane; local < rows_in_chunk; local += kWarpThreads) {
            const auto offset = uint64_t(row_rank[local]) * SourceCapacity + row_token[local];
            const auto* block = reinterpret_cast<const int4*>(staging + offset * kScaleBlocks);
            const uint32_t row = row_begin + local;
            #pragma unroll
            for (uint32_t v = warp; v < vectors; v += kWarps) {
                const auto value = __ldbl(block + v);
                const auto* elements = reinterpret_cast<const uint16_t*>(&value);
                #pragma unroll
                for (uint32_t i = 0; i < 8; ++i)
                    __stbl(dst_expert + row + uint64_t(v * 8 + i) * sfa_stride, elements[i]);
            }
        }
        return;
    }

    // Use idle warps for more rows without adding vector work per row.
    constexpr uint32_t kVectors = kScaleBlocks / 8;
    constexpr uint32_t kMaxPartitionVectors = WholeK ? kVectors : (kVectors + 2) / 3;
    constexpr uint32_t kMinVectorWarps = math::next_power_of_two(kMaxPartitionVectors);
    // Each row group needs enough warps for the widest K partition.
    constexpr uint32_t kMaxRowGroups =
        kMaxPartitionVectors > 0 && kWarps >= kMinVectorWarps &&
        (kWarps & (kWarps - 1)) == 0
            ? kWarps / kMinVectorWarps : 1;
    // Stop adding row groups once they no longer save a pass.
    uint32_t row_groups = 1;
    if constexpr (kMaxRowGroups > 1) {
        uint32_t required_groups = math::next_power_of_two(
            rows_in_chunk / kWarpThreads + (rows_in_chunk % kWarpThreads != 0));
        row_groups = required_groups < kMaxRowGroups
            ? required_groups : kMaxRowGroups;
    }

    // Specialize each row-group count to keep warp mapping fixed.
    constexpr int kNumGroupChoices = cute::log_2(kMaxRowGroups) + 1;
    cute::for_each(cute::make_int_sequence<kNumGroupChoices>{}, [&](auto group_log2) {
        constexpr uint32_t kRowGroups = 1u << decltype(group_log2)::value;
        if (row_groups == kRowGroups) {
            constexpr uint32_t kVectorWarps = kWarps / kRowGroups;
            uint32_t warp = threadIdx.x / kWarpThreads;
            uint32_t lane = threadIdx.x % kWarpThreads;
            uint32_t vector_warp = kRowGroups == 1 ? warp : warp % kVectorWarps;
            uint32_t row_group = kRowGroups == 1 ? 0 : warp / kVectorWarps;
            // Keep the warp that writes token metadata active.
            if (partition_begin + vector_warp >= partition_end &&
                !(partition_idx == 0 && vector_warp == 0))
                return;
            // Groups split rows; warps within a group split scales.
            for (uint32_t row = row_begin + lane + row_group * kWarpThreads;
                 row < row_end; row += kWarpThreads * kRowGroups) {
                uint32_t source_rank = 0;
                uint32_t rank_begin = 0;
                uint32_t prefix = 0;
                bool found = false;
                #pragma unroll
                for (uint32_t r = 0; r < NumRanks; ++r) {
                    uint32_t rank_end = smem_rank_prefix[r];
                    if (!found && row < rank_end) {
                        source_rank = r;
                        rank_begin = prefix;
                        found = true;
                    }
                    prefix = rank_end;
                }
                uint64_t expert_rank = expert_local * NumRanks + source_rank;
                uint64_t route_index = expert_rank * SourceCapacity + (row - rank_begin);
                uint32_t token_topk = __ldbl(token_base + route_index);
                uint32_t source_token = token_topk / TopK;
                if (partition_idx == 0 && vector_warp == 0) {
                    auto* token_dst = src_info + compact_base_m;
                    token_dst[row] = {source_rank, source_token, token_topk % TopK};
                }
                uint64_t scale_row = uint64_t(source_rank) * SourceCapacity + source_token;
                const uint16_t* src = staging + scale_row * kScaleBlocks;
                for (uint32_t vec_k = partition_begin + vector_warp;
                     vec_k < partition_end; vec_k += kVectorWarps) {
                    int4 value = __ldbl(
                        reinterpret_cast<const int4*>(src) + vec_k);
                    const uint16_t* elems = reinterpret_cast<const uint16_t*>(&value);
                    uint32_t kb0 = vec_k * 8;
                    #pragma unroll
                    for (uint32_t e = 0; e < 8; ++e) {
                        __stbl(dst_expert + row + static_cast<uint64_t>(kb0 + e) * sfa_stride,
                               elems[e]);
                    }
                }
            }
        }
    });
}

}  // namespace deep_gemm
