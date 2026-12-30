#pragma once

// Include this first to select the Actlize epilogue parameter layout.
#include <accutlass.hpp>
#include <cstdint>
#include <hggc.h>
#include <hggc_bf16.h>
#include <hggc_runtime.h>

#include <deep_gemm/common/types.cuh>
#include <deep_gemm/layout/dispatch_layout.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/scheduler/sm89_mega_moe.cuh>

#include <cutlass/gemm/config/gemm_configs.hpp>
#include <cutlass/gemm/config/gemm_operands.hpp>
#include <deep_gemm/mma/fp4_mma.cuh>
#include <deep_gemm/epilogue/fp4_epilogue_silu_and_mul_post_quant.cuh>
#include <deep_gemm/epilogue/mega_moe_l2_epilogue.cuh>
#include <deep_gemm/impls/fp4_mega_moe_dispatch.cuh>
#include <deep_gemm/impls/fp4_l1_choice.cuh>
#include <deep_gemm/impls/fp4_mega_moe_pair.cuh>
#include <deep_gemm/mma/fp4_mma_overlap_prologue.cuh>
#include <deep_gemm/comm/barrier.cuh>

namespace deep_gemm {
using namespace cute;

template <int N, int K, int BM, int BN, int BK, int WM, int WN,
          int Groups, int Stages, int Ranks, MegaMoEPhaseKind Stage,
          int CopyBlocks = 0, int KTilesPerFlag = 0,
          int SourceCapacity = 1, int TopK = 1,
          bool ApplyClamp = false, bool WideScatterOffset = false,
          bool WarpPipeline = false,
          GatedActivation Activation = GatedActivation::SwiGLU,
          bool kHasLinearBeta = true, bool FastMath = true, bool HasReplicas = false,
          bool AdaptiveRows = false, sched::Fp4L1Grid Grid = sched::Fp4L1Grid::Single,
          bool IndexedScatter = false>
struct MegaMoEMxfp4Kernel {
    static_assert(Stage == MegaMoEPhaseKind::Linear1 || Stage == MegaMoEPhaseKind::Linear2,
                  "unsupported MegaMoE stage");
    static constexpr bool kIsLinear1 = Stage == MegaMoEPhaseKind::Linear1;
    static_assert(!WarpPipeline || (!kIsLinear1 && BN == 256 && WN == 64 &&
                  Stages == 3 && N % BN == 0 && BM == 2 * WM &&
                  (IndexedScatter ? BK == 64 && !AdaptiveRows : BK == 128 && BM == 128)),
                  "unsupported scatter warp pipeline geometry");
    using WarpOnM = Int<BM / WM>;
    using WarpOnN = Int<BN / WN>;
    using Arch = cutlass::arch::PPU0015;
    using StrideCD = cutlass::detail::TagToStrideC_t<cutlass::layout::RowMajor>;
    using ElementD = std::conditional_t<kIsLinear1, uint8_t, cutlass::bfloat16_t>;
    static constexpr auto kGemmType = GemmType::MegaMoE;
    static constexpr auto kEpilogue = kIsLinear1 ? EpilogueType::SiluAndMulPostQuantFp4 : EpilogueType::Default;

    using OperandA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BM>, Int<BK>, false>;
    using OperandB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, cutlass::float4_t, false, Int<BN>, Int<BK>, true>;
    using OperandSFA = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<(BM < 16 ? 16 : BM)>, Int<BK / 32>, true, 0, false>;
    using OperandSFB = cutlass::gemm::config::DefaultGemm_AIU_Operand<
        Arch, uint16_t, true, Int<(BN < 16 ? 16 : BN)>, Int<BK / 32>, true, 0, false>;
    using Atom = MMA_Atom<PPU0015_16x16x64_F32F4F4F32_TN>;
    using WarpLayout = Layout<Shape<WarpOnM, WarpOnN, _1>>;
#if DG_MEGAMOE_L1_REGISTER_QUANT
    // Each warp owns 64 consecutive gate/up columns (32 activated values).
    using ContiguousN = Layout<Shape<_16, _4, _4>, Stride<_1, _64, _16>>;
    // A single warp along N already owns contiguous columns.
    using Mma = std::conditional_t<BN == 64, TiledMMA<Atom, WarpLayout>,
        TiledMMA<Atom, WarpLayout, Tile<Int<16 * WarpOnM::value>, ContiguousN, _32>>>;
#else
    using Mma = TiledMMA<Atom, WarpLayout>;
#endif
    using Rows = sched::Fp4L1Rows;
    static constexpr bool kFixedCompact = Grid == sched::Fp4L1Grid::FixedCompact;
    static constexpr bool kSingle = kFixedCompact || Grid == sched::Fp4L1Grid::Single;
    static constexpr bool kCompact = kFixedCompact || Grid == sched::Fp4L1Grid::Compact;
    static constexpr bool kPair = kCompact && K / BK <= KTilesPerFlag;
    static_assert(!kCompact || (kIsLinear1 && BM == Rows::kCompact && BN == 256 && BK == 64 &&
                  WM == 64 && WN == 64 && Stages == 4 && !AdaptiveRows && !HasReplicas &&
                  N % BN == 0 && K % BK == 0), "invalid compact L1 geometry");

    // Reuse the existing row-specialized MMA only for independent compact work.
    // The paired tail still follows its own register and scale layout.
    static constexpr bool kTrimCompact = kPair && kFixedCompact;
    static constexpr bool kPairFirst = kTrimCompact && Groups <= 32;
    template <int Depth>
    using MathPipeline = cutlass::gemm::collective::CollectiveMmaScaleFp4<
        cutlass::gemm::MainloopWithScalePPU0015Aiu<Depth>, Shape<Int<BM>, Int<BN>, Int<BK>>,
        cutlass::float4_t, cutlass::detail::TagToStrideA_t<cutlass::layout::RowMajor>,
        cutlass::float4_t, cutlass::detail::TagToStrideB_t<cutlass::layout::ColumnMajor>, Mma,
        typename OperandA::GmemTiledCopy, typename OperandA::SmemLayoutAtom,
        typename OperandA::SmemCopyAtom, identity,
        typename OperandB::GmemTiledCopy, typename OperandB::SmemLayoutAtom,
        typename OperandB::SmemCopyAtom, identity,
        uint16_t, cutlass::detail::TagToStrideA_t<cutlass::layout::ColumnMajor>,
        typename OperandSFA::GmemTiledCopy, typename OperandSFA::SmemLayoutAtom,
        uint16_t, cutlass::detail::TagToStrideB_t<cutlass::layout::RowMajor>,
        typename OperandSFB::GmemTiledCopy, typename OperandSFB::SmemLayoutAtom,
        FP4DynamicTileId::Disabled,
        kIsLinear1 ? math::ceil_div(K * 2, 64) : 0,
        WarpPipeline, AdaptiveRows || kTrimCompact, kPair ? KTilesPerFlag : 0>;
    using Mainloop = MathPipeline<Stages>;
    using ActivationEpilogue = cutlass::epilogue::collective::EpilogueSiluAndMulPostQuant<
        StrideCD, StrideCD,
        cutlass::epilogue::thread::LinearCombination<
            ElementD, 2, float, float, cutlass::epilogue::thread::ScaleType::Nothing,
            cutlass::FloatRoundStyle::round_to_nearest, float>,
        cutlass::gemm::EpilogueDefault, N % BN == 0, ApplyClamp, kEpilogue,
        GatedActivationOp<Activation, ApplyClamp, kHasLinearBeta, FastMath>, N>;
    using ScatterEpilogue = epilogue::MegaMoEScatterEpilogue<
        StrideCD, StrideCD, Layout<Shape<Int<(BM / WM) * 16>, Int<BN>>, cute::Stride<Int<BN>, _1>>,
        Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>, float, ElementD,
        cutlass::epilogue::thread::LinearCombination<ElementD, 16, float, float>,
        Ranks, WideScatterOffset, WarpPipeline, 0, WarpPipeline && IndexedScatter ? 2 : 3>;
    using Epilogue = std::conditional_t<kIsLinear1, ActivationEpilogue, ScatterEpilogue>;
    static_assert(!IndexedScatter || (!kIsLinear1 && !HasReplicas));
    using Scheduler = sched::SM89MegaMoEScheduler<
        N, K, BM, BN, Groups, Stage,
        Ranks, CopyBlocks, KTilesPerFlag, SourceCapacity, TopK, 2, IndexedScatter>;
    struct Kernel {
        static constexpr bool kInlineSelection = sched::Fp4L1Rows::select_in_dispatch(Ranks);
        CUTLASS_DEVICE static bool selected(layout::MegaMoESignals* signals) {
            // The previous launch has published one local decision. The exact
            // empty marker also skips a fixed grid, keeping the L2 protocol paired.
            const uint32_t choice = __ldbl(&signals->fp4_compact_l1);
            if constexpr (kSingle) return choice != comm::kEmptyGrid;
            return choice == uint32_t(kCompact);
        }
        using ProblemShape = Shape<int, int, int, int>;
        using TileShape = typename Mainloop::TileShape;
        using MainloopArguments = typename Mainloop::ArgumentsBase;
        using EpilogueParams = typename Epilogue::Params;
        using SchedulerParams = typename Scheduler::Params;
        static constexpr bool kIndexedPipeline = WarpPipeline && IndexedScatter;
        static constexpr uint32_t MaxThreadsPerBlock =
            WarpPipeline ? scatter_pipeline::kCtaThreads : CUTE_STATIC_V(size(Mma{}));
        static constexpr uint32_t MinBlocksPerMultiprocessor = kCompact ? 2 : 1;

        union OverlaidStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
        };
        struct PipelineStorage {
            typename Mainloop::SharedStorage mainloop;
            typename Epilogue::SharedStorage epilogue;
        };
        using SharedStorage = std::conditional_t<WarpPipeline, PipelineStorage, OverlaidStorage>;
        using Tail = MegaMoEMxfp4Kernel<N, K, Rows::kTail, BN, BK, Rows::kTail / 2, WN,
            Groups, Stages, Ranks, Stage, CopyBlocks, KTilesPerFlag, SourceCapacity, TopK,
            ApplyClamp, WideScatterOffset, WarpPipeline, Activation, kHasLinearBeta, FastMath>;
        using Pair = Fp4L1PanelPair<MegaMoEMxfp4Kernel, Tail, N, K, BK, Stages>;
        static constexpr int storage_bytes() {
            if constexpr (kPair) return sizeof(typename Pair::Pages);
            else return sizeof(SharedStorage);
        }
        static constexpr int SharedStorageSize = cute::max(storage_bytes(),
            kIsLinear1 ? Groups * (Ranks + kExpertMetadataAuxFields) * static_cast<int>(sizeof(uint32_t)) : 0);

        // Producer and scatter warps must see exactly the same sequence.
        // Reverse alternate grid rounds so short tails rotate across CTAs.
        static constexpr bool kContinue = WarpPipeline && AdaptiveRows && !HasReplicas &&
            K % BK == 0 && K / BK > Stages && !WideScatterOffset;
        CUTLASS_DEVICE static bool next_scatter(Scheduler& q, uint32_t& row, uint32_t& col) {
            if constexpr (!kContinue) return q.fetch_next_work(row, col);
            const uint32_t turn = q.current_iter++;
            const uint32_t slot = (turn & 1u) ? gridDim.x - 1 - blockIdx.x : blockIdx.x;
            return sched::fetch_scatter_work<2>(q, turn * gridDim.x + slot, row, col);
        }

        // A short tail uses adaptive MMA rows. Drain before switching from
        // a full-height producer to its smaller successor.
        CUTLASS_DEVICE static void produce_with_prefetch(Scheduler& q, const MainloopArguments& x,
                                            char* smem, Epilogue& scatter, char* slot, uint32_t& seq) {
            using Loop = cutlass::gemm::collective::CollectiveMmaScaleFp4OverlapPrologue<Mainloop>;
            typename Loop::PipelineState state{};
            Mma mma;
            uint32_t i, j;
            const auto describe = [&]() __attribute__((always_inline)) {
                typename Loop::Params p{};
                p.problem_shape = {q.curr_problem_m(), N, K};
                p.ptr_A = x.ptr_A + q.curr_offset_a();
                p.ptr_B = x.ptr_B + q.curr_offset_b();
                p.ptr_scale_A = x.ptr_scale_A + q.curr_offset_mxfp4_scalea();
                p.ptr_scale_B = x.ptr_scale_B + q.curr_offset_mxfp4_scaleb();
                p.dA = x.dA;
                p.dB = x.dB;
                p.dSFA = x.dSFA;
                p.dSFB = x.dSFB;
                return p;
            };
            bool valid = next_scatter(q, i, j);
            #pragma clang loop licm(disable)
            while (valid) {
                const uint32_t count = q.curr_problem_m();
                const uint32_t row = i;
                if (count - row * BM <= Rows::kTail) {
                    auto f = partition_fragment_C(mma, take<0, 2>(TileShape{}));
                    Mainloop::compute_tile(describe(), ProblemShape{count, N, K, 1},
                        make_coord(row, j, _, 0), f, threadIdx.x, smem);
                    scatter.produce(TileShape{}, row, f, mma, threadIdx.x, slot, count, seq);
                    valid = next_scatter(q, i, j);
                    continue;
                }
                const auto args = describe();
                const ProblemShape shape{count, N, K, 1};
                const auto pos = make_coord(row, j, _, 0);
                auto f = partition_fragment_C(mma, take<0, 2>(TileShape{}));
                valid = next_scatter(q, i, j);
                const bool ready = valid && q.curr_problem_m() - i * BM > Rows::kTail;
                auto load = [&]() __attribute__((always_inline)) {
                    if (ready) return make_tuple(describe(), ProblemShape{q.curr_problem_m(), N, K, 1},
                                                make_coord(uint32_t(i), uint32_t(j), _, 0));
                    return make_tuple(args, shape, pos);
                };
                Loop::compute_tile(args, shape, pos, f, threadIdx.x, smem, &state, load, ready);
                if (!ready) state = {};
                scatter.produce(TileShape{}, row, f, mma, threadIdx.x, slot, count, seq);
            }
        }

        // Split each row into 32-channel stripes. Spread equal offsets from
        // different stripes over disjoint float4 banks, preserving vector alignment.
        // Each lane owns two gate/up pairs four columns apart. Arrange
        // each group of eight as 0,4,1,5,2,6,3,7, then undo in registers.
        CUTLASS_DEVICE static int permute(int row, int x) {
            constexpr int width = 4;
            const int band = (x >> 5) & 3;
            return x ^ ((band * 8) & 31) ^ ((row & (32 / width - 1)) * width);
        }
        // Body and tail have distinct fragment layouts. Both write gate/up pairs
        // into the same row-major exchange, at disjoint row offsets.
        template <int TileRows, class Shape, class Acc>
        CUTLASS_DEVICE static void stage(const Acc& frag, const EpilogueParams& dst, int live,
                                         float* exchange) {
            using Act = GatedActivationOp<Activation, ApplyClamp, kHasLinearBeta, FastMath>;
            constexpr int wm = Shape::WarpOnM::value, wn = Shape::WarpOnN::value;
            constexpr int pitch = BN / 2;
            static_assert(wm * wn * 32 == MaxThreadsPerBlock);
            static_assert(sizeof(float) * TileRows * pitch <= SharedStorageSize);
            const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
            // The TC02 fragment is interleaved gate/up with 8 rows per lane group.
    #pragma unroll
            for (int i = 0; i < TileRows / (16 * wm); ++i) {
                const int base = (warp % wm + i * wm) * 16;
                if (base >= live)
                    break;
                if constexpr (Activation == GatedActivation::SiTU && FastMath && kHasLinearBeta) {
                    // Limit live fragments to one half while issuing independent softcaps.
                    constexpr int columns = BN / (16 * wn);
                    const float beta = dst.activation.beta;
                    const float linear = dst.activation.linear_beta;
                    const float inv = __ppu_rcpf(beta);
                    const float linv = __ppu_rcpf(linear);
    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int row = base + lane / 4 + half * 8;
                        float g[columns][2], u[columns][2], prob[columns][2];
    #pragma unroll
                        for (int j = 0; j < columns; ++j) {
    #pragma unroll
                            for (int p = 0; p < 2; ++p) {
                                const float a = frag(half * 2 + 4 * p, i, j);
                                const float b = frag(half * 2 + 4 * p + 1, i, j);
                                g[j][p] = beta * __ppu_tanhf(a * inv);
                                u[j][p] = linear * __ppu_tanhf(b * linv);
                                prob[j][p] = Act::sigmoid(a, dst.activation);
                            }
                        }
    #pragma unroll
                        for (int j = 0; j < columns; ++j) {
                            const int x = (warp / wm + j * wn) * 8 + (lane % 4) * 2;
                            auto apply = [&](int p) {
                                const float gb = g[j][p];
                                const float ub = u[j][p];
                                return (prob[j][p] * gb) * ub;
                            };
                            *reinterpret_cast<float2*>(exchange + row * pitch + permute(row, x)) =
                                make_float2(apply(0), apply(1));
                        }
                    }
                } else {
    #pragma unroll
                    for (int j = 0; j < BN / (16 * wn); ++j) {
    #pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const int row = base + lane / 4 + half * 8;
                            const int x = (warp / wm + j * wn) * 8 + (lane % 4) * 2;
                            const int k = half * 2;
                            float2 values = make_float2(
                                Act::apply(frag(k, i, j), frag(k + 1, i, j), dst.activation),
                                Act::apply(frag(k + 4, i, j), frag(k + 5, i, j), dst.activation));
                            *reinterpret_cast<float2*>(exchange + row * pitch + permute(row, x)) = values;
                        }
                    }
                }
            }
        }
        // A warp consumes consecutive channels from the CTA transpose. Each lane
        // stores a 32-channel group. Two lanes publish adjacent scales together.
        CUTLASS_DEVICE static void publish(const EpilogueParams& dst, unsigned row0, unsigned col,
                                           int live, const float* exchange) {
            constexpr int pitch = BN / 2;
            constexpr int channels = 32;
            constexpr int groups_per_row = pitch / channels;
            constexpr int rows_per_warp = 32 / groups_per_row;
            const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
            __syncthreads();
    #pragma unroll 1
            for (int base = warp * rows_per_warp; base < live;
                 base += MaxThreadsPerBlock / 32 * rows_per_warp) {
                const int row = base + lane / groups_per_row;
                const int group = lane % groups_per_row;
                // All lanes participate in the scale exchange, including the last partial row group.
                const int source_row = row < live ? row : 0;
                float values[channels];
    #pragma unroll
                for (int q = 0; q < channels; q += 4) {
                    const int sw = permute(source_row, group * channels + q);
                    const float4 v =
                        *reinterpret_cast<const float4*>(exchange + source_row * pitch + sw);
                    const int lo = (q / 8) * 8 + (q % 8) / 2;
                    values[lo] = v.x;
                    values[lo + 4] = v.y;
                    values[lo + 1] = v.z;
                    values[lo + 5] = v.w;
                }
                unsigned mx = 0;
    #pragma unroll
                for (int q = 0; q < channels; ++q) mx = max(mx, __float_as_uint(fabsf(values[q])));
                const unsigned scale = deep_gemm::epilogue::quant::mxfp4_scale_bits(mx);
                const float inv = deep_gemm::epilogue::quant::mxfp4_inverse(scale);
                const uint32_t high = __shfl_xor_sync(0xffffffffu, scale, 1);
                const auto output_row = int64_t(row0) + row;
                if (row < live && !(group & 1)) {
                    const auto pair = int64_t(col) * (groups_per_row / 2) + group / 2;
                    dst.ptr_SFD[pair * dst.shape_m + output_row] = (scale >> 23) | ((high >> 23) << 8);
                }
                unsigned words[channels / 8] = {};
    #pragma unroll
                for (int q = 0; q < channels; q += 2) {
                    const unsigned b =
                        deep_gemm::epilogue::quant::fp4_pair(values[q + 1] * inv, values[q] * inv);
                    words[q / 8] |= b << (4 * (q % 8));
                }
                if (row >= live)
                    continue;
                auto* dest = dst.ptr_D + output_row * (N / 4) + int64_t(col) * (BN / 4) +
                             group * (channels / 2);
                *reinterpret_cast<uint4*>(dest) = make_uint4(words[0], words[1], words[2], words[3]);
            }
        }
        CUTLASS_DEVICE static void publish_full(const EpilogueParams& dst, unsigned row0, unsigned col,
                                           const float* exchange) {
            constexpr int pitch = BN / 2;
            constexpr int channels = 32;
            constexpr int groups_per_row = pitch / channels;
            static_assert(BM * groups_per_row == 2 * MaxThreadsPerBlock && groups_per_row % 2 == 0);
            __syncthreads();
            // Assign both halves of one packed scale to the same thread.
            constexpr int pairs_per_row = groups_per_row / 2;
            const int row = threadIdx.x / pairs_per_row;
            const int pair = threadIdx.x % pairs_per_row;
            const int source_row = row;
            unsigned packed = 0;
    #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int group = 2 * pair + part;
                float values[channels];
    #pragma unroll
                for (int q = 0; q < channels; q += 4) {
                    const int sw = permute(source_row, group * channels + q);
                    const float4 v =
                        *reinterpret_cast<const float4*>(exchange + source_row * pitch + sw);
                    const int lo = (q / 8) * 8 + (q % 8) / 2;
                    values[lo] = v.x;
                    values[lo + 4] = v.y;
                    values[lo + 1] = v.z;
                    values[lo + 5] = v.w;
                }
                unsigned mx = 0;
    #pragma unroll
                for (int q = 0; q < channels; ++q) mx = max(mx, __float_as_uint(fabsf(values[q])));
                const unsigned scale = deep_gemm::epilogue::quant::mxfp4_scale_bits(mx);
                const float inv = deep_gemm::epilogue::quant::mxfp4_inverse(scale);
                packed |= (scale >> 23) << (8 * part);
                const auto output_row = int64_t(row0) + row;
                unsigned words[channels / 8] = {};
    #pragma unroll
                for (int q = 0; q < channels; q += 2) {
                    const unsigned b =
                        deep_gemm::epilogue::quant::fp4_pair(values[q + 1] * inv, values[q] * inv);
                    words[q / 8] |= b << (4 * (q % 8));
                }
                auto* dest = dst.ptr_D + output_row * (N / 4) + int64_t(col) * (BN / 4) +
                             group * (channels / 2);
                *reinterpret_cast<uint4*>(dest) = make_uint4(words[0], words[1], words[2], words[3]);
            }
        const auto offset = int64_t(col) * pairs_per_row + pair;
            dst.ptr_SFD[offset * dst.shape_m + int64_t(row0) + row] = packed;
        }
        // Keep full and paired fragments in separate instantiations. For
        // a pair, rebase A and SFA but preserve the full expert scale pitch.
        template <bool WithTail>
        CUTLASS_DEVICE static void run_ticket(Scheduler& q, const MainloopArguments& source,
                EpilogueParams dst, const SchedulerParams& meta, layout::MegaMoESignals* signals,
                uint32_t row, uint32_t col, char* storage, uint32_t gen) {
            const uint32_t count = q.curr_problem_m();
            const uint32_t shift = WithTail ? row : 0;
            const uint32_t height = count - shift;
            const auto pos = make_coord((row - shift) / BM, col, _, 0);
            const int e = q.problem_index();
            const uint64_t first = q.curr_cumsum_m;
            // The paired tail still owns a full-depth scratch allocation.
            // Independent panels can refill a shorter ring in the same space.
            using Loop = MathPipeline<kTrimCompact && !WithTail ? 3 : Stages>;
            static_assert(sizeof(typename Loop::SharedStorage) <= SharedStorageSize);
            typename Loop::Params p{};
            p.problem_shape = {height, N, K};
            p.ptr_A = reinterpret_cast<const typename Mainloop::ElementA*>(meta.local_data_buf) + (first + shift) * K;
            p.ptr_B = source.ptr_B + q.curr_offset_b();
            p.ptr_scale_A = meta.local_sfa_buf + uint64_t(FusedSfaPartitionLayout::row_offset(first, e)) *
                            ((K + 31u) / 32u) + shift;
            p.ptr_scale_B = source.ptr_scale_B + q.curr_offset_mxfp4_scaleb();
            p.dA = source.dA;
            p.dB = source.dB;
            p.dSFA = source.dSFA;
            get<1>(p.dSFA) = FusedSfaPartitionLayout::align_rows(count);
            p.dSFB = source.dSFB;
            p.generation = gen;
            p.copy_ready_flags = meta.copy_ready_flags + q.curr_global_block_m_idx;
            p.copy_k_tiles_per_flag = KTilesPerFlag;
            p.sfa_ready_flags = signals->preprocess_ready + 1 + e * FusedSfaPartitionLayout::kNumPartitions;
            dst.ptr_D += q.curr_offset_c();
            dst.ptr_SFD += q.curr_offset_c_scales();
            const int live = min(uint32_t(BM + (WithTail ? Rows::kTail : 0)), count - row);
            Mma mma;
            auto head = partition_fragment_C(mma, take<0, 2>(TileShape{}));
            const ProblemShape problem{height, N, K, 1};
            static_assert(sizeof(float) * (BM + (WithTail ? Rows::kTail : 0)) * (BN / 2) <= SharedStorageSize);
            auto* exchange = reinterpret_cast<float*>(storage);
            if constexpr (WithTail) {
                auto tail = partition_fragment_C(typename Tail::Mma{}, take<0, 2>(typename Tail::Mainloop::TileShape{}));
                Pair::multiply(p, problem, pos, head, tail, storage);
                stage<BM, MegaMoEMxfp4Kernel>(head, dst, BM, exchange);
                stage<Rows::kTail, Tail>(tail, dst, live - BM, exchange + BM * BN / 2);
            } else {
                Loop::compute_tile(p, problem, pos, head, threadIdx.x, storage);
                // All threads have the same live row count. Full tiles need
                // neither a partial lane mask nor a remapped source row.
                if (live == BM) {
                    stage<BM, MegaMoEMxfp4Kernel>(head, dst, BM, exchange);
                    if constexpr (BM * (BN / 64) == 2 * MaxThreadsPerBlock && BN % 128 == 0) {
                        publish_full(dst, row, col, exchange);
                    } else {
                        publish(dst, row, col, BM, exchange);
                    }
                    return;
                }
                stage<BM, MegaMoEMxfp4Kernel>(head, dst, live, exchange);
            }
            publish(dst, row, col, live, exchange);
        }

        // Reserve the same CTAs for the scale partition and payload stripe.
        // The data-copy loop reads its stride from the existing runtime parameters.
        static constexpr unsigned budget(unsigned original) {
            // At half the M extent, one wide panel becomes two copy tasks.
            return original * (Rows::kWide / Rows::kCompact);
        }
        struct SupplyScheduler : Scheduler {
            static constexpr unsigned kNumCopyBlocks = budget(CopyBlocks);
        };
        CUTLASS_DEVICE void operator()(MainloopArguments mainloop, const EpilogueParams& epilogue_params,
                                      const SchedulerParams& scheduler_params, layout::MegaMoESignals* signals,
                                      char* smem_buf, const MegaMoEReplicaWeights& replicas, uint32_t generation,
                                      const layout::SymBuffer<Ranks>* scatter_buffer = nullptr) {
            if constexpr (!kInlineSelection && !kSingle) {
                if (bool(__ldbl(&signals->fp4_compact_l1)) != kCompact) return;
            }
            if constexpr (kIsLinear1) {
                static_assert(Groups * (Ranks + kExpertMetadataAuxFields) * sizeof(uint32_t) <= SharedStorageSize,
                              "dispatch preprocess must fit the GEMM shared allocation");
                static_assert(sizeof(CopyRankMetadataShared<BM, Ranks>) <= SharedStorageSize,
                              "copy rank metadata must fit the GEMM shared allocation");
                constexpr bool adjust = kPair && kFixedCompact;
                const bool resize = adjust && budget(CopyBlocks) < gridDim.x;
                if (resize) {
                    prepare_expert_layout_and_reshape_sfa<SupplyScheduler, BM, MaxThreadsPerBlock, kPairFirst>(
                        scheduler_params, signals, smem_buf, generation);
                } else {
                    prepare_expert_layout_and_reshape_sfa<Scheduler, BM, MaxThreadsPerBlock, kPairFirst>(
                        scheduler_params, signals, smem_buf, generation);
                }
                const unsigned workers = resize ? budget(scheduler_params.num_copy_blocks)
                                                : scheduler_params.num_copy_blocks;
                if (blockIdx.x < workers) {
                    mega_moe_common::run_copy_block_strided<BM, Ranks, BK, KTilesPerFlag, K, MaxThreadsPerBlock, SourceCapacity, TopK>(
                        scheduler_params, scheduler_params.copy_grouped_layout[0], workers, smem_buf, generation,
                        [](uint32_t, bool) {});
                }
                __ppu_prefetch_KSD((void*)scheduler_params.copy_grouped_layout);
            } else {
                int warp = cutlass::canonical_warp_idx_sync();
                if (warp < cute::ceil_div(Groups, 32))
                    __ppu_prefetch_KSD((void*)(scheduler_params.grouped_layout + (warp << 5)));
            }

            if constexpr (kCompact) {
                // Claim the next ticket during the current MMA. The copy
                // queue still owns one entry for each 128-row panel.
                Scheduler q(scheduler_params);
                __shared__ uint32_t next;
                sched::MegaMoEWorkQueue queue{reinterpret_cast<uint32_t*>(scheduler_params.copy_grouped_layout + 1), &next};
                sched::IndexedMegaMoEBlocks index{scheduler_params.copy_grouped_layout, q.num_aligned_m_blocks};
                // One source lane per local expert. Copy flags still address physical panels.
                constexpr bool prune = kPairFirst;
                constexpr uint32_t all_lanes = 0xffffffffu;
                const uint32_t lane = threadIdx.x & 31u;
                uint32_t rows = 0, end = 0, base = 0, row_base = 0, copy_start = 0;
                if constexpr (prune) {
                    if (lane < Groups)
                        rows = __ldbl(reinterpret_cast<const uint32_t*>(scheduler_params.grouped_layout) + lane);
                    const uint32_t panels = rows / BM + (rows % BM != 0);
                    const bool covered = panels > 1 && Rows::work(panels - 1, rows) == Rows::Work::Covered;
                    const uint32_t useful = panels - uint32_t(covered);
                    end = panels;
                    row_base = rows;
                    #pragma unroll
                    for (uint32_t delta = 1; delta < 32; delta <<= 1) {
                        const uint32_t previous = __shfl_up_sync(all_lanes, end, delta);
                        const uint32_t prior_rows = __shfl_up_sync(all_lanes, row_base, delta);
                        if (lane >= delta) {
                            end += previous;
                            row_base += prior_rows;
                        }
                    }
                    const auto offsets = paired_panel_offsets(lane, panels, rows, end - panels);
                    copy_start = offsets.copy;
                    base = offsets.compute;
                    end = base + useful;
                    row_base -= rows;
                }
                // Each warp walks the physical copy table in ticket order.
                // A CTA's tickets only increase, so a window is read at most once.
                uint32_t next_panel = 0, compute_end = 0, compute_panel = 0;
                uint4 entry{};
                queue.prime(threadIdx.x);
                while (true) {
                    const uint32_t ticket = queue.current();
                    __syncthreads();
                    uint32_t i, j;
                    // Restrict neighboring M panels to one wave of double-buffered copy workers.
                    // A short final group still follows the actual expert row count.
                    constexpr int span = kPair && kFixedCompact
                        ? (CopyBlocks >= Stages ? 2 * Stages : 2) : 2;
                    if constexpr (prune) {
                        constexpr uint32_t columns = N / BN;
                        const uint32_t panel = ticket / columns;
                        // Expert lanes stay in logical order, so both interval bounds matter.
                        const uint32_t mask = __ballot_sync(all_lanes, panel - base < end - base);
                        if (!mask) break;
                        const uint32_t e = __ffs(mask) - 1;
                        const uint32_t start = __shfl_sync(all_lanes, base, e);
                        const uint32_t blocks = __shfl_sync(all_lanes, end, e) - start;
                        q.curr_group_idx = e;
                        q.curr_group_m = __shfl_sync(all_lanes, rows, e);
                        q.curr_cumsum = __shfl_sync(all_lanes, copy_start, e);
                        q.curr_cumsum_m = __shfl_sync(all_lanes, row_base, e);
                        sched::MegaMoETileOrder<columns, 1, span>::get_block_idx(
                            blocks, ticket - start * columns, i, j);
                        q.curr_global_block_m_idx = q.curr_cumsum + i;
                    } else if constexpr (kPair) {
                        constexpr uint32_t columns = N / BN;
                        const uint32_t panel = ticket / columns;
                        while (panel >= compute_end && next_panel < index.num_m_blocks) {
                            const uint32_t physical = next_panel + lane;
                            const bool active = index.get_block(physical, q, entry) &&
                                Rows::work(physical - entry.z, entry.y) != Rows::Work::Covered;
                            const uint32_t live = __ballot_sync(all_lanes, active);
                            const uint32_t prior = __popc(live & ((1u << lane) - 1u));
                            compute_panel = active ? compute_end + prior : UINT32_MAX;
                            compute_end += __popc(live);
                            next_panel += 32;
                        }
                        if (panel >= compute_end) break;
                        const uint32_t src = __ffs(__ballot_sync(all_lanes, compute_panel == panel)) - 1;
                        q.curr_group_idx = __shfl_sync(all_lanes, entry.x, src);
                        q.curr_group_m = __shfl_sync(all_lanes, entry.y, src);
                        q.curr_cumsum = __shfl_sync(all_lanes, entry.z, src);
                        q.curr_cumsum_m = __shfl_sync(all_lanes, entry.w, src);
                        // Only the final panel can be covered. All preceding panels
                        // keep their physical offset within the expert.
                        const uint32_t local_panel = next_panel - 32 + src - q.curr_cumsum;
                        const uint32_t blocks = math::ceil_div(q.curr_group_m, uint32_t(BM));
                        const bool paired = Rows::work(blocks - 1, q.curr_group_m) == Rows::Work::Covered;
                        sched::MegaMoETileOrder<columns, 1, span>::get_block_idx(
                            blocks - uint32_t(paired), local_panel * columns + ticket % columns, i, j);
                        q.curr_global_block_m_idx = q.curr_cumsum + i;
                    } else if (!q.template select_work<BM, N / BN, span>(ticket, i, j, index)) break;
                    queue.claim(threadIdx.x);
                    auto work = kPair ? Rows::work(i, q.curr_problem_m()) : Rows::Work::Independent;
                    if constexpr (kPair) {
                        if (work == Rows::Work::Pair)
                            run_ticket<true>(q, mainloop, epilogue_params, scheduler_params,
                                             signals, i * BM, j, smem_buf, generation);
                    }
                    if (work == Rows::Work::Independent)
                        run_ticket<false>(q, mainloop, epilogue_params, scheduler_params,
                                             signals, i * BM, j, smem_buf, generation);
                    __syncthreads();
                }
                return;
            }
            auto& shared = *reinterpret_cast<SharedStorage*>(smem_buf);
            auto* epilogue_smem = reinterpret_cast<char*>(&shared.epilogue);
            ElementD* extra = nullptr;
            if constexpr (WarpPipeline && !IndexedScatter && DG_MEGAMOE_SCATTER_SLOTS > 3) {
                // Keep the original dynamic shared layout and reserve the additional
                // BF16 stages separately. Producer and consumer share a stage index.
                constexpr int excess = Epilogue::kPipelineSlots - Epilogue::kMainSlots;
                __shared__ __align__(128) unsigned char slots[excess * 32 * BN * sizeof(ElementD)];
                extra = reinterpret_cast<ElementD*>(slots);
            }
            const int n = kIsLinear1 ? get<1>(mainloop.problem_shape) : N;
            const int k = kIsLinear1 ? get<2>(mainloop.problem_shape) : K;
            Scheduler scheduler{scheduler_params};
            const int tid = threadIdx.x;
            uint32_t sequence = 0, m_block, n_block;

            // Hoist L1 staging pointers out of the LICM-disabled tile loop.
            const uint8_t* fp4 = nullptr;
            const uint16_t* sfa = nullptr;
            volatile uint32_t* ready = nullptr;
            if constexpr (kIsLinear1) {
                fp4 = scheduler_params.local_data_buf;
                sfa = scheduler_params.local_sfa_buf;
                ready = scheduler_params.copy_ready_flags;
            }
            if constexpr (!kIsLinear1) {
                get<0>(mainloop.dA) = K;
                get<0>(mainloop.dB) = K;
                get<1>(mainloop.dSFB) = N;
            }

            if (WarpPipeline && tid >= scatter_pipeline::kComputeThreads) {
                if constexpr (WarpPipeline) {
                    static_assert(CUTE_STATIC_V(size(Mma{})) == scatter_pipeline::kComputeThreads);
                    CUTLASS_PRAGMA_UNROLL
                    for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                        __ppu_barrier_arrive(Epilogue::kFreeBarrier + slot, scatter_pipeline::kCtaThreads, 0);

                    Epilogue consumer{epilogue_params, shared.epilogue};
                    consumer.additional = extra;
                    while (next_scatter(scheduler, m_block, n_block)) {
                        auto shape = ProblemShape{scheduler.curr_problem_m(), n, k, 1};
                        consumer.consume(shape, TileShape{}, make_coord(m_block, n_block, _, 0),
                            tid - scatter_pipeline::kComputeThreads, epilogue_smem,
                            static_cast<uint32_t>(scheduler.curr_offset_m()), *scatter_buffer, sequence);
                    }
                }
            } else if constexpr (kContinue) {
                Epilogue producer{epilogue_params, shared.epilogue};
                    producer.additional = extra;
                produce_with_prefetch(scheduler, mainloop, smem_buf, producer, epilogue_smem, sequence);
                CUTLASS_PRAGMA_UNROLL
                for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                    __ppu_barrier_sync(Epilogue::kFreeBarrier + slot, scatter_pipeline::kCtaThreads);
            } else {
                #pragma clang loop licm(disable)
                while (true) {
                    if constexpr (kIsLinear1) {
                        if (!scheduler.fetch_next_work(m_block, n_block, reinterpret_cast<uint32_t*>(smem_buf)))
                            break;
                    } else if (!scheduler.fetch_next_work(m_block, n_block)) {
                        break;
                    }
                    const uint32_t m = scheduler.curr_problem_m();
                    const auto shape = ProblemShape{m, n, k, 1};
                    const auto coord = make_coord(m_block, n_block, _, 0);
                    typename Mainloop::Params tile{};
                    tile.problem_shape = {m, n, k};
                    tile.dA = mainloop.dA;
                    tile.dB = mainloop.dB;
                    tile.dSFA = mainloop.dSFA;
                    tile.dSFB = mainloop.dSFB;
                    if constexpr (kIsLinear1) {
                        const uint64_t base_m = scheduler.curr_cumsum_m;
                        tile.ptr_A = reinterpret_cast<const typename Mainloop::ElementA*>(fp4 + base_m * K);
                        const auto sfa_base_m = FusedSfaPartitionLayout::row_offset(base_m, scheduler.problem_index());
                        tile.ptr_scale_A = sfa + sfa_base_m * ((K + 31u) / 32u);
                        get<1>(tile.dSFA) = FusedSfaPartitionLayout::align_rows(m);
                        tile.copy_ready_flags = ready + scheduler.curr_global_block_m_idx;
                        tile.generation = generation;
                        tile.copy_k_tiles_per_flag = KTilesPerFlag;
                        tile.sfa_ready_flags = signals->preprocess_ready + 1 +
                            static_cast<uint32_t>(scheduler.problem_index()) * FusedSfaPartitionLayout::kNumPartitions;
                    } else {
                        tile.ptr_A = mainloop.ptr_A + scheduler.curr_offset_a();
                        tile.ptr_scale_A = mainloop.ptr_scale_A + scheduler.curr_offset_mxfp4_scalea();
                    }
                    if constexpr (HasReplicas) {
                        int expert = scheduler.problem_index();
                        const bool is_replica = expert >= replicas.num_master_experts;
                        if (is_replica) expert -= replicas.num_master_experts;
                        const auto* weights = is_replica
                            ? reinterpret_cast<const typename Mainloop::ElementB*>(replicas.weights) : mainloop.ptr_B;
                        const auto* scales = is_replica ? replicas.scales : mainloop.ptr_scale_B;
                        tile.ptr_B = weights + static_cast<int64_t>(expert) * N * K;
                        tile.ptr_scale_B = scales + static_cast<int64_t>(expert) * N * math::ceil_div(K, 32);
                    } else {
                        tile.ptr_B = mainloop.ptr_B + scheduler.curr_offset_b(m_block);
                        tile.ptr_scale_B = mainloop.ptr_scale_B + scheduler.curr_offset_mxfp4_scaleb(m_block);
                    }

                    Mma tiled_mma;
                    Tensor accum = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
                    auto residue = Mainloop::compute_tile(tile, shape, coord, accum, tid, smem_buf);
                    auto output = epilogue_params;
                    if constexpr (kIsLinear1) {
                        output.ptr_D += scheduler.curr_offset_c();
                        output.ptr_SFD += scheduler.curr_offset_c_scales();
                    }
                    Epilogue epilogue{output, shared.epilogue};
                    if constexpr (kIsLinear1) {
                        epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem);
                    } else if constexpr (WarpPipeline) {
                        epilogue.additional = extra;
                        epilogue.produce(TileShape{}, m_block, accum, tiled_mma, tid, epilogue_smem, m, sequence);
                    } else {
                        epilogue(shape, TileShape{}, coord, accum, tiled_mma, residue, tid, epilogue_smem,
                            static_cast<uint32_t>(scheduler.problem_index()),
                            static_cast<uint32_t>(scheduler.curr_offset_m()), *scatter_buffer);
                    }
                }

                // Only producers drain, including initially-free slots on CTAs without work.
                if constexpr (WarpPipeline) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int slot = 0; slot < Epilogue::kPipelineSlots; ++slot)
                        __ppu_barrier_sync(Epilogue::kFreeBarrier + slot, scatter_pipeline::kCtaThreads);
                }
            }

            if constexpr (WarpPipeline) __syncthreads();
            if constexpr (!kIsLinear1) {
                comm::scatter_release<Ranks>(*signals, *scatter_buffer,
                    gridDim.x, blockIdx.x, threadIdx.x, generation, BN == 256);
            }
        }
    };

    static_assert(is_supported_megamoe_rank_count(Ranks), "unsupported MegaMoE rank count");
    static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 128 || BM == 256,
                  "unsupported MegaMoE block M");
    static_assert(!kIsLinear1 ||
                  (K > 0 && N > 0 && Groups > 0 && N % 64 == 0 &&
                   Kernel::MaxThreadsPerBlock >= 64 &&
                   CopyBlocks > 0 && KTilesPerFlag > 0 && SourceCapacity > 0 && TopK > 0 &&
                   math::ceil_div(K / BK, KTilesPerFlag) <= 7 &&
                   ActivationEpilogue::get_shared_storage_size(BM, BN) <= Kernel::SharedStorageSize),
                  "invalid fused dispatch resources");
};

template <typename Kernel>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void sm89_fp4_fp4_mega_moe_l1(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              MegaMoEReplicaWeights replicas) {
    // Skip inactive blocks before the generation read.
    if constexpr (Kernel::kInlineSelection)
        if (!Kernel::selected(signals)) return;
    extern __shared__ char smem[];
    Kernel op;
    op(mainloop, epilogue, scheduler, signals, smem, replicas, resolve_fused_round_generation(*signals));
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__device__ __forceinline__ void mega_moe_reduce(
        const layout::SymBuffer<Ranks>& scatter_buffer, uint32_t token_capacity,
        const MegaMoEReduceParams& reduce, uint64_t writer_mask, const int2* first_routes = nullptr) {
    moe_reduce_dispatch<kOutputAligned, TopK, Hidden, Ranks, Kernel::MaxThreadsPerBlock,
                        kColumnSplits, kReduceGroupThreads>(
        scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>(),
        reduce.ids, reduce.weights, static_cast<__ppu_bfloat16*>(reduce.output),
        static_cast<int>(token_capacity), Groups, reduce.tokens, writer_mask, first_routes);
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned, bool EmitFp8 = false>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void sm89_fp4_fp4_mega_moe_l2(typename Kernel::MainloopArguments mainloop, typename Kernel::EpilogueParams epilogue,
                              typename Kernel::SchedulerParams scheduler, layout::MegaMoESignals* signals,
                              layout::SymBuffer<Ranks> scatter_buffer, MegaMoEReduceParams reduce,
                              MegaMoEReplicaWeights replicas) {
    extern __shared__ char smem[];
    const uint32_t generation = __ldbl(signals->preprocess_ready) & ~kPreprocessMetadataReadyBit;
    Kernel op;
    bool empty = false;
    if constexpr (sched::Fp4L1Rows::select_in_dispatch(Ranks))
        empty = __ldbl(&signals->fp4_compact_l1) == comm::kEmptyGrid;
    if (empty) {
        // Preserve the generation, scatter rendezvous and original reduction.
        comm::scatter_release<Ranks>(*signals, scatter_buffer, gridDim.x, blockIdx.x,
                                     threadIdx.x, generation, false);
    } else {
        op(mainloop, epilogue, scheduler, signals, smem, replicas, generation, &scatter_buffer);
    }
    if constexpr (!DG_MEGAMOE_SPLIT_SYNC && EmitFp8) {
        // The scale plane is dead after L1, until the next pre-dispatch.
        constexpr int threads = 32;
        constexpr int teams = Kernel::MaxThreadsPerBlock / threads;
        static_assert(teams * Hidden * sizeof(__ppu_bfloat16) + 256 <= Kernel::SharedStorageSize);
        const auto* data = scatter_buffer.template get_base_ptr<const __ppu_bfloat16*>();
        auto* codes = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(data) - reduce.fp8_offset);
        auto* scales = reinterpret_cast<float*>(codes + int64_t(epilogue.token_capacity) * Hidden);
        static_assert(TopK<=32 && Ranks<=64);
        __syncthreads();
        const int lane = threadIdx.x % 32;
        const int team = threadIdx.x / threads;
        const int limit = reduce.tokens;
        const int64_t width = int64_t(gridDim.x) * teams;
        const int64_t contiguous = int64_t(blockIdx.x) * teams + team;
        const int64_t block = int64_t(gridDim.x - 1 - blockIdx.x);
        // Keep adjacent rows together in the final wave too. The publishing
        // block receives the smaller count if this wave is uneven.
        for (int64_t base = 0; base < limit; base += width) {
            const uint32_t left = uint32_t(limit - base);
            int64_t row = base + contiguous;
            if (left < width) {
                const uint32_t share = left / gridDim.x;
                const uint32_t extra = left - share * gridDim.x;
                if (team >= share + (block < extra)) break;
                row = base + block * share + min(uint32_t(block), extra) + team;
            }
            const int token = int(row);
            const int id = lane < TopK ? int(__ldg(reduce.ids + int64_t(token) * TopK + lane)) : -1;
            const int peer = id < 0 ? 0 : id / Groups;
            uint32_t state = 1;
            if (id >= 0) {
                do {
                    state = tix::ld_ready_flag_uncached(signals->scatter_arrivals + peer);
                } while ((state >> 1) != generation);
            }
            // Each writer has already drained its scatter stores. The
            // full warp joins before reading any of this token's slots.
            const uint32_t wide = __ballot_sync(0xffffffffu, (state & 1u) != 0);
            uint64_t writer_mask = UINT64_MAX;
            if (wide != 0xffffffffu) {
                writer_mask = 0;
                #pragma unroll
                for (int i = 0; i < TopK; ++i) {
                    const int source = __shfl_sync(0xffffffffu, peer, i);
                    const int valid = __shfl_sync(0xffffffffu, int(id >= 0), i);
                    if (valid && ((wide >> i) & 1u)) writer_mask |= uint64_t(1) << source;
                }
            }
            auto consume = [&](auto paired) {
                moe_reduce_with_codes<kOutputAligned, TopK, Hidden, decltype(paired)::value, threads, 1>(
                    data, reduce.ids, reduce.weights, static_cast<__ppu_bfloat16*>(reduce.output),
                    int(epilogue.token_capacity), Groups, token, 0, writer_mask, threadIdx.x % threads, codes, scales);
            };
            if (writer_mask == UINT64_MAX) consume(std::false_type{});
            else consume(std::true_type{});
        }
        // Every warp, including one with no valid tokens, participates.
        __syncthreads();
        comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation,
                                        reinterpret_cast<uint32_t*>(smem));
    } else if constexpr (!DG_MEGAMOE_SPLIT_SYNC) {
        // Scatter has drained. Reuse its storage behind the writer mask for
        // the first reduce iteration. Only local routing metadata is ready
        // here. Peer data must wait for rank_barrier and its CTA sync.
        const int2* first_routes = nullptr;
        if constexpr (Kernel::kIndexedPipeline) {
            constexpr int threads = Kernel::MaxThreadsPerBlock;
            constexpr int groups = kReduceGroupThreads ? threads / kReduceGroupThreads : 1;
            constexpr int count = groups * TopK;
            static_assert(16 + count * sizeof(int2) <= Kernel::SharedStorageSize);
            auto* routes = reinterpret_cast<int2*>(smem + 16);
            for (int i = threadIdx.x; i < count; i += threads) {
                const int token = (blockIdx.x * groups + i / TopK) / kColumnSplits;
                if (token < reduce.tokens) {
                    const int64_t offset = int64_t(token) * TopK + i % TopK;
                    routes[i] = {static_cast<int>(__ldg(reduce.ids + offset)),
                                 __float_as_int(__ldg(reduce.weights + offset))};
                }
            }
            first_routes = routes;
        }
        comm::rank_barrier<Ranks, true>(signals->scatter_arrivals, generation,
                                        reinterpret_cast<uint32_t*>(smem));
        mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
            scatter_buffer, epilogue.token_capacity, reduce, *reinterpret_cast<const uint64_t*>(smem), first_routes);
    }
}

template <typename Kernel, int Ranks, int TopK, int Hidden, int Groups,
          int kColumnSplits, int kReduceGroupThreads, bool kOutputAligned>
__global__ __launch_bounds__(Kernel::MaxThreadsPerBlock, Kernel::MinBlocksPerMultiprocessor)
void sm89_fp4_fp4_mega_moe_reduce(layout::SymBuffer<Ranks> scatter_buffer, uint32_t token_capacity,
                                  const layout::MegaMoESignals* signals, MegaMoEReduceParams reduce) {
    mega_moe_reduce<Kernel, Ranks, TopK, Hidden, Groups, kColumnSplits, kReduceGroupThreads, kOutputAligned>(
        scatter_buffer, token_capacity, reduce, signals->scatter_writer_mask);
}

}  // namespace deep_gemm
