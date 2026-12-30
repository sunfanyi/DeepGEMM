"""Distributed regression for the optional quantized result of FP4 reduction."""

import pytest
import torch
import torch.distributed as dist

import deep_gemm
from test_mega_moe import (
    _capture_pipeline, _compile_kernels, _make_weights, _pre_dispatch,
    _transform_weights, mega_moe_group,
)


def _reference_rows(y):
    # A scalar divided by a tensor can lower to multiply-by-reciprocal.
    # Use one correctly rounded division for the FP32 multiplier.
    values = y.cpu().float()
    peak = values.abs().amax(-1, keepdim=True).clamp_min(1. / 512.)
    codes = (values * (torch.full_like(peak, 448.) / peak)).clamp(-448., 448.).to(torch.float8_e4m3fn)
    return codes.view(torch.uint8).to(y.device), (peak / torch.full_like(peak, 448.)).to(y.device)


@pytest.mark.parametrize("topk,split,short", [
    (8, False, True), (8, False, False), (8, True, False), (2, False, False),
])
def test_reduce_output(mega_moe_group, monkeypatch, topk, split, short):
    monkeypatch.setenv("DG_MEGAMOE_SPLIT_SYNC", str(int(split)))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.accelerator.current_accelerator()
    if world != 8:
        pytest.skip("Scratch capacity assertions use eight ranks")
    groups, hidden, intermediate = 16, 2048, 2560
    sms = deep_gemm.get_num_sms()
    # Leave a non-divisible final wave for the fused reduction.
    rows = sms if short else max(512, 16 * sms) + 1
    rng = torch.Generator(device=device).manual_seed(13 + rank)
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device=device, generator=rng) * .5
    raw1 = _make_weights(groups, 2 * intermediate, hidden, .5, rng)
    raw2 = _make_weights(groups, hidden, intermediate, .125, rng)
    w1, w2, _ = _transform_weights(raw1, raw2, "swiglu")
    ids = torch.rand(rows, groups * world, generator=rng, device=device).topk(topk).indices
    weights = torch.rand(rows, topk, generator=rng, device=device).softmax(-1)
    buf = deep_gemm.SymmBuffer(mega_moe_group, groups * world, rows, topk, hidden,
                               intermediate, activation="swiglu", mma_type="fp4xfp4")
    expected, actual = torch.empty_like(x), torch.empty_like(x)
    should_emit = topk == 8 and not split and not short
    projection = torch.randn(hidden, 32, dtype=x.dtype, device=x.device, generator=rng)
    torch.accelerator.synchronize()
    dist.barrier()

    def run(target, request):
        _pre_dispatch(x, ids, weights, buf)
        return deep_gemm.fp4_fp4_mega_moe(target, w1, w2, buf, return_fp8=request)

    def consume():
        result = run(actual, True)
        assert (result is not None) == should_emit
        if result is None:
            return actual @ projection
        codes, scales = result
        return codes.view(torch.uint8).clone(), scales.clone(), (codes.float() * scales).bfloat16() @ projection

    graph = None
    try:
        _compile_kernels(lambda: run(expected, False), lambda: run(actual, True))
        graph, result = _capture_pipeline(consume)
        original = ids.clone()
        masked = original.clone()
        masked[::3] = -1
        for i, route in enumerate((original, masked, original.roll(1, 0), torch.full_like(ids, -1), original)):
            ids.copy_(route)
            x.mul_(-1)
            assert run(expected, False) is None
            actual.fill_(float("nan"))
            # Poison only after all ranks have completed the previous operation.
            torch.accelerator.synchronize()
            dist.barrier()
            buf.l1_acts_sf.view(torch.uint8).fill_(0x51 + i)
            torch.accelerator.synchronize()
            dist.barrier()
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
            if should_emit:
                codes, scales = _reference_rows(expected)
                assert torch.equal(result[0], codes)
                assert torch.equal(result[1], scales)
                reconstructed = codes.view(torch.float8_e4m3fn).float() * scales
                assert torch.equal(result[2], reconstructed.bfloat16() @ projection)
            else:
                assert torch.equal(result, expected @ projection)
    finally:
        torch.accelerator.synchronize()
        del graph
        buf.destroy()
