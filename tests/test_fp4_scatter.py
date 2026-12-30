"""Compare local and cross-rank publication with replicated synthetic weights."""

import pytest
import torch
import torch.distributed as dist

import deep_gemm
from test_mega_moe import (
    _capture_pipeline, _compile_kernels, _make_weights, _pre_dispatch,
    _transform_weights, mega_moe_group,
)


@pytest.mark.parametrize("hidden,intermediate,topk", [(3072, 2560, 8), (2048, 1536, 4)])
def test_scatter_publication(mega_moe_group, hidden, intermediate, topk):
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.accelerator.current_accelerator()
    if world < 2:
        pytest.skip("Remote publication requires peers")
    rows = 513
    # The same local expert index has the same weights everywhere. Each route
    # changes the transport but leaves the ordered products unchanged.
    rng = torch.Generator(device=device).manual_seed(804)
    w1, w2, _ = _transform_weights(
        _make_weights(topk, 2 * intermediate, hidden, .5, rng),
        _make_weights(topk, hidden, intermediate, .125, rng), "situ",
    )
    rng.manual_seed(100 + rank)
    x = torch.randn(rows, hidden, device=device, dtype=torch.bfloat16, generator=rng) * .5
    weights = torch.rand((rows, topk), device=device, generator=rng).softmax(-1)
    local = torch.arange(topk, device=device).expand(rows, -1)
    peers = torch.randint(world, local.shape, generator=rng, device=device)
    ids = (local + topk * rank).contiguous()
    y = torch.empty_like(x)
    buf = deep_gemm.SymmBuffer(mega_moe_group, world * topk, rows, topk, hidden,
                               intermediate, activation="situ", mma_type="fp4xfp4")

    def publish():
        _pre_dispatch(x, ids, weights, buf)
        deep_gemm.fp4_fp4_mega_moe(y, w1, w2, buf, activation="situ", fast_math=True,
                                   situ_beta=4., situ_linear_beta=25.)
        return y

    graph = None
    try:
        _compile_kernels(publish)
        graph, result = _capture_pipeline(publish)
        graph.replay()
        ref = result.clone()
        assert torch.isfinite(ref).all() and torch.count_nonzero(ref) > 0
        # Queue changing routes without synchronizing the host between calls.
        copies = []
        for dst in ((rank + 1) % world, peers, None, 0, rank):
            if dst is None:
                ids.fill_(-1)
            else:
                ids.copy_(local + dst * topk)
            y.fill_(float("nan"))
            graph.replay()
            copies.append((result.clone(), dst is None))
        # Alternate local and remote destinations within a row, and leave
        # holes at both ends of a subtile. Poison any unwritten output rows.
        alternating = (rank + (local & 1)) % world
        ids.copy_(local + alternating * topk)
        ids[::31] = -1
        ids[-1] = -1
        y.fill_(float("nan"))
        graph.replay()
        partial = result.clone()
        ids.copy_(local + rank * topk)
        graph.replay()
        restored = result.clone()
        torch.accelerator.synchronize()
        torch.testing.assert_close(restored, ref, rtol=0, atol=0)
        expected = ref.clone()
        expected[::31] = 0
        expected[-1] = 0
        torch.testing.assert_close(partial, expected, rtol=0, atol=0)
        for actual, masked in copies:
            if masked:
                assert torch.count_nonzero(actual) == 0
            else:
                assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
    finally:
        torch.accelerator.synchronize()
        del graph
        buf.destroy()
