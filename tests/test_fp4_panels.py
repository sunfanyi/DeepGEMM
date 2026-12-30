"""Exercise the single-grid FP4 launch against an independently padded call."""

import pytest
import torch
import torch.distributed as dist

import deep_gemm
from test_mega_moe import _capture_pipeline, _compile_kernels, _make_weights, _pre_dispatch, _transform_weights, mega_moe_group


@pytest.mark.parametrize("hidden,intermediate", [(3072, 2048), (4608, 1536)])
def test_panel_boundaries(mega_moe_group, hidden, intermediate, capfd, monkeypatch):
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.accelerator.current_accelerator()
    if world not in (8, 16, 32, 64):
        pytest.skip("Requires a full peer group")
    groups = topk = 8
    experts, capacity = world * groups, 1152
    rng = torch.Generator(device=device).manual_seed(746 + rank)
    x = torch.randn(capacity, hidden, generator=rng, device=device, dtype=torch.bfloat16) * .5
    w1, w2, _ = _transform_weights(
        _make_weights(groups, 2 * intermediate, hidden, .5, rng),
        _make_weights(groups, hidden, intermediate, .125, rng),
        "situ",
    )
    ids = torch.empty(capacity, topk, dtype=torch.int64, device=device)
    weights = torch.rand(ids.shape, device=device, generator=rng).softmax(-1)
    routes = torch.rand(capacity, experts, device=device, generator=rng).topk(topk).indices
    local = torch.arange(topk, device=device) + rank * groups
    buf = deep_gemm.SymmBuffer(mega_moe_group, experts, capacity, topk, hidden,
                               intermediate, activation="situ", mma_type="fp4xfp4")
    candidate, reference = torch.empty_like(x), torch.empty_like(x)

    def run(rows, output):
        _pre_dispatch(x[:rows], ids[:rows], weights[:rows], buf)
        deep_gemm.fp4_fp4_mega_moe(output, w1, w2, buf, activation="situ", fast_math=True,
                                   situ_beta=4., situ_linear_beta=25.)
        return output

    graph = None
    try:
        ids.fill_(-1)
        for n in (511, 512, 513, 1023, 1024, 1025, 0):
            rows = n if n else (0 if rank == 0 else 1024 - rank % 2)
            # Padding only the output is legal. All extra rows must be cleared.
            def step():
                return run(rows, candidate[:rows + 1])

            _compile_kernels(lambda: run(capacity, reference))
            capfd.readouterr()
            with monkeypatch.context() as env:
                env.setenv("show_log", "1")
                _compile_kernels(step)
            trace = capfd.readouterr().out
            if n:
                # Check the dispatched grid, independent of the number of processors.
                l1 = trace.split("[mega_moe_copy]")[0]
                assert "[sm89_fp4_fp4_mega_moe_l1]" in l1
                if hidden == 4608:
                    assert "tile:[128,256,64]" not in l1
                elif "tile:[128,256,64]" in l1:
                    assert "bm:128" in trace
            graph, result = _capture_pipeline(step)
            # Even ranks donate two different tails to a neighbor. Column
            # zero keeps a light tail while column one can pair its last panel.
            donated = local.expand(capacity, -1).clone()
            if rank % 2 == 0:
                donated[:64, 0] += groups
                donated[:32, 1] += groups
            for route in (routes, local, donated, None, donated, routes):
                ids.fill_(-1)
                if route is not None:
                    ids[:rows].copy_(route if route.ndim == 1 else route[:rows])
                candidate.fill_(float("nan"))
                graph.replay()
                run(capacity, reference)
                torch.accelerator.synchronize()
                assert torch.equal(result.view(torch.int16), reference[:rows + 1].view(torch.int16))
                assert torch.count_nonzero(result[rows:]) == 0
            del result
            graph = None
    finally:
        torch.accelerator.synchronize()
        del graph
        buf.destroy()
