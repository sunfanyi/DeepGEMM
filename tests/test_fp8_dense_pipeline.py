"""Exercise the persistent channelwise FP8 path with known products."""

import pytest
import torch

import deep_gemm


@pytest.mark.parametrize("stages", [2, 3])
@pytest.mark.parametrize("m,n,k", [
    (128, 128, 256),     # one tile, no successor
    (1024, 1024, 256),   # exactly two K stages
    (1025, 1088, 384),   # partial M and N tiles, one refill
    (1025, 1024, 1024),  # repeated buffer reuse
])
def test_fp8_dense_pipeline(m, n, k, stages):
    device = torch.get_device_module().current_device()
    # Limit the persistent grid so a block must process several tiles.
    # Use the public configuration tuple without changing global settings.
    # The three-stage tile has a single resident block and enough room
    # for separate scales. Exercise partial tiles and repeated successors.
    tile = 256 if stages == 3 else 128
    config = (1, tile, tile, 128, 64, 64, stages, (2 * tile * 128 * stages, 128, 0))
    storage = torch.full((m * n + 64,), -7, device=device, dtype=torch.bfloat16)
    out = storage[32:-32].view(m, n)

    for seed in (17, 29):
        generator = torch.Generator(device=out.device).manual_seed(seed)

        def operand(rows):
            codes = torch.randint(-2, 3, (rows, k), generator=generator,
                                  device=device, dtype=torch.int32).float().to(torch.float8_e4m3fn)
            scales = torch.randint(1, 9, (rows, 1), generator=generator,
                                   device=device, dtype=torch.int32).float() / 8
            return codes, scales

        a, sa = operand(m)
        b, sb = operand(n)
        out.fill_(float("nan"))
        deep_gemm.fp8_gemm_nt((a, sa), (b, sb), out, configs=config)
        # Small integer dot products and binary fractions are exact in FP32.
        ref = (a.float() @ b.float().T) * sa * sb.T
        torch.testing.assert_close(out, ref.bfloat16(), rtol=0, atol=0)
        assert (storage[:32] == -7).all() and (storage[-32:] == -7).all()
