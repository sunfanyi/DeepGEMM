# FP4 scatter pipeline

The warp-specialized second projection produces four 32-row subtiles
per full tile. Four shared slots let the producer stage a complete tile
before reusing the first slot. Both roles advance their sequence only
for subtiles with live rows. Each slot has a ready barrier and a free
barrier. The producer drains all four slots before the final join.

The first three slots retain the existing dynamic allocation. The fourth
uses 16 KiB of aligned static shared memory for the existing 32 by 256
BF16 layout. The occupancy query sees the compiled kernel and the launch
still requests the original dynamic size. Ordinary scatter, routing and
the order of the final reduction are unchanged.

Run the distributed check on a supported device group.

```sh
torchrun --standalone --nproc-per-node=2 -m pytest -q tests/test_mega_moe.py -k smoke_fp4_scatter_pipeline
```

The test checks the selected tile in the launch log, compares sampled
outputs with the quantization-aware reference and changes routes during
graph replay. Compare end-to-end operator time at the same routing
distribution when evaluating the memory tradeoff.
