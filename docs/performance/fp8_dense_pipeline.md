# Channelwise FP8 dense pipeline

A persistent block can start loading its next tile while it scales and
stores the current result. The old scale vectors share space with the
operand stages. All threads must read both scales and reach the barrier
before a new copy may overwrite those stages.

The dense scheduler advances once per tile. The first tile fills the
pipeline normally. Each subsequent tile inherits committed copy groups
and advances its K iterator over them. One warp issues both successor
operands. The initial fill and steady K loop retain their copy policy.
The last tile issues no successor loads. The same stage count controls both ends of this handoff.

This applies to E4M3 operands with one warp group along K and an empty
epilogue storage type. Other configurations keep the ordinary prologue.
Problem dimensions and the presence of a successor remain runtime data.

Run `python -m pytest -q tests/test_fp8_dense_pipeline.py` on a supported
device. The tests compare against products of the actual quantized inputs
and check output guards. For performance comparisons, use the same tile
and grid settings and measure single-tile and multi-wave cases separately.

## Separate scale storage

For eligible three-stage tiles on M890, the operand buffers alone already
use more than half the shared store. If each lane handles at most one scale
per axis and both arrays fit in the remaining space, the first refill can
issue the scale loads into independent storage. The final wait covers these
loads before consumption. The successor can then refill its operands before
the current scales are read. Other tiles retain the shared-stage barrier.
