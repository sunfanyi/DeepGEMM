# Schedule compact FP4 panels near large row boundaries

Estimate the probability of a short final panel under uniform top-k routing. Use a single compact grid only when the packed reduction dimension fits one copy stripe and the expected tail work can fill a wave. Keep the existing two-grid vote for smaller problems. Use the same copy budget for the payload and scales.

The estimate is a launch hint. The actual expert row count determines masking, pairing and the row extent of each matrix operation. Uneven peer counts still participate in publication and release. The kernel does not inspect future requests.

Compare fixed and padded calls, hot routes, masked rows, replay and a zero-input peer with `tests/test_fp4_panels.py`. The estimate does not guarantee a speedup for skewed loads.

## Paired work and scale readiness

The copy queue retains a ticket for each physical panel. On a fixed compact
grid with one copy stripe and at most one warp of local experts, the compute
queue skips panels already covered by a paired operation. Both queues derive
the same expert permutation from current row counts. A light independent
tail can fill the last wave while paired work starts earlier. Row offsets
and the order of experts in the result remain unchanged.

Independent compact panels use three operand stages. Paired panels retain
their existing storage and depth. Prefix scans use half warps. When multiple
blocks prepare an expert's scales, each row resolves its source once before
the block copies the scale vectors. The last writer still publishes readiness.
