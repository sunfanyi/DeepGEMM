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

For other single-stripe compact grids, each warp scans the copy table
in windows of 32 physical panels. It excludes short tails already computed
by the preceding panel and maps the remaining compute tickets back to
physical panels. Tickets increase within a CTA, so the warp can reuse its
current window without a separate compute table. Copy readiness still
uses the original physical panel indices.

Independent compact panels use three operand stages. Paired panels retain
their existing storage and depth. Prefix scans use half warps. When multiple
blocks prepare an expert's scales, each row resolves its source once before
the block copies the scale vectors. The last writer still publishes readiness.

## Distributed grid selection

For 16 or 32 ranks, dispatch can select between two L1 grids on every
replay. If all senders need the same cost model, each owner sums its local
expert counts across senders and publishes its compact and wide costs.
Take the two maxima independently. They can come from different owners.
The balanced, light and empty shortcuts still precede the exchange.

The scores use one word per owner in the existing signal padding. A reader
clears its local slot before scatter joins the group. Mixed boundaries,
a missing vote or a generation reset retain the direct count reads.
Deploy the same dispatch protocol on every rank in the group.
