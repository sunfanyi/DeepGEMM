# Extend the FP4 scatter pipeline within the residency budget

Keep two slots for the indexed scatter pipeline. Extend only the wide warp pipeline from three slots to six when the combined shared storage fits without lowering the estimated number of resident blocks. Each extra slot stores 32 rows of BF16 values. The ready and free barriers use disjoint IDs.

The producer and consumer must wrap at the same pipeline depth. All issued stores must drain before publication. The split synchronization path and narrow fallback retain the original layout where the larger ring is ineligible. Profile the complete call, including synchronization and reduction. More slots can increase contention even if estimated residency is unchanged.
