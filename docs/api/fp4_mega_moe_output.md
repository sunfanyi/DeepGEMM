# Optionally return row-scaled FP8 from the FP4 reduction

Pass `return_fp8=True` to request E4M3 rows and FP32 scales alongside the mandatory BF16 destination. Check `deep_gemm.mega.SUPPORTS_FP4_REDUCE_FP8` when supporting older releases. The result is `None` unless the launched reduction emits both tensors. Split synchronization, insufficient scratch and unsupported layouts use the BF16 result. Existing calls retain their original behavior.

The caller must accept either result format. When a single wave of BF16 reduction teams covers the input, the reduction can retain more parallelism by processing one row with two warps. The dispatch decision uses the actual scatter launch and local row count. Short indexed panels use the wide-grid floor. Routing values and device counters are never copied to the host for this choice.

Codes use the rounded BF16 sum. For a row peak p, the dequantization scale is max(p / 448, 1 / (448 × 512)). Multiply by min(448 / p, 448 × 512) before conversion, using the upper limit for zero. Keep the two divisions independent.

The returned tensors borrow the input scale workspace. Consume them on the launch stream before the next pre-dispatch, reuse, graph replay or destruction of that workspace or an alias. Copy before storing them beyond this interval. A separate stream needs ordering in both directions. No new persistent allocation is required.

Run `tests/test_output.py` with eight distributed workers to check the ordinary entry, scratch eligibility, poisoned storage, split synchronization and the downstream projection.
