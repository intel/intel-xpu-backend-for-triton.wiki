# PR Summary

**Period**: 2026-08-16 to 2026-08-29 (Iteration 64) | **Total PRs**: 25 (15 from Xe2/Xe3/Xe3P, 10 from Xe4) | **Lines changed**: +7,035 / -988

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (15 PRs, +2,831 / -419)

> The team fixed multiple correctness bugs across the compiler stack while expanding FP8 conversion support and improving host tensor descriptor specialization. Three upstream synchronizations were completed with a 99.3% test pass rate.

**Key accomplishments:**
- Fixed six critical defects in mask removal optimization that caused crashes and unsound code transformations
- Fixed four silent miscompiles in loop distribution affecting loop-carried values and pure operations
- Rewrote FP8 to FP16 conversion using a more efficient six-operation sequence from oneDNN
- Capped host tensor descriptor shape divisibility to prevent unbounded JIT compilation
- Enabled cache control annotations by default on non-Windows platforms

### Memory Access & Lowering

Improvements to tensor descriptor specialization and FP8 conversion operations.

- [#7797 Cap shape divisibility specialization at 4](https://github.com/intel/intel-xpu-backend-for-triton/pull/7797) — Caps host tensor descriptor shape divisibility specialization at 4 to match hardware 2D block I/O requirements. (+46/-19, @whitneywhtsang)
- [#7793 Use max divisibility for bounded specialization](https://github.com/intel/intel-xpu-backend-for-triton/pull/7793) — Encodes maximum power-of-2 divisibility for tensor descriptor shapes to prevent unbounded JIT compilation. (+258/-55, @whitneywhtsang)
- [#7775 Rewrite fp8e4m3 -> fp16 with oneDNN sequence](https://github.com/intel/intel-xpu-backend-for-triton/pull/7775) — Replaces 20-op FP8E4M3 to FP16 converter with oneDNN's 6-op sequence for faster conversion. (+182/-101, @etiotto)
- [#7772 Propagate Inf/NaN in fp8e4m3 / fp8e5m2 -> bf16 conversion](https://github.com/intel/intel-xpu-backend-for-triton/pull/7772) — Fixes FP8 reserved encodings (Inf/NaN) to propagate correctly in bf16 conversions instead of producing finite values. (+170/-52, @etiotto)
- [#7717 Enable AnnotateCacheControl pass by default except on Windows](https://github.com/intel/intel-xpu-backend-for-triton/pull/7717) — Enables AnnotateCacheControl pass by default on non-Windows platforms for better memory performance. (+3/-1, @etiotto)
- [#7205 Allow block_io on masked loads](https://github.com/intel/intel-xpu-backend-for-triton/pull/7205) — Removes guard preventing block_io on masked loads after driver bug fix. (+0/-30, @whitneywhtsang)

### Analysis & Correctness

Critical bug fixes preventing incorrect code generation and crashes.

- [#7791 Fix crashes and unsound mask drops](https://github.com/intel/intel-xpu-backend-for-triton/pull/7791) — Fixes six defects in TritonIntelRemoveMasks: null RAUW crashes, double yields, and unsound mask drops. (+447/-43, @etiotto)
- [#7752 Clamp remainder divisibility to the result contiguity](https://github.com/intel/intel-xpu-backend-for-triton/pull/7752) — Fixes remainder divisibility deduction to clamp to result contiguity, preventing incorrect divisibility claims. (+49/-1, @whitneywhtsang)

### Compiler Infrastructure

Pass fixes and MLIR lowering improvements.

- [#7792 Move OpToFuncCallLowering to nested namespace to fix ODR violation](https://github.com/intel/intel-xpu-backend-for-triton/pull/7792) — Moves OpToFuncCallLowering to mlir::triton::intel namespace to fix ODR violation causing XLA linker segfaults. (+4/-3, @whitneywhtsang)
- [#7756 Fix arith.bitcast on multi-element tensors in LLVM l…](https://github.com/intel/intel-xpu-backend-for-triton/pull/7756) — Fixes arith.bitcast lowering on multi-element tensors by emitting per-element scalar bitcasts instead of invalid struct bitcasts. (+76/-0, @NathanVoldman)
- [#7751 Fix silent miscompiles, crash, and dropped loop attributes](https://github.com/intel/intel-xpu-backend-for-triton/pull/7751) — Fixes LoopDistribute pass: frozen iter_args, deleted pure ops, region capture crashes, and dropped loop attributes. (+1214/-38, @etiotto)

### Performance Optimization

Runtime performance improvements through kernel launch optimizations.

- [#7740 Speed up JIT kernel launch by reading `TRITON_DUMP_LAUNCH_PARAMS` once](https://github.com/intel/intel-xpu-backend-for-triton/pull/7740) — Reads TRITON_DUMP_LAUNCH_PARAMS once in constructor instead of on every kernel launch, reducing launch overhead by 8%. (+2/-1, @mieshkiwrk)
- [#7670 Re-land event-less kernel submission](https://github.com/intel/intel-xpu-backend-for-triton/pull/7670) — Re-lands event-less kernel submission with PTI workaround and LTS driver gating. (+104/-23, @mieshkiwrk)

### Test & CI Reliability

CI workflow improvements and vLLM integration updates.

- [#7810 Fix on-label workflow canceling runs when multiple benchmark labels are added](https://github.com/intel/intel-xpu-backend-for-triton/pull/7810) — Fixes on-label workflow to check all PR labels once instead of canceling when multiple benchmark labels are added. (+12/-12, @whitneywhtsang)
- [#7769 Add PR path change triggers to vLLM test workflows](https://github.com/intel/intel-xpu-backend-for-triton/pull/7769) — Adds PR path change triggers to vLLM test workflows for automatic test runs on relevant changes. (+18/-2, @quinnlp)
- [#7766 Update pin to `017e9f4448b700e85ee16023287b025693c72b9e`](https://github.com/intel/intel-xpu-backend-for-triton/pull/7766) — Updates vLLM pin to 017e9f4 fixing gdn_attn test failures and closes issues [#7767](https://github.com/intel/intel-xpu-backend-for-triton/issues/7767) and [#7705](https://github.com/intel/intel-xpu-backend-for-triton/issues/7705). (+63/-32, @quinnlp)
- [#7741 Add `batched_moe` tests to the `vllm-tdesc` test-suite](https://github.com/intel/intel-xpu-backend-for-triton/pull/7741) — Adds batched_moe kernel tests to vllm-tdesc test suite with VLLM_TRITON_USE_TD environment variable support. (+79/-21, @quinnlp)
- [#7630 Split Windows build](https://github.com/intel/intel-xpu-backend-for-triton/pull/7630) — Splits Windows CI build step to run on any available Windows machine without GPU requirement. (+113/-20, @kwasd)

### Upstream Alignment

_3 upstream merges from OpenAI Triton — pass rate 99.3%._
