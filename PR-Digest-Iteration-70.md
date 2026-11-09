# PR Summary

**Period**: 2026-11-08 to 2026-11-21 (Iteration 70) | **Total PRs**: 5 (Xe2/Xe3/Xe3P) | **Lines changed**: +1,131 / -1,327

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (5 PRs, +1,131 / -1,327)

> In the first two days of the iteration, grouped matrix-multiply kernels whose row bounds are only known at run time gained access to the hardware's fast block-load path, and an upstream Triton optimization that removes more layout conversions was ported with a guard against a slowdown it caused in one kernel. Autotuning became more robust, now skipping configurations that need more threads than the hardware allows instead of aborting. An obsolete compiler pass was removed and the vLLM integration was updated with no performance change.

**Key accomplishments:**
- Grouped matrix-multiply kernels with run-time row bounds can now use hardware 2D block loads instead of element-by-element masked loads
- Ported an upstream Triton layout optimization while keeping one microscaling-format conversion kernel from becoming about 2x slower
- Autotuning no longer aborts on configurations that exceed the work-group size; they are rejected at compile time and skipped
- Removed about 1,100 lines of an unused compiler pass that a fix in the underlying analysis made redundant
- Moved the vLLM integration to a newer version with no benchmark impact on B580

### Memory Access & Lowering

Extending hardware 2D block reads to loads whose bounds are only known at run time.

- [#8615 Permit block IO in `MaterializeBlockPointer` for row-limit masked loads](https://github.com/intel/intel-xpu-backend-for-triton/pull/8615) — Lets loads masked by a run-time row bound (e.g. grouped GEMM) get `ttig.block_io`, with the bound lowered to the 2D block load's height; completes the prefetch side merged in [#8664](https://github.com/intel/intel-xpu-backend-for-triton/issues/8664) and fixes [#8565](https://github.com/intel/intel-xpu-backend-for-triton/issues/8565). (+692/-47, @anmyachev)

### Compiler Pipeline

Layout-conversion improvements from upstream and removal of a redundant pass.

- [#8681 Hoist converts over multiple ext/broadcast ops](https://github.com/intel/intel-xpu-backend-for-triton/pull/8681) — Ports [triton-lang/triton#12298](https://github.com/triton-lang/triton/issues/12298) so RemoveLayoutConversions hoists a convert above chains of ext/broadcast ops, skipping store-protected converts so `_upcast_from_mxfp` keeps main's codegen (the unguarded port was 1.9–2.3x slower on B580); fixes [#8555](https://github.com/intel/intel-xpu-backend-for-triton/issues/8555). (+100/-29, @etiotto)
- [#8684 Remove `SpeculateSignedDivRem` pass](https://github.com/intel/intel-xpu-backend-for-triton/pull/8684) — Deletes the never-scheduled pass and its `SignedDivRemDeduction` analysis, now redundant because [#8610](https://github.com/intel/intel-xpu-backend-for-triton/issues/8610) recovers the same AxisInfo deductions in place. (+8/-1097, @whitneywhtsang)

### Autotuning & CI Reliability

Keeping autotuning runs alive on invalid configs and keeping the vLLM integration current.

- [#8659 Update pin](https://github.com/intel/intel-xpu-backend-for-triton/pull/8659) — Bumps the vLLM pin, closing [#8661](https://github.com/intel/intel-xpu-backend-for-triton/issues/8661) and filing [#8680](https://github.com/intel/intel-xpu-backend-for-triton/issues/8680) for a failing vLLM FP8 quantization test; no vLLM benchmark impact on B580 CI. (+160/-146, @quinnlp)
- [#8632 Raise OutOfResources when num_warps * warp_size > wg size](https://github.com/intel/intel-xpu-backend-for-triton/pull/8632) — Checks num_warps × warp_size against the maximum work-group size after the threads-per-warp annotation, raising `OutOfResources` so the autotuner skips the config instead of failing at launch; closes [#8614](https://github.com/intel/intel-xpu-backend-for-triton/issues/8614). (+168/-1, @dudilester)
