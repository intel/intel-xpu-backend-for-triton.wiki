# PR Summary

**Period**: 2026-04-13 to 2026-04-26 (Iteration 55) | **Total PRs**: 29 (23 from Xe2/Xe3/Xe3P, 6 from Xe4) | **Lines changed**: +8,943 / -5,627 (Xe2/Xe3/Xe3P) +13,747 / -6,558 (Xe4)

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (23 PRs, +8,943 / -5,627)

> The team completed the final steps of the block pointer to tensor descriptor migration,
> including python-only block pointer rewriting and removal of remaining legacy code. New
> efficient memory access paths convert contiguous descriptor gather and scatter operations
> into hardware 2D block I/O. A critical correctness fix prevented LLVM from exploiting
> undefined behavior in masked division/remainder. Two upstream synchronizations were
> completed with pass rates of 97.77–99.55%.

**Key accomplishments:**
- Completed the block pointer to tensor descriptor migration with python-only frontend rewriting
- Added efficient 2D block I/O rewrites for contiguous descriptor gather and scatter operations
- Fixed a critical bug where LLVM O3 exploited masked div/rem undefined behavior to produce wrong results
- Fixed a dominance violation in layout conversion hoisting that could cause verifier failures
- Switched the XPU runtime to a static kernel launcher for lower dispatch overhead

### Block Pointer Modernization

Final migration steps and new 2D block I/O paths for descriptor operations.

- [#6584 Rewrite contiguous descriptor_gather to 2D block loads](https://github.com/intel/intel-xpu-backend-for-triton/pull/6584) — Detects contiguous descriptor gather patterns and rewrites them into hardware 2D block load sequences. (+568/-45, @etiotto)
- [#6604 Rewrite contiguous descriptor_scatter to descriptor_store](https://github.com/intel/intel-xpu-backend-for-triton/pull/6604) — Converts contiguous scatter patterns into descriptor store ops for efficient 2D block stores. (+402/-105, @etiotto)
- [#6696 Reland "Rewrite block pointer to be python-only"](https://github.com/intel/intel-xpu-backend-for-triton/pull/6696) — Completes the migration of block pointer rewriting to Python frontend. Fixes [#6353](https://github.com/intel/intel-xpu-backend-for-triton/issues/6353). (+97/-625, @whitneywhtsang)
- [#6666 Lower block pointers to tensor descriptors in frontend](https://github.com/intel/intel-xpu-backend-for-triton/pull/6666) — Adds Python frontend lowering path from block pointers to tensor descriptor operations. (+74/-9, @whitneywhtsang)
- [#6655 Conditionally pre-apply alignment in descriptor load lowering](https://github.com/intel/intel-xpu-backend-for-triton/pull/6655) — Applies 64-byte alignment compensation conditionally based on descriptor metadata. (+46/-13, @whitneywhtsang)
- [#6691 Refactor 1D strided store into reusable helpers](https://github.com/intel/intel-xpu-backend-for-triton/pull/6691) — Extracts shared logic for 1D strided store reshape into standalone utility functions. (+134/-102, @etiotto)
- [#6695 Add H==1 test coverage for 1D strided store reshape](https://github.com/intel/intel-xpu-backend-for-triton/pull/6695) — Adds test cases covering single-row tile edge cases in the strided store path. (+118/-63, @whitneywhtsang)
- [#6682 Restrict 1D strided store reshape to single row tiles](https://github.com/intel/intel-xpu-backend-for-triton/pull/6682) — Prevents incorrect reshape when tile height exceeds 1 row. (+12/-7, @wdziurdz)
- [#6687 Remove remaining Intel block pointer references](https://github.com/intel/intel-xpu-backend-for-triton/pull/6687) — Cleans up residual block pointer code paths after migration. (+23/-58, @whitneywhtsang)

### Compiler Pipeline & Correctness

Undefined behavior fix, dominance violation repair, and runtime improvements.

- [#6675 Fix masked div/rem UB exploitation by LLVM O3](https://github.com/intel/intel-xpu-backend-for-triton/pull/6675) — Prevents LLVM from exploiting undefined behavior in masked division/remainder operations that produced wrong results. (+120/-93, @etiotto)
- [#6681 Fix dominance violation in hoistConvertOnTopOfExtOrBroadcast](https://github.com/intel/intel-xpu-backend-for-triton/pull/6681) — Corrects IR dominance ordering when hoisting layout conversions above extension/broadcast ops. (+88/-13, @wdziurdz)
- [#6650 Switch to static launcher](https://github.com/intel/intel-xpu-backend-for-triton/pull/6650) — Replaces dynamic kernel dispatch with a static launcher for lower overhead. (+865/-450, @anmyachev)
- [#6534 Enable tests from test_debug.py](https://github.com/intel/intel-xpu-backend-for-triton/pull/6534) — Re-enables debug tests that were previously skipped. (+60/-44, @mieshkiwrk)

### Upstream Alignment

_2 upstream merges from OpenAI Triton (commits `43badaa`, `09a2aad`) — pass rate 97.77–99.55%._

### Test, CI & Benchmarks

vLLM integration, benchmark additions, and CI workflow improvements.

- [#6610 Add fused moe to benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/6610) — Adds fused mixture-of-experts kernel to the benchmark suite. (+489/-0, @chengjunlu)
- [#6617 Move vLLM benchmarks to triton_kernels_benchmark package](https://github.com/intel/intel-xpu-backend-for-triton/pull/6617) — Consolidates vLLM benchmarks into the shared benchmark infrastructure. (+29/-29, @quinnlp)
- [#6601 Add vllm-tests bmg workflow](https://github.com/intel/intel-xpu-backend-for-triton/pull/6601) — Creates a dedicated CI workflow for running vLLM tests on BMG hardware. (+15/-0, @quinnlp)
- [#6686 Fix BMG workflow and move reports to reusable workflow](https://github.com/intel/intel-xpu-backend-for-triton/pull/6686) — Fixes BMG CI workflow and extracts report generation into a reusable component. (+11/-68, @whitneywhtsang)
- [#6703 Fix stale swiglu_opts indices in xe2 triton_kernels skiplist](https://github.com/intel/intel-xpu-backend-for-triton/pull/6703) — Updates shifted parametrize indices after upstream added a new test case. (+10/-10, @exolyr)
- [#6670 Remove malformed section in vLLM patch](https://github.com/intel/intel-xpu-backend-for-triton/pull/6670) — Cleans up invalid patch section that caused application warnings. (+19/-64, @quinnlp)
- [#6467 Remove cuda -> xpu replacements from vllm-fix.patch](https://github.com/intel/intel-xpu-backend-for-triton/pull/6467) — Eliminates cuda-to-xpu string replacements now handled natively by vLLM. (+2/-127, @quinnlp)
- [#6599 Update PyTorch pin](https://github.com/intel/intel-xpu-backend-for-triton/pull/6599) — Updates PyTorch dependency version for CI stability. (+3/-58, @anmyachev)
- [#6679 Loosen CPU RAM check in gemm_postop_addmatrix int8 benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/6679) — Relaxes memory threshold to allow benchmark execution on smaller systems. (+6/-4, @whitneywhtsang)
