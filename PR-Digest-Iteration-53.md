# PR Summary

**Period**: 2026-03-15 to 2026-03-28 (Iteration 53) | **Total PRs**: 6 (from Xe2/Xe3/Xe3P) | **Lines changed**: +437 / -57

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (6 PRs, +437 / -57)

> The team fixed a block I/O tile-size selection bug for transposed layouts, reordered the TensorDescToBlockPointer pass for correctness, and improved error handling in the ZEBIN compilation path.

**Key accomplishments:**
- Fixed a block I/O tile-size bug that produced incorrect transposed 2D block loads when row and memory-contiguous dimensions differ
- Reordered TensorDescToBlockPointer after MaterializeBlockPointer to resolve issue [#5684](https://github.com/intel/intel-xpu-backend-for-triton/issues/5684)
- Improved GPU error reporting by raising Intel-specific exceptions from ZEBIN compilation

### Memory Access & Lowering

Tensor descriptor and 2D block I/O correctness fixes.

- [#6365 Fix issue in getBlockIOTileSize for transposed case where rowDim differs from memory-contiguous dim](https://github.com/intel/intel-xpu-backend-for-triton/pull/6365) — (+38/0, @chengjunlu)
- [#6331 Move TensorDescToBlockPointer after MaterializeBlockPointer](https://github.com/intel/intel-xpu-backend-for-triton/pull/6331) — (+320/-8, @whitneywhtsang)

### Analysis & Correctness

Error handling improvements for GPU compilation.

- [#6369 Raise IntelGPUError in make_zebin instead of RuntimeError](https://github.com/intel/intel-xpu-backend-for-triton/pull/6369) — (+72/-9, @anmyachev)

### Test & CI Reliability

Skip list maintenance and runtime regression revert.

- [#6372 Remove verified-passing tests from xe2 debug skiplist (issue #6067)](https://github.com/intel/intel-xpu-backend-for-triton/pull/6372) — (+0/-6, @copilot-swe-agent)
- [#6363 Revert "Use event-less SYCL APIs whenever possible"](https://github.com/intel/intel-xpu-backend-for-triton/pull/6363) — (+6/-33, @whitneywhtsang)
- [#6366 Update spirv-llvm-translator.conf](https://github.com/intel/intel-xpu-backend-for-triton/pull/6366) — (+1/-1, @glados-intel)
