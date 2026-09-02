# PR Summary

**Period**: 2026-08-30 to 2026-09-12 (Iteration 65) | **Total PRs**: 14 (14 from Xe2/Xe3/Xe3P) | **Lines changed**: +3,889 / -2,279

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (14 PRs, +3,889 / -2,279)

> This period was dominated by unblocking the hardware-accelerated 2D memory path for
> shapes that were previously falling back to slow generic loads — one attention-style
> tensor layout was running up to ten times slower than necessary and is now fixed. A
> latent correctness bug in batched 2D loads that could silently read the wrong memory
> was found and repaired. The team also landed reusable register-pressure analysis
> infrastructure that future optimization passes can build on, and continued reducing
> the maintenance gap against upstream Triton. One upstream synchronization was
> completed, holding the test pass rate at 99.24%.

**Key accomplishments:**
- Unlocked hardware 2D block memory access for two tensor shapes that previously fell back to a much slower path, one of them up to ten times slower
- Fixed a silent correctness bug where batched loads could address the wrong memory for non-contiguous tensors
- Delivered a reusable register-pressure analysis that future performance passes can consume instead of each re-implementing their own estimate
- Improved compiler-generated code for PyTorch-originated integer division patterns
- Made oversized shared-memory requests fail with a clear, actionable error instead of an opaque failure
- Hardened release engineering: nightly and benchmark wheels are now cryptographically signed

### Memory Access & Lowering

Work on the 2D block load/store path — extending which tensor shapes qualify for hardware-accelerated memory access, and fixing address computation for batched tiles.

- [#7897 Carry batch strides on `ttig.2d_block_load`](https://github.com/intel/intel-xpu-backend-for-triton/pull/7897) — Adds explicit batch-dimension strides to the op so LLVM lowering no longer re-derives a single wrong multiplier from tile-plane parameters; fixes [#7882](https://github.com/intel/intel-xpu-backend-for-triton/issues/7882). (+243/-10, @aditzhaki)
- [#7852 Fuse reshape for descriptors with a unit middle dimension](https://github.com/intel/intel-xpu-backend-for-triton/pull/7852) — Collapses Nx1xM descriptor shapes (a one-head tile of a TOKENS/HEADS/HEAD_DIM tensor) so a 2D block load can be emitted instead of a up-to-10x-slower pointer load; closes [#7679](https://github.com/intel/intel-xpu-backend-for-triton/issues/7679). (+205/-70, @wdziurdz)
- [#7867 Default `tt.descriptor_load` to predicated loads](https://github.com/intel/intel-xpu-backend-for-triton/pull/7867) — Makes descriptor loads match the other three predicated-instruction specializations by defaulting on, producing straight-line control flow instead of a branch diamond. (+183/-17, @etiotto)
- [#7826 Lift the H != 1 guard on 1D strided stores](https://github.com/intel/intel-xpu-backend-for-triton/pull/7826) — Removes a guard that made the 1D strided store reshape effectively dead, restoring the transform for the multi-row cases where the benefit actually lives. (+354/-103, @NathanVoldman)

### Analysis & Compiler Infrastructure

New reusable analysis, arithmetic pattern recognition, and consolidation of duplicated logic against upstream helpers.

- [#7912 Reduce upstream divergence in histogram and print lowering](https://github.com/intel/intel-xpu-backend-for-triton/pull/7912) — NFC realignment of two Intel lowering files onto the tensor-element APIs upstream is evolving; closes [#7913](https://github.com/intel/intel-xpu-backend-for-triton/issues/7913). (+5/-6, @etiotto)
- [#7868 Recognize PyTorch floordiv patterns](https://github.com/intel/intel-xpu-backend-for-triton/pull/7868) — Teaches SimplifySignedArithmetic the two idioms PyTorch Inductor emits for floor division, enabling the signed-to-unsigned division rewrite it previously missed. (+228/-3, @whitneywhtsang)
- [#7320 Add reusable `RegisterPressureAnalysis`](https://github.com/intel/intel-xpu-backend-for-triton/pull/7320) — Predicts per-thread GRF pressure from TTGIR by peak live-set byte size, replacing two ad-hoc implementations; pointers now correctly contribute 8 bytes per element. Closes [#7319](https://github.com/intel/intel-xpu-backend-for-triton/issues/7319). (+474/-102, @etiotto)
- [#7878 Raise `OutOfResources` for oversized static shared memory](https://github.com/intel/intel-xpu-backend-for-triton/pull/7878) — Reports an explicit OutOfResources error when a kernel's static shared-memory request exceeds the device limit. (+50/-0, @anmyachev)
- [#7873 Use shared `attachAllocationSizeAndOffsetAttr` in AllocateSharedMemory](https://github.com/intel/intel-xpu-backend-for-triton/pull/7873) — Deletes Intel's drifted copy of the allocation-attribute walk in favor of the upstream helper that upstream, NVIDIA and AMD all call. (+32/-43, @etiotto)

### Upstream Alignment

_1 upstream merge from OpenAI Triton (commit `5889527`) — pass rate 99.24%._

### Test & CI Reliability

Runner rebalancing, wheel supply-chain signing, and making the vLLM pin update resilient to partial nightly failures.

- [#7914 Run SGLang BMG tests on b60 instead of b580](https://github.com/intel/intel-xpu-backend-for-triton/pull/7914) — Moves the SGLang BMG suite to the b60 runner to reduce b580 contention. (+4/-6, @quinnlp)
- [#7900 Use rss-ubuntu-2404 runner for CodeQL workflow](https://github.com/intel/intel-xpu-backend-for-triton/pull/7900) — Switches the CodeQL analyze and report jobs off the code-scanning runner label. (+17/-2, @kwasd)
- [#7840 Sign nightly and benchmarks wheels with keyless Sigstore](https://github.com/intel/intel-xpu-backend-for-triton/pull/7840) — Adds OIDC-based Sigstore signing bundles to nightly and benchmark wheel artifacts so consumers can verify origin. (+48/-1, @kwasd)
- [#7881 Use wheels from partially-failed nightly runs](https://github.com/intel/intel-xpu-backend-for-triton/pull/7881) — Lets the vLLM installer take wheels from a run where only some Python versions failed, avoiding spurious commit-mismatch errors. (+61/-25, @whitneywhtsang)
