# PR Summary

**Period**: 2026-08-30 to 2026-09-12 (Iteration 65) | **Total PRs**: 57 (37 from Xe2/Xe3/Xe3P, 20 from Xe4) | **Lines changed**: +21,027 / -7,312

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (37 PRs, +9,916 / -3,591)

> The team unlocked the efficient hardware memory path for several tensor-descriptor shapes that
> previously fell back to slow element-by-element access, including one case that was running up to
> ten times slower than it should. A group of correctness fixes closed off situations where the
> compiler could silently produce wrong results, and a new memory-error test harness found and fixed
> real leaks and out-of-bounds accesses in the backend. Two upstream synchronizations were completed
> with a test pass rate of 99.24 to 99.26 percent.

**Key accomplishments:**
- Recovered up to a tenfold speedup on attention-style workloads by enabling the fast hardware load path for descriptor shapes it previously rejected
- Closed three separate compiler bugs that could silently produce wrong results or fail to compile valid kernels
- Added an automated memory-error test harness to the CI toolbox and fixed the leaks and out-of-bounds accesses it uncovered
- Fixed a driver-level crash that could take down user processes during garbage collection, and cut per-launch overhead for repeatedly dispatched kernels
- Brought the reported register-spill metric in line with the other GPU vendors so that shared tuning heuristics behave correctly on Intel hardware

### Memory Access & Lowering

Extending the hardware 2D block I/O and descriptor paths to shapes and access patterns that
previously fell back to slower generic lowering, plus correctness fixes in those rewrites.

- [#7956 Cap tensor descriptor shape divisibility at the block extent](https://github.com/intel/intel-xpu-backend-for-triton/pull/7956) — Raises the host-side descriptor divisibility cap so a rank-3 descriptor's unit dimension can be proven collapsible, unblocking 2D block loads. (+50/-10, @wdziurdz)
- [#7548 Add Triton Intel GPU gather op lowering](https://github.com/intel/intel-xpu-backend-for-triton/pull/7548) — Lowers `ttig.descriptor_gather` to either predicated LLVM loads or a subgroup gather-load fast path when layout and tile constraints allow. (+786/-4, @chengjunlu)
- [#7948 Map store cache modifiers `ca` and `cv`](https://github.com/intel/intel-xpu-backend-for-triton/pull/7948) — Maps the `ca`/`cv` store cache modifiers instead of aborting the compiler, and stops lowering store `cg`/`cs` to `!nontemporal`. Closes [#7899](https://github.com/intel/intel-xpu-backend-for-triton/issues/7899). (+166/-17, @etiotto)
- [#7938 Reshape `other` in the 1D strided load rewrite](https://github.com/intel/intel-xpu-backend-for-triton/pull/7938) — Reshapes the `other` operand into the delivery encoding so masked 1D strided loads no longer produce ill-typed IR that fails to compile. (+452/-3, @etiotto)
- [#7920 Fix wrong per-warp base in 1D strided load reshape](https://github.com/intel/intel-xpu-backend-for-triton/pull/7920) — Corrects the per-warp base address computed by the 1D strided load reshape, which produced wrong results. (+143/-21, @etiotto)
- [#7901 Stop lowering load `cg`/`cs` to `!nontemporal`](https://github.com/intel/intel-xpu-backend-for-triton/pull/7901) — Removes the `!nontemporal` annotation for `cg`/`cs` load cache modifiers, which did not match their intended cache behavior. Closes [#7843](https://github.com/intel/intel-xpu-backend-for-triton/issues/7843). (+136/-9, @etiotto)
- [#7897 Carry batch strides on `ttig.2d_block_load`](https://github.com/intel/intel-xpu-backend-for-triton/pull/7897) — Adds explicit batch strides to the op so rank > 2 results stop relying on a re-derived stride during LLVM lowering. Closes [#7882](https://github.com/intel/intel-xpu-backend-for-triton/issues/7882). (+243/-10, @aditzhaki)
- [#7852 Fuse reshape for descriptors with a unit middle dimension](https://github.com/intel/intel-xpu-backend-for-triton/pull/7852) — Collapses an Nx1xM descriptor's unit middle dimension so a one-head tile of a `(TOKENS, HEADS, HEAD_DIM)` tensor gets a 2D block load instead of a path up to 10x slower. Closes [#7679](https://github.com/intel/intel-xpu-backend-for-triton/issues/7679). (+205/-70, @wdziurdz)
- [#7867 Default `tt.descriptor_load` to predicated loads](https://github.com/intel/intel-xpu-backend-for-triton/pull/7867) — Makes descriptor loads default to the predicated lowering, matching the three other load/store specializations. (+183/-17, @etiotto)
- [#7826 Lift the H != 1 guard on 1D strided stores](https://github.com/intel/intel-xpu-backend-for-triton/pull/7826) — Removes a guard that made the 1D strided store reshape effectively dead, so multi-row tiles can now become 2D block stores. (+354/-103, @NathanVoldman)

### Correctness & Compiler Analysis

Fixes to layout rematerialization and resource checks that prevent silently wrong results or
compiler aborts, plus new reusable analysis and memory-error tooling.

- [#7892 Stop backward slice at while/warp-specialize results](https://github.com/intel/intel-xpu-backend-for-triton/pull/7892) — Restricts the rematerialization backward slice to a whitelist of ops so `ttg.warp_specialize` and `scf.while` results no longer yield IR that fails its own verifier. Fixes [#7891](https://github.com/intel/intel-xpu-backend-for-triton/issues/7891). (+90/-0, @etiotto)
- [#7962 Fix race condition with same pointer, different encodings](https://github.com/intel/intel-xpu-backend-for-triton/pull/7962) — Rejects rematerialization when a loaded pointer is also stored under a different encoding, closing a thread-to-address mismatch that let threads read the wrong memory. Fixes [#7890](https://github.com/intel/intel-xpu-backend-for-triton/issues/7890). (+167/-0, @whitneywhtsang)
- [#7927 Add unit test for issue #7925](https://github.com/intel/intel-xpu-backend-for-triton/pull/7927) — Adds a regression test covering [#7925](https://github.com/intel/intel-xpu-backend-for-triton/issues/7925). (+50/-0, @anmyachev)
- [#7831 Add ASan/LeakSanitizer harness and fix memory bugs it found](https://github.com/intel/intel-xpu-backend-for-triton/pull/7831) — Adds `scripts/test-triton.sh --asan` to run the C++ and lit suites under LeakSanitizer, and fixes the leaks and memory errors it surfaced. Implements [#5029](https://github.com/intel/intel-xpu-backend-for-triton/issues/5029). (+528/-409, @Niz13)
- [#7320 Add reusable RegisterPressureAnalysis](https://github.com/intel/intel-xpu-backend-for-triton/pull/7320) — Introduces a shared register-pressure analysis that passes can query instead of each rolling its own live-range heuristic. (+474/-102, @etiotto)
- [#7878 Raise `OutOfResources` for oversized static shared memory](https://github.com/intel/intel-xpu-backend-for-triton/pull/7878) — Reports a proper `OutOfResources` error when a kernel's static shared memory exceeds the device limit. (+50/-0, @anmyachev)
- [#7868 Recognize PyTorch floordiv patterns](https://github.com/intel/intel-xpu-backend-for-triton/pull/7868) — Teaches SimplifySignedArithmetic to prove non-negativity through Inductor's bitwise-NOT and guarded-absolute floordiv lowerings. (+228/-3, @whitneywhtsang)

### Upstream Alignment

Periodic synchronization with OpenAI Triton, plus non-functional cleanups that shrink the Intel
backend's divergence from upstream files.

_2 upstream merges from OpenAI Triton (commits `e08ec19`, `5889527`) — pass rate 99.24-99.26%._

- [#7979 Remove unused constant-splat helpers from `TritonLLVMOpBuilder`](https://github.com/intel/intel-xpu-backend-for-triton/pull/7979) — Deletes two callerless splat helpers and rewrites the single `const_val` use, making the shared utility header identical to upstream. (+2/-28, @mieshkiwrk)
- [#7912 Reduce upstream divergence in histogram and print lowering](https://github.com/intel/intel-xpu-backend-for-triton/pull/7912) — Switches to upstream's `unpack/packUniqueTensorElements` API with no change in emitted LLVM. Closes [#7913](https://github.com/intel/intel-xpu-backend-for-triton/issues/7913). (+5/-6, @etiotto)
- [#7873 Use shared `attachAllocationSizeAndOffsetAttr` in AllocateSharedMemory](https://github.com/intel/intel-xpu-backend-for-triton/pull/7873) — Replaces Intel's drifted copy of the allocation-attribute walk with the upstream helper, restoring the missing `allocation.size` handling. (+32/-43, @etiotto)

### Runtime, Tooling & CI

Runtime overhead and crash fixes, corrected spill reporting, and CI/benchmark infrastructure work
including sharded test execution and signed wheel builds.

- [#7989 Update Triton shim package version 3.7.2 to 3.8.0](https://github.com/intel/intel-xpu-backend-for-triton/pull/7989) — Bumps the Triton shim package version. (+6/-6, @anmyachev)
- [#7950 Report `n_spills` in dword-equivalents per lane](https://github.com/intel/intel-xpu-backend-for-triton/pull/7950) — Divides the raw Level Zero spill size by `4 * subgroupSize` so the public `n_spills` matches the CUDA/HIP convention that downstream thresholds are calibrated against; codegen unchanged. (+158/-15, @etiotto)
- [#7761 Never unload `spirv_utils`: fixes GC segfault](https://github.com/intel/intel-xpu-backend-for-triton/pull/7761) — Stops unloading a module whose statically allocated `PyTypeObject` was still referenced by live instances, which segfaulted on the next garbage collection. Fixes [#7682](https://github.com/intel/intel-xpu-backend-for-triton/issues/7682). (+199/-14, @januszjah)
- [#7949 Correct the stale auto-GRF spill threshold (1000 to 0)](https://github.com/intel/intel-xpu-backend-for-triton/pull/7949) — Fixes documentation that reported the auto-GRF-256 retry threshold as 1000 bytes when any spill triggers the retry. (+6/-4, @etiotto)
- [#7703 Cache kernel `num_args` per specialization](https://github.com/intel/intel-xpu-backend-for-triton/pull/7703) — Caches the shared-memory-binding decision per kernel specialization instead of re-querying SYCL kernel info on every launch, cutting per-launch overhead for repeated dispatch. (+43/-32, @NathanVoldman)
- [#7921 Add support for sharded CI](https://github.com/intel/intel-xpu-backend-for-triton/pull/7921) — Adds test sharding support and splits the language suite into two shards. (+77/-28, @gshimansky)
- [#7261 Add Wan torch inductor tests](https://github.com/intel/intel-xpu-backend-for-triton/pull/7261) — Adds a vLLM inductor test suite with a Wan2.2 test file. Closes [#7283](https://github.com/intel/intel-xpu-backend-for-triton/issues/7283). (+795/-1, @quinnlp)
- [#7893 Update `vllm` pin](https://github.com/intel/intel-xpu-backend-for-triton/pull/7893) — Advances the vLLM pin with no benchmark performance impact. Closes [#7871](https://github.com/intel/intel-xpu-backend-for-triton/issues/7871). (+9/-34, @quinnlp)
- [#7911 Grant `id-token` to benchmark wheel-build jobs for Sigstore signing](https://github.com/intel/intel-xpu-backend-for-triton/pull/7911) — Adds the `id-token: write` permission that the new signing step needs, unblocking benchmark workflows that were failing at startup validation. (+24/-4, @quinnlp)
- [#7874 Unskip KDA tests](https://github.com/intel/intel-xpu-backend-for-triton/pull/7874) — Re-enables the vLLM KDA tests. (+24/-23, @quinnlp)
- [#7932 Move CodeQL build toolchain install into a reusable action](https://github.com/intel/intel-xpu-backend-for-triton/pull/7932) — Extracts the gcc/libffi install into a composite action so other workflows needing a C compiler can reuse it. (+19/-8, @kwasd)
- [#7914 Run SGLang BMG tests on b60 instead of b580](https://github.com/intel/intel-xpu-backend-for-triton/pull/7914) — Moves the SGLang BMG suite to `b60` runners to reduce load on `b580`. (+4/-6, @quinnlp)
- [#7900 Use `rss-ubuntu-2404` runner for CodeQL workflow](https://github.com/intel/intel-xpu-backend-for-triton/pull/7900) — Switches the CodeQL analyze and report jobs to the `rss-ubuntu-2404` runner label. (+17/-2, @kwasd)
- [#7840 Sign nightly and benchmarks wheels with keyless Sigstore](https://github.com/intel/intel-xpu-backend-for-triton/pull/7840) — Attaches a Sigstore bundle to each nightly and benchmark wheel so consumers can verify wheel origin without stored keys. (+48/-1, @kwasd)
- [#7881 Use wheels from partially-failed nightly runs](https://github.com/intel/intel-xpu-backend-for-triton/pull/7881) — Lets the vLLM install script take wheels from the latest run even when an unrelated Python version failed, avoiding pin/commit mismatch errors. (+61/-25, @whitneywhtsang)
