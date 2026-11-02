# PR Summary

**Period**: 2026-10-25 to 2026-11-07 (Iteration 69) | **Total PRs**: 30 (Xe2/Xe3/Xe3P) | **Lines changed**: +19,459 / -4,605

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (30 PRs, +19,459 / -4,605)

> Nine days into the iteration, the team sped up matrix-multiply and attention kernels: fp8 matrix multiplies
> with a bf16 result now run on the matrix engine of Arc B-series and Max-series GPUs, a layout fix removes a
> costly data reshuffle from 3-D attention kernels, and kernels whose loops share one guard now take a single
> branch. A data-corruption bug in tensor descriptor accesses near the left edge of a tensor was fixed. Four
> upstream synchronizations were completed with a 99.02% test pass rate.

**Key accomplishments:**
- Moved fp8 matrix multiplies with a bf16 result onto the GPU's matrix engine on GPUs without native fp8 support, instead of the general-purpose multiply-add path
- Cut the run time of a 3-D flash-attention kernel by about 16% on Arc B580 by removing a redundant data reshuffle through shared memory
- Fixed a silent data-corruption bug where tensor descriptor loads and stores at negative column offsets could read or overwrite memory next to the tensor
- Restored fused multiply-add as the default after an upstream change silently turned it off, recovering a roughly 20% slowdown in one fp8 attention configuration
- Moved register file size requests onto the kernel itself, added three new sizes for Crescent Island, and now report the size the compiler actually chose

### Performance & Code Generation

Faster matrix-multiply and attention code through matrix-engine use, layout and branch simplification, cache hints and native math.

- [#8606 Assume pid_m/pid_n non-negative in gemm-tensor-of-ptr](https://github.com/intel/intel-xpu-backend-for-triton/pull/8606) — Adds `tl.assume` hints to the tensor-of-pointers GEMM benchmark so the B column offset remainders become unsigned and the B pointers stay contiguous. (+6/-0, @whitneywhtsang)
- [#8563 Keep the DPAS encoding through reshapes whose inferred linear layout equals it](https://github.com/intel/intel-xpu-backend-for-triton/pull/8563) — RemoveLayoutConversions reuses a `tt.dot`'s DPAS encoding when a reshape infers an equivalent `#linear` layout, removing a 32 KB SLM convert before the store in 3-D attention kernels (B580: 7.44 → 6.28 ms, −15.6%). Part of [#8511](https://github.com/intel/intel-xpu-backend-for-triton/issues/8511). (+169/-2, @etiotto)
- [#8575 Default `TRITON_ALLOW_FP_FUSION` to `True`](https://github.com/intel/intel-xpu-backend-for-triton/pull/8575) — Restores FP fusion by default after upstream made it opt-in, recovering fp8 tensor-descriptor unified attention prefill on B580 (16 → 20.4 TFLOPS); non-descriptor fp8 prefill is ~18% slower with fusion, see [#8573](https://github.com/intel/intel-xpu-backend-for-triton/issues/8573). (+7/-6, @quinnlp)
- [#8540 Use DPAS for fp8 dots with a bf16 accumulator](https://github.com/intel/intel-xpu-backend-for-triton/pull/8540) — On targets without fp8 DPAS (e.g. BMG, PVC), fp8 × fp8 → bf16 dots, mixed fp8 formats included, are extended to fp16, accumulated in fp32 on DPAS and rounded to bf16 once, instead of taking the FMA path. Closes [#8497](https://github.com/intel/intel-xpu-backend-for-triton/issues/8497). (+320/-2, @dudilester)
- [#8570 Single-warp layouts have no cross-subgroup reuse](https://github.com/intel/intel-xpu-backend-for-triton/pull/8570) — SpatialReuseAnalysis no longer treats every dim as warp-invariant when `num_warps=1`, so AnnotateCacheControl gives single-warp streaming loads the same `.cg` hint as multi-warp ones. (+123/-28, @NathanVoldman)
- [#8480 Combine same-guard ifs when code sits between them](https://github.com/intel/intel-xpu-backend-for-triton/pull/8480) — PrepareIfCombining CSEs the guards and copies intervening code into both branches (capped by a new `max-cloned-ops` option, default 32), so the per-loop `scf.if` versions RemoveMasks creates under one guard merge into one. Closes [#8404](https://github.com/intel/intel-xpu-backend-for-triton/issues/8404). (+1235/-35, @etiotto)
- [#8526 Keep the unified attention reassociation for bf16, drop it for fp8](https://github.com/intel/intel-xpu-backend-for-triton/pull/8526) — vLLM unified attention keeps pre-scaling Q for bf16 (3–7% faster in CI) and goes back to scaling the Q·K product for fp8, where the pre-scale cost 1–3% and requantized Q in software. (+26/-14, @quinnlp)
- [#8534 Lower `libdevice.exp2` for f16 and f32 types to `tl.math.exp2` to speedup](https://github.com/intel/intel-xpu-backend-for-triton/pull/8534) — Lowers fp16/fp32 `libdevice.exp2` to the native `llvm.exp2` instead of the software `__imf_exp2*` calls (fp64 is unchanged); across all finite fp16 inputs the max error drops from 1.52 to 0.50 ulp. Closes [#8500](https://github.com/intel/intel-xpu-backend-for-triton/issues/8500). (+38/-6, @anmyachev)

### Correctness Fixes

Fixes for out-of-bounds descriptor accesses, an invalid-IR rewrite, and analyses that silently lost information.

- [#8579 Keep comparisons that feed `llvm.intr.assume`](https://github.com/intel/intel-xpu-backend-for-triton/pull/8579) — FoldTrueCmpI no longer folds a `tl.assume` condition to `%true`, so passes later in `make_ttir` keep the assumed fact; comparisons that only follow from an assumption still fold. (+73/-3, @whitneywhtsang)
- [#8520 Pad or drop descriptor 2D block accesses left of column 0](https://github.com/intel/intel-xpu-backend-for-triton/pull/8520) — With the 64-byte base-alignment compensation, a descriptor access at a negative column on a misaligned base read (or, for stores, overwrote) bytes left of the tensor; such messages are now pushed out of bounds or masked while keeping the 2D block path. Fixes [#8479](https://github.com/intel/intel-xpu-backend-for-triton/issues/8479). (+483/-30, @etiotto)
- [#8569 Fix arith.constant value/result type mismatch in `setEncodingInPlace`](https://github.com/intel/intel-xpu-backend-for-triton/pull/8569) — When RemoveLayoutConversions re-encodes an `arith.constant` in place, its dense value attribute is now reshaped to the new type too, so the op stays valid. Fixes [#8564](https://github.com/intel/intel-xpu-backend-for-triton/issues/8564). (+37/-1, @anmyachev)
- [#8580 Load DeadCodeAnalysis so range analysis runs](https://github.com/intel/intel-xpu-backend-for-triton/pull/8580) — SimplifySignedArithmetic's solver lacked DeadCodeAnalysis, so every block looked dead and no computed value got a range; it now uses `createDataFlowSolver()`. (+100/-4, @whitneywhtsang)

### Runtime, Register Modes & Tooling

How kernels request register files, which SPIR-V extensions get emitted, and launcher and replay-tool fixes.

- [#8576 Add a raw Level Zero probe for SPIR-V capabilities/extensions](https://github.com/intel/intel-xpu-backend-for-triton/pull/8576) — Decides whether to emit `SPV_EXT_long_vector` and `SPV_INTEL_maximum_registers` by asking the module's consumer (the driver's JIT via Level Zero, or `ocloc` for AOT), so older drivers keep working. Closes [#8589](https://github.com/intel/intel-xpu-backend-for-triton/issues/8589). (+500/-180, @anmyachev)
- [#8330 Accept grf_mode='160', '192' and '512' on CRI only](https://github.com/intel/intel-xpu-backend-for-triton/pull/8330) — CRI accepts three more GRF sizes, requested through the `SPV_INTEL_maximum_registers` execution mode; other archs reject them, and LTS rejects '160' and '192'. (+90/-33, @whitneywhtsang)
- [#8527 Don't emit `SPV_EXT_long_vector` for an `ocloc` that doesn't support it](https://github.com/intel/intel-xpu-backend-for-triton/pull/8527) — AOT compilation probes the `ocloc` on `PATH` once and falls back to `SPV_INTEL_vector_compute` if it rejects the extension, fixing the Windows AOT matmul tests; JIT and LTS are unchanged. Fixes [#8376](https://github.com/intel/intel-xpu-backend-for-triton/issues/8376). (+177/-16, @januszjah)
- [#8322 Request explicit GRF modes through `SPV_INTEL_maximum_registers`](https://github.com/intel/intel-xpu-backend-for-triton/pull/8322) — Explicit `grf_mode` values ('128', '256', '512', 'auto') are now set on the kernel through the execution mode instead of IGC build flags; 'default' and the large-GRF retry are unchanged. (+142/-17, @whitneywhtsang)
- [#8514 Use event-less submission only on the Level Zero v2 adapter](https://github.com/intel/intel-xpu-backend-for-triton/pull/8514) — On the v1 adapter (PVC's default) kernels are submitted with an event again and the `PTI_COLLECTION_MODE=0` override is dropped, since it slowed SYCL graph replays and launches after any profiler session. (+17/-16, @mieshkiwrk)
- [#8535 Fix the static launcher leaking every loaded XPU kernel/module](https://github.com/intel/intel-xpu-backend-for-triton/pull/8535) — `driver.c` now hands the kernel and module objects to the returned tuple instead of taking an extra reference, so they are freed; adds a regression test. Closes [#8536](https://github.com/intel/intel-xpu-backend-for-triton/issues/8536). (+25/-1, @anmyachev)
- [#8397 Align the binary load flow for native binary, SPIRVRunner and driver.c; rename SPIRVRunner -> TritonKernelRunner](https://github.com/intel/intel-xpu-backend-for-triton/pull/8397) — Renames SPIRVRunner to TritonKernelRunner and adds native zebin loading alongside SPIR-V, keeping the dumped metadata in sync with the GRF mode the driver settled on. **Breaking:** the dump env vars drop `SPIRV_` (e.g. `TRITON_XPU_ENABLE_DUMP_SPIRV_KERNEL_ARGS` → `TRITON_XPU_ENABLE_DUMP_KERNEL_ARGS`), and the old names are no longer read. Closes [#5529](https://github.com/intel/intel-xpu-backend-for-triton/issues/5529). (+372/-172, @anmyachev)
- [#8498 Report the GRF count IGC compiled with as n_regs](https://github.com/intel/intel-xpu-backend-for-triton/pull/8498) — Under `grf_mode='auto'`, `n_regs` now reports the register file size IGC actually chose, queried from Level Zero, instead of 128 inferred from the build flags; drivers without the extension fall back to the flag-derived value. (+55/-1, @cyyever)

### Workloads, Test & CI

Third-party workload pins, E2E dependency alignment and Windows test coverage.

- [#8542 Update pin to `d19f19d68cbd959619c19ce1cd3192bd38b67888`](https://github.com/intel/intel-xpu-backend-for-triton/pull/8542) — Updates the SGLang pin to `d19f19d`. Closes [#8541](https://github.com/intel/intel-xpu-backend-for-triton/issues/8541). (+117/-139, @wdziurdz)
- [#8568 Update pin](https://github.com/intel/intel-xpu-backend-for-triton/pull/8568) — Updates the vLLM pin, picking up `vllm-xpu-kernels` 0.1.16.2, with no vLLM benchmark change on B580 CI. Closes [#8539](https://github.com/intel/intel-xpu-backend-for-triton/issues/8539). (+149/-428, @quinnlp)
- [#8560 Align huggingface/timm_models/torchbench on pytorch-pinned transformers and timm](https://github.com/intel/intel-xpu-backend-for-triton/pull/8560) — The E2E huggingface, timm_models and torchbench jobs now install the transformers and timm versions pinned by PyTorch. Closes [#8562](https://github.com/intel/intel-xpu-backend-for-triton/issues/8562). (+6/-2, @anmyachev)
- [#8528 Expect the Windows abort exit code for XPU device asserts](https://github.com/intel/intel-xpu-backend-for-triton/pull/8528) — `test_debug.py` now accepts the Windows exit codes for an XPU device-side abort (`0xC0000409`, plus `0x80000003` for `test_device_assert`), and the matching A770/Xe2 skips are removed. Fixes [#7480](https://github.com/intel/intel-xpu-backend-for-triton/issues/7480) and [#7481](https://github.com/intel/intel-xpu-backend-for-triton/issues/7481). (+12/-88, @januszjah)

### Upstream Alignment

Upstream synchronizations, plus fork changes moved out of core files.

_4 upstream merges from OpenAI Triton (commits `3b0d4f8`, `8d81295`, `1b4a204`, `cd2e01c`) — pass rate 99.02%._

- [#8473 Move `IntelGPUError` out of core into the Intel backend](https://github.com/intel/intel-xpu-backend-for-triton/pull/8473) — `IntelGPUError` now lives in `third_party/intel/backend/errors.py`, with a deprecated alias left in core until PyTorch switches ([pytorch/pytorch#201640](https://github.com/pytorch/pytorch/issues/201640)); its `__module__` becomes `triton.backends.intel.errors`. (+32/-17, @mieshkiwrk)
- [#8551 Drop dead fork changes from core's `AxisInfo` and `getPredMask`](https://github.com/intel/intel-xpu-backend-for-triton/pull/8551) — Removes block-pointer (`!tt.ptr<tensor>`) handling from core AxisInfo and `getPredMask`, dead now that nothing creates `tt.make_tensor_ptr` (see [#4584](https://github.com/intel/intel-xpu-backend-for-triton/issues/4584)). (+2/-7, @mieshkiwrk)
