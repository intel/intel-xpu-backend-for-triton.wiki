# PR Summary

**Period**: 2026-10-11 to 2026-10-24 (Iteration 68) | **Total PRs**: 48 (Xe2/Xe3/Xe3P) | **Lines changed**: +31,326 / -7,809

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (48 PRs, +31,326 / -7,809)

> The team built a symbolic bounds prover that can show a load's guard is always true, and
> connected it to mask removal behind an opt-in switch, so default compilation is unchanged.
> Cheaper FP8 to FP16 conversion code and more accurate register pressure accounting trimmed
> instructions and avoided spills in matrix multiply and attention kernels. Several fixes
> addressed bugs that could silently produce wrong results. vLLM test coverage grew by about
> 7,000 tests, and five upstream synchronizations were completed with a 98.93–99.01% test pass rate.

**Key accomplishments:**
- Introduced a symbolic bounds prover that can prove load guards always hold, with mask removal able to use it on request
- Reduced instruction counts and register spilling in FP8 matrix multiply and attention kernels
- Fixed silent wrong results in boolean sum reductions, wide integer to bfloat16 conversions, volatile loads, and one masked load pattern
- Expanded vLLM test coverage by about 7,000 tests and cut about two hours from the PVC benchmark run with parallel autotuning
- Stayed aligned with upstream Triton through five synchronizations (98.93–99.01% pass rate)

### Bounds Analysis & Mask Removal

A new symbolic bounds prover that decides whether a mask is always true, plus the range analysis fixes it relies on. Using it in mask removal is opt-in, so default compilation is unchanged.

- [#8371 Add tripCountAtLeast](https://github.com/intel/intel-xpu-backend-for-triton/pull/8371) — Adds a prover query that decides whether an `scf.for` always runs at least N iterations. Nothing calls it yet. (+863/-29, @etiotto)
- [#8333 Use the symbolic bounds prover to remove masks](https://github.com/intel/intel-xpu-backend-for-triton/pull/8333) — With `TRITON_INTEL_SYMBOLIC_MASKS=1`, RemoveMasks decides masks in outermost `scf.for` bodies with the prover instead of its three pattern-based validators. Off by default. (+1773/-25, @etiotto)
- [#8482 Skip assumes, trip counts and loop IV ranges for integers wider than 64 bits](https://github.com/intel/intel-xpu-backend-for-triton/pull/8482) — Stops `IntegerRangeAnalysis` from aborting, or computing a wrong range, on integer types wider than 64 bits, which only hand-written IR produces. Fixes [#8368](https://github.com/intel/intel-xpu-backend-for-triton/issues/8368). (+295/-0, @etiotto)
- [#8424 SymbolicBounds: wider condition search and mask queries](https://github.com/intel/intel-xpu-backend-for-triton/pull/8424) — Adds three more kinds of runtime condition, keeps the proof that holds for the most launches, and adds `proveTrue` for whole masks. Nothing calls it yet. (+2540/-43, @etiotto)
- [#8423 SymbolicBounds: loops, division and assume facts](https://github.com/intel/intel-xpu-backend-for-triton/pull/8423) — Extends the prover to comparisons inside loops and to division by a positive constant, and lets proofs use `llvm.intr.assume` facts. Nothing calls it yet. (+3271/-177, @etiotto)
- [#8181 Keep a bounds mask whose offset is updated by the loop](https://github.com/intel/intel-xpu-backend-for-triton/pull/8181) — Stops RemoveMasks from removing a mask whose offset the loop updates. Closes [#8060](https://github.com/intel/intel-xpu-backend-for-triton/issues/8060). (+478/-56, @slawblauciak)
- [#8418 Scope assume facts by the assume op, not its comparison](https://github.com/intel/intel-xpu-backend-for-triton/pull/8418) — An `llvm.intr.assume` now applies only where the assume itself dominates the use, so an assume inside a branch or after a loop no longer narrows ranges where its condition may not hold. Also lands the stacked [#8419](https://github.com/intel/intel-xpu-backend-for-triton/pull/8419), the loop-free core of the prover. (+3054/-19, @etiotto)

### Code Generation & Register Pressure

Cheaper FP8 to FP16 conversions, and register pressure numbers that the hoisting and sinking decisions can trust.

- [#8519 No compare and select in the FP8E4M3 -> FP16 pair upcast](https://github.com/intel/intel-xpu-backend-for-triton/pull/8519) — Replaces the compare/select NaN check in the pair upcast with integer arithmetic. In the unified attention decode K loop, flag-register moves drop from over 100 to 5. Fixes [#8478](https://github.com/intel/intel-xpu-backend-for-triton/issues/8478). (+57/-7, @januszjah)
- [#8488 Upcast FP8E4M3 in pairs for a dot B operand held by every warp](https://github.com/intel/intel-xpu-backend-for-triton/pull/8488) — When every warp of a dot lies along M, each warp upcasts the whole B tile, so the tile is now upcast in pairs to keep fewer values live and stop the loop spilling. Closes [#8463](https://github.com/intel/intel-xpu-backend-for-triton/issues/8463). (+26/-7, @wdziurdz)
- [#8392 Count nested-region pressure in the in-loop sink gate](https://github.com/intel/intel-xpu-backend-for-triton/pull/8392) — The ReduceVariableLiveness sink gate now sees pressure peaks inside nested regions such as a hot `scf.if`, so it sinks loads it used to miss. Closes [#8201](https://github.com/intel/intel-xpu-backend-for-triton/issues/8201). (+129/-12, @oelayan7)
- [#8456 Cheaper NaN detection in the FP8E4M3 -> FP16 upcast](https://github.com/intel/intel-xpu-backend-for-triton/pull/8456) — Re-biases with one exact multiply, then detects the reserved bytes with one compare and select. On BMG that is three instructions instead of four float instructions, and finite values decode bit-identically. (+110/-111, @januszjah)
- [#8159 Fix nested-region live-through pressure undercounting](https://github.com/intel/intel-xpu-backend-for-triton/pull/8159) — `RegisterPressureAnalysis` no longer skips nested regions or values live through region-holding ops. Also fixes the HoistLayoutConversions decisions that the corrected numbers exposed. Closes [#8053](https://github.com/intel/intel-xpu-backend-for-triton/issues/8053), fixes [#8202](https://github.com/intel/intel-xpu-backend-for-triton/issues/8202). (+2453/-500, @oelayan7)
- [#8286 Allocate loop-invariant ReduceDataDuplication buffers before the loop](https://github.com/intel/intel-xpu-backend-for-triton/pull/8286) — Upstream reordering no longer hoists the shared-memory allocation for a loop-invariant conversion past Intel prefetches. The allocation is now placed before the loop, so its store no longer runs every iteration. (+453/-68, @oelayan7)
- [#8267 Avoid byte MOVs in the FP8E4M3 -> FP16 upcast](https://github.com/intel/intel-xpu-backend-for-triton/pull/8267) — Reads FP8 bytes directly from the dwords that 32-bit block loads return, and upcasts one element at a time. This avoids the per-byte register moves IGC emits for width-changing bitcasts. Fixes [#7561](https://github.com/intel/intel-xpu-backend-for-triton/issues/7561). (+377/-31, @wdziurdz)

### Correctness Fixes

Fixes for bugs that gave wrong results, left invalid IR, or ignored a setting.

- [#8507 Do not rematerialize volatile loads via the expensive-load bypass](https://github.com/intel/intel-xpu-backend-for-triton/pull/8507) — Stops RemoveLayoutConversions from cloning a volatile `tt.load` into a new layout, which made the volatile read run twice. Fixes [#8495](https://github.com/intel/intel-xpu-backend-for-triton/issues/8495). (+72/-0, @etiotto)
- [#8413 Round wide integer and fp64 to bf16 conversions once](https://github.com/intel/intel-xpu-backend-for-triton/pull/8413) — Removes double rounding when converting integers wider than 24 bits, and fp64, to bf16. The old path gave wrong results for some int32/uint32 values above 2^24. Fixes [#8393](https://github.com/intel/intel-xpu-backend-for-triton/issues/8393). (+118/-39, @wdziurdz)
- [#8483 Check layout conflicts when hoisting converts into conditionals (port triton-lang/triton#9083)](https://github.com/intel/intel-xpu-backend-for-triton/pull/8483) — `hoistConvertIntoConditionals` now detects layout conflicts between an `scf.if`'s branches and the enclosing slice. It used to drop them silently, which could leave invalid IR. Closes [#8324](https://github.com/intel/intel-xpu-backend-for-triton/issues/8324). (+122/-12, @etiotto)
- [#8451 Promote fp16/bf16 to fp32 in isinf, isnan and signbit](https://github.com/intel/intel-xpu-backend-for-triton/pull/8451) — `libdevice.isinf`/`isnan`/`signbit` now accept half-precision inputs by promoting them to fp32. This fixes a compile failure Inductor hits when lowering `floor_divide` on bf16. Fixes [#8430](https://github.com/intel/intel-xpu-backend-for-triton/issues/8430). (+33/-0, @jiqing-feng)
- [#8439 Resolve `enable_fp_fusion` through `knobs.language.fp_fusion_enabled`](https://github.com/intel/intel-xpu-backend-for-triton/pull/8439) — `TRITON_FORCE_DISABLE_FP_FUSION` now takes effect on XPU, as it already did on NVIDIA and AMD, and the four tests that caught this are unskipped. Default codegen is byte-identical. (+3/-50, @whitneywhtsang)
- [#8410 Put the remaining Intel knob env vars in the compile cache key](https://github.com/intel/intel-xpu-backend-for-triton/pull/8410) — The remaining Intel env vars that change compilation are now in the compile cache key, so toggling one no longer reuses a stale cached kernel. A new test checks that every Intel knob is classified. (+163/-11, @slawblauciak)
- [#8377 Avoid predicated load for uniform address with divergent mask](https://github.com/intel/intel-xpu-backend-for-triton/pull/8377) — When a load's address is the same in every lane but its mask is not, it now uses a branch-guarded load, because IGC miscompiles that combination as a predicated load. Closes [#8374](https://github.com/intel/intel-xpu-backend-for-triton/issues/8374). (+109/-29, @anmyachev)
- [#8344 Fix `i1` add/maxsi/minsi sub-group ops](https://github.com/intel/intel-xpu-backend-for-triton/pull/8344) — Corrects how boolean combines map to sub-group ops, so a boolean sum reduction now returns the parity instead of a logical OR. Fixes [#8212](https://github.com/intel/intel-xpu-backend-for-triton/issues/8212). (+93/-46, @aditzhaki)

### Workloads, Benchmarks & CI

vLLM and SGLang pins and test coverage, benchmark accuracy fixes, faster autotuning in the benchmark run, and CI hardening.

- [#8476 Update `vllm` pin](https://github.com/intel/intel-xpu-backend-for-triton/pull/8476) — Moves the vLLM pin forward with no vLLM benchmark impact on B580 CI. Files follow-ups [#8484](https://github.com/intel/intel-xpu-backend-for-triton/issues/8484), [#8485](https://github.com/intel/intel-xpu-backend-for-triton/issues/8485) and [#8486](https://github.com/intel/intel-xpu-backend-for-triton/issues/8486), and closes [#8396](https://github.com/intel/intel-xpu-backend-for-triton/issues/8396). (+264/-219, @quinnlp)
- [#8462 Speedup kernel autotuning by using multiple processes, activated by `TRITON_AUTOTUNE_WARMUP_WORKERS` env var](https://github.com/intel/intel-xpu-backend-for-triton/pull/8462) — Adds opt-in parallel autotuning warm-up, based on an upstream change, and turns it on in the benchmarks workflow. The Max 1550 benchmark run drops from 5h46m to 3h32m. (+76/-0, @anmyachev)
- [#8422 Enable XPU tests per test in `vllm-fix.patch`, not per file in `vllm_xpu_patch.py`](https://github.com/intel/intel-xpu-backend-for-triton/pull/8422) — Enables CUDA-only vLLM tests on XPU one test at a time instead of per file, and only for tests that launch a tracked Triton kernel. Closes [#8403](https://github.com/intel/intel-xpu-backend-for-triton/issues/8403), [#8352](https://github.com/intel/intel-xpu-backend-for-triton/issues/8352) and [#8354](https://github.com/intel/intel-xpu-backend-for-triton/issues/8354). (+867/-307, @quinnlp)
- [#8464 Lazily import all benchmark modules in CONFIGS](https://github.com/intel/intel-xpu-backend-for-triton/pull/8464) — Imports each benchmark module only when it runs, so one benchmark's global-scope side effects no longer affect another. (+49/-65, @anmyachev)
- [#8436 Fix INT4 unified_attention per-token-head test reference](https://github.com/intel/intel-xpu-backend-for-triton/pull/8436) — Rotates the INT4 cache the way the real cache writer does, so the reference matches the kernel and the tolerance tightens from 0.5 to 5e-2. Fixes [#8358](https://github.com/intel/intel-xpu-backend-for-triton/issues/8358). (+61/-6, @dudilester)
- [#8440 Zero the output inside the stream-K GEMM and benchmark the shapes where it wins](https://github.com/intel/intel-xpu-backend-for-triton/pull/8440) — The timed stream-K call now pays for zeroing its output, which makes it comparable with the data-parallel kernel and oneDNN. Also adds the five shapes where stream-K wins. (+13/-1, @januszjah)
- [#8442 Name the provider and shape in benchmark correctness errors](https://github.com/intel/intel-xpu-backend-for-triton/pull/8442) — vLLM benchmark correctness errors now say which provider and shape failed. Closes [#8443](https://github.com/intel/intel-xpu-backend-for-triton/issues/8443). (+12/-5, @quinnlp)
- [#8367 Unskip test_extend_attention_sliding_window](https://github.com/intel/intel-xpu-backend-for-triton/pull/8367) — Re-enables the SGLang sliding-window extend attention test. Closes [#8297](https://github.com/intel/intel-xpu-backend-for-triton/issues/8297). (+28/-9, @wdziurdz)
- [#8414 Limit Python install workers without hiding CPU topology](https://github.com/intel/intel-xpu-backend-for-triton/pull/8414) — Caps Python build and bytecode-compile workers at the smallest of 8, the available CPUs, and the cgroup quota. The previous fix hid CPU sysfs on large CI hosts, which broke oneAPI's hwloc topology discovery. (+68/-3, @exolyr)
- [#8415 Compute the torch reference in fp32 and tighten GEMM rtol](https://github.com/intel/intel-xpu-backend-for-triton/pull/8415) — The GEMM benchmarks' torch reference now keeps an fp32 accumulator instead of rounding through bf16, which lets `rtol` tighten from 1e-2 to 1e-3. (+22/-25, @whitneywhtsang)
- [#8420 Use reset_to_zero for the split-K and stream-K output buffers](https://github.com/intel/intel-xpu-backend-for-triton/pull/8420) — States the atomic-add GEMM kernels' need for a zeroed output through `reset_to_zero`, instead of relying on how the benchmark first allocates the buffer. (+8/-2, @whitneywhtsang)
- [#8349 Extend CI suites to cover more vLLM Triton kernels](https://github.com/intel/intel-xpu-backend-for-triton/pull/8349) — Adds upstream vLLM test files that cover every Triton kernel an upstream test reaches, plus three new suites, for about 7,000 more passing tests. Closes [#7718](https://github.com/intel/intel-xpu-backend-for-triton/issues/7718). (+681/-23, @quinnlp)
- [#8364 Unskip test_all_kernels_triton_matches_torch](https://github.com/intel/intel-xpu-backend-for-triton/pull/8364) — Re-enables the SGLang all-kernels Triton-vs-torch test. Closes [#8296](https://github.com/intel/intel-xpu-backend-for-triton/issues/8296). (+21/-7, @wdziurdz)
- [#8400 Make oneDNN output the same fp32 dtype as other providers do in the GEMM benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/8400) — oneDNN now writes fp32 like the other providers, so the comparison is like-for-like. On the memory-bound 4x32768x4096x128 shape, oneDNN's TFlops goes from 45.6 to 23.2. Addresses [#8399](https://github.com/intel/intel-xpu-backend-for-triton/issues/8399). (+8/-4, @mzweilin)
- [#8382 Remove quantized-only fused_moe tests from the vllm-tdesc suite](https://github.com/intel/intel-xpu-backend-for-triton/pull/8382) — Drops four quantized fused_moe test files from the tensor descriptor suite: quantized launches never take the descriptor path, and the tests already run in other suites. Closes [#7812](https://github.com/intel/intel-xpu-backend-for-triton/issues/7812). (+4/-18, @dudilester)
- [#8165 Add new configs for GEMM benchmarking found by the analytical model](https://github.com/intel/intel-xpu-backend-for-triton/pull/8165) — Adds two autotune configs picked by an analytical model. They are about 2.2x faster than the previous best on two of 37 tested shapes (M=8 and M=1, with N=1024 and K=4096). (+13/-0, @mzweilin)
- [#8394 Xfail tests in test_block_io.py if 2d block io feature is unsupported](https://github.com/intel/intel-xpu-backend-for-triton/pull/8394) — Marks the block-load tests xfail, instead of skipping them, on devices without 2D block I/O. (+6/-3, @anmyachev)
- [#8390 Update pin to `7953751bfa83239e1dad6dd3a45864db8ce28021`](https://github.com/intel/intel-xpu-backend-for-triton/pull/8390) — Moves the SGLang pin to a newer commit, refreshes the test-fix patch for it, and updates a renamed `fused_moe_lora` kernel path in the README. Closes [#8389](https://github.com/intel/intel-xpu-backend-for-triton/issues/8389). (+31/-31, @wdziurdz)
- [#8300 Update pin](https://github.com/intel/intel-xpu-backend-for-triton/pull/8300) — Bumps the vLLM pin and refreshes the vLLM skip lists: drops the GDN attention skips, moves the KDA spec-decode entries to the new test IDs, and skips a BF16 fp8-quant mismatch tracked in [#8342](https://github.com/intel/intel-xpu-backend-for-triton/issues/8342). Closes [#8213](https://github.com/intel/intel-xpu-backend-for-triton/issues/8213). (+68/-42, @quinnlp)
- [#8138 Sanitize runner_label/driver_version before use in artifact names](https://github.com/intel/intel-xpu-backend-for-triton/pull/8138) — Adds a shared action that replaces characters `actions/upload-artifact` rejects (e.g. the `:` in `dle:2026.1.3`) before the build/test, Windows and reports workflows build artifact names. `runs-on` still uses the raw label. (+57/-12, @kwasd)
- [#8375 Enable more tests](https://github.com/intel/intel-xpu-backend-for-triton/pull/8375) — Lets the Gluon FPSan tests run on XPU instead of skipping them, gates the dot tests on DPAS support, and extends the no-MMA assertion to `ttig.dpas`. (+33/-24, @anmyachev)

### Upstream Alignment

_5 upstream merges from OpenAI Triton (commits `b575c0c`, `19159e7`, `8844646`, `6bf64a5`, `cbac129`) — pass rate 98.93–99.01%._

> **Porting debt**: The upstream merges in this period introduced changes to files tracked by the Intel backend. Run `/upstream-divergence-review` for full analysis.
>
> | Pass | Priority Changes | Shared Functions Touched |
> |------|-----------------|------------------------|
> | RemoveLayoutConversions | 1 normal | `LayoutPropagation::map`, `LayoutPropagation::rewrite`, `LayoutRematerialization::hoistConvertOnTopOfExtOrBroadcast` |
> | ElementwiseOpToLLVM | 1 normal | `populateElementwiseOpToLLVMPatterns` |
