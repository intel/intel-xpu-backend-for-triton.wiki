# PR Summary

**Period**: 2026-06-07 to 2026-06-20 (Iteration 59) | **Total PRs**: 43 (34 from Xe2/Xe3/Xe3P, 9 from Xe4) | **Lines changed**: +42,033 / -30,804

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (34 PRs, +17,092 / -12,060)

> The sprint delivered broad improvements across the memory access and compiler optimization stacks. A major feature landed enabling 2D block loads for tensors with runtime (non-constant) row strides, expanding hardware-accelerated memory access to more kernel configurations. The layout optimization pass was made cost-aware of 2D block encoding constraints, and single-use expensive loads became eligible for rematerialization, both reducing layout-induced performance regressions. FP8-to-FP16 conversion was rewritten from a software table-lookup to a single hardware fused multiply, significantly reducing FP8 inference overhead. Four upstream synchronizations were completed with a 99.5% test pass rate.

**Key accomplishments:**
- Enabled 2D block hardware loads for tensors with runtime row strides, widening the class of kernels that benefit from block I/O
- Made the layout optimization pipeline aware of 2D block encoding costs, preventing layout choices that degrade hardware utilization
- Reduced FP8 inference overhead by replacing a software 880-operation table-lookup converter with a single hardware fused multiply
- Extended native sin/cos hardware lowering and unified fast math environment variable handling for cleaner, faster numerical paths
- Maintained full upstream alignment with a 99.5% pass rate across four synchronizations

### Memory Access & Lowering

Improvements to 2D block I/O lowering, tensor descriptor load/store correctness, SPIR-V vs GenISA path selection, and hardware math instruction lowering.

- [#6974 Enable 2D block load for runtime row strides](https://github.com/intel/intel-xpu-backend-for-triton/pull/6974) — Adds support for 2D block hardware loads when the row stride is a runtime value rather than a compile-time constant, enabling block I/O in more matrix kernel configurations. (+545/-54, @wdziurdz)
- [#7136 Use SPV_INTEL_rounded_divide_sqrt for precise math lowering](https://github.com/intel/intel-xpu-backend-for-triton/pull/7136) — Lowers division and square root operations to the SPIR-V rounded-divide-sqrt extension, improving numerical precision for non-fast-math paths. (+74/-13, @whitneywhtsang)
- [#7186 Use GenISA for unsupported SPV 2D block read](https://github.com/intel/intel-xpu-backend-for-triton/pull/7186) — Falls back to GenISA intrinsics for 2D block read operations whose signatures are not supported by the SPIR-V builtin interface, fixing a gap in lowering coverage. (+12/-0, @whitneywhtsang)
- [#7175 Share 2D block store tile validation](https://github.com/intel/intel-xpu-backend-for-triton/pull/7175) — Consolidates duplicate tile parameter validation logic for 2D block store operations, reducing code duplication and maintenance risk. (+70/-32, @etiotto)
- [#7130 Anchor transpose convert feeding descriptor store](https://github.com/intel/intel-xpu-backend-for-triton/pull/7130) — Marks transpose layout conversions that feed descriptor stores as layout anchors, preventing incorrect hoisting that caused wrong results. (+154/-0, @etiotto)
- [#7114 Fix issue in TDESC load/store lowering for reduced rank](https://github.com/intel/intel-xpu-backend-for-triton/pull/7114) — Corrects tensor-descriptor load and store lowering when rank reduction is applied, preventing incorrect code generation in those cases. (+178/-33, @chengjunlu)
- [#7120 Lower math.sin/cos to native HW under TRITON_INTEL_FAST_MATH=1](https://github.com/intel/intel-xpu-backend-for-triton/pull/7120) — Lowers sin and cos operations to native Intel GPU hardware instructions when fast math is enabled, improving throughput for trigonometric operations. (+138/-2, @etiotto)
- [#7029 Replace FP8E4M3FN→FP16 table-lookup converter with single fmul](https://github.com/intel/intel-xpu-backend-for-triton/pull/7029) — Replaces the software 880-operation FP8-to-FP16 table lookup with a single hardware fused multiply, eliminating a major FP8 inference bottleneck identified in [#7080](https://github.com/intel/intel-xpu-backend-for-triton/issues/7080). (+196/-67, @etiotto)
- [#7135 Reduce 2D block read GenISA usage](https://github.com/intel/intel-xpu-backend-for-triton/pull/7135) — Shifts more 2D block read operations from the GenISA fallback path to the preferred SPIR-V builtin path, improving performance on non-LTS drivers. (+44/-96, @whitneywhtsang)

### Compiler Pipeline & Correctness

Improvements to layout optimization, pass correctness, fast math consolidation, JIT kernel launch performance, and Windows/NVIDIA portability.

- [#7207 Speed up JIT kernel launch with fast device/stream lookup](https://github.com/intel/intel-xpu-backend-for-triton/pull/7207) — Replaces slow Python-wrapped device and stream queries in the XPU JIT launch path with fast C-level lookups, achieving a ~1.4x speedup in host kernel launch overhead. (+12/-4, @mieshkiwrk)
- [#7133 Allow rematerialization of single-use expensive loads in RemoveLayoutConversions](https://github.com/intel/intel-xpu-backend-for-triton/pull/7133) — Extends the layout optimization pass to rematerialize expensive loads used by only a single consumer, enabling more layout conversions to be eliminated. (+191/-2, @etiotto)
- [#7147 Make RemoveLayoutConversions cost-aware of 2D block load encodings](https://github.com/intel/intel-xpu-backend-for-triton/pull/7147) — Adds a hardware-cost model to the layout optimization pass that accounts for 2D block load encoding constraints, preventing layout choices that force expensive fallbacks. (+257/-35, @etiotto)
- [#7183 Consolidate TRITON_INTEL_FAST_MATH and TORCHINDUCTOR_USE_FAST_MATH logic](https://github.com/intel/intel-xpu-backend-for-triton/pull/7183) — Unifies the handling of the two fast-math environment variables to avoid inconsistent behavior depending on which variable is set. (+50/-28, @whitneywhtsang)
- [#7165 FuseReshape: Reject fusion when stride divisibility cannot be proven](https://github.com/intel/intel-xpu-backend-for-triton/pull/7165) — Prevents FuseReshape from combining operations when the required stride divisibility cannot be statically guaranteed, fixing potential miscompilations. (+50/-0, @whitneywhtsang)
- [#7163 Fix RemoveMasks map poisoning on multi-mask ops](https://github.com/intel/intel-xpu-backend-for-triton/pull/7163) — Fixes a bug in RemoveMasks where multiple mask operands on a single operation would corrupt the internal mask map, causing incorrect mask removal. (+60/-12, @etiotto)
- [#7168 Make load_binary and library linking backend-agnostic for NVIDIA compatibility](https://github.com/intel/intel-xpu-backend-for-triton/pull/7168) — Refactors binary loading and library linking so the XPU backend can coexist with NVIDIA's backend in the same Python environment. (+15/-9, @mieshkiwrk)
- [#7157 Exclude *.ilk artifacts from wheel](https://github.com/intel/intel-xpu-backend-for-triton/pull/7157) — Filters out MSVC incremental linker files from the Windows wheel build output, reducing package size. (+16/-2, @anmyachev)
- [#7153 Fix portability of 1L << 31 on MSVC](https://github.com/intel/intel-xpu-backend-for-triton/pull/7153) — Replaces a non-portable left-shift expression that triggered undefined behavior warnings on MSVC with a standards-compliant equivalent. (+32/-1, @alona-meir)
- [#7145 Allow CSE pass to optimize sqrt_cr/divide_cr](https://github.com/intel/intel-xpu-backend-for-triton/pull/7145) — Marks precise square root and divide operations as eligible for common subexpression elimination, enabling the CSE pass to deduplicate them. (+19/-4, @anmyachev)
- [#7139 Fix reduce-rank load in Materialize block pointer pass](https://github.com/intel/intel-xpu-backend-for-triton/pull/7139) — Corrects handling of rank-reduced tensor loads in the MaterializeBlockPointer pass to avoid incorrect lowering. (+19/-68, @chengjunlu)
- [#7123 Fix crash on rank-reducing descriptor loads in OptimizeDotOperands](https://github.com/intel/intel-xpu-backend-for-triton/pull/7123) — Prevents a crash in the OptimizeDotOperands pass when it encounters a descriptor load that reduces the tensor rank. (+35/-4, @whitneywhtsang)
- [#7137 Fix gluon tests by using GenericLinearEncodingAttr](https://github.com/intel/intel-xpu-backend-for-triton/pull/7137) — Updates Gluon dialect lowering tests to use the correct generic linear encoding attribute after an upstream API change. (+4/-60, @anmyachev)

### vLLM & Benchmark Infrastructure

Updates to vLLM integration, benchmark additions for SwiGLU and FP8 attention, and SYCL-TLA provider infrastructure.

- [#7152 Add fused_gemm_benchmark.py: fused two-GEMM SwiGLU kernel benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/7152) — Adds a benchmark for a fused two-GEMM SwiGLU activation kernel, providing a representative workload for gated MLP inference. (+247/-0, @app/copilot-swe-agent)
- [#7192 Increase BLOCK_M floor to 32 for unified attention kernel](https://github.com/intel/intel-xpu-backend-for-triton/pull/7192) — Raises the minimum BLOCK_M tile size in the vLLM unified attention kernel to 32, improving GPU utilization for short-sequence workloads. (+15/-5, @quinnlp)
- [#7187 Use explicit accumulator in tl.dot across benchmarks and tutorials](https://github.com/intel/intel-xpu-backend-for-triton/pull/7187) — Updates all benchmark and tutorial kernels to pass an explicit accumulator argument to tl.dot, aligning with the current API and enabling DPAS optimization. (+45/-34, @whitneywhtsang)
- [#7105 SYCL-TLA provider for fused MoE benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/7105) — Adds a SYCL-TLA backend provider for the fused mixture-of-experts benchmark, enabling comparison against the Triton reference. (+44/-21, @dev-tomek)
- [#7088 SYCL-TLA provider for unified attention benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/7088) — Adds a SYCL-TLA backend provider for the unified attention benchmark. (+36/-0, @dev-tomek)
- [#7033 Update vllm pin to cf1c906](https://github.com/intel/intel-xpu-backend-for-triton/pull/7033) — Updates the vLLM integration pin and removes tests that now pass after the update. (+181/-401, @quinnlp)
- [#7173 Fix incorrect dram_gbps](https://github.com/intel/intel-xpu-backend-for-triton/pull/7173) — Corrects the DRAM bandwidth value reported in benchmark output, fixing misleading efficiency percentages. (+18/-2, @dev-tomek)
- [#7109 Add install-vllm action that decides how to install vllm-xpu-kernels](https://github.com/intel/intel-xpu-backend-for-triton/pull/7109) — Introduces a reusable CI action that selects the correct vLLM installation method (build from source vs. wheels) based on the runner environment. (+84/-52, @quinnlp)
- [#7134 Add mrv2 skips and reorganize mrv2 skiplists](https://github.com/intel/intel-xpu-backend-for-triton/pull/7134) — Adds skip entries for known failures on MRv2 hardware and reorganizes the mrv2 skiplist files for clarity. (+40/-43, @quinnlp)
- [#7142 Remove XE-TLA residuals](https://github.com/intel/intel-xpu-backend-for-triton/pull/7142) — Removes all legacy XE-TLA benchmark code from the repository, completing the migration to the SYCL-TLA provider. (+5/-4212, @slawblauciak)
- [#6972 Add FP8 input support to flash_attention_benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/6972) — Extends the flash attention benchmark to accept FP8 input tensors, enabling performance measurement on FP8 attention workloads. (+81/-17, @app/copilot-swe-agent)

### Upstream Alignment

_4 upstream merges from OpenAI Triton (commits `e039939`, `f5aa532`, `94c9863`, `20efbd5`) — pass rate 99.5%._
