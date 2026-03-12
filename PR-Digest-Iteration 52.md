# PR Summary

**Period**: 2026-03-01 to 2026-03-14 (Iteration 52) | **Total PRs**: 66 (66 from Xe2/Xe3/Xe3P, 0 from Xe4) | **Lines changed**: +12,634 / -6,271

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (66 PRs, +12,634 / -6,271)

> The team delivered a major new hardware-accelerated memory access path for tensor descriptor loads, including transpose fusion for dot operands. Several correctness fixes addressed bugs in stride analysis, atomic barrier removal, and layout rematerialization that could produce wrong results. The coalesce pass was unified with upstream, and a new standalone stride analysis was introduced. Seven upstream synchronizations were completed with a 97.53% test pass rate.

**Key accomplishments:**
- Unlocked efficient 2D block loads for tensor descriptor operations and fused transpose directly into descriptor loads for dot operands, eliminating redundant data movement
- Fixed correctness bugs in stride analysis (multiply, divide, remainder), atomic barrier removal, and layout rematerialization that could silently produce wrong results
- Replaced the Intel-specific coalesce pass with the common upstream implementation, reducing code by 1,170 lines
- Introduced a standalone StrideInfo analysis as the first step toward refactoring AxisInfo into modular components
- Restructured vLLM benchmarks as diffs against upstream for easier pin updates, and separated them into a dedicated CI pipeline

### Tensor Descriptor & Memory Access

New lowering infrastructure for tensor descriptor loads and improvements to the block pointer conversion pipeline.

- [#6238 Fuse transpose into descriptor load for dot operands](https://github.com/intel/intel-xpu-backend-for-triton/pull/6238) — Fuses transpose operations directly into descriptor loads when feeding dot operands, avoiding extra layout conversions. (+465/-20, @etiotto)
- [#6253 Lower tt.descriptor_load to efficient 2D block loads](https://github.com/intel/intel-xpu-backend-for-triton/pull/6253) — Adds lowering path for descriptor loads into 2D block-load sequences with DPAS-friendly packing. (+443/-7, @etiotto)
- [#6246 Support tt.descriptor_load in remove layout backward propagation](https://github.com/intel/intel-xpu-backend-for-triton/pull/6246) — Enables layout rematerialization through descriptor load/store ops. (+62/-12, @chengjunlu)
- [#6257 Support tensor rank > layout rank in TensorDescToBlockPointer](https://github.com/intel/intel-xpu-backend-for-triton/pull/6257) — Handles rank-mismatched tensors in block pointer conversion. (+80/-21, @whitneywhtsang)
- [#6286 Move TensorDescToBlockPointer after AccelerateMatmul pass](https://github.com/intel/intel-xpu-backend-for-triton/pull/6286) — Reorders pass to run after matmul acceleration for better layout decisions. (+18/-12, @whitneywhtsang)
- [#6275 Move TensorDescToBlockPointer after RemoveLayoutConversions pass](https://github.com/intel/intel-xpu-backend-for-triton/pull/6275) — Defers block pointer conversion until after layout cleanup. (+1/-1, @whitneywhtsang)
- [#6267 Move TensorDescToBlockPointer after coalesce pass](https://github.com/intel/intel-xpu-backend-for-triton/pull/6267) — Further reorders the pass for correct coalesced layout input. (+1/-1, @whitneywhtsang)
- [#6211 Limit BlockPointerToTensorDesc to row-major](https://github.com/intel/intel-xpu-backend-for-triton/pull/6211) — Restricts block pointer to tensor descriptor conversion to row-major layouts to avoid incorrect transforms. (+61/-19, @whitneywhtsang)
- [#6252 Refactor LoadOpToBlockIOConversion to extract shared helpers](https://github.com/intel/intel-xpu-backend-for-triton/pull/6252) — Extracts reusable helper functions from block I/O conversion for descriptor load support. (+364/-274, @etiotto)
- [#6284 Remove static from const bool env var declaration](https://github.com/intel/intel-xpu-backend-for-triton/pull/6284) — Fixes a static initialization issue in LoadStoreOpToLLVM. (+2/-2, @whitneywhtsang)

### Compiler Pipeline & Correctness

Stride analysis fixes, layout pass improvements, and correctness fixes for atomics and rematerialization.

- [#6330 Fix barrier removal for non-relaxed atomics with unused results](https://github.com/intel/intel-xpu-backend-for-triton/pull/6330) — Preserves barriers for acq_rel/release atomics even when the result is unused. (+44/-12, @etiotto)
- [#6260 Fix rematerialization for atomic operations](https://github.com/intel/intel-xpu-backend-for-triton/pull/6260) — Prevents layout propagation through non-rematerializable atomic ops. (+136/-0, @etiotto)
- [#6258 Fix getStride of mul and div in AxisInfo](https://github.com/intel/intel-xpu-backend-for-triton/pull/6258) — Corrects stride analysis for multiply/divide to avoid invalid 2D block I/O selection. (+73/-15, @whitneywhtsang)
- [#6227 Fix remainder op stride analysis to prevent incorrect 2D block I/O](https://github.com/intel/intel-xpu-backend-for-triton/pull/6227) — Fixes stride inference for remainder operations that caused wrong results. (+93/-7, @dev-tomek)
- [#6217 Add standalone StrideInfo analysis with lit tests](https://github.com/intel/intel-xpu-backend-for-triton/pull/6217) — Introduces a new modular stride analysis as the first step toward refactoring AxisInfo. (+1,354/-1, @mieshkiwrk)
- [#6287 Use common Coalesce pass](https://github.com/intel/intel-xpu-backend-for-triton/pull/6287) — Replaces the Intel-specific coalesce pass with the upstream common implementation. (+32/-1,170, @whitneywhtsang)
- [#6071 Enhance remove layout for issue 5763](https://github.com/intel/intel-xpu-backend-for-triton/pull/6071) — Improves layout removal to handle additional conversion patterns. Fixes [#5763](https://github.com/intel/intel-xpu-backend-for-triton/issues/5763). (+497/-56, @whitneywhtsang)
- [#6188 Reapply "Refactor forward layout propagation"](https://github.com/intel/intel-xpu-backend-for-triton/pull/6188) — Re-lands upstream forward layout propagation refactoring. (+215/-427, @slawblauciak)
- [#6231 Intel RemoveLayoutConversions pass support for tensor descriptors](https://github.com/intel/intel-xpu-backend-for-triton/pull/6231) — Extends the layout removal pass to handle tensor descriptor operations. (+123/-1, @mieshkiwrk)
- [#6328 Revert KhronosGroup/SPIRV-LLVM-Translator#3609](https://github.com/intel/intel-xpu-backend-for-triton/pull/6328) — Reverts a translator change that caused regressions. (+254/-72, @whitneywhtsang)
- [#6316 Reland upstream commit 6915ba7](https://github.com/intel/intel-xpu-backend-for-triton/pull/6316) — Re-applies an upstream fix after resolving conflicts. (+68/-2, @mieshkiwrk)
- [#6313 Extract TritonGENMemorySpace enum into its own header](https://github.com/intel/intel-xpu-backend-for-triton/pull/6313) — Reduces header dependencies by isolating the memory space enum. (+26/-18, @etiotto)
- [#6272 Remove transitive TritonGENDialect.h include](https://github.com/intel/intel-xpu-backend-for-triton/pull/6272) — Eliminates unnecessary header inclusion from TritonIntelGPU dialect. (+9/-1, @etiotto)
- [#6306 Fix build failure from StrideInfo on LTS](https://github.com/intel/intel-xpu-backend-for-triton/pull/6306) — Fixes an LTS build break caused by the new StrideInfo analysis. (+3/-3, @mieshkiwrk)

### Benchmarks & Tooling

vLLM benchmark restructuring and developer tooling improvements.

- [#6280 Separate vLLM into its own CI and folder](https://github.com/intel/intel-xpu-backend-for-triton/pull/6280) — Moves vLLM benchmarks to a dedicated CI pipeline and directory. (+313/-125, @Egor-Krivov)
- [#6237 Implement benchmarks as diff for easier pin updates](https://github.com/intel/intel-xpu-backend-for-triton/pull/6237) — Restructures vLLM benchmarks as patches against upstream for maintainability. (+1,069/-1,501, @Egor-Krivov)
- [#6200 Implement batched MOE benchmark as diff](https://github.com/intel/intel-xpu-backend-for-triton/pull/6200) — Restructures the batched MOE benchmark as a diff against upstream. (+677/-689, @Egor-Krivov)
- [#6265 Change vLLM benchmarks configuration for CRI requirements](https://github.com/intel/intel-xpu-backend-for-triton/pull/6265) — Updates vLLM benchmark configuration to match CRI infrastructure. (+166/-118, @Egor-Krivov)
- [#6290 Dump all launch kernel commands](https://github.com/intel/intel-xpu-backend-for-triton/pull/6290) — Adds kernel launch command dumping for debugging and profiling. (+47/-0, @anmyachev)
- [#6319 Add --artifact-pattern flag to filter downloaded artifacts](https://github.com/intel/intel-xpu-backend-for-triton/pull/6319) — Adds filtering support for artifact downloads in triton_utils. (+69/-1, @vlad-penkin)
- [#6235 Print long names in triton_utils](https://github.com/intel/intel-xpu-backend-for-triton/pull/6235) — Improves readability of test names in triton_utils output. (+132/-13, @vlad-penkin)
- [#6263 Fix backward profiling event mismatch in FlashAttn benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/6263) — Fixes a profiling event name mismatch in the flash attention backward pass benchmark. (+3/-1, @mieshkiwrk)
- [#6131 Build benchmarks wheel as GitHub Actions artifact](https://github.com/intel/intel-xpu-backend-for-triton/pull/6131) — Packages benchmarks as a distributable wheel for CI consumption. (+62/-0, @januszjah)

### Upstream Alignment

_7 upstream merges from OpenAI Triton (commits `9b61f2a`, `f7abce7`, `4473e29`, `58bc6d3`, `9a39c7c`, `d28db13`, `52e69ac`) — pass rate 97.53%._

### Test & CI Reliability

Test parameter tuning, CI rebalancing, and infrastructure improvements.

- [#6343 Add TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS checks in descriptor-load-block-2d.mlir](https://github.com/intel/intel-xpu-backend-for-triton/pull/6343) — Adds FileCheck patterns for the block I/O all-layouts environment variable. (+4/-2, @whitneywhtsang)
- [#6327 Fix test_host_tensor_descriptor_in_tuple for Intel XPU](https://github.com/intel/intel-xpu-backend-for-triton/pull/6327) — Fixes a test that was not properly adapted for Intel XPU. (+40/-61, @etiotto)
- [#6335 Don't let tutorials influence each other through environment variables](https://github.com/intel/intel-xpu-backend-for-triton/pull/6335) — Isolates tutorial environment to prevent cross-test contamination. (+1/-0, @anmyachev)
- [#6334 Enable test_reduce_funky_layout on XPU](https://github.com/intel/intel-xpu-backend-for-triton/pull/6334) — Removes skip for a now-passing test. Closes [#6096](https://github.com/intel/intel-xpu-backend-for-triton/issues/6096). (+0/-3, @slawblauciak)
- [#6301 Unskip 01-vector-add for B580](https://github.com/intel/intel-xpu-backend-for-triton/pull/6301) — Re-enables the vector-add tutorial on B580. (+0/-2, @kwasd)
- [#6295 Use tl.constexpr for strides in test_dot and test_dot3d](https://github.com/intel/intel-xpu-backend-for-triton/pull/6295) — Makes strides compile-time constants to enable 2D block I/O and fix excessive run time. (+91/-6, @whitneywhtsang)
- [#6296 Reduce test_pipeline_matmul tensor shape](https://github.com/intel/intel-xpu-backend-for-triton/pull/6296) — Shrinks tensor shapes to reduce CRI execution time. (+3/-1, @whitneywhtsang)
- [#6293 Reduce tensor shape in test_tensor_descriptor](https://github.com/intel/intel-xpu-backend-for-triton/pull/6293) — Shrinks tensor shapes for faster CRI runs. (+9/-1, @whitneywhtsang)
- [#6270 Reduce number of iterations in test_load_store_same_ptr](https://github.com/intel/intel-xpu-backend-for-triton/pull/6270) — Cuts iteration count to reduce test time. (+1/-1, @whitneywhtsang)
- [#6269 Reduce number of iterations in test_divide](https://github.com/intel/intel-xpu-backend-for-triton/pull/6269) — Cuts iteration count to reduce test time. (+7/-8, @whitneywhtsang)
- [#6303 Fix issue that breaks running the reproducer on CRI](https://github.com/intel/intel-xpu-backend-for-triton/pull/6303) — Fixes a script issue preventing reproducer execution on CRI. (+7/-12, @chengjunlu)
- [#6310 Move run_line_info_tests before use](https://github.com/intel/intel-xpu-backend-for-triton/pull/6310) — Fixes script function ordering to prevent undefined function errors. (+12/-12, @whitneywhtsang)
- [#6294 Create utility to run language tests](https://github.com/intel/intel-xpu-backend-for-triton/pull/6294) — Adds a helper script for running language test suites. (+25/-13, @whitneywhtsang)
- [#6274 Run matmul tests separately from other language tests](https://github.com/intel/intel-xpu-backend-for-triton/pull/6274) — Splits matmul tests into a separate suite for better parallelism. (+69/-67, @whitneywhtsang)
- [#6277 Rebalance test suites](https://github.com/intel/intel-xpu-backend-for-triton/pull/6277) — Rebalances CI test suite assignments for more even execution time. (+2/-4, @whitneywhtsang)
- [#6289 Install cmake from pip in auto-update-translator-cid.yml](https://github.com/intel/intel-xpu-backend-for-triton/pull/6289) — Aligns cmake installation method with other CI workflows. (+4/-0, @anmyachev)
- [#6278 Use the most current pip version in setup-pyenv-python action](https://github.com/intel/intel-xpu-backend-for-triton/pull/6278) — Ensures CI uses the latest pip for dependency resolution. (+9/-3, @anmyachev)
- [#6264 Build benchmarks before running microbench tests](https://github.com/intel/intel-xpu-backend-for-triton/pull/6264) — Fixes test ordering so benchmarks are built before being tested. (+2/-0, @anmyachev)
- [#6314 Only trigger build-benchmarks-wheel on main branch](https://github.com/intel/intel-xpu-backend-for-triton/pull/6314) — Prevents unnecessary benchmark wheel builds on feature branches. (+2/-0, @whitneywhtsang)
- [#6241 Remove third party workflow usage](https://github.com/intel/intel-xpu-backend-for-triton/pull/6241) — Replaces third-party GitHub Actions with inline equivalents. (+42/-14, @whitneywhtsang)
- [#6240 Bump actions/upload-artifact from 6 to 7](https://github.com/intel/intel-xpu-backend-for-triton/pull/6240) — Updates the upload-artifact action to v7. (+26/-26, @app/dependabot)
- [#6281 Disable example plugins on Windows](https://github.com/intel/intel-xpu-backend-for-triton/pull/6281) — Disables example plugins that fail to build on Windows. (+22/-2, @quinnlp)
- [#6282 Fix XPUUtils warning](https://github.com/intel/intel-xpu-backend-for-triton/pull/6282) — Fixes a compiler warning in XPUUtils. (+1/-0, @etiotto)
- [#6307 Don't perform automatic status checking for viewGetNextRecord in Proton](https://github.com/intel/intel-xpu-backend-for-triton/pull/6307) — Switches to manual status handling for a Proton function call. (+1/-1, @anmyachev)
- [#6332 Update spirv-llvm-translator.conf](https://github.com/intel/intel-xpu-backend-for-triton/pull/6332) — Automated translator commit ID update. (+1/-1, @glados-intel)
- [#6304 Update spirv-llvm-translator.conf](https://github.com/intel/intel-xpu-backend-for-triton/pull/6304) — Automated translator commit ID update. (+1/-1, @glados-intel)
