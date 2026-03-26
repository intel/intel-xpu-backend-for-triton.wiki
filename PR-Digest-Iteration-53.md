# PR Summary

**Period**: 2026-03-15 to 2026-03-28 (Iteration 53) | **Total PRs**: 106 (64 from Xe2/Xe3/Xe3P, 42 from Xe4) | **Lines changed**: +43,372 / -24,287

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (64 PRs, +13,218 / -9,052)

> The team completed a major phase of migrating from legacy block pointers to the new tensor descriptor API, landing the TensorDescToBlockPointer pass and integrating tensor descriptors into prefetch, pipelining, transpose fusion, and layout removal passes. Support was extended to rank > 2 tensors across the block IO stack, unlocking batched matrix operations. The Intel AxisInfo analysis was consolidated with upstream, eliminating an entire forked file. Three upstream synchronizations were completed with a 97.9% test pass rate.

**Key accomplishments:**
- Completed the tensor descriptor migration, replacing legacy block pointers with the new API across the full compiler pipeline
- Extended 2D block IO support to rank > 2 tensors for batched operations (loads, stores, prefetches, and transpose fusion)
- Eliminated the forked AxisInfo analysis by adopting upstream's extensible visitor callback system
- Added iterative backward rematerialization to capture cascading layout conversion opportunities
- Fixed multiple correctness bugs including a crash in RemoveMasks and a wrong-result bug in transpose loads

### Tensor Descriptor Migration & Block IO

The dominant effort this period: migrating from legacy block pointers to tensor descriptors, building the TensorDescToBlockPointer pass, and extending block IO to rank > 2 tensors.

- [#6473 Remove descriptor-store layout conversion parity with block pointer store](https://github.com/intel/intel-xpu-backend-for-triton/pull/6473) — Enables RemoveLayoutConversions to propagate layouts through and rewrite descriptor stores, eliminating unnecessary conversions. (+82/-15, @whitneywhtsang)
- [#6472 Move TensorDescToBlockPointer to end of TTGIR](https://github.com/intel/intel-xpu-backend-for-triton/pull/6472) — Final pass ordering placement for the tensor descriptor lowering pass. (+1/-1, @whitneywhtsang)
- [#6464 Enhance TensorDescToBlockPointer for MakeTensorDesc loop values](https://github.com/intel/intel-xpu-backend-for-triton/pull/6464) — Fixes a crash when loop-carried descriptor paths cause later make_tensor_descriptor results to be retagged during type propagation. (+105/-44, @whitneywhtsang)
- [#6463 Relax FuseTransWithDescriptorLoad to support arbitrary single-use chains](https://github.com/intel/intel-xpu-backend-for-triton/pull/6463) — Extends transpose fusion to walk through any single-use op chain (e.g. fp_to_fp) between trans and the consuming dot. (+74/-60, @whitneywhtsang)
- [#6457 Insert descriptor_prefetch at descriptor_load before sink](https://github.com/intel/intel-xpu-backend-for-triton/pull/6457) — Fixes [#5687](https://github.com/intel/intel-xpu-backend-for-triton/issues/5687) by inserting prefetch ops at the right point in the pipeline. (+4/-5, @anthonycanino)
- [#6452 Move TensorDescToBlockPointer towards end of TTGIR](https://github.com/intel/intel-xpu-backend-for-triton/pull/6452) — Intermediate pass ordering adjustment during incremental migration. (+1/-1, @whitneywhtsang)
- [#6432 Migrate remaining files from old block pointer API to new TD API](https://github.com/intel/intel-xpu-backend-for-triton/pull/6432) — Completes the block pointer to tensor descriptor migration across all remaining usage sites. Closes [#5667](https://github.com/intel/intel-xpu-backend-for-triton/issues/5667). (+36/-0, @Egor-Krivov)
- [#6430 Refactor DescriptorLoadOp to use explicit permuteDescDim flag](https://github.com/intel/intel-xpu-backend-for-triton/pull/6430) — Replaces the memoryRowMajor-based index reversal with explicit descriptor shape/stride swaps. (+188/-19, @app/copilot-swe-agent)
- [#6425 Move TensorDescToBlockPointer after SoftwarePipeliner](https://github.com/intel/intel-xpu-backend-for-triton/pull/6425) — Ensures descriptor-to-block-pointer conversion runs after pipelining decisions are made. (+1/-1, @whitneywhtsang)
- [#6423 Support rank > 2 tensors in matmul loop pipelining](https://github.com/intel/intel-xpu-backend-for-triton/pull/6423) — Extends prefetch eligibility in the matmul loop pipeliner to cover rank > 2 tensor loads including descriptor loads. (+55/-23, @etiotto)
- [#6421 Support rank > 2 descriptor loads in transpose fusion](https://github.com/intel/intel-xpu-backend-for-triton/pull/6421) — Updates dot-operand transpose fusion to handle batched descriptors and interprets column_major as an explicit permutation flag. (+126/-16, @etiotto)
- [#6407 Introduce BlockPointerFields and unpackBlockPointer helper](https://github.com/intel/intel-xpu-backend-for-triton/pull/6407) — Replaces the rank-2-specific struct with a rank-generic helper for block pointer unpacking. (+82/-149, @etiotto)
- [#6404 Extract unpackDescriptor helper for tensor descriptor unpacking](https://github.com/intel/intel-xpu-backend-for-triton/pull/6404) — Introduces a reusable struct to replace repeated inline unpacking across descriptor load/store/prefetch patterns. (+64/-68, @etiotto)
- [#6399 Handle DescriptorPrefetchOp in TensorDescToBlockPointer](https://github.com/intel/intel-xpu-backend-for-triton/pull/6399) — Adds lowering support for prefetch operations through the descriptor-to-block-pointer conversion. (+65/-2, @whitneywhtsang)
- [#6396 Move TensorDescToBlockPointer after OptimizeDotOperands](https://github.com/intel/intel-xpu-backend-for-triton/pull/6396) — Pass ordering adjustment to allow dot operand optimization before descriptor lowering. (+1/-1, @whitneywhtsang)
- [#6395 Extend 2D block prefetch lowering to rank > 2 tensors](https://github.com/intel/intel-xpu-backend-for-triton/pull/6395) — Generalizes prefetch lowering paths to handle batch dimensions via GEP byte-offset arithmetic. (+270/-108, @etiotto)
- [#6394 Move TensorDescToBlockPointer after RemoveLayoutConversions](https://github.com/intel/intel-xpu-backend-for-triton/pull/6394) — Ensures layout conversion removal has full visibility before descriptor lowering. (+1/-1, @whitneywhtsang)
- [#6392 Replace block_io string literals with BlockIOMode enum](https://github.com/intel/intel-xpu-backend-for-triton/pull/6392) — Defines BlockIOMode as an I32EnumAttr providing type-safe helpers, replacing fragile string comparisons. (+59/-25, @etiotto)
- [#6390 Read block_io attribute in DescriptorStoreOp lowering](https://github.com/intel/intel-xpu-backend-for-triton/pull/6390) — Updates store lowering to read the attribute set by MaterializeBlockPointer instead of hardcoding row_major. (+35/-28, @etiotto)
- [#6381 Handle tensor descriptor column_major attribute in TensorDescToBlockPointer](https://github.com/intel/intel-xpu-backend-for-triton/pull/6381) — Propagates column_major attribute through the descriptor-to-block-pointer conversion. (+127/-46, @whitneywhtsang)
- [#6378 Handle tensor descriptor with multi encodings in TensorDescToBlockPointer](https://github.com/intel/intel-xpu-backend-for-triton/pull/6378) — Supports descriptors used with multiple layout encodings in a single function. (+196/-70, @whitneywhtsang)
- [#6365 Fix getBlockIOTileSize for transpose case](https://github.com/intel/intel-xpu-backend-for-triton/pull/6365) — Fixes block IO tile-size selection when the row dimension doesn't match the memory-contiguous dimension. (+38/-0, @chengjunlu)
- [#6362 Remove block pointer usage in TTIR](https://github.com/intel/intel-xpu-backend-for-triton/pull/6362) — Removes legacy block pointer infrastructure from the TTIR stage. Closes [#5668](https://github.com/intel/intel-xpu-backend-for-triton/issues/5668). (+44/-809, @whitneywhtsang)
- [#6344 Add DescriptorPrefetchOp to software pipelines](https://github.com/intel/intel-xpu-backend-for-triton/pull/6344) — Integrates descriptor prefetch into the software pipelining pass. Closes [#5678](https://github.com/intel/intel-xpu-backend-for-triton/issues/5678). (+625/-144, @anthonycanino)
- [#6331 Move TensorDescToBlockPointer after MaterializeBlockPointer](https://github.com/intel/intel-xpu-backend-for-triton/pull/6331) — Initial pass placement establishing the correct ordering. Fixes [#5684](https://github.com/intel/intel-xpu-backend-for-triton/issues/5684). (+320/-8, @whitneywhtsang)
- [#6325 Add DescriptorLoadOp to ReduceVariableLiveness pass](https://github.com/intel/intel-xpu-backend-for-triton/pull/6325) — Enables the register pressure optimization pass to handle descriptor loads. (+826/-58, @anthonycanino)
- [#5757 Mark block io attribute for rank > 2 regular pointer](https://github.com/intel/intel-xpu-backend-for-triton/pull/5757) — Extends block IO attribute marking to higher-dimensional tensor loads. (+246/-58, @chengjunlu)
- [#6426 Add USE_TMA kernel option for custom_masks benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/6426) — Ensures tensor descriptor is used in FlexAttn custom_masks benchmark. (+3/-1, @whitneywhtsang)

### Compiler Correctness & Optimization

Bug fixes, analysis improvements, and code quality refactors across the compiler pipeline.

- [#6477 Fix crash on broadcast mask in InvariantMaskValidator](https://github.com/intel/intel-xpu-backend-for-triton/pull/6477) — Prevents a crash in RemoveMasks when processing broadcast masks. Fixes [#6398](https://github.com/intel/intel-xpu-backend-for-triton/issues/6398). (+56/-5, @wdziurdz)
- [#6455 Make backward remat iteration count configurable, default to 1](https://github.com/intel/intel-xpu-backend-for-triton/pull/6455) — Adds a pass option to control backward rematerialization iterations, replacing the hardcoded cap. (+19/-7, @etiotto)
- [#6435 Replace recursive isOpSingleUse with iterative nonSliceOnlyValues analysis](https://github.com/intel/intel-xpu-backend-for-triton/pull/6435) — Ports upstream's iterative two-phase external-use analysis into backward rematerialization. (+112/-111, @etiotto)
- [#6433 Fix transpose load using wrong base width and height](https://github.com/intel/intel-xpu-backend-for-triton/pull/6433) — Uses isTransposeRequired instead of memoryRowMajor for shape dimension selection, fixing wrong results. (+98/-3, @app/copilot-swe-agent)
- [#6412 Revert refactor of MaterializeBlockPointer.cpp](https://github.com/intel/intel-xpu-backend-for-triton/pull/6412) — Reverts refactoring that introduced a regression. Fixes [#6411](https://github.com/intel/intel-xpu-backend-for-triton/issues/6411). (+278/-121, @whitneywhtsang)
- [#6409 Remove dead functions in LoadStoreOpToLLVM](https://github.com/intel/intel-xpu-backend-for-triton/pull/6409) — Cleans up unused functions from the lowering code. (+0/-27, @whitneywhtsang)
- [#6384 Refactor MaterializeBlockPointer.cpp](https://github.com/intel/intel-xpu-backend-for-triton/pull/6384) — Consolidates duplicated code in the block pointer materialization pass. (+121/-278, @chengjunlu)
- [#6380 Add iterative backward rematerialization](https://github.com/intel/intel-xpu-backend-for-triton/pull/6380) — Wraps backward rematerialization in a do-while loop to capture cascading layout conversion opportunities across loop-carried values. (+75/-49, @etiotto)
- [#6371 Replace Intel AxisInfo fork with upstream addVisitors callback](https://github.com/intel/intel-xpu-backend-for-triton/pull/6371) — Eliminates the full forked copy of AxisInfo.cpp by using upstream's extensible visitor mechanism. (+531/-1606, @mieshkiwrk)
- [#6369 Raise IntelGPUError in make_zebin instead of RuntimeError](https://github.com/intel/intel-xpu-backend-for-triton/pull/6369) — Uses domain-specific exception type for better error classification. (+72/-9, @anmyachev)
- [#6493 Fix sporadic build failure due to missing TritonGEN tablegen dependency](https://github.com/intel/intel-xpu-backend-for-triton/pull/6493) — Adds missing CMake dependencies to prevent race conditions under high parallelism. Closes [#6492](https://github.com/intel/intel-xpu-backend-for-triton/issues/6492). (+3/-0, @januszjah)
- [#6481 Backward for SYCL-TLA provider in FlashAttn](https://github.com/intel/intel-xpu-backend-for-triton/pull/6481) — Adds FlashAttention backward pass support for the SYCL-TLA provider. (+13/-45, @mieshkiwrk)
- [#6230 Fix test_partitioned_shared_layout for swizzled variant](https://github.com/intel/intel-xpu-backend-for-triton/pull/6230) — Adds Intel conversion lit tests verifying partitioned shared encoding with swizzled inner layout. (+2/-3, @app/copilot-swe-agent)
- [#6405 Update Triton version to 3.7.1 (cherry pick)](https://github.com/intel/intel-xpu-backend-for-triton/pull/6405) — Cherry-picks version bump to align with release. (+4/-4, @anmyachev)
- [#6403 Update Triton version to 3.7.1](https://github.com/intel/intel-xpu-backend-for-triton/pull/6403) — Bumps Triton version identifier. (+4/-4, @anmyachev)
- [#6363 Revert use of event-less SYCL APIs](https://github.com/intel/intel-xpu-backend-for-triton/pull/6363) — Reverts event-less SYCL API change that caused issues. (+6/-33, @whitneywhtsang)

### Upstream Alignment

_3 upstream merges from OpenAI Triton (commits `11ee114`, `a590e14`, `443f4fe`) — pass rate 97.9%._

- [#6444 Update spirv-llvm-translator.conf](https://github.com/intel/intel-xpu-backend-for-triton/pull/6444) — Automated SPIR-V translator commit update. (+1/-1, @glados-intel)
- [#6400 Update spirv-llvm-translator.conf](https://github.com/intel/intel-xpu-backend-for-triton/pull/6400) — Automated SPIR-V translator commit update. (+1/-1, @glados-intel)
- [#6366 Update spirv-llvm-translator.conf](https://github.com/intel/intel-xpu-backend-for-triton/pull/6366) — Automated SPIR-V translator commit update. (+1/-1, @glados-intel)
- [#6239 Bump actions/download-artifact from 7 to 8](https://github.com/intel/intel-xpu-backend-for-triton/pull/6239) — Dependabot CI dependency update. (+4/-4, @app/dependabot)

### Test, CI & Tooling

Benchmark infrastructure, CI scheduling, skip list management, and documentation updates.

- [#6483 Skip test_partitioned_shared_layout swizzled tests](https://github.com/intel/intel-xpu-backend-for-triton/pull/6483) — Temporarily skips failing swizzled layout tests on CRI. (+3/-1, @whitneywhtsang)
- [#6471 Fix test_abs_fp8: mark unsupported fp8 types as xfail on XPU](https://github.com/intel/intel-xpu-backend-for-triton/pull/6471) — Marks unsupported FP8 types as expected failures instead of hard failures. (+1/-1, @Roshan1299)
- [#6443 Enhance compare mode (v0.5.0)](https://github.com/intel/intel-xpu-backend-for-triton/pull/6443) — Adds time column, sort-by notation, compare-scope filtering, pretty flag, and name minification to the triton_utils comparison tool. (+578/-12, @vlad-penkin)
- [#6440 Add backward autotune configs for FlexAttn](https://github.com/intel/intel-xpu-backend-for-triton/pull/6440) — Adds autotuning configurations for FlexAttention backward pass. (+12/-7, @whitneywhtsang)
- [#6438 Revert compilation time tracking in CI](https://github.com/intel/intel-xpu-backend-for-triton/pull/6438) — Reverts compilation tracking due to BMG Triton Benchmarks CI failures. (+20/-268, @whitneywhtsang)
- [#6422 Change third party benchmarks schedule](https://github.com/intel/intel-xpu-backend-for-triton/pull/6422) — Adjusts CI scheduling to run third-party and vLLM benchmarks at different times. (+4/-8, @whitneywhtsang)
- [#6420 Add grid order section to performance tutorial](https://github.com/intel/intel-xpu-backend-for-triton/pull/6420) — Documents grid ordering best practices. Closes [#5699](https://github.com/intel/intel-xpu-backend-for-triton/issues/5699). (+36/-0, @Egor-Krivov)
- [#6417 Update vLLM pin to latest](https://github.com/intel/intel-xpu-backend-for-triton/pull/6417) — Updates vLLM dependency, removing transitory functions and reducing patch size. Closes [#6318](https://github.com/intel/intel-xpu-backend-for-triton/issues/6318). (+129/-455, @Egor-Krivov)
- [#6413 Add more shapes for FlexAttn](https://github.com/intel/intel-xpu-backend-for-triton/pull/6413) — Expands FlexAttention benchmark coverage with additional shape configurations. (+4/-4, @whitneywhtsang)
- [#6406 Include peak memory usage in vLLM unified-attention benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/6406) — Adds peak memory tracking to the is_enough_memory() reference function. (+33/-6, @quinnlp)
- [#6397 Speed up test_matmul.py](https://github.com/intel/intel-xpu-backend-for-triton/pull/6397) — Reduces workload size and tunes launch parameters for faster CRI unit tests. (+12/-3, @chengjunlu)
- [#6372 Remove verified-passing tests from xe2 debug skiplist](https://github.com/intel/intel-xpu-backend-for-triton/pull/6372) — Removes five tests confirmed to pass from the Xe2 debug skip list. (+0/-6, @app/copilot-swe-agent)
- [#6347 Add compilation time tracking to CI](https://github.com/intel/intel-xpu-backend-for-triton/pull/6347) — Enables compilation report generation with kernel statistics and compilation times. (+268/-20, @Egor-Krivov)
