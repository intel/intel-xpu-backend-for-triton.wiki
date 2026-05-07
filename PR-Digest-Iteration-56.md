# PR Summary

**Period**: 2026-04-26 to 2026-05-09 (Iteration 56) | **Total PRs**: 77 (49 from Xe2/Xe3/Xe3P, 28 from Xe4) | **Lines changed**: +93,927 / -32,763

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (34 PRs, +38,258 / -6,810)

> The team built out the new 2D-block-load lowering stack end-to-end: new intermediate ops, per-variant lowering conversions, and a replacement pipeline pass that unifies the descriptor-load, tensor-of-pointers, and block-pointer paths. Alongside this, new analyses (spatial reuse, cache-control annotation) and widened vectorization (up to 256-bit Xe3P store/load) landed to improve memory throughput. Six upstream synchronizations were completed with a 98.99–99.26% test pass rate.

**Key accomplishments:**
- Unified the 2D block-load code path into a single pipeline pass that handles descriptor loads, tensor-of-pointers, and block pointers through one set of intermediate ops
- Widened elementwise load/store vectorization to 256 bits on Xe3P, lifting sustained memory bandwidth for bandwidth-bound kernels
- Landed a new Spatial Reuse analysis that complements the existing temporal reuse facade, giving future optimization passes a single place to query reuse information
- Fixed a vLLM startup segfault by hardening Level Zero initialization with clearer, debuggable error paths instead of hard crashes
- Maintained ongoing alignment with the upstream Triton compiler across six merges

### Memory Access & Lowering

New intermediate ops (`ttig.2d_block_load`, `ttig.2d_block_load_from_ptr`, `ttig.extract_desc`) and per-variant conversion patterns that together form a reusable, unified 2D-block-load lowering stack.

- [#6853 Add ttig.extract_desc op for runtime descriptor field extraction](https://github.com/intel/intel-xpu-backend-for-triton/pull/6853) — Introduces an op to pull runtime descriptor fields (base, shape, strides) out at lowering time. (+149/-29, @whitneywhtsang)
- [#6850 Remove LowerTo2DBlockLoad pass from pipeline](https://github.com/intel/intel-xpu-backend-for-triton/pull/6850) — Retires the dedicated pass now that the unified pipeline covers descriptor loads, tensors-of-pointers, and block pointers. (+338/-1, @whitneywhtsang)
- [#6847 Add Subgroup2DBlockLoadFromPtrOpConversion for ttig.2d_block_load_from_ptr](https://github.com/intel/intel-xpu-backend-for-triton/pull/6847) — Lowers the from-pointer variant of the new 2D block load op into subgroup 2D block sequences. (+380/-1, @whitneywhtsang)
- [#6827 Add SpatialReuseAnalysis](https://github.com/intel/intel-xpu-backend-for-triton/pull/6827) — New analysis that identifies same-location accesses, complementing the existing temporal reuse facade. (+510/-0, @etiotto)
- [#6815 Add LowerTo2DBlockLoad pass for tensor-of-pointers](https://github.com/intel/intel-xpu-backend-for-triton/pull/6815) — Extends the lowering pass to convert tensor-of-pointers loads into 2D block sequences. (+332/-5, @whitneywhtsang)
- [#6816 Use SPV_INTEL_predicated_io](https://github.com/intel/intel-xpu-backend-for-triton/pull/6816) — Switches predicated load/store lowering to the SPIR-V extension where available, replacing GenISA fallbacks on newer drivers. (+92/-93, @whitneywhtsang)
- [#6804 Add Subgroup2DBlockLoadOpConversion for ttig.2d_block_load](https://github.com/intel/intel-xpu-backend-for-triton/pull/6804) — Adds the main lowering conversion that emits subgroup 2D block load sequences for the new op. (+375/-362, @whitneywhtsang)
- [#6801 Add LowerTo2DBlockLoad pass for descriptor loads](https://github.com/intel/intel-xpu-backend-for-triton/pull/6801) — First stage of the unified pipeline: rewrites descriptor loads to the new 2D block load ops. (+438/-0, @whitneywhtsang)
- [#6792 Add ttig.2d_block_load and ttig.2d_block_load_from_ptr ops](https://github.com/intel/intel-xpu-backend-for-triton/pull/6792) — Introduces the op definitions that anchor the new 2D block load lowering path. (+200/-0, @whitneywhtsang)
- [#6787 Widen tt.load too; rename pass to WidenLoadStoreEncoding](https://github.com/intel/intel-xpu-backend-for-triton/pull/6787) — Extends the vectorization-widening pass to cover loads in addition to stores. (+222/-38, @etiotto)
- [#6786 Extract block IO utilities from LoadStoreOpToLLVM](https://github.com/intel/intel-xpu-backend-for-triton/pull/6786) — Moves shared block-IO helpers into a dedicated utility header to reduce duplication across lowerings. (+448/-377, @whitneywhtsang)
- [#6747 Reland MaterializeBlockPointer 1D→2D load reshape with W<tpw bail-out](https://github.com/intel/intel-xpu-backend-for-triton/pull/6747) — Re-lands 1D-to-2D reshape for block-pointer loads with a guard for narrow widths. (+640/-31, @etiotto)
- [#6727 Widen elementwise store vectorization to 256 bits (Xe3P)](https://github.com/intel/intel-xpu-backend-for-triton/pull/6727) — Promotes elementwise stores to 256-bit vectors on Xe3P to saturate memory bandwidth. (+446/-17, @etiotto)
- [#6723 Add tritonintelgpu-annotate-cache-control pass](https://github.com/intel/intel-xpu-backend-for-triton/pull/6723) — New pass that annotates load/store ops with cache-control hints for downstream lowering. (+933/-0, @etiotto)

### Analysis & Correctness

Bug fixes and analysis hardening across the lowering stack — from runtime descriptor checks to block-pointer boundary handling.

- [#6777 Guard sqrt_cr/divide_cr builtins behind SPV_INTEL_rounded_divide_sqrt capability](https://github.com/intel/intel-xpu-backend-for-triton/pull/6777) — Prevents emitting the correctly-rounded SPIR-V builtins on targets that do not advertise the extension. (+134/-31, @whitneywhtsang)
- [#6782 Return failure instead of asserting on unsupported tileWidth](https://github.com/intel/intel-xpu-backend-for-triton/pull/6782) — Replaces a lowering assertion with a clean rewrite failure, letting fallback paths run. (+46/-0, @wdziurdz)
- [#6772 Allow hoistConvertDotOperand across UpcastFpOpInterface](https://github.com/intel/intel-xpu-backend-for-triton/pull/6772) — Extends the backward convert-layout hoist to traverse upcast-fp ops, reducing redundant conversions. (+7/-2, @etiotto)
- [#6771 Fix test_enable_fp_fusion by respecting default_fp_fusion knob](https://github.com/intel/intel-xpu-backend-for-triton/pull/6771) — Honors the `default_fp_fusion` runtime knob so the test observes the intended fusion behavior. (+10/-10, @anmyachev)
- [#6768 Fix boundary_check bug of tl.make_block_ptr for column-major for SGLANG](https://github.com/intel/intel-xpu-backend-for-triton/pull/6768) — Corrects the out-of-bounds check for column-major block pointers, unblocking an SGLang workload. (+23/-6, @anmyachev)
- [#6767 Fix vLLM startup segfault: initialize Level Zero early](https://github.com/intel/intel-xpu-backend-for-triton/pull/6767) — Initializes the Level Zero driver during XPU init and surfaces debuggable errors instead of segfaulting. (+119/-48, @lslusarczyk)
- [#6750 Use twisted grid order for flash attention kernel](https://github.com/intel/intel-xpu-backend-for-triton/pull/6750) — Reorders the flash-attention grid to improve L3 locality. (+16/-9, @chengjunlu)
- [#6800 Add debug statistics and TRITON_INTEL_HLC_STATS env var to HoistLayoutConversions](https://github.com/intel/intel-xpu-backend-for-triton/pull/6800) — Adds an opt-in stats dump for the hoist-layout-conversions pass to help diagnose layout issues. (+42/-6, @etiotto)

### Compiler Pipeline

Pipeline maintenance: supporting utilities moved into shared headers, small pass refactors, and dialect plumbing.

- [#6805 Move vBlocks capping into getBlockIOTileSize](https://github.com/intel/intel-xpu-backend-for-triton/pull/6805) — Centralizes the vBlocks clamp in one helper used by both load and store paths. (+23/-23, @whitneywhtsang)
- [#6806 Move getOpIdx, getDpasLayout, computeTransposeShuffleMapping to BlockIOUtils](https://github.com/intel/intel-xpu-backend-for-triton/pull/6806) — Consolidates shared block-IO utilities following the header extraction in [#6786](https://github.com/intel/intel-xpu-backend-for-triton/issues/6786). (+111/-74, @whitneywhtsang)
- [#6370 Add handleArgPtrDatatype to pipeline manager](https://github.com/intel/intel-xpu-backend-for-triton/pull/6370) — Plumbs pointer-arg datatype handling through the pipeline manager. (+15/-48, @dev-tomek)
- [#6720 Refactor SPIRVRunner arg dump to kernel cache, add dump-dir overrides](https://github.com/intel/intel-xpu-backend-for-triton/pull/6720) — Restructures the SPIR-V runner's argument dumping to write into the kernel cache with configurable output directories. (+93/-36, @app/copilot-swe-agent)
- [#6470 Revert "Disable example plugins on Windows"](https://github.com/intel/intel-xpu-backend-for-triton/pull/6470) — Re-enables the example plugins on Windows after the upstream blocker was resolved. (+2/-21, @quinnlp)

### Upstream Alignment

_6 upstream merges from OpenAI Triton (commits `3123400`, `88e8e52`, `9f34338`, `e570a63`, `ef05530`, `ef05530`) — pass rate 98.99–99.26%._

### Test & CI Reliability

CI suite maintenance, benchmark infrastructure, and skip-list management.

- [#6870 Skip test_sort with num_warps=8 (icpx 2025.3.3 regression)](https://github.com/intel/intel-xpu-backend-for-triton/pull/6870) — Skips a test that regressed on icpx 2025.3.3 pending a compiler fix. (+24/-0, @whitneywhtsang)
- [#6794 Reduce peak memory in unified_attention benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/6794) — Lowers peak memory in the unified attention benchmark so it fits within CI budget. (+31/-26, @dev-tomek)
- [#6830 Fix OSTYPE to support cygwin](https://github.com/intel/intel-xpu-backend-for-triton/pull/6830) — Accepts `cygwin` values for `OSTYPE` in build scripts. (+11/-11, @kwasd)
- [#6812 Use content-based IDs for triton_kernels test_matmul parametrize](https://github.com/intel/intel-xpu-backend-for-triton/pull/6812) — Stabilizes pytest IDs for matmul parametrize so they survive ordering changes. (+17/-10, @exolyr)
- [#6807 Accept additional env vars as input in triton-benchmarks.yml](https://github.com/intel/intel-xpu-backend-for-triton/pull/6807) — Lets the benchmark workflow accept extra environment variables as dispatch inputs. (+27/-0, @anmyachev)
- [#6818 Run benchmarks when updating PyTorch pin](https://github.com/intel/intel-xpu-backend-for-triton/pull/6818) — Triggers the benchmark workflow on PRs that bump the PyTorch pin. (+2/-2, @anmyachev)
- [#6803 Update vLLM pin to 9f771b3ab92d26a7d91a8255572c5d8d2b3ad601](https://github.com/intel/intel-xpu-backend-for-triton/pull/6803) — Advances the pinned vLLM revision. (+239/-95, @quinnlp)
- [#6761 Fix xe2 triton_kernels skiplist after upstream PR #9986](https://github.com/intel/intel-xpu-backend-for-triton/pull/6761) — Realigns the xe2 skiplist following upstream [#9986](https://github.com/intel/intel-xpu-backend-for-triton/issues/9986). (+14/-14, @exolyr)

