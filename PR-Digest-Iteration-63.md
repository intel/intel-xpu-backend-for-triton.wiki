# PR Summary

**Period**: 2026-08-02 to 2026-08-15 (Iteration 63) | **Total PRs**: 63 (43 from Xe2/Xe3/Xe3P, 20 from Xe4) | **Lines changed**: +43,946 / -19,112

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (43 PRs, +15,224 / -7,628)

> Compiler work this iteration made the layout optimizer and the integer arithmetic analysis smarter, cutting kernel time on a gated delta-rule attention kernel and turning more expensive signed divisions into cheap unsigned ones. The memory access path gained column-major prefetching and regained a cache-policy mapping that had previously been rolled back for causing a slowdown. Framework integration was the largest single area of activity, with a new SGLang kernel benchmark suite landing and the vLLM test suite moving substantially closer to running unskipped. Three upstream synchronizations were completed with a 99.33% test pass rate.

**Key accomplishments:**
- Made the layout optimizer price register-only conversions correctly and handle loops better, measurably speeding up an attention kernel
- Restored the cache-policy hint mapping that was previously rolled back, this time without the slowdown that forced the revert
- Added column-major prefetch and transpose support to the hardware two-dimensional memory path, benefiting matrix-heavy workloads
- Brought up a new SGLang kernel benchmark suite covering attention, block-quantized matrix multiply, and scaled matrix multiply
- Cut vLLM test skips substantially by fixing a tie-breaking flaw in mixture-of-experts test generation and pushing platform guards upstream

### Compiler Optimization & Correctness

Layout-conversion cost modelling, signed-arithmetic analysis, and codegen correctness fixes — including two reverts that restore alignment with upstream.

- [#7685 Don't charge free converts an SLM round-trip](https://github.com/intel/intel-xpu-backend-for-triton/pull/7685) — Removes the shared-memory 32-element rounding from `getConvertCost` so register-only layout converts are no longer over-priced by up to 32x. (+66/-5, @etiotto)
- [#7634 Improve the remove layout in handling loop op](https://github.com/intel/intel-xpu-backend-for-triton/pull/7634) — Improves RemoveLayoutConversions handling of loop-related values during rematerialization to avoid duplicated loop bodies (235us to 207us on `chunk_gated_delta_rule_fwd`, [#7604](https://github.com/intel/intel-xpu-backend-for-triton/issues/7604)). (+178/-26, @chengjunlu)
- [#7676 Extend non-negative analysis to catch more signed→unsigned conversions](https://github.com/intel/intel-xpu-backend-for-triton/pull/7676) — Widens `isNonNegative` to see through `andi`/`extui`/`extsi`/`shrsi` and tile-coordinate patterns so more signed `divsi`/`remsi` become unsigned. (+467/-27, @etiotto)
- [#7667 Strengthen isNonNegative for RemSIOp, DivSIOp, and MaxSIOp](https://github.com/intel/intel-xpu-backend-for-triton/pull/7667) — Extends the non-negativity analysis to three more operations, enabling additional signed-to-unsigned rewrites. (+194/-5, @whitneywhtsang)
- [#7663 Revert this incomplete AxisInfo fix to restore alignment with upstream](https://github.com/intel/intel-xpu-backend-for-triton/pull/7663) — Reverts a constancy fix whose `divisibility >= contiguity` guard was unsound for negative windows. (+6/-38, @whitneywhtsang)
- [#7662 Revert "Guard host descriptor synthesis with env var"](https://github.com/intel/intel-xpu-backend-for-triton/pull/7662) — Reverts the environment-variable guard added to RewriteTensorDescriptorToPointer in [#7459](https://github.com/intel/intel-xpu-backend-for-triton/pull/7459). (+2/-13, @whitneywhtsang)
- [#7657 Sync DecomposeScaledBlocked broadcastScale from upstream](https://github.com/intel/intel-xpu-backend-for-triton/pull/7657) — Replaces the expand-dims/transpose scale broadcast with the upstream reshape form, avoiding unnecessary layout conversions. (+61/-51, @NathanVoldman)
- [#7628 Fix fp4_to_fp to produce correct amount of outputs when lowering to llvm](https://github.com/intel/intel-xpu-backend-for-triton/pull/7628) — Corrects the output element count emitted by the `fp4_to_fp` LLVM lowering. (+36/-3, @NathanVoldman)

### Memory Access, Lowering & Runtime

Two-dimensional block I/O lowering fixes, column-major prefetch support, cache-control mapping, and kernel-launch path improvements.

- [#7724 Re-land eviction_policy -> LSC cache modes without the nontemporal regression](https://github.com/intel/intel-xpu-backend-for-triton/pull/7724) — Re-lands the eviction-policy to LSC cache-mode mapping while dropping the `!nontemporal` derivation that caused the `mobilevit_s` slowdown ([#7520](https://github.com/intel/intel-xpu-backend-for-triton/issues/7520)). (+189/-3, @etiotto)
- [#7695 Speed up JIT kernel launch by binding the device/stream lookups once](https://github.com/intel/intel-xpu-backend-for-triton/pull/7695) — Binds the torch device and stream lookups in the XPU driver constructor instead of re-running the import machinery on every launch. (+8/-19, @mieshkiwrk)
- [#7693 Fix globaltimer and smid on XPU](https://github.com/intel/intel-xpu-backend-for-triton/pull/7693) — Corrects the `globaltimer` and `smid` implementations on XPU. Closes [#7627](https://github.com/intel/intel-xpu-backend-for-triton/issues/7627). (+46/-4, @wdziurdz)
- [#7697 Skip 64-byte 2D block IO base-address alignment compensation on relaxed targets](https://github.com/intel/intel-xpu-backend-for-triton/pull/7697) — Drops the redundant base-pointer masking and offset shifting on targets that only require 4-byte alignment. (+135/-7, @whitneywhtsang)
- [#7698 Clamp the 2D block load base width to the HW minimum of 64 bytes](https://github.com/intel/intel-xpu-backend-for-triton/pull/7698) — Clamps the column-offset-adjusted base width with `umax` so narrow tiles no longer trip the `triton_gen.2Dblockload` verifier. (+28/-0, @whitneywhtsang)
- [#7603 Improve prefetching op lowering to support column major B matrix prefetching](https://github.com/intel/intel-xpu-backend-for-triton/pull/7603) — Derives prefetch tile shapes from LinearLayout so column-major operand-B matrices get proper two-dimensional block prefetching. (+537/-319, @chengjunlu)
- [#7624 Fix regression that the transpose block IO is not used for column major matrix](https://github.com/intel/intel-xpu-backend-for-triton/pull/7624) — Restores selection of the transpose block I/O path for column-major matrices. (+52/-1, @chengjunlu)
- [#7589 Implement getGlobalTimer for atomic_poll timeout](https://github.com/intel/intel-xpu-backend-for-triton/pull/7589) — Implements `getGlobalTimer` with the SPIR-V shader clock so `atomic_poll` with a timeout no longer crashes. Fixes [#7391](https://github.com/intel/intel-xpu-backend-for-triton/issues/7391). (+150/-29, @wdziurdz)
- [#7623 Guard auto-GRF-256 upgrade against num_warps > 32](https://github.com/intel/intel-xpu-backend-for-triton/pull/7623) — Applies the `num_warps > 32` restriction to the automatic large-GRF upgrade, not just the explicit paths, preventing invalid-group-size launch failures on BMG. (+263/-1, @ElroiIzaks)
- [#7606 Drop the local_accessor shared memory argument](https://github.com/intel/intel-xpu-backend-for-triton/pull/7606) — Removes the trailing shared-memory kernel argument bound with a SYCL `local_accessor`, unblocking the handler-less submit APIs. (+196/-37, @mieshkiwrk)

### Upstream Alignment

_3 upstream merges from OpenAI Triton (commits `d4882a3`, `9f6f9e0`, `56de38e`) — pass rate 99.33%._

### Framework Integration, Tests & CI

vLLM and SGLang pin updates and skiplist reduction, a new SGLang benchmark suite, and continuous-integration workflow consolidation.

- [#7722 Make vLLM tests reusable workflow rolling/lts aware on PVC](https://github.com/intel/intel-xpu-backend-for-triton/pull/7722) — Makes the reusable vLLM test workflow rolling/LTS aware on PVC. Fixes [#7721](https://github.com/intel/intel-xpu-backend-for-triton/issues/7721). (+2/-6, @kwasd)
- [#7613 Update pin to a0c092ee](https://github.com/intel/intel-xpu-backend-for-triton/pull/7613) — Updates the vLLM pin and trims the kernel patches now that upstream implements most tensor-descriptor pathways; no benchmark performance impact on B580. (+385/-1496, @quinnlp)
- [#7734 Match the large-GRF retry flag the target actually uses](https://github.com/intel/intel-xpu-backend-for-triton/pull/7734) — Teaches the retry tests that CRI upgrades to 512-GRF while other targets use 256-GRF, fixing a false failure on CRI. (+19/-11, @whitneywhtsang)
- [#7730 Replace check-paths jobs with paths: filter in benchmark workflows](https://github.com/intel/intel-xpu-backend-for-triton/pull/7730) — Replaces `check-paths` jobs with GitHub's native `paths:` filter in six benchmark workflows, removing runner overhead. (+58/-138, @whitneywhtsang)
- [#7723 Use self-hosted linux runner for check-paths jobs](https://github.com/intel/intel-xpu-backend-for-triton/pull/7723) — Moves the `check-paths` jobs onto a self-hosted Linux runner. (+6/-6, @kwasd)
- [#7713 Skip KDA test failing on Max1100](https://github.com/intel/intel-xpu-backend-for-triton/pull/7713) — Skips a KDA test that fails on Max 1100, tracked by [#7712](https://github.com/intel/intel-xpu-backend-for-triton/issues/7712). (+8/-0, @quinnlp)
- [#7707 Skip marlin MoE for XPU in pytest](https://github.com/intel/intel-xpu-backend-for-triton/pull/7707) — Patches vLLM's `test_moe.py` to guard unsupported marlin tests on XPU and removes them from the default and Xe2 skiplists. (+47/-12, @sarah12121212)
- [#7706 Add comments to skiplist](https://github.com/intel/intel-xpu-backend-for-triton/pull/7706) — Adds skiplist comments tracking the upstream fix for the deep-GEMM silu-mul FP8 quant test ([#7705](https://github.com/intel/intel-xpu-backend-for-triton/issues/7705)). (+6/-0, @sarah12121212)
- [#7708 Add missed skips for MOE interface mismatch](https://github.com/intel/intel-xpu-backend-for-triton/pull/7708) — Adds the mixture-of-experts interface-mismatch skips that were missed on PVC. (+28/-0, @quinnlp)
- [#7700 Consolidate label-triggered workflows into a single dispatcher](https://github.com/intel/intel-xpu-backend-for-triton/pull/7700) — Introduces one `on-label.yml` workflow that routes all label events, removing the `labeled` trigger and concurrency hacks from eight wrappers. (+120/-54, @whitneywhtsang)
- [#7683 Split benchmark workflows into per-platform wrappers](https://github.com/intel/intel-xpu-backend-for-triton/pull/7683) — Gives the SGLang PVC and BMG wrappers their own cron and wheel build so runs no longer fall back to a stale artifact. (+88/-24, @mieshkiwrk)
- [#7539 Update vLLM pin](https://github.com/intel/intel-xpu-backend-for-triton/pull/7539) — Updates the vLLM and vLLM-XPU-kernels pins and moves the mixture-of-experts benchmarks to the new SYCL TLA reference interface. (+1314/-367, @quinnlp)
- [#7678 Add pull_request triggers to workflow files](https://github.com/intel/intel-xpu-backend-for-triton/pull/7678) — Adds `pull_request` triggers to the end-to-end, SGLang, and third-party workflows. (+41/-0, @whitneywhtsang)
- [#7671 Harden install-sglang.sh and drop dead code from the scaled_mm benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/7671) — Resets and verifies the pinned SGLang checkout before patching so a half-failed run is no longer silently reused. (+181/-113, @mieshkiwrk)
- [#7559 Add run-vllm-benchmarks / run-vllm-tests PR labels](https://github.com/intel/intel-xpu-backend-for-triton/pull/7559) — Adds label triggers for on-demand vLLM benchmark and test runs. Closes [#7221](https://github.com/intel/intel-xpu-backend-for-triton/issues/7221). (+33/-15, @quinnlp)
- [#7580 Avoid top-k boundary ties causing test failures](https://github.com/intel/intel-xpu-backend-for-triton/pull/7580) — Regenerates routing scores when the k-th and k+1-th values tie, unskipping 30 Xe2 and 28 default mixture-of-experts cases. (+26/-60, @sarah12121212)
- [#6789 Initial integration of sglang kernels to benchmarks](https://github.com/intel/intel-xpu-backend-for-triton/pull/6789) — Registers six SGLang benchmark configs covering prefill/decode/extend attention, block-FP8 matrix multiply, and int8/FP8 scaled matrix multiply. (+1088/-95, @chengjunlu)
- [#7659 Install torchvision for SGLang benchmarks](https://github.com/intel/intel-xpu-backend-for-triton/pull/7659) — Installs `torchvision` in the SGLang benchmark jobs. Closes [#7660](https://github.com/intel/intel-xpu-backend-for-triton/issues/7660). (+15/-0, @quinnlp)
- [#7666 Skip failing mrv2 and spec-decode tests](https://github.com/intel/intel-xpu-backend-for-triton/pull/7666) — Adds the failing mrv2 and speculative-decode tests to the skiplist. (+35/-0, @sarah12121212)
- [#7664 Fix codeql sarif report and analysis](https://github.com/intel/intel-xpu-backend-for-triton/pull/7664) — Repairs the CodeQL SARIF report and analysis step. (+39/-1, @exolyr)
- [#7567 Add vLLM BMG benchmarks to source change trigger and move PVC schedule](https://github.com/intel/intel-xpu-backend-for-triton/pull/7567) — Adds BMG to source-change-triggered vLLM benchmark runs and narrows the PVC path filter to the vLLM benchmark directory. (+47/-11, @quinnlp)
- [#7608 Update SGLang pin to v0.5.16](https://github.com/intel/intel-xpu-backend-for-triton/pull/7608) — Retargets the SGLang patches and test paths after upstream moved the quantization and test directories, and runs four test files under a JUnit-reporting suite. (+95/-672, @wdziurdz)
