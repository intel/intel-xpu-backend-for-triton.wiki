# PR Summary

**Period**: 2026-11-22 to 2026-12-05 (Iteration 71) | **Total PRs**: 31 (Xe2/Xe3/Xe3P) | **Lines changed**: +14,176 / -2,878

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (31 PRs, +14,176 / -2,878)

> The iteration concentrated on matrix multiply performance. GEMM epilogues now use hardware block transfers for more result stores and bias loads, and a new compiler fold keeps transposed operands in registers, speeding up the attention backward loop by about 1.5x to 1.7x. Low-precision FP4 and FP8 scaled matrix multiply got faster decoding and loop pipelining, plus safe fallbacks for scale formats the hardware cannot take. One upstream synchronization was completed with a 99.22% test pass rate, and the 3.9.1 release branch received fixes for PyTorch integration regressions.

**Key accomplishments:**
- Sped up the attention backward loop by about 1.5x to 1.7x (geometric mean) on B580, B70 and PVC by removing shared-memory staging of transposed operands
- Made FP4 scaled matrix multiply 1.2x to 1.6x faster on B580 (geometric mean per input-type pair), and replaced compile failures and wrong results for unsupported scale formats with a correct fallback
- Extended efficient hardware block stores and loads to more GEMM epilogue shapes, including boundary-masked tiles and broadcast bias loads
- Fixed two bugs that could silently produce wrong results: a memory-ordering bug in a register-pressure optimization and incorrect fill values in masked integer loads
- Stabilized the 3.9.1 release for PyTorch by restoring fused multiply-add defaults and reverting two upstream caching changes that slowed autotuning and broke runtime-cache export

### Memory Access & Lowering

More GEMM epilogue stores and bias loads now use efficient 2D block transfers, and masked and descriptor loads are lowered correctly.

- [#8940 Use 2D block stores for masked pointer stores whose mask bound isn't a multiple of the tile width](https://github.com/intel/intel-xpu-backend-for-triton/pull/8940) — Boundary-masked epilogue stores (e.g. N=504 or odd M) now become 2D block stores sized to the bound instead of falling back to scalar stores. (+1498/-52, @etiotto)
- [#8983 Model sub_group_block_write as a convergent write](https://github.com/intel/intel-xpu-backend-for-triton/pull/8983) — Fixes the op's memory effects so canonicalize and CSE cannot delete it, and marks its builtin call convergent; needed by the native descriptor scatter. (+22/-11, @etiotto)
- [#8869 Store 16-bit DPAS results with 64-byte block rows](https://github.com/intel/intel-xpu-backend-for-triton/pull/8869) — Stores bf16/fp16 DPAS results as 8x32 block messages (full 64-byte rows) instead of two 8x16 messages, reducing memory traffic for the memory-bound bmm in [#8723](https://github.com/intel/intel-xpu-backend-for-triton/issues/8723). (+663/-28, @etiotto)
- [#8950 Load once and drop the anchor threshold for broadcast loads feeding DPAS](https://github.com/intel/intel-xpu-backend-for-triton/pull/8950) — The 2D block load lowering issues one shared message per broadcast row, and such bias loads are no longer layout anchors at any tile width, avoiding shared-memory converts and spills. (+632/-43, @dudilester)
- [#8888 Cost broadcast loads by distinct addresses](https://github.com/intel/intel-xpu-backend-for-triton/pull/8888) — RemoveLayoutConversions costs partially uniform loads (e.g. an addmm bias) by their distinct addresses, so small bias loads no longer force layout conversions through shared memory. (+485/-2, @dudilester)
- [#7167 Lower DescriptorLoadOp to LoadOp when 2D block IO cannot be used](https://github.com/intel/intel-xpu-backend-for-triton/pull/7167) — LowerTo2DBlockLoad turns every descriptor load that cannot use 2D block IO into a masked tt.load, so no descriptor loads remain after the pass. (+1052/-184, @whitneywhtsang)
- [#8660 Write narrow-row 2D block stores back through L1 on BMG](https://github.com/intel/intel-xpu-backend-for-triton/pull/8660) — Marks 32-byte-row block stores as L1 write-back on BMG when tile rows are at least 64 B wide, up to 1.95x on store-bound GEMMs on Arc B570 ([#8247](https://github.com/intel/intel-xpu-backend-for-triton/issues/8247)). (+671/-3, @aditzhaki)
- [#8893 Fix the packed 'other' of masked integer loads with a negative constant](https://github.com/intel/intel-xpu-backend-for-triton/pull/8893) — Masked i8/i16/i64 loads with a negative splat 'other' now pack the element bits correctly instead of reading -1 in masked-off lanes ([#8892](https://github.com/intel/intel-xpu-backend-for-triton/issues/8892)). (+58/-6, @NathanVoldman)

### Matrix Multiply & Compiler Pipeline

Faster and more robust low-precision scaled matrix multiply, a transpose fold for attention backward, and a correctness fix in liveness reduction.

- [#8995 Declare the FP4 DPAS feature in the dot_scaled scale-format lit test](https://github.com/intel/intel-xpu-backend-for-triton/pull/8995) — Test-only fix: adds the FP4 DPAS module attribute so the scale-format lit test exercises the gate it targets ([#8994](https://github.com/intel/intel-xpu-backend-for-triton/issues/8994)). (+8/-8, @oelayan7)
- [#8952 Decode fp4 with integer operations instead of a table lookup](https://github.com/intel/intel-xpu-backend-for-triton/pull/8952) — On targets without e2m1 conversion builtins, fp4_to_fp decodes nibbles with shifts and masks instead of a dynamically indexed table, speeding up 4096^3 dot_scaled GEMMs by 1.18x to 1.62x on B580 ([#8951](https://github.com/intel/intel-xpu-backend-for-triton/issues/8951)). (+142/-365, @dudilester)
- [#8976 Decompose tt.dot_scaled whose scales the block scaled DPAS cannot take](https://github.com/intel/intel-xpu-backend-for-triton/pull/8976) — dot_scaled with scales other than E8M0 per 32 elements (e.g. NVFP4) is decomposed instead of failing to compile or returning wrong results ([#8881](https://github.com/intel/intel-xpu-backend-for-triton/issues/8881)). (+191/-2, @Niz13)
- [#8824 RVL: do not move a pre-loop dot operand past a write](https://github.com/intel/intel-xpu-backend-for-triton/pull/8824) — ReduceVariableLiveness no longer moves a pre-loop dot operand load past a global-memory write, fixing a miscompile ([#8823](https://github.com/intel/intel-xpu-backend-for-triton/issues/8823)). (+721/-15, @oelayan7)
- [#8958 Pipeline tt.dot_scaled K loops and load their scales in the DPAS scale layout](https://github.com/intel/intel-xpu-backend-for-triton/pull/8958) — The pipeliner now prefetches loads feeding tt.dot_scaled, and scales are loaded directly in the DPAS scale layout instead of going through shared memory each iteration ([#8931](https://github.com/intel/intel-xpu-backend-for-triton/issues/8931)). (+634/-9, @Niz13)
- [#8883 Gate native FP4 tt.dot_scaled on its own device feature](https://github.com/intel/intel-xpu-backend-for-triton/pull/8883) — Adds a dedicated FP4 scaled-DPAS device feature; without it, FP4 dot_scaled is decomposed or up-converted instead of aborting in the DPAS lowering ([#8903](https://github.com/intel/intel-xpu-backend-for-triton/issues/8903)). (+85/-7, @aditzhaki)
- [#8786 Fold tl.trans of a computed tile into its producers](https://github.com/intel/intel-xpu-backend-for-triton/pull/8786) — AccelerateMatmul computes transposed dot operands (e.g. dot(trans(p), do) in attention backward) directly in registers instead of staging them through shared memory, 1.47x to 1.71x geomean on the dK/dV loop ([#8634](https://github.com/intel/intel-xpu-backend-for-triton/issues/8634)). (+1640/-28, @oelayan7)

### Upstream Alignment & Releases

Upstream synchronization, the remaining scan relands, and fixes for PyTorch integration on the 3.9.1 release branch.

- _1 upstream merge from OpenAI Triton (commit `441eb1c`) — pass rate 99.22%._
- [#8973 Revert "Store file cache group children relative to the cache dir" on release/3.9.1](https://github.com/intel/intel-xpu-backend-for-triton/pull/8973) — Reverts an upstream file-cache format change on release/3.9.1 because PyTorch's runtime-cache export only accepts the old format, which failed 49 precompile tests. (+2/-25, @anmyachev)
- [#8914 Move the `get_dram_gbps` fix out of core into the Intel backend](https://github.com/intel/intel-xpu-backend-for-triton/pull/8914) — Moves the PVC DRAM bandwidth workaround from core testing.py into the backend driver, so it also works on an unmodified upstream core. (+33/-17, @mieshkiwrk)
- [#8962 Reland the remaining upstream scan commits](https://github.com/intel/intel-xpu-backend-for-triton/pull/8962) — Relands four upstream scan commits and adapts the Intel target info to the new core API, completing [#8726](https://github.com/intel/intel-xpu-backend-for-triton/issues/8726). (+615/-266, @wdziurdz)
- [#8957 Restore the fp-fusion defaults to True on release/3.9.1](https://github.com/intel/intel-xpu-backend-for-triton/pull/8957) — Restores the FMA contraction defaults so Inductor's enable_fp_fusion=True takes effect on XPU again ([#8901](https://github.com/intel/intel-xpu-backend-for-triton/issues/8901), [#8573](https://github.com/intel/intel-xpu-backend-for-triton/issues/8573)). (+15/-14, @anmyachev)
- [#8887 Reland the upstream generalize scan lowering and keep the hardware sub-group scan](https://github.com/intel/intel-xpu-backend-for-triton/pull/8887) — Relands the upstream scan rewrite and adds an Intel blocked-layout scan lowering that keeps the hardware sub-group scan (part of [#8726](https://github.com/intel/intel-xpu-backend-for-triton/issues/8726)). (+2285/-1095, @wdziurdz)
- [#8948 Revert "Hash source locations in cache keys" on release/3.9.1](https://github.com/intel/intel-xpu-backend-for-triton/pull/8948) — Reverts an upstream JIT cache-key change that made Inductor autotuning on XPU about 28x slower to benchmark. (+23/-69, @anmyachev)

### Runtime, Build & CI

Lower launch overhead, a Windows stable-ABI build fix, shared PyTorch builds in CI, and new benchmarks.

- [#9027 Link python3.dll (Python3::SABIModule) for TRITON_STABLE_ABI builds on Windows (#9004)](https://github.com/intel/intel-xpu-backend-for-triton/pull/9027) — Backport of the Windows stable-ABI link fix to release/3.9.1. (+33/-14, @anmyachev)
- [#9013 Skip the scratch allocator setup in XPULauncher when no scratch is needed (#8334 slowdown seen in #8981)](https://github.com/intel/intel-xpu-backend-for-triton/pull/9013) — Halves the Python-side per-launch cost by skipping scratch allocator setup for kernels with no scratch, which recovers the Windows slowdown bisected in [#8981](https://github.com/intel/intel-xpu-backend-for-triton/issues/8981). (+28/-21, @anmyachev)
- [#8924 Build PyTorch once per E2E run and share the wheel](https://github.com/intel/intel-xpu-backend-for-triton/pull/8924) — E2E performance and accuracy workflows build PyTorch once and pass the wheel to matrix jobs that miss their host cache. (+90/-3, @oelayan7)
- [#9004 Link python3.dll (Python3::SABIModule) for TRITON_STABLE_ABI builds on Windows](https://github.com/intel/intel-xpu-backend-for-triton/pull/9004) — Windows stable-ABI wheels now import python3.dll instead of python3XX.dll, so they load on Python 3.13+ ([#9012](https://github.com/intel/intel-xpu-backend-for-triton/issues/9012)). (+33/-14, @chuanqi129)
- [#8923 Build PyTorch once per workflow run and share the wheel](https://github.com/intel/intel-xpu-backend-for-triton/pull/8923) — setup-pytorch gains upload/download artifact inputs, so the jobs in one run reuse a single PyTorch build. (+70/-7, @oelayan7)
- [#8898 Update `vllm` pin to pick up `vllm-xpu-kernels` 0.1.17](https://github.com/intel/intel-xpu-backend-for-triton/pull/8898) — Bumps the vLLM pin, with no vLLM benchmark performance change on B580 CI ([#8943](https://github.com/intel/intel-xpu-backend-for-triton/issues/8943)). (+124/-309, @quinnlp)
- [#8915 Add spill-free flex attention bwd configs](https://github.com/intel/intel-xpu-backend-for-triton/pull/8915) — Adds four 8/16-warp backward autotune configs that do not spill at D_HEAD=128 (part of [#8845](https://github.com/intel/intel-xpu-backend-for-triton/issues/8845)). (+8/-0, @Niz13)
- [#8852 S2b: golden-vector corpus for the regression gate](https://github.com/intel/intel-xpu-backend-for-triton/pull/8852) — Adds 62 synthetic golden cases and a test that runs the benchmark-monitor regression gate on each. (+214/-0, @vlad-penkin)
- [#8748 Add a TorchInductor GEMM benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/8748) — Benchmarks 34 FP16 GEMMs where Inductor's Triton GEMM lags ATen against grouped-tile, Split-K and Stream-K kernels, to suggest an algorithm per shape. (+434/-0, @chengjunlu)
