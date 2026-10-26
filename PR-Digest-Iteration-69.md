# PR Summary

**Period**: 2026-10-25 to 2026-11-07 (Iteration 69) | **Total PRs**: 6 (Xe2/Xe3/Xe3P) | **Lines changed**: +9,505 / -1,636

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (6 PRs, +9,505 / -1,636)

> In the first two days of the iteration, the base-2 exponent math function became both
> faster and more accurate on Intel GPUs by switching to the hardware instruction. The
> standalone kernel replay tool was renamed and can now replay precompiled native binaries.
> Kernels compiled in automatic register mode now report the register count the compiler
> actually picked. Two upstream synchronizations were completed with a 99.02% test pass rate.

**Key accomplishments:**
- Made the base-2 exponent function faster and more accurate in half and single precision by using the GPU's native instruction instead of a software routine
- Extended the kernel replay tool to precompiled native binaries, so kernels compiled ahead of time can be reproduced outside of Python
- Fixed the register count reported for kernels compiled in automatic register mode, so tuning and spill analysis get accurate data
- Made the device-assert tests pass on Windows, so they run instead of being skipped
- Stayed aligned with upstream Triton through two synchronizations (99.02% pass rate)

### Performance & Code Generation

Routing math library calls to native hardware instructions.

- [#8534 Lower `libdevice.exp2` for f16 and f32 types to `tl.math.exp2` to speedup](https://github.com/intel/intel-xpu-backend-for-triton/pull/8534) — Lowers fp16/fp32 `libdevice.exp2` to the native `llvm.exp2` instead of the software `__imf_exp2*` calls (fp64 is unchanged). Across all finite fp16 inputs, the max error drops from 1.52 to 0.50 ulp. Closes [#8500](https://github.com/intel/intel-xpu-backend-for-triton/issues/8500). (+38/-6, @anmyachev)

### Runtime & Developer Tooling

Kernel loading and reporting fixes in the driver and the standalone replay tool.

- [#8397 Align the binary load flow for native binary, SPIRVRunner and driver.c; rename SPIRVRunner -> TritonKernelRunner](https://github.com/intel/intel-xpu-backend-for-triton/pull/8397) — Renames SPIRVRunner to TritonKernelRunner and adds native zebin loading alongside SPIR-V. Keeps the dumped metadata in sync with the GRF mode the driver settled on. **Breaking:** the dump env vars drop `SPIRV_` (e.g. `TRITON_XPU_ENABLE_DUMP_SPIRV_KERNEL_ARGS` → `TRITON_XPU_ENABLE_DUMP_KERNEL_ARGS`), and the old names are no longer read. Closes [#5529](https://github.com/intel/intel-xpu-backend-for-triton/issues/5529). (+372/-172, @anmyachev)
- [#8498 Report the GRF count IGC compiled with as n_regs](https://github.com/intel/intel-xpu-backend-for-triton/pull/8498) — Under `grf_mode='auto'`, `n_regs` now reports the register file size IGC actually chose, queried from Level Zero, instead of 128 inferred from the build flags. Drivers without the extension fall back to the flag-derived value. (+55/-1, @cyyever)

### Test & CI Reliability

Windows test coverage restored for device-side asserts.

- [#8528 Expect the Windows abort exit code for XPU device asserts](https://github.com/intel/intel-xpu-backend-for-triton/pull/8528) — `test_debug.py` now accepts the Windows exit codes for an XPU device-side abort (`0xC0000409`, plus `0x80000003` for `test_device_assert`), and the matching A770/Xe2 skips are removed. Fixes [#7480](https://github.com/intel/intel-xpu-backend-for-triton/issues/7480) and [#7481](https://github.com/intel/intel-xpu-backend-for-triton/issues/7481). (+12/-88, @januszjah)

### Upstream Alignment

_2 upstream merges from OpenAI Triton (commits `3b0d4f8`, `8d81295`) — pass rate 99.02%._
