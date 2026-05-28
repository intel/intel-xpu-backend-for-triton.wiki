# PR Summary

**Period**: 2026-05-24 to 2026-06-06 (Iteration 58) | **Total PRs**: 28 (19 from Xe2/Xe3/Xe3P, 9 from Xe4) | **Lines changed**: +55,391 / -10,244

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (19 PRs, +1,508 / -604)

> The team strengthened compiler robustness with two fixes that prevent silent miscompiles and crashes on real workloads, and added a new analysis primitive that gives downstream optimizations a stronger guarantee about memory-reuse decisions. A large share of the iteration's effort went into preparing the codebase for the oneAPI 2026.0 release and CRI hardware bring-up, with tutorials, vLLM integration, and CI all updated. One upstream synchronization with OpenAI Triton was completed at a 99.06% test pass rate.

**Key accomplishments:**
- Avoided a verifier crash on real PyTorch workloads (T5) where 2D block-load surface pitch exceeded the hardware's 24-bit limit, by gracefully falling back to vectorized loads.
- Fixed a compilation crash on deeply-unrolled vLLM kernels by relaxing the layout-conversion cleanup phase so non-convergence on best-effort scf canonicalization no longer aborts the build.
- Strengthened the reuse-analysis framework with a positive-proof helper, giving aggressive optimizations a safer signal than the previous best-guess query.
- Prepared tutorials, vLLM scripts, and CI for the upcoming oneAPI 2026 release and CRI hardware power-on.

### Memory Access & Lowering

Hardware-limit safety for 2D block I/O lowering and a new TritonGen primitive for sub-group data movement.

- [#7032 Skip block IO when surface pitch exceeds 24-bit hardware limit](https://github.com/intel/intel-xpu-backend-for-triton/pull/7032) — Returns a null pitch in `getPitch()` when the surface pitch exceeds 24 bits so the lowering falls back to vectorized loads instead of crashing the verifier on real PyTorch workloads. (+119/-2, @dev-tomek)
- [#7020 Add TritonGen Op SubGroupBitcastShuffle](https://github.com/intel/intel-xpu-backend-for-triton/pull/7020) — Adds a TritonGen op that fuses bitcast with sub-group shuffle so layout-conversion lowering can move data across lanes more cheaply. (+100/-6, @chengjunlu)

### Analysis & Correctness

Bug fixes that prevent compile-time crashes plus an analysis extension giving downstream passes a positive-proof reuse signal.

- [#7011 Split cleanup phase; tolerate SCF non-convergence](https://github.com/intel/intel-xpu-backend-for-triton/pull/7011) — Ports upstream PR #10132 so the layout-conversion cleanup splits ConvertLayoutOp canonicalization (must converge) from scf canonicalization (best-effort), preventing crashes on deeply-unrolled scf.if ladders in vLLM kernels. (+14/-6, @etiotto)
- [#6991 Revert the changes for tt.local_alloc for i1 type which is invalid](https://github.com/intel/intel-xpu-backend-for-triton/pull/6991) — Reverts an earlier i1 `tt.local_alloc` change after upstream confirmed the configuration is invalid. (+11/-116, @chengjunlu)
- [#6985 Extend ReuseAnalysis umbrella with knownReuse helper](https://github.com/intel/intel-xpu-backend-for-triton/pull/6985) — Adds `knownReuse(load)` returning true only when at least one underlying analysis can positively prove reuse; complements the conservative `anyReuse` for callers that force actions like setting `EVICT_LAST`. (+140/-0, @etiotto)

### Upstream Alignment

Synchronization with OpenAI Triton plus a stale-file cleanup against AMD upstream.

- _1 upstream merge from OpenAI Triton (commit `2c873e5`) — pass rate 99.06%._
- [#6997 Sync third_party/amd files with upstream c7391a2](https://github.com/intel/intel-xpu-backend-for-triton/pull/6997) — Removes stale merge-conflict residue from three `third_party/amd` files that upstream had already deleted at or before commit `c7391a2`. (+1/-20, @etiotto)

### Test & CI Reliability

oneAPI 2026 / CRI bring-up plumbing across tutorials, vLLM scripts, and CI configuration; plus targeted test stabilization on BMG and Windows.

- [#7031 Add dynamic input size adjustment for CRI](https://github.com/intel/intel-xpu-backend-for-triton/pull/7031) — Adjusts default benchmark sizes dynamically when running on CRI hardware. (+10/-6, @whitneywhtsang)
- [#7010 Update vLLM XPU translator script and mamba skiplist](https://github.com/intel/intel-xpu-backend-for-triton/pull/7010) — Teaches the vLLM XPU translator to rewrite `.cuda()` to `.xpu()` and removes `test_causal_conv1d_varlen` from the mamba skiplist now that it passes. (+14/-1, @sarah12121212)
- [#7019 Fix `spirv-dis` build for `PredicatedIOINTEL` support](https://github.com/intel/intel-xpu-backend-for-triton/pull/7019) — Always builds `spirv-dis` from a known-good source commit so the new SPV_INTEL_predicated_io capability decodes correctly under DLE 2026.0. (+1/-12, @whitneywhtsang)
- [#7014 Fix CI issues on release branch](https://github.com/intel/intel-xpu-backend-for-triton/pull/7014) — Cherry-picks several release-branch CI fixes to simplify the switch to oneAPI 2026.0. (+4/-67, @anmyachev)
- [#7012 Use `-cl-fp32-correctly-rounded-divide-sqrt` for LTS](https://github.com/intel/intel-xpu-backend-for-triton/pull/7012) — Cherry-picks the LTS-driver math correctness flag onto the release branch. (+55/-1, @anmyachev)
- [#7008 Add patch for test_mamba_ssm.py to fix failing test_selective_state_update test](https://github.com/intel/intel-xpu-backend-for-triton/pull/7008) — Reorders the PyTorch reference computation in the mamba SSM test so it matches the kernel's bf16 rounding sequence. (+19/-2, @sarah12121212)
- [#7015 Add dynamic input size adjustment for CRI](https://github.com/intel/intel-xpu-backend-for-triton/pull/7015) — Adds `is_xpu_cri()` detection to tutorials 03/03a/05/09 so they shrink inputs automatically when run on CRI hardware. (+43/-15, @whitneywhtsang)
- [#7006 Use `-cl-fp32-correctly-rounded-divide-sqrt` for LTS](https://github.com/intel/intel-xpu-backend-for-triton/pull/7006) — Adds the IEEE-correct fp32 divide/sqrt build flag for the LTS driver path. (+55/-1, @anmyachev)
- [#6995 Add NVL archs](https://github.com/intel/intel-xpu-backend-for-triton/pull/6995) — Cherry-picks NVL architecture support so subsequent test paths can target it. (+11/-0, @anmyachev)
- [#6990 WA for unified attention BMG OOM failures](https://github.com/intel/intel-xpu-backend-for-triton/pull/6990) — Adds a workaround skip for unified-attention OOM failures on BMG pending driver-team investigation, tracking [#6759](https://github.com/intel/intel-xpu-backend-for-triton/issues/6759). (+11/-0, @dev-tomek)
- [#6954 Fix test_device_assert_barrier crash on BMG with --forked](https://github.com/intel/intel-xpu-backend-for-triton/pull/6954) — Converts `test_device_assert_barrier` to subprocess isolation so xdist + pytest-forked don't inherit corrupted Level Zero state on BMG, fixes [#6819](https://github.com/intel/intel-xpu-backend-for-triton/issues/6819). (+29/-11, @januszjah)
- [#6924 Add `inductor/test_cooperative_reductions.py` and align test suite on windows with linux one](https://github.com/intel/intel-xpu-backend-for-triton/pull/6924) — Adds the inductor cooperative-reductions test and brings the Windows test suite into alignment with the Linux one. (+36/-42, @anmyachev)
