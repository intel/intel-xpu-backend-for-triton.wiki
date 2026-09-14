# PR Summary

**Period**: 2026-09-13 to 2026-09-26 (Iteration 66) | **Total PRs**: 7 (Xe2/Xe3/Xe3P) | **Lines changed**: +8,875 / -2,561

> **Note**: Iteration 66 began on 2026-09-13, so this digest covers only the first two days of the sprint.

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (7 PRs, +8,875 / -2,561)

> The sprint opened with two large synchronizations against the upstream Triton compiler, both landing at over 99 percent test pass rate and accounting for the bulk of the code movement. Alongside them, the team removed a Windows-only carve-out so that cache-control annotation now runs uniformly on every platform, and guarded a newer sub-group lowering path that the long-term-support graphics driver cannot execute. Continuous integration health also improved, with a hanging attention test isolated and a set of previously skipped speculative-decoding tests restored to the suite.

**Key accomplishments:**
- Kept the backend closely aligned with the upstream Triton compiler through two synchronizations, each validated at better than 99 percent pass rate
- Brought Windows to parity with other platforms for cache-control annotation, eliminating a workaround whose original justification no longer applied
- Prevented kernel failures on long-term-support graphics drivers that lack support for a recently added data-shuffling instruction
- Recovered continuous integration capacity by isolating a test that could hang an entire job for its full sixteen-hour timeout
- Restored previously disabled speculative-decoding coverage now that it passes reliably

### Compiler Pipeline & Platform Parity

Changes to which lowering paths and passes run on which platforms and drivers, aligning behavior across operating systems while respecting driver capability limits.

- [#8035 Disable sub-group reinterpret cast on LTS drivers](https://github.com/intel/intel-xpu-backend-for-triton/pull/8035) — Gates the sub-group reinterpret cast lowering, whose GenISA shuffle intrinsic is unimplemented on the LTS driver, so affected kernels no longer fail there. (+18/-10, @whitneywhtsang)
- [#8025 Enable AnnotateCacheControl by default on Windows too](https://github.com/intel/intel-xpu-backend-for-triton/pull/8025) — Drops the Windows-only default disabling of AnnotateCacheControl now that the mechanism it worked around was removed, and pins the new default with a regression test. (+22/-3, @januszjah)

### Upstream Alignment

Periodic synchronization with the upstream OpenAI Triton repository, plus follow-up fixes for behavior changes the merges introduced.

- _2 upstream merges from OpenAI Triton (commits `8a51a34`, `3a07c15`) — pass rate 99.2–99.34%._
- [#8037 Cleanup undefined extras components in pip install command](https://github.com/intel/intel-xpu-backend-for-triton/pull/8037) — Removes references to pip extras components that upstream deleted, keeping the install command valid. (+6/-6, @anmyachev)
- [#8032 Fix KDA test collection: drop non-argument NC from autotune key](https://github.com/intel/intel-xpu-backend-for-triton/pull/8032) — Removes the grid variable NC from the KDA kernel autotune key after an upstream change began rejecting keys that are not kernel arguments, fixing collection errors. Closes [#8033](https://github.com/intel/intel-xpu-backend-for-triton/issues/8033). (+36/-10, @quinnlp)

### Test & CI Reliability

Test suite hygiene: isolating a job-wedging test and restoring coverage that had been skipped.

- [#8039 Skip flex attention test that wedges the GPU on IGC 2.40.x](https://github.com/intel/intel-xpu-backend-for-triton/pull/8039) — Skips a flex attention test whose kernel never retires on IGC 2.40.13, which previously hung the following test and consumed the job's full timeout. (+17/-0, @whitneywhtsang)
- [#7974 Unskip spec_decode tests relying on gated HF models](https://github.com/intel/intel-xpu-backend-for-triton/pull/7974) — Re-enables speculative-decoding tests that pass in CI, restoring coverage previously blocked by gated Hugging Face model access ([#7347](https://github.com/intel/intel-xpu-backend-for-triton/issues/7347)). (+5/-28, @dudilester)
