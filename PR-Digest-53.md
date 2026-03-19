# PR Summary

**Period**: 2026-03-15 to 2026-03-28 (Iteration 53) | **Total PRs**: 28 (28 from Xe2/Xe3/Xe3P, 0 from Xe4) | **Lines changed**: +6,794 / -4,252

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (28 PRs, +6,794 / -4,252)

> The team made significant progress on the tensor descriptor pipeline, building out the
> TensorDescToBlockPointer pass to handle multi-encoding tensors, column-major descriptors,
> and prefetch operations. Software pipelining now supports descriptor prefetch for improved
> memory latency hiding. Legacy block pointer usage was removed from TTIR, simplifying the
> IR. One upstream synchronization was completed with a 97.91% test pass rate.

**Key accomplishments:**
- Established a complete tensor descriptor to block pointer conversion pipeline with proper pass ordering and multi-encoding support
- Integrated descriptor prefetch into the software pipelining infrastructure for better memory latency hiding
- Removed legacy block pointer usage from TTIR, simplifying the intermediate representation
- Extended 2D block prefetch lowering to handle higher-rank tensors
- Added compilation time tracking to CI for ongoing performance monitoring

### Tensor Descriptor & Block I/O

Major buildout of the tensor descriptor pipeline and 2D block I/O improvements.

- [#6399 Handle DescriptorPrefetchOp in TensorDescToBlockPointer](https://github.com/intel/intel-xpu-backend-for-triton/pull/6399) — Adds support for lowering descriptor prefetch operations through the block pointer conversion pass. (+65/-2, @whitneywhtsang)
- [#6396 Move TensorDescToBlockPointer after OptimizeDotOperands](https://github.com/intel/intel-xpu-backend-for-triton/pull/6396) — Repositions the pass to run after dot operand optimization for correct layout propagation. (+1/-1, @whitneywhtsang)
- [#6395 Extend 2D block prefetch lowering to support rank > 2 tensors](https://github.com/intel/intel-xpu-backend-for-triton/pull/6395) — Generalizes prefetch lowering to handle batched (3D+) tensor access patterns. (+270/-108, @etiotto)
- [#6394 Move TensorDescToBlockPointer after RemoveLayoutConversions](https://github.com/intel/intel-xpu-backend-for-triton/pull/6394) — Adjusts pass ordering so layout conversions are cleaned up before block pointer materialization. (+1/-1, @whitneywhtsang)
- [#6392 Replace block_io string literals with BlockIOMode enum](https://github.com/intel/intel-xpu-backend-for-triton/pull/6392) — Replaces stringly-typed block I/O mode attributes with a type-safe enum. (+59/-25, @etiotto)
- [#6390 Read block_io attribute in DescriptorStoreOp lowering](https://github.com/intel/intel-xpu-backend-for-triton/pull/6390) — Enables the store lowering path to use block I/O attributes set by MaterializeBlockPointer. (+35/-28, @etiotto)
- [#6381 Handle tensor descriptor column_major attribute](https://github.com/intel/intel-xpu-backend-for-triton/pull/6381) — Adds column-major support to TensorDescToBlockPointer for transposed memory access patterns. (+127/-46, @whitneywhtsang)
- [#6378 Handle tensor descriptor with multi encodings](https://github.com/intel/intel-xpu-backend-for-triton/pull/6378) — Supports tensors used with multiple layout encodings in the descriptor-to-block-pointer conversion. (+196/-70, @whitneywhtsang)
- [#6365 Fix getBlockIOTileSize for transpose case](https://github.com/intel/intel-xpu-backend-for-triton/pull/6365) — Corrects tile size calculation when the row dimension differs from the memory-contiguous dimension. (+38/-0, @chengjunlu)
- [#6362 Remove block pointer usage in TTIR](https://github.com/intel/intel-xpu-backend-for-triton/pull/6362) — Removes legacy block pointer operations from TTIR, completing migration to tensor descriptors. (+44/-809, @whitneywhtsang)
- [#6344 Add DescriptorPrefetchOp to software pipelines](https://github.com/intel/intel-xpu-backend-for-triton/pull/6344) — Integrates descriptor prefetch into the loop pipelining infrastructure for memory latency hiding. (+625/-144, @anthonycanino)
- [#6331 Move TensorDescToBlockPointer after MaterializeBlockPointer](https://github.com/intel/intel-xpu-backend-for-triton/pull/6331) — Establishes correct pass ordering so block I/O attributes are set before descriptor conversion. (+320/-8, @whitneywhtsang)

### Compiler Pipeline & Code Quality

Layout conversion improvements, error handling, and internal code cleanup.

- [#6412 Revert refactor of MaterializeBlockPointer.cpp](https://github.com/intel/intel-xpu-backend-for-triton/pull/6412) — Reverts [#6384](https://github.com/intel/intel-xpu-backend-for-triton/issues/6384) due to regression ([#6411](https://github.com/intel/intel-xpu-backend-for-triton/issues/6411)). (+278/-121, @whitneywhtsang)
- [#6409 Remove dead functions from LoadStoreOpToLLVM](https://github.com/intel/intel-xpu-backend-for-triton/pull/6409) — Cleans up unused helper functions in the load/store lowering code. (+0/-27, @whitneywhtsang)
- [#6407 Introduce BlockPointerFields and unpackBlockPointer helper](https://github.com/intel/intel-xpu-backend-for-triton/pull/6407) — Replaces rank-2-specific struct with a rank-generic block pointer unpacking helper. (+82/-149, @etiotto)
- [#6404 Extract unpackDescriptor helper for tensor descriptor unpacking](https://github.com/intel/intel-xpu-backend-for-triton/pull/6404) — Centralizes repeated descriptor struct unpacking into a reusable helper. (+64/-68, @etiotto)
- [#6384 Refactor MaterializeBlockPointer.cpp](https://github.com/intel/intel-xpu-backend-for-triton/pull/6384) — NFC refactoring of the MaterializeBlockPointer pass (later reverted in [#6412](https://github.com/intel/intel-xpu-backend-for-triton/pull/6412)). (+121/-278, @chengjunlu)
- [#6380 Add iterative backward rematerialization to RemoveLayoutConversions](https://github.com/intel/intel-xpu-backend-for-triton/pull/6380) — Extends layout conversion removal with iterative backward propagation for deeper optimization. (+75/-49, @etiotto)
- [#6369 Raise IntelGPUError in make_zebin instead of RuntimeError](https://github.com/intel/intel-xpu-backend-for-triton/pull/6369) — Uses a domain-specific exception for GPU compilation failures, improving error diagnostics. (+72/-9, @anmyachev)
- [#6363 Revert event-less SYCL APIs](https://github.com/intel/intel-xpu-backend-for-triton/pull/6363) — Reverts the switch to event-less SYCL APIs to restore correctness. (+6/-33, @whitneywhtsang)

### Upstream Alignment

- _1 upstream merge from OpenAI Triton (commit `443f4fe`) — pass rate 97.91%._

### Test & CI Reliability

Test speedups, CI infrastructure, and dependency updates.

- [#6397 Speed up test_matmul.py](https://github.com/intel/intel-xpu-backend-for-triton/pull/6397) — Reduces matmul test execution time by trimming parameter combinations. (+12/-3, @chengjunlu)
- [#6372 Remove verified-passing tests from xe2 debug skiplist](https://github.com/intel/intel-xpu-backend-for-triton/pull/6372) — Removes 6 tests from the Xe2 skip list after confirming they now pass ([#6067](https://github.com/intel/intel-xpu-backend-for-triton/issues/6067)). (+0/-6, @app/copilot-swe-agent)
- [#6347 Add compilation time tracking to the CI](https://github.com/intel/intel-xpu-backend-for-triton/pull/6347) — Adds infrastructure to track and report kernel compilation times in CI runs. (+268/-20, @Egor-Krivov)
- [#6405 Update Triton version to 3.7.1](https://github.com/intel/intel-xpu-backend-for-triton/pull/6405) — Bumps Triton version to 3.7.1. (+4/-4, @anmyachev)
- [#6403 Update Triton version to 3.7.1](https://github.com/intel/intel-xpu-backend-for-triton/pull/6403) — Version bump (cherry-picked in [#6405](https://github.com/intel/intel-xpu-backend-for-triton/pull/6405)). (+4/-4, @anmyachev)
- [#6400 Update spirv-llvm-translator.conf](https://github.com/intel/intel-xpu-backend-for-triton/pull/6400) — Automated SPIR-V translator configuration update. (+1/-1, @glados-intel)
- [#6366 Update spirv-llvm-translator.conf](https://github.com/intel/intel-xpu-backend-for-triton/pull/6366) — Automated SPIR-V translator configuration update. (+1/-1, @glados-intel)
