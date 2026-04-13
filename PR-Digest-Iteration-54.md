# PR Summary

**Period**: 2026-04-06 to 2026-04-13 (Iteration 54) | **Total PRs**: 37 (24 from Xe2/Xe3/Xe3P, 13 from Xe4) | **Lines changed**: +37,201 / -11,027

---

## Triton XPU BE (Xe2/Xe3/Xe3P) (24 PRs, +14,434 / -2,849)

> The team expanded 2D block I/O coverage by adding efficient hardware load paths for
> contiguous descriptor gather operations and enabling 1D strided stores through reshape-to-2D
> lowering. Several RemoveLayoutConversions improvements were ported from upstream, reducing
> divergence with mainline Triton. The histogram lowering was replaced with an atomic-based
> algorithm and the overflow sanitizer was re-enabled. Three upstream synchronizations were
> completed with pass rates of 97.77%–99.69%.

**Key accomplishments:**
- Unlocked a 2D block load path for contiguous descriptor gather operations, enabling hardware-accelerated memory access for more kernel patterns
- Added 1D strided store-to-2D-block-IO reshaping, widening the set of kernels that benefit from efficient hardware store paths
- Ported upstream RemoveLayoutConversions improvements (cost gating, copy-on-write semantics, simplification), reducing mainline divergence
- Re-enabled overflow sanitizer and replaced histogram lowering with an atomic-based algorithm, improving correctness tooling
- Expanded vLLM kernel test coverage on BMG and added fused MoE benchmarking

### Memory Access & Block I/O

New efficient load and store paths using 2D block operations and block pointer improvements.

- [#6584 Rewrite contiguous descriptor_gather to 2D block loads](https://github.com/intel/intel-xpu-backend-for-triton/pull/6584) — Rewrites contiguous DescriptorGatherOp into 2D block load sequences when the gather indices form a contiguous range. (+568/-45, @etiotto)
- [#6531 Support 1D strided stores via reshape to 2D block IO](https://github.com/intel/intel-xpu-backend-for-triton/pull/6531) — Reshapes 1D strided store patterns into 2D tensor shapes eligible for 2D block store lowering. (+608/-11, @etiotto)
- [#6579 Propagate padding from MakeTensorDescOp to descriptor load/store as attribute](https://github.com/intel/intel-xpu-backend-for-triton/pull/6579) — Carries padding information through the descriptor pipeline so downstream passes can use it. (+54/-63, @whitneywhtsang)
- [#6570 Move RewriteTensorPointer to intel](https://github.com/intel/intel-xpu-backend-for-triton/pull/6570) — Moves the RewriteTensorPointer pass into the Intel backend to enable Intel-specific customizations. (+650/-18, @whitneywhtsang)
- [#6552 Reland partial "Rewrite block pointer to be python-only"](https://github.com/intel/intel-xpu-backend-for-triton/pull/6552) — Re-applies the upstream block pointer python-only rewrite with Intel-specific adjustments. (+98/-304, @whitneywhtsang)

### Compiler Pipeline & Correctness

Layout conversion optimizations, upstream porting, and correctness improvements across the compiler pipeline.

- [#6629 Simplify ext/broadcast loop in hoistConvertOnTopOfExtOrBroadcast](https://github.com/intel/intel-xpu-backend-for-triton/pull/6629) — Removes redundant loop structure in the layout conversion hoisting logic. (+2/-21, @etiotto)
- [#6621 Replace ballot-based histogram algorithm with atomic-per-element](https://github.com/intel/intel-xpu-backend-for-triton/pull/6621) — Switches HistogramOpToLLVM from a ballot-based approach to atomic increments per element, simplifying the lowering and improving correctness. (+48/-107, @etiotto)
- [#6619 Skip backward propagation when encoding already matches](https://github.com/intel/intel-xpu-backend-for-triton/pull/6619) — Adds an early-exit check to avoid unnecessary layout conversion backward propagation. (+7/-0, @etiotto)
- [#6613 Reduce upstream divergence in DecomposeScaledBlocked](https://github.com/intel/intel-xpu-backend-for-triton/pull/6613) — Aligns the Intel DecomposeScaledBlocked pass closer to the upstream implementation. (+62/-35, @etiotto)
- [#6582 Re-enable sanitize-overflow](https://github.com/intel/intel-xpu-backend-for-triton/pull/6582) — Re-enables the overflow sanitizer pass that had been temporarily disabled. (+116/-25, @mieshkiwrk)
- [#6580 Replace vector extract with select chain for partitioned shared layout](https://github.com/intel/intel-xpu-backend-for-triton/pull/6580) — Switches from vector extract to a select chain for partitioned shared layout lowering, fixing correctness issues. (+6/-9, @wdziurdz)
- [#6574 Port cost gate to hoistConvertOnTopOfExtOrBroadcast](https://github.com/intel/intel-xpu-backend-for-triton/pull/6574) — Ports the upstream cost-based gating logic to the Intel layout conversion hoisting pass. (+45/-0, @etiotto)
- [#6573 Port copy-on-write semantics to getRematerializableSlice](https://github.com/intel/intel-xpu-backend-for-triton/pull/6573) — Ports upstream copy-on-write rematerialization semantics, preventing unintended IR mutations. (+10/-4, @etiotto)

### Upstream Alignment

_3 upstream merges from OpenAI Triton (commits `851353d`, `798d24c`, `6786088`) — pass rate 97.77%–99.69%._

### Test, CI & Benchmarks

vLLM test enablement, benchmark additions, CI workflow improvements, and developer tooling.

- [#6610 Add fused moe to benchmark](https://github.com/intel/intel-xpu-backend-for-triton/pull/6610) — Adds fused Mixture-of-Experts kernel to the benchmark suite. (+489/-0, @chengjunlu)
- [#6550 Enable tests for P1/P2 vLLM kernels](https://github.com/intel/intel-xpu-backend-for-triton/pull/6550) — Enables end-to-end tests for priority vLLM kernels on XPU. (+1,650/-93, @quinnlp)
- [#6360 Extract reports into reusable workflow and add manual reports dispatch](https://github.com/intel/intel-xpu-backend-for-triton/pull/6360) — Refactors CI reporting into a reusable GitHub Actions workflow. (+318/-64, @vlad-penkin)
- [#6601 Add vllm-tests bmg workflow](https://github.com/intel/intel-xpu-backend-for-triton/pull/6601) — Adds a dedicated BMG workflow for vLLM test execution. (+15/-0, @quinnlp)
- [#6630 Remove sed search and replace (cuda -> xpu) commands](https://github.com/intel/intel-xpu-backend-for-triton/pull/6630) — Removes unnecessary sed-based cuda-to-xpu string replacements from vLLM scripts. (+1/-8, @quinnlp)
- [#6585 Cache results from `get_current_target` call](https://github.com/intel/intel-xpu-backend-for-triton/pull/6585) — Caches the device target query to avoid redundant driver calls at runtime. (+7/-3, @anmyachev)
- [#6583 Remove merge conflict markers from plugin tests](https://github.com/intel/intel-xpu-backend-for-triton/pull/6583) — Cleans up stale merge conflict markers left in plugin test files. (+2/-10, @quinnlp)
- [#6568 Skip failing triton-kernels matmul test configurations](https://github.com/intel/intel-xpu-backend-for-triton/pull/6568) — Adds known-failing matmul test configurations to the BMG skip list. (+15/-0, @quinnlp)
- [#6259 Fix tutorials: always collect all FA configs to prevent skiplist missing-test errors on Windows](https://github.com/intel/intel-xpu-backend-for-triton/pull/6259) — Ensures all flash attention configurations are collected so skip lists validate correctly. (+38/-11, @app/copilot-swe-agent)
- [#6518 Trim CLAUDE.md and move runtime details to reference doc](https://github.com/intel/intel-xpu-backend-for-triton/pull/6518) — Reduces CLAUDE.md size by relocating runtime reference material. (+13/-40, @etiotto)
