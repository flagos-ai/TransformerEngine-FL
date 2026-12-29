# Supplementary Coverage Register: Batch D (`test_supp_d_*.py`)

> Category: **supplementary coverage** (plan v2, phase three in section 7 and quality requirements in section 9).
> Naming convention: `tests/pytorch/coverage/test_supp_d_<target>.py`.
> Scope: Python control flow, validation, state management, and operator/communication wrappers, with selected real device operations. Stubbed kernels and collectives do not establish hardware numerical correctness or multi-rank communication correctness.

## Source and accounting

This register was reconstructed from the eight test files at commit `30ae8206d56ae33d980f6de2a4a21abb307d69ce`, the local supplementary-coverage handoff, the 2026-12-23 repair logs, and subsequent commit records. No hardware tests were rerun to create this document.

The local handoff is `~/Desktop/CICD/共享补充覆盖专项-交接.md` (the shared supplementary-coverage handoff), which identifies the original `supp/batch-d` branch and requires registration of targets, methods, assertions, and coverage deltas. The tests first entered the PR in [8091dfc0](https://github.com/flagos-ai/TransformerEngine-FL/commit/8091dfc04044f79058c3c7a75b89dec62906c668), an overnight snapshot whose commit message explicitly left remaining verification for later.

Counts below are **statically counted test functions**, not measured pass totals or a fresh pytest collection. The eight files contain **253 test functions**. Paths in the target column are relative to `transformer_engine/`.

## Register overview

| File | Test functions | Target modules and branches | Method | Assertion basis |
| --- | ---: | --- | --- | --- |
| [test_supp_d_cpu_offload_v1.py](test_supp_d_cpu_offload_v1.py) | 18 | pytorch/cpu_offload_v1.py: activation-offload markers and flags; saved-tensor hook pack/unpack; OffloadHandler; GroupCommitFunction forward/backward; synchronized and double-buffered handlers; get_cpu_offload_context validation | Real hook/handler code, CPU tensors and minimal QuantizedTensorStorage fixtures; stream calls through the platform compatibility layer; CPU simulations for selected transfer-adjacent paths; stream capability guards | Marker flags; hook event order and forwarded arguments; saved/restored tensor data; buffer clearing/restoration; tensor tags, group counters, and layer windows; context types and exception messages |
| [test_supp_d_cross_entropy.py](test_supp_d_cross_entropy.py) | 13 | pytorch/cross_entropy.py and pytorch/triton/cross_entropy.py: input validation, deprecated arguments, overwrite/reduce_loss paths, autograd wrappers, repeated-backward guard, single-rank and TP orchestration | Patched Triton forward/backward entry points, recording kernel launchers, and simulated rank/world size/gather; vendor Tensor.is_cuda alignment; scoped non-strict dispatch fixture | Input/target dtype, shape and device errors; output/gradient shape and presence; saved non-ignored count; overwrite aliasing; kernel launch/argument records; repeated-backward errors |
| [test_supp_d_distributed.py](test_supp_d_distributed.py) | 69 | pytorch/distributed.py: RNG state/tracker; recompute contexts and checkpoint; collective wrappers; FP8/blockwise/MXFP8/NVFP4/debug all-gather; symmetric memory; FSDP helpers and guards | Real Python helpers and checkpoint autograd; fake process groups, work handles, collectives, tex kernels, and FSDP wrappers; real TE Linear device forward/backward in five guarded checkpoint tests | RNG restoration; TP attributes and initialization; cache/rank/world-size values; checkpoint gradients/shapes and misuse errors; collective shapes/identity; quantized storage types/metadata; async post-processing; symmetric-buffer reuse; FSDP state propagation |
| [test_supp_d_ep.py](test_supp_d_ep.py) | 24 | pytorch/ep.py: NCCL runtime checks; bootstrap/finalize state and errors; EpBuffer validation/zero-copy fields; custom-op init/raw wrappers; dispatch/combine forward/backward and public guards | Patched ctypes library queries, tex.ep_* and torch.ops.transformer_engine_ep calls, barrier/process group, and symmetric-memory allocation; real Python state and autograd wrappers | Version warnings/errors; lifecycle reset after errors; alignment and group-size validation; forwarded calls; returned shapes/dtypes; zero-copy buffer pointer identity; backward outputs |
| [test_supp_d_graph.py](test_supp_d_graph.py) | 50 | pytorch/graph.py: capture flags; gradient/GC wrappers; _make_graphed_callables pre-capture validation and pipeline scheduling; FP8 tensor save/restore; public wrapper deprecations/autocast | Real pre-capture Python logic and tensor state; patched CUDA RNG/generator queries and selected graph context entry; validation failures stop before real capture | Capture/GC/gradient restoration; argument-count/order/mode/hook/FP8 conflict errors; warning behavior; quantized-parameter skip flags; saved/restored FP8 metadata |
| [test_supp_d_permutation.py](test_supp_d_permutation.py) | 36 | pytorch/permutation.py and pytorch/triton/permutation.py: index/mask-map permute/unpermute; chunk sorting; padding; custom-op fake implementations; FP8 wrapping and autograd | FakeTensorMode for shape contracts; fake tex MoE operators and Triton launchers; real Python public APIs/custom-op/autograd wrappers; vendor device alignment and scoped non-strict dispatch | Shapes/dtypes; empty-input behavior; index/device/size/FP8 validation errors; warnings; forwarded calls and launch configuration; output tensor types; gradient presence; padding offsets |
| [test_supp_d_router.py](test_supp_d_router.py) | 9 | pytorch/router.py: routing-map enum/int/string validation; fused top-k, score and auxiliary-loss wrappers; float64 rejection | Patched five tex router/MoE kernel entry points; real routing validation and Python autograd wrappers | Valid/invalid formats; dtype errors; contiguous-gradient handling; saved context; shapes/dtypes; scalar loss; forward/backward argument routing |
| [test_supp_d_utils.py](test_supp_d_utils.py) | 34 | pytorch/utils.py: cached/cleared tensors; GLU layouts; split/combine including Float8TensorStorage/Float8Tensor; context/RNG tracker validation; viewless checks; device/dtype/capability helpers; quantized-GEMM predicate; NVTX; weak references | Real tensor/helper execution; patched external device properties/capabilities, torch-version/cuDNN queries, NVTX calls, and default process-group lookup | Cache identity; data/shape preservation and layout round trips; split/combine types; divisibility and validation errors; capability/version predicates; device/dtype normalization; NVTX events; weak-reference pointers and errors |

## Isolation boundaries and platform behavior

- **CPU offload:** selected handler bookkeeping and transfer-adjacent paths use CPU fixtures. Stream-dependent cases skip when torch.cuda.Stream is unavailable. These tests do not establish end-to-end asynchronous D2H/H2D performance or correctness on every platform.
- **Cross entropy:** kernels are replaced by stubs, so assertions cover Python orchestration rather than cross-entropy kernel numerical accuracy. The scoped _non_strict_dispatch_policy fixture allows registered native Python wrappers to execute and restores the prior policy. Vendor builds align Tensor.is_cuda with the active device type for CUDA-flavored product guards.
- **Distributed:** collectives and process groups are simulated in a single process. RNG and checkpoint logic also execute real torch/device operations. Generator graph-safe tests skip when the build lacks graphsafe_get_state or clone_state support. Platform fixtures handle generator/device differences, fake tex operations isolate unavailable dequantize/swap_first_dims paths, and NVFP4 boolean-shift setup uses a CPU fallback where needed.
- **MetaX checkpoint guard:** five tests execute real TE Linear forward/backward. They skip for PLATFORM=metax/c550 because the generic_gemm backward dgrad kernel (mm_kernel_nn) can abort with xnack/ATU address-translation or illegal-memory-access errors. Other platforms retain those tests.
- **EP:** simulated bootstrap, collectives, and kernels test state/argument contracts, not a real multi-rank EP run. The default-device case skips when EpBuffer's hardcoded CUDA default cannot represent the platform device.
- **Graph:** this batch validates pre-capture logic; it does **not** perform real CUDA Graph capture. graph_pool_handle skips when unavailable. Real capture coverage, where supported, belongs to separate tests such as test_graph_callables.py.
- **Permutation and router:** fake kernels establish shape, metadata, dispatch, and autograd-wrapper contracts. They do not prove the underlying MoE/router kernels' numerical accuracy. The permutation device-validation case requires a non-CPU device.
- **Utilities:** the compute-capability case skips when the platform harness has replaced the helper with an implementation lacking cache_clear. Device-query patches exercise predicates rather than establish actual hardware capabilities.

## Historical cross-platform repair results (2026-12-23)

Local evidence directory: `~/Desktop/CICD/logs/2026-12-23-ci-fix/`.

**Scope limitation:** each normal repair log summarizes 152 executed/skipped items, whereas this register lists 253 test functions. The retained output does not include a complete invocation or collected-node manifest. These results are therefore recorded as a **repair subset with incompletely documented selection**, not as a full batch D pass or validation of the current PR head. A zero failure count below reflects the retained pytest summary, not proof that every batch D file ran.

| Platform | Evidence file | Passed | Skipped | Failed |
| --- | --- | ---: | ---: | ---: |
| CUDA | cuda_fix.log | 152 | 0 | 0 |
| ascend | ascend_fix.log | 151 | 1 | 0 |
| enflame | enflame_fix.log | 149 | 3 | 0 |
| hygon | hygon_fix.log | 152 | 0 | 0 |
| iluvatar | iluvatar_fix.log | 152 | 0 | 0 |
| kunlunxin | kunlun_fix.log | 152 | 0 | 0 |
| metax | metax_fix.log | 152 | 0 | 0 |
| musa | musa_fix.log | 150 | 2 | 0 |
| ppu | ppu_fix.log | 152 | 0 | 0 |

The skip counts above are historical aggregates. The logs do not provide a complete per-node skip-reason manifest; do not assign every historical skip to a current capability guard solely from these totals.

### Strict-mode failure record

The separate cuda_fix_strict.log records **147 passed, 5 failed**. The failed tests were:

- test_checkpoint_te_module_reentrant
- test_checkpoint_te_module_non_reentrant
- test_checkpoint_non_reentrant_distribute_warns
- test_checkpoint_custom_context_fn_and_kwargs
- test_checkpoint_grad_disallowed

The retained failure output reports Triton CompilationError. Keep this result separate from cuda_fix.log's 152 passes; the two results do not establish equivalent dispatch conditions. [598dbf2e](https://github.com/flagos-ai/TransformerEngine-FL/commit/598dbf2e260ba8d8156f16dc2f18575435f12348) subsequently records fixes for leaked strict global policy, scoped non-strict fixtures in cross-entropy/permutation wrapper tests, and distributed/utils platform compatibility. That commit description alone does not establish a successful strict-mode rerun of the five checkpoint tests.

### Subsequent MetaX checkpoint guard (2026-12-24)

[080bae81](https://github.com/flagos-ai/TransformerEngine-FL/commit/080bae8190ad3dae69f8e5ee831b965aa854ea7c) adds the MetaX/c550 guard to the five real device GEMM checkpoint cases. Its commit message reports:

| Scope | Reported result | Evidence level |
| --- | --- | --- |
| MetaX, test_supp_d_distributed.py | 64 passed, 5 skipped | Commit-message validation record |
| CUDA, test_supp_d_distributed.py | 69 passed; guard inactive | Commit-message validation record |

These are results for the distributed file, not all eight files. The counts are attributed to the commit message; they are not presented as newly inspected raw pytest logs.

## Coverage delta and remaining evidence gaps

- **Additional covered lines: not established from the recovered evidence.** No standalone batch D before/after coverage JSON pair with matching source/configuration was found during reconstruction.
- The handoff's estimated 2,000–3,000 lines is a planning target, not a measured delta. Do not substitute it for a coverage result or add it to another batch's measured increase.
- A complete per-platform result for all eight files at the current head remains undocumented in this register. Existing repair-subset logs and the distributed-only commit record must retain their stated scopes.
- If full-batch validation or a measured delta is added later, retain the source SHA, platform/image and dispatch settings, exact invocation, per-file collected/pass/skip/fail counts and skip reasons, and matching baseline/after coverage artifacts. Keep each platform's coverage scope separate.
