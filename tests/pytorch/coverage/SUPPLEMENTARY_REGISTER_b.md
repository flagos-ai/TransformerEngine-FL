# Supplementary Coverage Register: Batch B

> Category: **supplementary coverage** (plan v2, phase three in section 7 and quality requirements in section 9).
> Naming convention: `tests/pytorch/coverage/test_supp_<batch>_<target>.py`; account for these tests separately from real business tests.
> Principles: execute the code under test; use monkeypatch to isolate external dependencies or hardware operators; leave product code unchanged and record defects; retain a minimum meaningful assertion in every test.

## Register overview

The batch A rows below are retained from the original planning overview. See [the batch A register](SUPPLEMENTARY_REGISTER_a.md) for its detailed measurements and validation record.

| File | Batch | Target modules | Method | Additional covered lines (planning estimate) |
| --- | --- | --- | --- | --- |
| `test_supp_a_custom_recipes.py` | A | `transformer_engine/pytorch/custom_recipes/*.py` | Real CPU execution with hardware operators isolated | ~900 |
| `test_supp_a_debug.py` | A | `transformer_engine/debug/**/*.py` | Real nvdlfw_inspect initialization, CPU tensors, isolated quantization kernels | ~1,000 |
| `test_supp_b_ops_basic.py` | B | `pytorch/ops/{op,fuser,sequential,linear,_common}.py` and `pytorch/ops/basic/*.py` | Real device tensors; monkeypatch communication and hardware queries | ~1,500 |
| `test_supp_b_ops_fused.py` | B | `pytorch/ops/fused/*.py`, `pytorch/ops/basic/grouped_linear.py`, `pytorch/ops/fused/grouped_mlp.py` | Real fusion matching, fake tex/communication stubs, capability-based skips | ~1,600 |
| `test_supp_b_plugin_flagos.py` | B | `plugin/core/backends/flagos/**`, `plugin/core/ops.py`, `plugin/core/{manager,registry}.py`, `plugin/core/backends/fa_utils.py` | Recording stubs for forwarding, real flag_gems kernels, pure Python manager/registry | ~1,200 |
| `test_supp_b_plugin_reference.py` | B | `plugin/core/backends/reference/**` and `plugin/core/backends/vendor/compat.py` | Real reference implementations (SDPA/pure torch), subprocess capability probes | ~900 |
| `test_supp_b_plugin_core.py` | B | `plugin/core/{registry,manager,policy,logger_manager,types,builtin_ops}.py` and `plugin/core/triton_dispatch/**` | Real Python objects with small operator stubs | ~700 |

## 1. `test_supp_b_ops_basic.py`

**Target modules:** `transformer_engine/pytorch/ops/{op,fuser,sequential,linear,_common}.py` and `ops/basic/*.py`: `activation.py`, `layer_norm.py`, `rmsnorm.py`, `bias.py`, `basic_linear.py`, `dropout.py`, `l2normalization.py`, `identity.py`, `constant_scale.py`, `reshape.py`, `add_extra_input.py`, `make_extra_output.py`, `quantize.py`, `swiglu.py`, `all_reduce.py`, `all_gather.py`, and `reduce_scatter.py`.

**Method:**

- Execute basic-op forward/backward on device tensors selected by te_device_type(); OperationContext; OperationFuser fusion registration/cleanup, caching, and extra-input errors; all Sequential container methods; Linear fusion state_dict/TP combinations; Bias/LayerNorm/RMSNorm parameter and ONNX-export branches.
- Isolate dependencies at these interfaces:
  - torch.distributed.get_world_size/all_reduce/reduce_scatter_tensor/is_initialized for TP/communication branches.
  - Recording stubs for gather_along_first_dim/reduce_scatter_along_first_dim in ops.basic.basic_linear.
  - Construction-time JIT warmup set_jit_fusion_options/warmup_* and torch.cuda.is_available in ops.basic.l2normalization.
  - A patched tex.bgrad_quantize for Bias backward quantization.
  - FP8GlobalStateManager.is_fp8_enabled/get_fp8_recipe/is_fp8_available and quantization.check_fp8_support for FP8 recipe/extra-state orchestration, without FP8 compute kernels.
  - A duck-typed _FakeQuantizer for BasicLinear quantization orchestration.
- Capability probes skip unsupported float64 tests when the device build silently converts to float32, and NVFP4 recipe branches when NVFP4Quantizer construction fails (missing bitwise kernels on ascend/kunlun).

**Assertion basis:** independent references (`x @ W.T`, F.layer_norm, analytical torch.rsqrt, torch.softmax); input/output shape and dtype; exception types/messages; state transitions (ctx.quantize_backward, _fp8_metas keys, amax_history length, optimizer state).

**Recorded product defects (product code unchanged):**

1. LayerNorm.op_onnx_forward in ops/basic/layer_norm.py hardcodes normalized_shape to input_.shape[-1:]. Multidimensional normalized_shape raises a shape error in F.layer_norm on strict torch builds.
2. Linear(bias=False)._load_from_state_dict in ops/linear.py inserts bias=None into the shared state_dict, causing load_state_dict to report an unexpected bias key. The test asserts the current behavior.

## 2. `test_supp_b_ops_fused.py`

**Target modules:** `transformer_engine/pytorch/ops/fused/*.py` (`forward_linear_bias_activation`, `forward_linear_bias_add`, `forward_linear_scale_add`, `backward_linear_add`, `backward_linear_scale`, `backward_activation_bias`, `backward_add_rmsnorm`, `userbuffers_forward_linear`, `userbuffers_backward_linear`, `grouped_mlp`) and `ops/basic/grouped_linear.py`.

**Method:**

- Execute fuse_forward_ops/fuse_backward_ops/fuse_grouped_mlp_ops matching branches, including negative cases for row TP, missing bias, non-in-place/noncontiguous inputs, FP32 weights, and cuDNN FE version gates. Also trigger fusion through real Sequential forward/backward.
- Userbuffers: execute construction, fusion guards, and _functional_forward/_functional_backward validation. Use recording/minimal stubs for get_ub, fill_userbuffers_buffer_for_all_gather, and general_gemm to isolate communication and GEMM hardware entry points.
- GroupedLinear: real FP32/BF16 forward/backward; scale_bias; delay_wgrad; main_grad accumulation; single_grouped_weight/bias; pre_first_fuser_forward consistency errors; recipe state; graph-safe path selection; grouped weight/bias preparation. Use dimensions >=16 for PPU/flag_gems GEMM constraints. Probe small grouped forward/backward operations and skip unsupported cases (Enflame GCU cannot compile 64-bit operators in grouped-dbias Triton kernels; Hygon lacks splits_to_offsets, etc.).
- grouped_mlp: execute Python helpers for cuDNN FE version checks, validate_grouped_mlp_dims, is_glu_activation, fusion/recipe gates, _nvfp4_amax, _pack_grouped_linear_bias_for_cudnn, _compute_grad_params orchestration, fuse_ops, and fuse_srelu_ops. Isolate SM100-specific APIs such as tex.group_quantize with a recording _FakeTex. Skip when NVFP4Quantizer construction fails.

**Assertion basis:** independent fusion references (`x @ W.T + b`, `torch.relu(x @ W.T)*2+e`); fused-op types and _op_idxs; exception types/messages; GroupedLinear output and gradient shapes/values.

**Recorded product observations:**

- In-place extra-input views for ForwardLinearBiasAdd/BackwardLinearAdd can be noncontiguous in some layouts, causing general_gemm to raise `Output tensor is not contiguous`. Tests use a no-grad variant and record this limitation.
- grouped_mlp CuTeGEMM fusion depends on SM100 cuDNN/CuTe APIs absent from the image; is_supported() returns False. Tests patch wrappers to exercise fuse_ops/fuse_srelu_ops dispatch and use _FakeTex for quantization dispatch.

## 3. `test_supp_b_plugin_flagos.py`

**Target modules:** `transformer_engine/plugin/core/backends/flagos/**` (`flagos.py`, `register_ops.py`, `impl/{gemm,multi_tensor,normalization,rmsnorm,softmax,fused_adam}.py`, `impl/trition/fused_rope.py`, `attention/dot_product_attention/backends.py`); `plugin/core/backends/fa_utils.py`; parts of `plugin/core/ops.py`; `plugin/core/{manager,registry}.py`.

**Method:**

- FlagOSBackend forwarding: replace impl functions using `monkeypatch.setattr(flagos_module, "*_fl", recorder)` to check argument forwarding while executing the forwarding logic under test.
- FlagOS implementations: execute real flag_gems kernels on device tensors (gemm/grouped_gemm/softmax/layernorm/rmsnorm/multi_tensor/fused_adam/rope/FlashAttentionFL forward). Probe flag_gems.add and required operators once at startup; skip incompatible Triton kernels on Ascend (npupatch), Enflame GCU, Kunlun, and other unsupported platforms.
- fa_utils: real mask/get_cp_info calculations; monkeypatch torch.distributed for collective communication.
- TEFLModule/OpManager/OpRegistry: real objects and small operator stubs; replace ensure_initialized with a no-op in isolated tests.

**Assertion basis:** forwarded argument positions/values; independent torch references (flag_gems.mm, analytical softmax/layernorm/rmsnorm, RoPE rotation round trip with duplicated half frequencies, one-step Adam update); exception types/messages; OpManager caching and strict/fallback/per-op-order/vendor-filter policy.

**Recorded product defects / platform limits:**

- Vendor tefl modules lack operators such as bgrad_quantize or fused_amax_and_scale_update_after_reduction (hygon/ppu/kunlun/ascend).
- Ascend npu_patch causes Triton to report `2 active drivers`; flag_gems kernels cannot execute (also observed in CI).
- Kunlun fused_adam_param_remainder raises `[NOT IMPLEMENTED]` for uint16/bfloat16 view paths.

## 4. `test_supp_b_plugin_reference.py`

**Target modules:** `transformer_engine/plugin/core/backends/reference/**` (`reference.py`, `register_ops.py`, `flash_attention.py`, `impl/{activation,gemm,softmax,dropout,normalization,rmsnorm,context_parallel,optimizer}.py`) and `plugin/core/backends/vendor/compat.py`.

**Method:**

- Execute pure PyTorch reference implementations: all activation variants, GELU/GEMM fusion/reduction, softmax, dropout, layernorm/rmsnorm, optimizers, THD conversion, and context-parallel index validation.
- Execute real SDPA in FlashAttentionTorch for sbhd/bshd/bhsd/thd, cu_seqlens, masks, windows, and GQA. Patch torch.distributed and all_gather_along_seq for CP branches.
- Use a recording fake extension with compat.VendorTECompat to check ABI fallback logic.
- Probe float8 casts in a subprocess to avoid process aborts on platforms such as Enflame GCU.

**Assertion basis:** independent analytical/reference formulas (F.gelu, analytical layer normalization, reverse accumulation, softmax values); exception types/messages; exact _legacy_arguments tuples; shapes and object identity (`is`).

**Recorded product defects:**

1. dropout_fwd_torch(prob==0.0, out=...) ignores out and returns a clone; dropout_bwd_torch(prob==0.0, grad_input=...) likewise ignores grad_input.
2. ReferenceBackend.multi_tensor_sgd forwards 11 arguments to the 8-argument multi_tensor_sgd_torch, raising TypeError.
3. The ops/basic/layer_norm.py ONNX path described above.

## 5. `test_supp_b_plugin_core.py`

**Target modules:** `transformer_engine/plugin/core/{registry,manager,policy,logger_manager,types,builtin_ops}.py` and `plugin/core/triton_dispatch/{entry,hook,manifest,__init__}.py`.

**Method:**

- Drive branches with real Python objects (OpRegistry, OpManager, SelectionPolicy, LoggerManager, TritonDispatchFinder/Loader) and small lambda/stub operators. Replace OpManager.ensure_initialized with a no-op for isolated tests; a separate test exercises real builtin registration.
- Use real make_entry/remember_natives/forget_natives; patch the global default manager and _build_replacements for loader tests.

**Assertion basis:** registration/lookup/snapshots and generation counts; duplicate-registration errors; policy priority, strict mode, per-op ordering and vendor filtering; fallback/cache hits; log-once behavior; entry fast paths and re-registration; manifest mismatch messages; exception types.

## Historical validation notes

These results and estimates are retained from the original register; this translation does not constitute a new hardware validation run.

- Tests select devices through te_device_type() rather than hardcoding device="cuda". Platform-related skips use capability probes or the device type.
- Capability differences (missing operators or Triton kernels, unavailable FP8/NVFP4, unsupported int64, etc.) produce pytest.skip outcomes, not failures.
- Local validation evidence: `~/Desktop/CICD/logs/2026-12-22-supp-b/`.
- Batch B coverage measurement on CUDA te-preview, using the `tests/pytorch/coverage` + `tests/plugin/coverage` subset:
  - Before, excluding test_supp_b_*.py: 17,703 / 32,053 = 55.23%.
  - After, adding the five test_supp_b_*.py files: 21,006 / 32,053 = 65.54%.
  - Additional coverage: **+3,303 lines (+10.31 percentage points)**.
- Nine-platform validation status: cuda/musa/ppu/ascend/hygon/metax/kunlunxin/enflame completed with zero failures; platform skips were capability-based (see summary.txt). Iluvatar was unverified because the container was unreachable over SSH.
- Total collected: 195 tests; CUDA: 194 passed, 1 skipped.
