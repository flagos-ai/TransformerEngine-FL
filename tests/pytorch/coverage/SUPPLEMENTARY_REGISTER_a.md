# Supplementary Coverage Register: Batch A

> Category: **supplementary coverage** (plan v2, phase three in section 7 and quality requirements in section 9).
> Naming convention: `tests/pytorch/coverage/test_supp_<batch>_<target>.py`; account for these tests separately from real business tests.
> Principles: execute the code under test; use monkeypatch to isolate external dependencies or hardware operators; leave product code unchanged and record defects; retain a minimum meaningful assertion in every test.

## Register overview

| File | Batch | Target modules | Method | Additional covered lines (estimate / recorded measurements) |
| --- | --- | --- | --- | --- |
| `test_supp_a_custom_recipes.py` | A | `transformer_engine/pytorch/custom_recipes/{gemm,quantization,quantization_factory_examples,quantization_recipes_base,quantization_ref_current_scaling,quantization_ref_nvfp4,utils}.py` | Real CPU execution with hardware operators isolated (`torch._scaled_mm`, NPU/XPU boolean left shift) | MUSA: 879/917; CUDA: 908/917; approximately 879 additional lines relative to the baseline |
| `test_supp_a_debug.py` | A | `transformer_engine/debug/**/*.py` (`pytorch/debug_quantization.py`, `pytorch/debug_state.py`, `pytorch/utils.py`, `features/*.py`, `features/utils/*.py`) | Real nvdlfw_inspect initialization, CPU tensors, isolated quantization kernels | MUSA: 1,039/1,242; CUDA: 1,161/1,242; approximately 948 additional lines relative to the baseline |

## 1. `test_supp_a_custom_recipes.py`

**Target modules:** all seven files in `transformer_engine/pytorch/custom_recipes/`.

**Method:**

- Execute the pure PyTorch reference implementations on **CPU tensors**: current scaling, NVFP4 E2M1 packing/unpacking, Hadamard/RHT, padding/swizzling, and factory dispatch. Derive expected values independently using lookup tables, analytical formulas, and manual calculations.
- The nonempty `CurrentScalingQuantizerRef.qgemm` path depends on hardware `torch._scaled_mm`, which fails on A100 without FP8 tensor cores. Isolate that operator with `monkeypatch.setattr(torch, "_scaled_mm", fake)`. The fake uses an exact CPU reference matmul to test scaling, bias, and accumulation branches while preserving the scaling and argument handling under test.
- On torch builds without float8 casts, use a capability probe (`torch.tensor(...).to(torch.float8_e4m3fn)`) rather than platform names to skip tests that need those casts.
- On builds without CPU float8 `torch.where` support (MUSA torch 2.5), use a capability probe to skip 4over6 candidate selection tests.

**Assertion basis:**

| Test group | Assertion basis |
| --- | --- |
| `test_roundup_div_contract` / `test_high_precision_dtypes_contains_float_family` / `test_gemm_type_and_mm_params` | Utility contracts: `(x+y-1)//y`, the hardware floating-point dtype set, and enum values |
| `test_recipes_base_factories_exercise_all_roles` / `test_factory_examples_dispatch_matrix` | Source docstrings and factory branches: grad_output to E5M2; weights to 2D blocks; NVFP4 weight/input/grad RHT, 2D, and stochastic combinations; DPA s/dp to DelayedScalingRequest; dpa_output/dpa_grad_input to current scaling or MXFP8 |
| `test_current_scaling_scale_from_amax_math` / `compute_scale` / `quantize_dequantize_contract` | Independent formulas: `scale=fp8_max/amax`; power-of-two rounding to `2**floor(log2(scale))`; amax==0 gives scale 1; infinity gives scale 0; `dequantize(data,scale)=data*scale` |
| `test_current_scaling_usage_flags_and_defaults` / `usage_variants_real_cast` / `pow2_quantize...` | Presence of data/scale/data_t/scale_t for rowwise/columnwise usage combinations; `data_t == data.t()`; an assertion when amax reduction has no group; process-group removal in `__getstate__` |
| `test_current_scaling_tensor_storage_helpers` / `save_restore_update_quantized_make_empty` / `transpose_qresult` | `_data/_scale_inv` aliases; shape reconstruction through size(); usage deletion, creation, and errors; save/restore field round trips; flattening 3D input while retaining original_shape; make_empty shape/dtype/device and 2D checks; transpose preconditions |
| `test_current_scaling_qgemm_zero_sized_and_errors` | Empty-input early returns: output shape/dtype, K==0 with bias, accumulate with out, and error assertions |
| `test_current_scaling_qgemm_nonzero_cpu_reference` | With torch._scaled_mm isolated: reference matmul agreement; inverse relationship between use_fast_accum and split accumulator; BF16 bias forwarding; FP32 bias addition afterward; empty-bias handling; accumulation |
| `test_nvfp4_cast_to_from_fp4x2_roundtrip` / `cast_to_e8_and_e4m3` / `high_precision_gemm_ref` | Independent FP4 lookup table; clamped ceil(log2) for E8; E4M3 multiplication by global_amax clamped to ±448; addmm transpose, bias, accumulation, and errors |
| `test_nvfp4_tensor_ref_storage_helpers` / `hadamard_rht_and_swizzle_helpers` / `padding_helpers` | `H@H.T = nI`; RHT norm preservation; padding/removal inverse; inverse permutation for swizzled scales; size() returns original_shape |
| `test_nvfp4_constructor_and_quantize_validation` / `quantize_basic_and_4over6_variants` / `qgemm_cpu_reference` / `qgemm_pow2_scale_branches` | Constructor errors; basic/2D/RHT/row_scaled/4over6 output shapes and fields; qgemm versus independently unpacked block dot products and global scales (atol/rtol 1e-3); K/N/sx/sw validation and accumulate/out constraints; uint8/float power-of-two scale branches |
| `test_custom_gemm_fprop_dgrad_wgrad_dispatch` / `validation_errors` / `end_to_end_with_nvfp4_ref` | Custom-tensor FPROP/DGRAD/WGRAD dispatch; A/B swapping; 3D reshape; out_dtype parsing; quantizer fallback; ValueError for missing fields; end-to-end shapes |

**Recorded product defects (product code unchanged):**

1. `NVFP4QuantizerRef._quantize` references undefined `row_input` when `pow_2_scales=True`, raising `UnboundLocalError`. `test_nvfp4_quantize_pow2_path_raises_defect` asserts the current behavior.
2. The empty-input early return in `CurrentScalingQuantizerRef.qgemm` ignores the supplied `out` argument: it neither writes to it nor validates accumulation semantics.
3. The empty-tensor path in `NVFP4QuantizerRef.compute_scale` allocates uninitialized `amax(1)`. Its value is nondeterministic, so the test asserts only shape and dtype.

## 2. `test_supp_a_debug.py`

**Target modules:** `transformer_engine/debug/`, including `features/api.py`, `_test_dummy_feature.py`, `disable_*.py`, `dump_tensors.py`, `fake_quant.py`, `per_tensor_scaling.py`, `log_tensor_stats.py`, `log_fp8_tensor_stats.py`, `log_nvfp4_tensor_stats.py`, `features/utils/{__init__,stats_buffer,stats_computation}.py`, and `pytorch/{debug_quantization,debug_state,utils}.py`.

**Method:**

- Call the real `nvdlfw_inspect.api.initialize(config, feature_dirs=[transformer_engine/debug/features], log_dir=<temporary directory>)` and public APIs (inspect_tensor, modify_tensor, step, end_debug, inspect_tensor_enabled, etc.). Give each test a separate temporary directory and a custom BaseLogger collector.
- Execute statistics and buffering on real torch tensors. Construct Float8Tensor (Float8TensorStorage) and NVFP4Tensor on CPU to avoid platform quantization kernels. Give DebugQuantizer a real, small custom parent Quantizer implementing quantize_impl/update_quantized/make_empty/copy.
- Isolate external/hardware dependencies:
  - Patch torch.cuda.get_device_capability to exercise block-scaling (Hopper) and MXFP8 (Blackwell) capability branches.
  - Patch log_fp8_tensor_stats._get_new_quantizer to isolate what-if requantization kernels.
  - Patch nv_storage_mod._FromNVFP4Func.forward to isolate tex.dequantize for MSE statistics.
  - fake_quantize and per_tensor_cast need real FP8 kernels. Use `hasattr(tex, "quantize")` and platform guards: skip on musa/metax/ascend/kunlunxin/hygon/enflame/iluvatar/ppu and execute on CUDA, matching the official debug tests' skip matrix.
- Assert actual contracts for Python scalar returns and methods without arguments. Import nvdlfw_inspect feature modules after initialization because they depend on LOGGER.

**Assertion basis:**

| Test group | Assertion basis |
| --- | --- |
| `test_blockwise_dynamic_range_stat_str` / `test_dynamic_range_top_bottom_helpers` / `test_compute_max_blockwise_dynamic_range_paths` / `test_compute_variance_and_std_welford` | String naming; log2(max)/log2(min); 1D/2D blocks; max_over_orientations; zero blocks yield 0; 3D flattening; manual Welford result 0.5 |
| `test_fp8_delayed_scaling_overflows_num` / `test_count_nonzero_fp8_and_nvfp4` | E4M3 (448) / E5M2 (57344) thresholds times scale_inv; uint8 zero values {0,128}; FP4 nibble zero values {0,8} |
| `test_stats_registry_and_combinators` / `test_recipe_stats_registration_lambdas_and_combinators` | Independent min/max/sum/mean/l1/l2/var/std/cur_amax/dynamic_range; underflow/overflow counts and percentages; _scale_inv/_rowwise_scale_inv/_columnwise_scale_inv fallbacks and padding-zero filtering; `mse=sum((x-deq)^2)/n`; idempotent blockwise registration and invalid-dimension assertions |
| `test_buffer_feed_log_and_reduction` / `test_buffer_duck_typed_tensor_paths` / `test_stats_buffers_registry_and_log_stats` | Empty tensors skipped; microbatch combination; first-value preservation with reduce_within_microbatch=False; skip_reduction shapes; duck-typed get_data_tensors; None tensors and aux_dict; idempotent buffer creation; _if_run_reduction iteration gating; reset |
| `test_get_reduction_params_matrix` / `test_next_enabled_iter_schedule` | Weight reduction rules (tp_size/tp_group/switches); (run_current, next_iter) for freq/start_step/end_step/start_end_list schedules |
| `test_tedebug_state_lifecycle` / `test_debug_utils_quantizer_aggregation` | Three-state debug_enabled initialization and misuse errors; layer count increments; buffer reset; minimum non-None next iteration; any_feature_enabled |
| `test_config_api_mapper_parsing` / `test_default_features_and_api_class` / `test_api_call_feature_compat_wrappers` / `test_api_step_and_end_debug_hooks` | Config matching for gemms/gemms_struct/tensors/tensors_struct; enabled-key removal and errors; default feature returns; API input/output assertions, routing, and combined feature outputs (tuple/bool, minimum non-None); compatibility trimming and postquantize deprecation; step logging and end_debug reset |
| `test_disable_features_direct_and_via_api` / `test_test_dummy_feature_counters_and_inspect_only_once` | DisableQuantizationGEMM/Layer returns (False, iteration+1); invalid/extra config errors; deprecated aliases and inheritance; dummy-feature counters and inspect_only_once |
| `test_log_tensor_stats_feature_direct` / `test_log_tensor_stats_end_to_end_via_api` / `test_log_tensor_stats_weight_from_quantized_tensor_and_fp8_rejection` | Supported-stat and max_blockwise_dynamic_range validation; dequantization when high-precision weights are None; rejection of FP8/uint8 as high-precision inputs; independently computed min=-6, max=8, mean=13/8; inspect_tensor_enabled scheduling |
| `test_log_fp8_update_aux_dict_and_inspect_tensor` / `test_log_fp8_inspect_tensor_via_api` / `test_log_fp8_tensor_stats_stat_validation` | Recipe validation matrix: missing/unknown recipe, missing high precision, unsupported columnwise data, overflows% only for delayed scaling, Hopper/Blackwell capability limits, unknown stats; recipe naming and new quantizers; usage switches and what-if; underflows%=25, scale_inv=0.5, independent CPU-dequantized MSE; None/non-QuantizedTensor warnings |
| `test_log_nvfp4_tensor_stats_feature` | Supported-stat checks; nvfp4_ prefix; underflow percentages counted from packed nibbles; MSE with isolated dequantization; three warning branches; unknown-stat errors |
| `test_dump_tensors_feature_direct_and_files` / `test_dump_tensors_via_api_and_log_directory` | Scheduling; hp/quantized flags and torch.load content comparisons; rowwise/columnwise mismatch errors; name sanitization; repeated dump overwrite and logging; TensorLogger directory changes, uninitialized errors, and rank_0 |
| `test_debug_quantizer_*` | Quantize/High Precision plan selection and missing-parent/modify paths; next_debug_iter; GEMM output handling; quantized wrapping; make_empty; multi_tensor_quantize; DebugQuantizedTensor save/restore, usage deletion/reconstruction errors, device/dequantize/quantize_ assertions; High Precision copy or Quantize delegation (including skipping rowwise data for columnwise-only usage); noop_flag assertions |

**Recorded product defects (product code unchanged):**

1. For MXFP8E4M3/MXFP8E5M2, fake_quantize passes a format string directly to `MXFP8Quantizer(fp8_dtype=...)`, but DType.cast accepts only enums/integers. This raises ValueError; tests assert the current behavior.
2. `DebugQuantizer.quantize(tensor, out=...)` calls `update_quantized(tensor, self)` without explicitly handling missing quantization fields on self. A High Precision quantizer can raise AttributeError.
3. LogFp8TensorStats uses the original configured stat name as its output key. Prefixes such as fp8_delayed_scaling_underflows% appear only if explicitly configured.

## 3. Historical validation record

Local evidence: `~/Desktop/CICD/logs/2026-12-22-supp-a/` (platform pytest output and `summary.txt`). These are historical results, not a new validation run performed for this translation.

| Platform | Result |
| --- | --- |
| CUDA | 68 passed |
| ascend | 66 passed, 2 skipped (NPU run_pytest.py adapter with TORCHDYNAMO_DISABLE=1) |
| enflame / hygon / kunlunxin / metax / musa / ppu | 66 passed, 2 skipped |
| iluvatar | Not run: the bastion connection reported No route to host and the container was unreachable; rerun pending connectivity restoration |

Coverage on MUSA, running only the two supplementary files against the round 7 `/tmp/new.json` baseline: 1,918/2,169 lines covered by supplementary tests alone, with 1,827 additional covered lines. CUDA supplementary-only coverage: 2,069/2,159 lines.
