# Controlled Supplementary Coverage Register

> Plan v2, sections 7 and 9: this register tracks **supplementary coverage**, accounted for separately from real business tests.
> Files live in `tests/pytorch/coverage/` and use the prefix `test_supp_<batch>_*.py`.
> Methods: `fake-tex` means patched transformer_engine_torch kernels; `monkeypatch` means dependency isolation (device queries, torch.distributed, torch.version.cuda, etc.); `touch` means branch/error-path coverage with a minimum meaningful assertion.

## Batch index

| Batch | Register |
| --- | --- |
| A | [Custom recipes and debug](SUPPLEMENTARY_REGISTER_a.md) |
| B | [Basic/fused operations and plugin backends](SUPPLEMENTARY_REGISTER_b.md) |
| C | [Quantization, tensors, and module base](#batch-c) (below) |
| D | [CPU offload, cross entropy, distributed, EP, graph, permutation, router, and utilities](SUPPLEMENTARY_REGISTER_d.md) |
| E | [Attention and context-parallel branches](SUPPLEMENTARY_REGISTER_e.md) |

## Batch C

Files: `test_supp_c_*.py`; original branch: `supp/batch-c`.

Paths below are relative to `transformer_engine/`. Every row is registered as **supplementary coverage**; registration status is separate from a runtime pass result.

| File | Test count (historical register) | Target modules and branches | Method | Assertion basis |
| --- | ---: | --- | --- | --- |
| `test_supp_c_quantization.py` | 48 | pytorch/quantization.py: _compute_{fp8,mxfp8,nvfp4,fp8_block_scaling}_support; check_* caches; check_recipe_support; get_default_fp8_recipe; FP8GlobalStateManager skip tensor/autocast/recompute/global amax buffers; autocast/fp8_autocast/fp8_model_init/quantized_model_init; _update_amax_history/_default_sf_compute/_compute_*_history/split_and_copy; make_quantizers for Float8CurrentScalingRecipeState/MXFP8/Float8BlockScaling/NVFP4BlockScaling (4over6 matrix); CustomRecipeState/DelayedScalingRequest shared state and inheritance | fake-tex; patched get_device_compute_capability, torch.version.cuda, torch.compiler.is_compiling; real check_fp8_support including torch.version.cuda=None with _FP8_SUPPORT cache cleanup | Support predicates and errors; one-time cache evaluation; buffer registration counts and pointer reuse; recipe-state types and quantizer options; real TypeError with CUDA version None and cache remaining None |
| `test_supp_c_quantized_tensor.py` | 32 | pytorch/quantized_tensor.py: QuantizedTensorStorage abstract methods, _get_quantizer/quantize_/update_quantizer; prepare_for_saving/restore_from_saved/restore_from_func_ctx; Quantizer methods and custom make_empty guards; QuantizedTensor cached properties/data setter/dispatch (copy_, _to_copy, view errors, new_empty, empty_like, numel, is_pinned, passthrough, in-place requantization); make_like/to_dtype; tensor/_quantization_helpers.py (_stride_from_shape, _QuantizeFunc, _IdentityFunc); tensor/__init__.py (Module.float/half/bfloat16 patches, get_all_tensor_types) | Stubbed tex.quantize/dequantize/create_empty_quantized_tensor and monkeypatch | State/usage transitions; error types/messages; copied values; reconstructed tensor types/dtypes; parameter types after module casts |
| `test_supp_c_float8.py` | 31 | tensor/float8_tensor.py and tensor/storage/float8_tensor_storage.py: Float8Quantizer/Float8CurrentScalingQuantizer initialization, deprecation, __getstate__, copy/update_quantized/calibrate/quantize_impl/create_tensor_from_data/ONNX/_canonicalized_amax_reduction_group; Float8Tensor repr/dequantize/quantize_/detach/clone/contiguous/view/reshape/make_like; dispatch view/slice/select/split/new_zeros/as_strided/detach/clone/copy_/FSDP warnings; FSDP2 pre/post all-gather, data setter, pickle/legacy reduce; storage clear/copy/metadata/get_data_tensors/old and new update_usage/prepare/restore/view/repr/_create_transpose | Stubbed tex.quantize/dequantize/fp8_transpose and torch.ops.tex.*; patched _get_module_fsdp_state and is_non_tn_fp8_gemm_supported | Tensor type/dtype/shape; cache invalidation; scale_inv values; errors; FSDP metadata tuples; pickle data preservation |
| `test_supp_c_mxfp8.py` | 21 | tensor/mxfp8_tensor.py and tensor/storage/mxfp8_tensor_storage.py: MXFP8Quantizer copy/is_quantizable/get_scale_shape/create_tensor_from_data/update_quantized/ONNX; storage clear/copy/metadata/prepare/restore/empty dequantize/device/size/view/update_usage errors/vector paths; _FromMXFP8Func empty/no-data/non-CUDA transfer; MXFP8Tensor repr/device/_build_default_quantizer/dequantize/quantize_/detach/clone/contiguous/view/reshape and backward; dispatch copy_/split/as_strided/slice/new_zeros/default; FSDP2 hooks, data setter, pickle | fake-tex and patched _get_module_fsdp_state | Types/shapes; scale padding and 128/4 alignment; errors; FSDP metadata; split counts and scale alignment |
| `test_supp_c_nvfp4.py` | 25 | tensor/nvfp4_tensor.py and tensor/storage/nvfp4_tensor_storage.py: RHT helpers get_no_random_sign_vector/get_wgrad_sign_vector/get_sign_from_vector/get_hadamard_matrix/get_rht_matrix/get_random_sign_mask_for_rht/_fp4_e2m1_vals; NVFP4Quantizer validation/__getstate__/copy/is_quantizable/scale and columnwise shapes/convert_shape_for_fp4/update_quantized/quantize_impl; _FromNVFP4Func guards; storage initialization/metadata/six copy validations/clear/prepare/restore/size/device/view/update_usage/_create_columnwise guards/dequantize; NVFP4Tensor repr/properties/_get_quantizer/dequantize/quantize_/detach/clone/contiguous/view/reshape and backward; dispatch view/as_strided/slice/record_stream/copy_/empty_like/zero_/default; FSDP hooks/data setter/pickle | Stubbed tex.quantize/dequantize/nvfp4_data_transpose/nvfp4_2d_scale_transpose and monkeypatch | RHT orthogonality (H·H^T≈I); sign masks; scale shapes; errors; usage flags; columnwise buffer generation; FSDP metadata |
| `test_supp_c_blockwise.py` | 18 | tensor/float8_blockwise_tensor.py and tensor/storage/float8_blockwise_tensor_storage.py: Float8BlockQuantizer initialization/copy/1D and 2D scale shapes/invalid dimension/is_quantizable/columnwise shape/update_quantized/quantize_impl; storage initialization/metadata/copy/clear/prepare/restore/size/device/repr/_transpose_dq_columnwise_output/1D vectorwise and 2D blockwise dequantize with padding trimming (rowwise/columnwise)/update_usage/_create_columnwise/_transpose_columnwise_data; Float8BlockwiseQTensor repr/device/properties/quantize_/dequantize/detach/clone/contiguous/view/reshape and backward; dispatch view/as_strided/slice/record_stream/default; FSDP hooks/data setter/pickle | Stubbed tex.quantize/fp8_transpose and patched _get_module_fsdp_state | Scale alignment; dequantized values (1.0 × scale); errors; usage flags; FSDP metadata; local columnwise derivation |
| `test_supp_c_grouped_and_utils.py` | 27 | tensor/grouped_tensor.py and tensor/storage/grouped_tensor_storage.py: make_grouped_tensor_with_shapes/from_rowwise_data validation, 1D members, make_tensor_offsets; make_grouped_tensor recipes (unquantized/delayed/current/MXFP8/blockwise/NVFP4 including row_scaled and guards); split_into_quantized_tensors recipe branches and scale-offset recalculation; quantize; GroupedTensor construction/dispatch (detach/alias/expand/expand_as/view(-1)/banned/default/in-place ops); tensor/utils.py replace_raw_data for all types, post_all_gather_processing dispatch, _nvfp4_2d_multi_tensor_transpose, quantize_master_weights/cast_master_weights_to_fp8 and validation/error paths in five _cast_master_weights_to_* helpers | fake-tex; patched torch.distributed.all_reduce, multi_tensor_applier, tex.* partials/kernels; real storage/tensor code | Metadata/buffer counts/offsets; errors; split tensor types/shapes; dispatch return types; data references and copied values after replace_raw_data |
| `test_supp_c_module_base.py` | 42 | pytorch/module/base.py: is_ub_initialized/using_cublasmp_backend/destroy_ub/get_dummy_wgrad/get_ub; initialize_ub validation and construction (multicast, quantization_modes, MPI/backend/skipmc, domains, user config, atomic_gemm, cuBLASMp); fill_userbuffers_buffer_for_all_gather (cuBLASMp/unquantized/FP8/MXFP8/invalid quantizer); _is_weight_workspace_valid; quantize_weight cache/update/skip; quantizer roles and DS-state reconstruction; adjust_amax_history_length; get/reset_fp8_meta_tensors; init_fp8_metadata disabled/same-recipe/change-warning/cache-clear branches; prepare_forward/end_forward/prepare_forward_ctx/delayed-scaling sequence_parallel, capture and recompute paths; set_nccl_overlap_warning_if_tp; get/set_extra_state (TE 1.x, BytesIO, recompute-key removal); grad_output_preprocess non-FP8/FP8/debug/UB/all-gather/bias; reset_parameters RNG/primary FP8/high-precision initialization; _load_from_state_dict; backward_dw/hooks; is_debug_iter/no_debug_features_active; _check_weight_tensor_recipe_correspondence | _FakeUBTex for tex.CommOverlap* and related calls; patched torch.distributed, fill_userbuffers_* dependencies, torch.cuda.synchronize | UB object counts and arguments including buffer_dtype/use_cublasmp; errors; state flags; global-buffer pointer identity; grad_output/bias values; restored extra-state metadata |

These tests cover tensor quantizer state/branches and remaining module/base.py branches. fake-tex drives tex.* calls without mocking the quantizers themselves. The torch.version.cuda=None path is exercised by test_check_fp8_support_cuda_none_raises_and_cache_untouched: patch the version, call real check_fp8_support, and clean up _FP8_SUPPORT.

Device tensors use te_device_type(). Hardware kernel dependencies are stubbed; local CPU fallback cases use CPU tensors rather than hardcoded CUDA devices.

## Historical batch C validation (2026-12-22/23)

The original record reports **244 passed** across all eight files on CUDA te-preview (A100, capability 8.0). Local evidence: `~/Desktop/CICD/logs/2026-12-22-supp-c/`. These historical measurements have not been rerun for this translation.

| Platform | Container | Passed | Skipped | Failed | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| CUDA | te-preview | 244 | 0 | 0 | All passed |
| musa | te-musa-verify | 230 | 14 | 0 | Skip CUDA-only real dequantize/repr paths: _FromMXFP8Func/_FromNVFP4Func hardcode .to(cuda) |
| hygon | te-hygon-verify | 244 | 0 | 0 | All passed; assertions accommodate the known torch.version.cuda=None defect |
| enflame | te-enflame-verify | 220 | 24 | 0 | Skip device float8 casts and host/device mixing that can abort GCU |
| metax | te-metax-verify | 244 | 0 | 0 | All passed |
| kunlunxin | te-kunlun-verify | 238 | 6 | 0 | Skip device float8 casts/non-CUDA real dequantize paths; CPU fallback for RHT boolean shifts |
| ppu | te-ppu-verify | 244 | 0 | 0 | All passed |
| ascend | te-ascend-verify | 221 | 23 | 0 | Skip device float8 casts/non-NPU real dequantize paths; RHT boolean-shift CPU fallback; skip related assertions when the platform harness replaces check_fp8_support |
| iluvatar | te-iluvatar-verify (yumiao-02ac) | 244 | 0 | 0 | All passed; log: logs/2026-12-22-supp-c/iluvatar-02ac.txt |

Historical coverage estimates:

- On CUDA, `coverage run --rcfile=covrc` running these eight files versus the tests/pytorch/coverage baseline without them added **2,743 covered lines** in tensor/*, tensor/storage/*, tensor/utils.py, module/base.py, quantization.py, and quantized_tensor.py.
- Relative to missing_lines in the preceding MUSA `/tmp/new.json`, the batch covered **3,630 lines**, including previously uncovered tensor quantization/blockwise/MXFP8/NVFP4/grouped/base branches. This comparison is distinct from the CUDA subset delta above.
- The target code is shared across nine platforms, so these tests can benefit each platform's coverage; the per-platform results remain separate.

Compatibility techniques (test isolation only; no product-code changes):

1. Stub tex.quantize/dequantize/fp8_transpose/nvfp4_* and torch.ops.tex.* calls. Some platform FL plugins do not register dequantize/quantize/create_empty_quantized_tensor.
2. Probe and skip unsupported device float8 view/cast operations on ascend/kunlun/GCU. GCU is rejected by PLATFORM without probing to avoid aborts. Skip non-CUDA to("cuda") paths in _FromMXFP8Func/_FromNVFP4Func on musa/ascend/enflame/kunlun.
3. Replace NVFP4 RHT get_sign_from_vector with a CPU equivalent when device boolean shifts are unavailable (ascend/kunlun), and clear its LRU cache.
4. Use .cpu().item() for device scalar assertions: device uint8 reductions followed by .item() can abort on Enflame GCU.
5. Compare is_cuda against the underlying buffer's is_cuda to accommodate torch_npu transfer semantics.
6. Inject fakes for torch.distributed, fill_userbuffers_*, and tex dependencies in initialize_ub/fill_userbuffers_buffer_for_all_gather/quantize_weight/grad_output_preprocess rather than relying on real communication/device kernels.
