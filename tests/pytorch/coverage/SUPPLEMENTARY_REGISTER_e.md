# Supplementary Coverage Register: Batch E (`test_supp_e_*.py`)

> Category: **supplementary coverage** (plan v2, phase three in section 7 and quality requirements in section 9).
> Naming convention: `tests/pytorch/coverage/test_supp_e_<target>.py`.
> Principles: execute the Python logic under test; use monkeypatch to isolate dependencies such as device queries, tex extensions, torch.distributed, and torch.cuda.stream/current_device; leave product code unchanged.

## Batch E overview

Paths are relative to `transformer_engine/`.

| File | Test count | Target modules and branches | Method | Recorded Enflame coverage | Status |
| --- | ---: | --- | --- | --- | --- |
| `test_supp_e_attention_branches.py` | 22 | pytorch/attention/dot_product_attention/utils.py: real get_attention_backend (dpa_utils._original_get_attention_backend), including compute capability/dtype; FlashAttention v2/v3/v4 version, size, and validation; FP8 recipe matrix (DS/CS/MXFP8/Block/NVFP4, local_recipes/fp8_mha); num_splits/return_max_logit/score_mod; KV cache/paging; MLA head dimensions; softmax type; context-parallel filters; mask/sliding window/ALiBi/bias; FusedAttention backend queries/determinism filters; missing flash-attn warning; get_qkv_format/maybe_contiguous/_get_supported_versions/get_attention_quantizers/print_quantizers/transpose_to_bhsd_htd_pytorch; mxfp8_quantize_fast_path empty/invalid-format/bshd paths | Real execution; patched get_device_compute_capability/get_cudnn_version, FlashAttentionUtils version flags, dpa_utils.tex.get_fused_attn_backend, torch.cuda.current_device, dpa_utils.dist.is_initialized | utils.py: 385 → 646 covered lines, running this file alone | Registered supplementary coverage |
| `test_supp_e_context_parallel_branches.py` | 15 | pytorch/attention/dot_product_attention/context_parallel.py: get_bsh_dims; get_kv_seq_info_after_all_gather (None/explicit window/negative left); reorder_seq_chunks_for_a2a_before_attn/after_attn; reorder_seq_chunks_before_a2a_after_attn_thd/after_a2a_before_attn_thd; _get_cu_seqlens_info_with_cp cache; flash_attn_p2p_communicate (batched/unbatched, odd/even ranks); flash_attn_a2a_communicate (input names/THD cu_seqlens validation, bshd/thd before/after, three QKV tensors); attn_forward_func_with_cp argument validation | Real CPU tensor execution; patched torch.distributed P2POp/batch_isend_irecv/isend/irecv/all_to_all_single, torch.cuda.stream/current_stream, cp.dist_group_type | context_parallel.py: 132 → 216 covered lines, running this file alone | Registered supplementary coverage |

## Historical batch E validation (2026-12-23)

These are the original recorded results; this translation does not constitute a new validation run.

| Platform | Host / container | Result |
| --- | --- | --- |
| CUDA | baai-yumiao-3d42 / te-preview | test_supp_e_attention_branches.py: 22 passed; test_supp_e_context_parallel_branches.py: 15 passed |
| enflame | cm-enflame-s60 / te-enflame-verify | 22 passed; 15 passed; both with zero skips and zero failures |

Notes:

- Enflame measurement used COVERAGE_PROCESS_START for startup coverage collection and ran only these two files:
  - pytorch/attention/dot_product_attention/utils.py: 385 → 646 (+261 lines), mainly real get_attention_backend branches.
  - pytorch/attention/dot_product_attention/context_parallel.py: 132 → 216 (+84 lines).
- The tests target code shared by nine platforms and can benefit CUDA and other platforms. The table above records validation only on CUDA and Enflame.
- Compatibility: no hardcoded device="cuda"; attn_forward_func_with_cp validation uses CPU tensors and replaces dist_group_type/objects without starting communication; these tests do not depend on FP8/device kernels.
