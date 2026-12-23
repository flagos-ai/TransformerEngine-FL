# 补充覆盖登记表 · 批次 E（`test_supp_e_*.py`）

> 类别：**补充覆盖**（方案 v2 §7 阶段三 / §9 质量控制要求）。
> 命名约定：`tests/pytorch/coverage/test_supp_e_<目标>.py`。
> 原则：真实执行被测 Python 逻辑；monkeypatch 仅隔离外部依赖（设备查询、`tex` 扩展、`torch.distributed`、`torch.cuda.stream/current_device` 等），不改产品代码。

## 批次 E 总览

| 文件 | 用例数 | 覆盖目标模块 | 手段 | 新增覆盖（enflame 实测） | 状态 |
| --- | ---: | --- | --- | ---: | --- |
| `test_supp_e_attention_branches.py` | 22 | `pytorch/attention/dot_product_attention/utils.py`：真实 `get_attention_backend`（`dpa_utils._original_get_attention_backend`，覆盖 compute capability、dtype、FlashAttention v2/v3/v4 版本/尺寸/校验、FP8 recipe 矩阵（DS/CS/MXFP8/Block/NVFP4 + local_recipes/fp8_mha）、num_splits、return_max_logit、score_mod、KV cache / paged、MLA head dim、softmax type、context parallel 各过滤分支、mask/sliding window/ALiBi/bias、FusedAttention 后端查询与确定性过滤、缺失 flash-attn 告警路径）、`get_qkv_format`、`maybe_contiguous`、`_get_supported_versions`、`get_attention_quantizers`、`print_quantizers`、`transpose_to_bhsd_htd_pytorch`、`mxfp8_quantize_fast_path` 空输入/非法格式/bshd 路径 | 真实执行 + monkeypatch（`get_device_compute_capability`、`get_cudnn_version`、`FlashAttentionUtils` 版本标志、`dpa_utils.tex.get_fused_attn_backend`、`torch.cuda.current_device`、`dpa_utils.dist.is_initialized`） | utils.py 385 → 646 行（单独运行本文件） | 注册（补充覆盖） |
| `test_supp_e_context_parallel_branches.py` | 15 | `pytorch/attention/dot_product_attention/context_parallel.py`：`get_bsh_dims`、`get_kv_seq_info_after_all_gather`（window None/显式窗口/负 left）、`reorder_seq_chunks_for_a2a_before_attn` / `reorder_seq_chunks_for_a2a_after_attn`、`reorder_seq_chunks_before_a2a_after_attn_thd` / `reorder_seq_chunks_after_a2a_before_attn_thd`、`_get_cu_seqlens_info_with_cp` 缓存、`flash_attn_p2p_communicate`（batch/非 batch、奇偶 rank）、`flash_attn_a2a_communicate`（输入名/THD cu_seqlens 校验、bshd/thd before/after、qkv 三张量）、`attn_forward_func_with_cp` 的参数校验分支 | 纯张量（CPU）真实执行 + monkeypatch（`torch.distributed` P2POp/batch_isend_irecv/isend/irecv/all_to_all_single、`torch.cuda.stream/current_stream`、`cp.dist_group_type`） | context_parallel.py 132 → 216 行（单独运行本文件） | 注册（补充覆盖） |

## 批次 E 验证结果（2026-12-23）

| 平台 | 容器 | 结果 |
| --- | --- | --- |
| CUDA | `baai-yumiao-3d42` / `te-preview` | `test_supp_e_attention_branches.py` 22 passed；`test_supp_e_context_parallel_branches.py` 15 passed |
| enflame | `cm-enflame-s60` / `te-enflame-verify` | 22 passed；15 passed（均 0 skip / 0 fail） |

说明：
- 在 enflame 上（用 `COVERAGE_PROCESS_START` 启动期采集测量，仅跑这两个文件）：
  - `pytorch/attention/dot_product_attention/utils.py`：385 → 646（+261 行，主要来自 `get_attention_backend` 的真实分支）
  - `pytorch/attention/dot_product_attention/context_parallel.py`：132 → 216（+84 行）
- 新增测试对 9 平台共享，CUDA 与其他平台同步受益。
- 平台兼容性：不使用 `device="cuda"` 硬编码；`attn_forward_func_with_cp` 校验测试用 CPU 张量并替换 `dist_group_type`/对象，不启动通信；无 FP8/设备内核依赖。
