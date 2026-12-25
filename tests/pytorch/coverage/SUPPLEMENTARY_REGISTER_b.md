# 补充覆盖登记表（SUPPLEMENTARY_REGISTER）

> 类别：**补充覆盖**（方案 v2 §7 阶段三 / §9 质量控制要求）。
> 命名约定：`tests/pytorch/coverage/test_supp_<批次>_<目标>.py`，与真实业务测试分开统计。
> 原则：真实执行被测代码；Monkey Patch 仅隔离外部依赖/硬件算子；不修改产品代码（缺陷只登记）；每条用例保留最小断言。

## 登记总览

| 文件 | 批次 | 覆盖目标模块 | 手段 | 新增覆盖行（预估） |
| --- | --- | --- | --- | --- |
| `test_supp_a_custom_recipes.py` | A | `transformer_engine/pytorch/custom_recipes/*.py` | CPU 真实执行 + 隔离硬件算子 | ~900 |
| `test_supp_a_debug.py` | A | `transformer_engine/debug/**/*.py` | 真实初始化 nvdlfw_inspect + CPU 张量 + 隔离量化内核 | ~1,000 |
| `test_supp_b_ops_basic.py` | B | `pytorch/ops/{op,fuser,sequential,linear,_common}.py` + `pytorch/ops/basic/*.py` | 设备张量真实执行 + 「仅隔离通信/硬件查询」monkeypatch | ~1,500 |
| `test_supp_b_ops_fused.py` | B | `pytorch/ops/fused/*.py` + `pytorch/ops/basic/grouped_linear.py` + `pytorch/ops/fused/grouped_mlp.py` | 融合模式匹配真实执行 + fake tex/通信 stub + 能力探测 skip | ~1,600 |
| `test_supp_b_plugin_flagos.py` | B | `plugin/core/backends/flagos/**` + `plugin/core/ops.py` + `plugin/core/{manager,registry}.py` + `plugin/core/backends/fa_utils.py` | 转发层记录桩 + 真实 flag_gems 内核 + 纯 Python manager/registry | ~1,200 |
| `test_supp_b_plugin_reference.py` | B | `plugin/core/backends/reference/**` + `plugin/core/backends/vendor/compat.py` | 参考实现真实执行（SDPA/纯 torch）+ 子进程能力探测 | ~900 |
| `test_supp_b_plugin_core.py` | B | `plugin/core/{registry,manager,policy,logger_manager,types,builtin_ops}.py` + `plugin/core/triton_dispatch/**` | 纯 Python 真实对象 + 小型算子桩 | ~700 |

---

## 1. `test_supp_b_ops_basic.py`

**目标模块**：`transformer_engine/pytorch/ops/{op,fuser,sequential,linear,_common}.py` 与 `ops/basic/*.py`
（`activation.py`、`layer_norm.py`、`rmsnorm.py`、`bias.py`、`basic_linear.py`、`dropout.py`、
`l2normalization.py`、`identity.py`、`constant_scale.py`、`reshape.py`、`add_extra_input.py`、
`make_extra_output.py`、`quantize.py`、`swiglu.py`、`all_reduce.py`、`all_gather.py`、`reduce_scatter.py`）

**手段**：
- 设备张量（`te_device_type()`）上真实执行全部 basic op 的 forward/backward、`OperationContext`、
  `OperationFuser`（fusion 注册/清理、缓存、extra input 错误）、`Sequential` 容器全部方法、
  `Linear` 融合算子（state_dict/TP 组合）、`Bias`/`LayerNorm`/`RMSNorm` 的参数与 ONNX 导出分支。
- 仅隔离外部依赖：
  - `torch.distributed.get_world_size/all_reduce/reduce_scatter_tensor/is_initialized` 用于 TP/通信分支；
  - `ops.basic.basic_linear` 内 `gather_along_first_dim/reduce_scatter_along_first_dim`（记录桩）；
  - `ops.basic.l2normalization` 构造期 JIT warmup 的 `set_jit_fusion_options/warmup_*` 与 `torch.cuda.is_available`；
  - `tex.bgrad_quantize` 用 monkeypatch 注入假实现（Bias 反向量化分支）；
  - `FP8GlobalStateManager.is_fp8_enabled/get_fp8_recipe/is_fp8_available` 与 `quantization.check_fp8_support`
    用于 FP8 recipe-state/extra-state 编排分支（不涉及 FP8 计算内核）；
  - `_FakeQuantizer`（duck-typed）用于 BasicLinear 量化编排分支。
- 能力探测：`float64` 被设备构建静默降为 float32 时 skip 不支持 dtype 用例；
  `NVFP4Quantizer` 构造失败（ascend/kunlun 缺位运算 kernel）时跳过 nvfp4 recipe 分支。

**断言依据**：独立参考计算（`x @ W.T`、`F.layer_norm`、`torch.rsqrt` 解析公式、`torch.softmax`）、
输入输出形状/dtype、异常类型与消息、状态转移（`ctx.quantize_backward`、`_fp8_metas` 键与
amax_history 长度、optimizer state）。

**已登记产品缺陷（未修改产品代码）**：
1. `ops/basic/layer_norm.py::LayerNorm.op_onnx_forward` 把 `normalized_shape` 硬编码为
   `input_.shape[-1:]`，多维 `normalized_shape` 在严格 torch 构建上 `F.layer_norm` 抛形状错。
2. `ops/linear.py::Linear(bias=False)._load_from_state_dict` 向共享 `state_dict` 插入 `bias=None`，
   导致 `load_state_dict` 报 `Unexpected key(s) ... "bias"`（用例按现状断言）。

---

## 2. `test_supp_b_ops_fused.py`

**目标模块**：`transformer_engine/pytorch/ops/fused/*.py`（`forward_linear_bias_activation`、
`forward_linear_bias_add`、`forward_linear_scale_add`、`backward_linear_add`、`backward_linear_scale`、
`backward_activation_bias`、`backward_add_rmsnorm`、`userbuffers_forward_linear`、
`userbuffers_backward_linear`、`grouped_mlp`）、`ops/basic/grouped_linear.py`

**手段**：
- 各 `fuse_forward_ops/fuse_backward_ops/fuse_grouped_mlp_ops` 模式匹配分支真实执行（含
  row-TP/bias 缺失/非 in-place/非 contiguous/fp32 权重/cuDNN FE 版本门槛等否定分支），
  以及通过 `Sequential` 真实前反向触发融合路径。
- Userbuffers：构造/fuse 守卫/`_functional_forward(_backward)` 校验分支真实执行；
  `get_ub`/`fill_userbuffers_buffer_for_all_gather`/`general_gemm` 用记录型/最小 stub 隔离
  Userbuffers 通信与 GEMM 硬件入口（仅 stub 外部依赖）。
- `GroupedLinear`：真实前反向（fp32/bf16、scale_bias、delay_wgrad、main_grad 累积、
  single_grouped_weight/bias、pre_first_fuser_forward 一致性错误矩阵、recipe state、
  graph-safe 路径判定、grouped bias/weight 准备）。使用较大维度（>=16）以适配
  ppu/flag_gems 的 GEMM 形状约束；能力探测（前向+反向小组测试）不可用（enflame GCU
  无法编译 grouped-dbias Triton 内核 64-bit 算子、hygon 缺 `splits_to_offsets` 等）时 skip。
- `grouped_mlp`：纯 Python 辅助函数（cuDNN FE 版本、`validate_grouped_mlp_dims`、
  `is_glu_activation`、fuse 模式与 recipe 门槛、`_nvfp4_amax`、`_pack_grouped_linear_bias_for_cudnn`、
  `_compute_grad_params` 编排、`fuse_ops`/`fuse_srelu_ops`）；`tex.group_quantize` 等 SM100 专属
  API 用 recording `_FakeTex` 隔离；`NVFP4Quantizer` 构造失败时 skip。

**断言依据**：融合前后独立参考值（`x @ W.T + b`、`torch.relu(x @ W.T)*2+e`）、
融合算子类型与 `_op_idxs` 索引、异常/消息、`GroupedLinear` 输出与梯度形状/数值。

**已登记产品观察**：
- `ForwardLinearBiasAdd`/`BackwardLinearAdd` 的 in-place extra input 视图在部分布局下非 contiguous，
  `general_gemm` 抛 `Output tensor is not contiguous`（用例规避为 no-grad 形态并登记）。
- `grouped_mlp` 的 CuTeGEMM 融合依赖 SM100 cuDNN/CuTe API（镜像未提供），`is_supported()` 为 False，
  用例以 monkeypatch 包装器覆盖 `fuse_ops`/`fuse_srelu_ops` 分派与 `_FakeTex` 覆盖 quantize 分派。

---

## 3. `test_supp_b_plugin_flagos.py`

**目标模块**：`transformer_engine/plugin/core/backends/flagos/**`（`flagos.py`、`register_ops.py`、
`impl/{gemm,multi_tensor,normalization,rmsnorm,softmax,fused_adam}.py`、
`impl/trition/fused_rope.py`、`attention/dot_product_attention/backends.py`）、
`plugin/core/backends/fa_utils.py`、`plugin/core/ops.py` 部分、`plugin/core/{manager,registry}.py`

**手段**：
- `FlagOSBackend` 转发方法：用 `monkeypatch.setattr(flagos_module, "*_fl", recorder)` 把
  impl 函数替换为记录桩，只验证转发参数编排（不替代被测转发逻辑）。
- `flagos impl` 用设备张量真实执行 flag_gems 内核（gemm/grouped_gemm/softmax/layernorm/rmsnorm/
  multi_tensor/fused_adam/rope/FlashAttentionFL 前向）。启动时一次性能力探测（`flag_gems.add`
  及所需 op；Ascend(npupatch)/Enflame GCU/kunlun 等不适配的 Triton 内核 → skip）。
- `fa_utils`：mask/`get_cp_info` 纯计算；集合通信用 monkeypatch `torch.distributed` 模拟。
- `TEFLModule`/`OpManager`/`OpRegistry`：真实对象 + 小型算子桩（`ensure_initialized` 替换为 noop）。

**断言依据**：转发参数位置/值、独立 torch 参考（`flag_gems.mm` 数值、softmax 解析、
layer_norm/rmsnorm 解析公式、RoPE 正交旋转 roundtrip（half 频率复制）、adam 一次更新公式）、
异常/消息、`OpManager` 缓存与策略（strict/fallback/per-op order/vendor 过滤）行为。

**已登记产品缺陷/平台限制**：
- 各 vendor tefl 模块缺 `bgrad_quantize` / `fused_amax_and_scale_update_after_reduction` 等 op（hygon/ppu/kunlun/ascend）。
- Ascend npu_patch 下 Triton 报 "2 active drivers"，flag_gems 内核不可执行（CI 同样现象）。
- kunlun `fused_adam_param_remainder` 的 uint16/bfloat16 视图路径抛 `[NOT IMPLEMENTED]`。

---

## 4. `test_supp_b_plugin_reference.py`

**目标模块**：`transformer_engine/plugin/core/backends/reference/**`（`reference.py`、
`register_ops.py`、`flash_attention.py`、`impl/{activation,gemm,softmax,dropout,normalization,
rmsnorm,context_parallel,optimizer}.py`）、`plugin/core/backends/vendor/compat.py`

**手段**：
- 参考后端全部纯 PyTorch 实现真实执行（activation 全部变体、GELU/GEMM 融合/归约、软最大化、
  dropout、layernorm/rmsnorm、optimizer 全套、THD 转换、context-parallel 索引校验）。
- `FlashAttentionTorch` 真实 SDPA 执行（sbhd/bshd/bhsd/thd/cu_seqlens/掩码/window/GQA）；
  CP 分支用 monkeypatch `torch.distributed` 与 `all_gather_along_seq` 模拟。
- `compat.VendorTECompat` 用记录型 fake extension 验证 ABI 回退逻辑（外部扩展隔离）。
- float8 cast 在子进程探测，避免 enflame GCU 等平台 abort 进程。

**断言依据**：独立解析/参考公式（`F.gelu`、解析层规范、倒序累积、softmax 数值）、
异常类型与消息、`_legacy_arguments` 精确元组、形状/别名（`is`）关系。

**已登记产品缺陷**：
1. `dropout_fwd_torch(prob==0.0, out=...)` 忽略 `out` 返回 clone；`dropout_bwd_torch(prob==0.0, grad_input=...)` 同样忽略 `grad_input`。
2. `ReferenceBackend.multi_tensor_sgd` 转发 11 参数到 8 参数 `multi_tensor_sgd_torch` → `TypeError`。
3. `ops/basic/layer_norm.py` onnx 路径（见上）。

---

## 5. `test_supp_b_plugin_core.py`

**目标模块**：`transformer_engine/plugin/core/{registry,manager,policy,logger_manager,types,
builtin_ops}.py`、`plugin/core/triton_dispatch/{entry,hook,manifest,__init__}.py`

**手段**：
- 纯 Python 真实对象（`OpRegistry`、`OpManager`、`SelectionPolicy`、`LoggerManager`、
  `TritonDispatchFinder`/`Loader`）驱动分支；算子用小型 lambda/桩；
  `OpManager.ensure_initialized` 在隔离测试中替换为 noop，另有一例真实走 builtin 注册。
- triton_dispatch 用真实 `make_entry`/`remember_natives`/`forget_natives` + monkeypatch
  全局默认 manager 与 `_build_replacements`（loader 测试）。

**断言依据**：注册/查询/快照生成与 generation 计数、重复注册异常、策略优先级/strict/per-op/
vendor 过滤、回退与缓存命中路径、日志 once 语义、entry 快速路径与重新注册、
manifest 一致性错误消息、异常类型。

---

## 备注

- 所有测试均通过 `te_device_type()` 获取设备，无 `device="cuda"` 硬编码；
  `PLATFORM` 相关跳过通过能力探测或 `Te_device_type` 完成。
- 平台能力差异（缺 op、无 Triton 内核、无 FP8/NVFP4 支持、int64 不支持等）一律
  以 `pytest.skip` 处理，不计为失败。
- 批次 B 验证记录见 `/Users/meicheng/Desktop/CICD/logs/2026-12-22-supp-b/`。
- 批次 B 实测（CUDA te-preview，子集口径 `tests/pytorch/coverage` + `tests/plugin/coverage`）：
  - before（排除 `test_supp_b_*.py`）：17,703 / 32,053 = 55.23%
  - after（加入 5 个 `test_supp_b_*.py`）：21,006 / 32,053 = 65.54%
  - 净新增覆盖 **+3,303 行**（+10.31pp）
- 9 平台验证：cuda / musa / ppu / ascend / hygon / metax / kunlunxin / enflame 8 平台全绿
  （0 failed；各平台 skip 均为能力探测，见 summary.txt）；iluvatar 容器 SSH 不可达，未验证。
- 用例总数：195 collected（cuda: 194 passed + 1 skipped）。
