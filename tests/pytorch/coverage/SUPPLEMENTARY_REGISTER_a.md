# 补充覆盖登记表（SUPPLEMENTARY_REGISTER）

> 类别：**补充覆盖**（方案 v2 §7 阶段三 / §9 质量控制要求）。
> 命名约定：`tests/pytorch/coverage/test_supp_<批次>_<目标>.py`，与真实业务测试分开统计。
> 原则：真实执行被测代码；Monkey Patch 仅隔离外部依赖/硬件算子；不修改产品代码（缺陷只登记）；每条用例保留最小断言。

## 登记总览

| 文件 | 批次 | 覆盖目标模块 | 手段 | 新增覆盖行（预估） |
| --- | --- | --- | --- | --- |
| `test_supp_a_custom_recipes.py` | A | `transformer_engine/pytorch/custom_recipes/{gemm,quantization,quantization_factory_examples,quantization_recipes_base,quantization_ref_current_scaling,quantization_ref_nvfp4,utils}.py` | CPU 真实执行 + 隔离硬件算子（`torch._scaled_mm`、NPU/XPU bool 左移） | musa 实测：879/917（CUDA 实测 908/917）；相对基线净新增 ~879 行 |
| `test_supp_a_debug.py` | A | `transformer_engine/debug/**/*.py`（`pytorch/debug_quantization.py`、`pytorch/debug_state.py`、`pytorch/utils.py`、`features/*.py`、`features/utils/*.py`） | 真实初始化 nvdlfw_inspect + CPU 构造张量 + 隔离量化内核 | musa 实测：1,039/1,242（CUDA 实测 1,161/1,242）；相对基线净新增 ~948 行 |

---

## 1. `test_supp_a_custom_recipes.py`

**目标模块**：`transformer_engine/pytorch/custom_recipes/`（全部 7 个文件）

**手段**：
- 纯 PyTorch 参考实现（current-scaling、NVFP4 E2M1 打包/解包、Hadamard/RHT、padding/swizzle、工厂分发）在 **CPU 张量**上真实执行；所有期望值独立推导（独立 LUT、解析公式、手工计算）。
- `CurrentScalingQuantizerRef.qgemm` 的非空路径依赖硬件 `torch._scaled_mm`（A100 无 FP8 张量核会报错）：用 `monkeypatch.setattr(torch, "_scaled_mm", fake)` 隔离该硬件算子，fake 内部用精确的 CPU 参考 matmul，用于验证 qgemm 的缩放/bias/accumulate 分支逻辑（不替代被测的缩放与参数处理代码）。
- 无 float8 cast 能力的 torch 构建：用**能力探测**（`torch.tensor(...).to(torch.float8_e4m3fn)`）而非平台名判断，跳过需要 cast 的用例。
- `torch.where` 对 CPU float8 不支持（musa torch 2.5）的构建：用能力探测跳过 4over6 候选选择用例。

**断言依据**：
| 用例组 | 断言依据 |
| --- | --- |
| `test_roundup_div_contract` / `test_high_precision_dtypes_contains_float_family` / `test_gemm_type_and_mm_params` | 工具契约：`(x+y-1)//y`，HW 浮点 dtype 集合，枚举值 |
| `test_recipes_base_factories_exercise_all_roles` / `test_factory_examples_dispatch_matrix` | 源码 docstring 与工厂分支：`grad_output→E5M2`、weight→2D block、NVFP4 weight/input/grad 的 RHT/2D/stochastic 组合、DPA s/dp→DelayedScalingRequest、dpa_output/dpa_grad_input→current scaling/MXFP8 |
| `test_current_scaling_scale_from_amax_math` / `compute_scale` / `quantize_dequantize_contract` | 独立解析公式：`scale=fp8_max/amax`，pow2 取 `2**floor(log2(scale))`，`amax==0→scale=1`，`inf→scale=0`；`dequantize(data,scale)=data*scale` |
| `test_current_scaling_usage_flags_and_defaults` / `usage_variants_real_cast` / `pow2_quantize...` | `rowwise_usage/columnwise_usage` 组合的输出字段（data/scale/data_t/scale_t 为 None 与否）；`data_t == data.t()`；`with_amax_reduction` 缺 group 时 assert；`__getstate__` 清空 process group |
| `test_current_scaling_tensor_storage_helpers` / `save_restore_update_quantized_make_empty` / `transpose_qresult` | 属性别名 `_data/_scale_inv`；`size()` 形状重建；`update_usage` 删除/生成/异常；`prepare_for_saving/restore_from_saved` 字段往返；3D 输入展平并保留 `original_shape`；`make_empty` 形状/dtype/device 与 2D 断言；`transpose_qresult` 前置条件 assert |
| `test_current_scaling_qgemm_zero_sized_and_errors` | 零尺寸早退分支：输出 shape/dtype，K==0+bias，accumulate+out，异常断言 |
| `test_current_scaling_qgemm_nonzero_cpu_reference` | 隔离 `torch._scaled_mm` 后验证：参考 matmul 一致、`use_fast_accum` 与 split accumulator 反向、bf16 bias 传入、fp32 bias 后加、空 bias 跳过、accumulate 累加 |
| `test_nvfp4_cast_to_from_fp4x2_roundtrip` / `cast_to_e8_and_e4m3` / `high_precision_gemm_ref` | 独立 FP4 LUT；`cast_to_e8` 的 `ceil(log2)` 夹取；E4M3 乘 global_amax 夹到 ±448；addmm 矩阵乘/转置/bias/accumulate/异常 |
| `test_nvfp4_tensor_ref_storage_helpers` / `hadamard_rht_and_swizzle_helpers` / `padding_helpers` | `H@H.T = nI`（正交）；RHT 保持 norm；`_pad_tensor` 补零与 `_rm_pad_tensor` 裁剪互逆；`_recover_swizzled_scales` 的 permute 逆变换；`size()` 返回 `original_shape` |
| `test_nvfp4_constructor_and_quantize_validation` / `quantize_basic_and_4over6_variants` / `qgemm_cpu_reference` / `qgemm_pow2_scale_branches` | 构造参数校验的异常分支；基础/2D/RHT/row_scaled/4over6 的量化输出形状与字段；qgemm 与独立解包 + 分块内积 + global scale 参考值（atol/rtol 1e-3）；qgemm 的 K/N/sx/sw 校验与 accumulate/out 约束；pow2 的 uint8/float 缩放分支 |
| `test_custom_gemm_fprop_dgrad_wgrad_dispatch` / `validation_errors` / `end_to_end_with_nvfp4_ref` | 分发器对 custom 张量的 FPROP/DGRAD/WGRAD 选择、A/B 交换、3D reshape、out_dtype 解析、quantizer 回退；各字段缺失的 ValueError；端到端形状 |

**已登记产品缺陷（未修改产品代码）**：
1. `NVFP4QuantizerRef._quantize` 在 `pow_2_scales=True` 时引用未定义的 `row_input` → `UnboundLocalError`（`test_nvfp4_quantize_pow2_path_raises_defect` 按现状断言）。
2. `CurrentScalingQuantizerRef.qgemm` 零尺寸早退分支忽略传入的 `out` 参数（不写入/不校验 accumulate 语义）。
3. `NVFP4QuantizerRef.compute_scale` 空张量路径分配未初始化 `amax(1)`（结果不确定，仅断言形状/dtype）。

---

## 2. `test_supp_a_debug.py`

**目标模块**：`transformer_engine/debug/`（`features/api.py`、`_test_dummy_feature.py`、`disable_*.py`、`dump_tensors.py`、`fake_quant.py`、`per_tensor_scaling.py`、`log_tensor_stats.py`、`log_fp8_tensor_stats.py`、`log_nvfp4_tensor_stats.py`、`features/utils/{__init__,stats_buffer,stats_computation}.py`、`pytorch/{debug_quantization,debug_state,utils}.py`）

**手段**：
- 真实调用 `nvdlfw_inspect.api.initialize(config, feature_dirs=[transformer_engine/debug/features], log_dir=临时目录)` + 公共 API（`inspect_tensor`、`modify_tensor`、`step`、`end_debug`、`inspect_tensor_enabled` 等），每个用例独立临时目录与自定义 `BaseLogger` 收集器。
- 统计计算/缓冲在真实 torch 张量上运行；量化张量用 **CPU 构造**的 `Float8Tensor`（`Float8TensorStorage`）与 `NVFP4Tensor`，避免依赖各平台量化内核；`DebugQuantizer` 用真实的小型自定义 `Quantizer`（实现 `quantize_impl/update_quantized/make_empty/copy`）作为 parent。
- 只隔离外部/硬件依赖：
  - `monkeypatch.setattr(torch.cuda, "get_device_capability", ...)` 覆盖 block-scaling(Hopper) / mxfp8(Blackwell) 能力分支；
  - `monkeypatch.setattr(log_fp8_tensor_stats._get_new_quantizer, ...)` 隔离 what-if 重算的量化内核；
  - `monkeypatch.setattr(nv_storage_mod._FromNVFP4Func, "forward", ...)` 隔离 `tex.dequantize` 内核，用于 mse 统计；
  - `fake_quantize`/`per_tensor_cast` 需真实 FP8 量化内核：用能力探测（`hasattr(tex, "quantize")` + 平台环境守卫，musa/metax/ascend/kunlunxin/hygon/enflame/iluvatar/ppu 跳过，CUDA 执行，与官方 debug 测试的 skip 矩阵一致）。
- 对函数返回 python 标量/无参方法按实际契约断言；`nvdlfw_inspect` feature 模块导入依赖 `LOGGER`（需先 `initialize`），测试在会话内导入。

**断言依据**：
| 用例组 | 断言依据 |
| --- | --- |
| `test_blockwise_dynamic_range_stat_str` / `test_dynamic_range_top_bottom_helpers` / `test_compute_max_blockwise_dynamic_range_paths` / `test_compute_variance_and_std_welford` | `__str__` 命名规则；`log2(max)`/`log2(min)`；1D/2D 分块、max_over_orientations、全零块=0、3D 展平；Welford 公式手算 0.5 |
| `test_fp8_delayed_scaling_overflows_num` / `test_count_nonzero_fp8_and_nvfp4` | E4M3(448)/E5M2(57344) 阈值 × `scale_inv`；uint8 零值 {0,128}；FP4 半字节零值 {0,8} |
| `test_stats_registry_and_combinators` / `test_recipe_stats_registration_lambdas_and_combinators` | 每个 stat 的 lambda 与 combiner 对照独立计算的 min/max/sum/mean/l1/l2/var/std/cur_amax/dynamic_range；underflows/overflows 计数差与百分比；`_scale_inv` / `_rowwise_scale_inv` / `_columnwise_scale_inv` 回退与 padding 零过滤；mse=sum((x-deq)^2)/n；blockwise 注册幂等与非法 dims 断言 |
| `test_buffer_feed_log_and_reduction` / `test_buffer_duck_typed_tensor_paths` / `test_stats_buffers_registry_and_log_stats` | `_Buffer.feed/log`：空张量跳过、microbatch 合并（combinator）与 `reduce_within_microbatch=False` 保留首值、`skip_reduction` 形状、鸭子类型 `get_data_tensors`、None 张量 + aux_dict；`StatsBuffers` 幂等建缓冲、`_if_run_reduction` 迭代门控、reset 清空 |
| `test_get_reduction_params_matrix` / `test_next_enabled_iter_schedule` | weight 专属归约规则（tp_size/tp_group/开关）；`freq`/`start_step`/`end_step`/`start_end_list` 的 `(run_current, next_iter)` 调度 |
| `test_tedebug_state_lifecycle` / `test_debug_utils_quantizer_aggregation` | `initialize` 的 debug_enabled 三态与误用异常；`get_layer_count` 递增；`_reset` 清缓冲；`next_iter_when_debug_should_be_run` 取最小非 None；`any_feature_enabled` |
| `test_config_api_mapper_parsing` / `test_default_features_and_api_class` / `test_api_call_feature_compat_wrappers` / `test_api_step_and_end_debug_hooks` | `TEConfigAPIMapper` 解析 `gemms`/`gemms_struct`/`tensors`/`tensors_struct` 的匹配、剔除 `enabled`、异常；`TEDefaultFeatures` 默认返回；`TransformerEngineAPI` 的 input/output 断言、路由、多 feature 输出合并（tuple/bool、None 最小值）；`call_feature` 兼容裁剪与 postquantize 弃用告警；`step` 触发缓冲日志、`end_debug` 复位 |
| `test_disable_features_direct_and_via_api` / `test_test_dummy_feature_counters_and_inspect_only_once` | `DisableQuantizationGEMM/Layer` 的 `(False, iteration+1)` 与非法/多余配置键异常；弃用别名告警与继承关系；`TestDummyFeature` 计数器与 `inspect_only_once` |
| `test_log_tensor_stats_feature_direct` / `test_log_tensor_stats_end_to_end_via_api` / `test_log_tensor_stats_weight_from_quantized_tensor_and_fp8_rejection` | `_is_supported_stat` 与 `max_blockwise_dynamic_range` 配置校验；权重张量为 None 时从量化张量反量化；拒绝直接把 FP8/uint8 作为高精度输入；端到端标量数值与独立计算一致（min=-6, max=8, mean=13/8）；调度由 `inspect_tensor_enabled` 决定 |
| `test_log_fp8_update_aux_dict_and_inspect_tensor` / `test_log_fp8_inspect_tensor_via_api` / `test_log_fp8_tensor_stats_stat_validation` | recipe 校验矩阵（无 recipe/未知/高精度缺失/columnwise 不支持/overflows% 仅 delayed/Hopper 与 Blackwell 能力门槛/未知 stat）；`_get_recipe_name` 与 `_get_new_quantizer`；`update_aux_dict` 的 usage 切换与 what-if；underflows%=25、scale_inv=0.5、mse 与 CPU 反量化独立一致；None/非 QuantizedTensor 告警 |
| `test_log_nvfp4_tensor_stats_feature` | `check_if_stat_is_supported`；前缀 `nvfp4_`；underflows% 按打包半字节计数、mse 与隔离反量化一致；三类告警分支；未知 stat 抛错 |
| `test_dump_tensors_feature_direct_and_files` / `test_dump_tensors_via_api_and_log_directory` | 调度；hp/quantized 标志与文件内容（`torch.load` 比对）；rowwise/columnwise 不一致抛错；名称清洗；重复 dump 覆盖并写日志；`TensorLogger` 目录切换、未初始化抛错、rank_0 |
| `test_debug_quantizer_*` | 计划选择（Quantize/High Precision、无 parent/modify）、`next_debug_iter` 更新、`process_gemm_output`、`wrap_quantized_tensor`、`make_empty`、`multi_tensor_quantize`；`DebugQuantizedTensor` 的 save/restore、`update_usage` 删除与重建异常、`device`、`dequantize`、`quantize_` 断言、`update_quantized` 的 High Precision 复制 / Quantize 委托（含列优先时跳过行）路径、`noop_flag` 断言 |

**已登记产品缺陷（未修改产品代码）**：
1. `fake_quantize` 对 `MXFP8E4M3/MXFP8E5M2` 直接把格式字符串传给 `MXFP8Quantizer(fp8_dtype=...)`，而 `DType.cast` 只接受枚举/整数 → `ValueError`（用例按现状断言）。
2. `DebugQuantizer.quantize(tensor, out=...)` 调用 `update_quantized(tensor, self)` 时未显式处理 `self` 缺少量化字段的情况（对 High Precision 量化器会 `AttributeError`）。
3. `LogFp8TensorStats` 统计输出键使用配置中的原始 stat 名（无 recipe 前缀时不带前缀），文档 `fp8_delayed_scaling_underflows%` 等前缀名只在配置显式带前缀时生效。

---

## 3. 批次验证记录

见 `~/Desktop/CICD/logs/2026-12-22-supp-a/`（各平台 pytest 输出与汇总 `summary.txt`）。

| 平台 | 结果 |
| --- | --- |
| CUDA | 68 passed |
| ascend | 66 passed, 2 skipped（NPU 适配器 run_pytest.py + TORCHDYNAMO_DISABLE=1） |
| enflame / hygon / kunlunxin / metax / musa / ppu | 66 passed, 2 skipped |
| iluvatar | 未运行（堡垒机 No route to host，容器不可达，待恢复后补跑） |

覆盖率（musa，仅跑 2 个 supp 文件，相对 round 7 基线 `/tmp/new.json`）：supp-only 覆盖 1,918/2,169 行，净新增覆盖 1,827 行；CUDA supp-only 覆盖 2,069/2,159 行。
