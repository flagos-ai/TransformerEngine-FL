# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】custom_recipes 纯 Python 参考实现。

目标模块：
    transformer_engine/pytorch/custom_recipes/*.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 直接真实执行 reference 实现（current-scaling / NVFP4 / custom_gemm /
      工厂函数 / 小工具）。
    * 计算默认在 CPU 张量上执行（纯 PyTorch 算子），避开各平台设备算子差异
      （musa 无 torch.frexp / uint8 floor-div，enflame 等无 float8 cast）；
      需要 float8 cast 的用例在无该能力的平台 skip。
    * ``CurrentScalingQuantizerRef.qgemm`` 的非空分支依赖硬件 ``torch._scaled_mm``，
      本文件用等价的 CPU 参考 matmul 隔离该硬件算子，仅验证其缩放/bias/
      accumulate 逻辑。
    * 产品缺陷（设计缺陷不修复，仅按现状断言并在 register 登记）：
      - NVFP4QuantizerRef pow_2_scales 路径引用未定义变量 row_input
        （UnboundLocalError），用例断言现状抛出。
"""

import os
import pickle

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.pytorch.custom_recipes import quantization
from transformer_engine.pytorch.custom_recipes import quantization_factory_examples as examples
from transformer_engine.pytorch.custom_recipes import quantization_recipes_base as recipes_base
from transformer_engine.pytorch.custom_recipes import quantization_ref_current_scaling as cs_ref
from transformer_engine.pytorch.custom_recipes import quantization_ref_nvfp4 as nvfp4_ref
from transformer_engine.pytorch.custom_recipes import utils as recipe_utils
from transformer_engine.pytorch.custom_recipes.gemm import custom_gemm
from transformer_engine.pytorch.quantization import DelayedScalingRequest, QuantizerRole
from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage

_PLATFORM = (os.environ.get("PLATFORM", "") + " " + str(te_device_type())).lower()


def _cpu_float8_cast_ok():
    try:
        torch.tensor([1.0], dtype=torch.float32).to(torch.float8_e4m3fn)
        return True
    except Exception:
        return False


# All reference code runs on CPU tensors; capability probe (not platform names).
requires_float8_cast = pytest.mark.skipif(
    not _cpu_float8_cast_ok(),
    reason="torch build lacks CPU float8 cast; reference cast path skipped",
)


def _nvfp4_ctor_ok():
    try:
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

        NVFP4Quantizer()
        return True
    except Exception:
        return False


_NVFP4_CTOR_OK = _nvfp4_ctor_ok()


@pytest.fixture
def nvfp4_rht_safe(monkeypatch):
    """Isolate device bool-shift in RHT matrix init on NPU/XPU torch builds.

    NVFP4Quantizer.__init__ builds Hadamard / sign-mask constants with
    `(v == -1) << i` on a device tensor; torch_npu / torch_xmlir reject bool
    left-shift. Those constants are unrelated to the role-dispatch logic
    under test, so substitute CPU-equivalent constants when the constructor
    probe fails.
    """
    if not _NVFP4_CTOR_OK:
        import transformer_engine.pytorch.tensor.nvfp4_tensor as nv_mod

        monkeypatch.setattr(nv_mod, "get_random_sign_mask_for_rht", lambda *a, **k: 0)
        monkeypatch.setattr(nv_mod, "get_rht_matrix", lambda *a, **k: torch.zeros(16, 16))
    yield


def _float8_cpu_where_supported():
    try:
        a = torch.zeros(2, dtype=torch.float8_e4m3fn)
        torch.where(torch.tensor([True, False]), a, a)
        return True
    except Exception:
        return False


_HAS_FLOAT8_WHERE = _float8_cpu_where_supported()
requires_device = lambda plat: pytest.mark.skipif(
    plat in _PLATFORM,
    reason=f"device-specific operator unavailable on {plat}",
)

# FP4 E2M1 decoded values, indexed by 4-bit code (independent lookup table).
_FP4_LUT = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _unpack_fp4x2(packed):
    """Independent decoder: packed uint8 [rows, cols] -> float32 [rows, 2*cols]."""
    lo = (packed & 0x0F).to(torch.long)
    hi = ((packed >> 4) & 0x0F).to(torch.long)
    lut = torch.tensor(_FP4_LUT, dtype=torch.float32)
    out = torch.empty(packed.shape[0], packed.shape[1] * 2, dtype=torch.float32)
    out[:, ::2] = lut[lo]
    out[:, 1::2] = lut[hi]
    return out


# ===========================================================================
# utils.py / quantization.py
# ===========================================================================


def test_roundup_div_contract():
    assert recipe_utils.roundup_div(0, 4) == 0
    assert recipe_utils.roundup_div(4, 4) == 1
    assert recipe_utils.roundup_div(5, 4) == 2
    assert recipe_utils.roundup_div(9, 4) == 3
    with pytest.raises(AssertionError):
        recipe_utils.roundup_div(-1, 2)
    with pytest.raises(AssertionError):
        recipe_utils.roundup_div(3, 0)


def test_high_precision_dtypes_contains_float_family():
    assert torch.float32 in recipe_utils.HIGH_PRECISION_FLOAT_DTYPES
    assert torch.float16 in recipe_utils.HIGH_PRECISION_FLOAT_DTYPES
    assert torch.bfloat16 in recipe_utils.HIGH_PRECISION_FLOAT_DTYPES
    assert recipe_utils.Fp4Formats.E2M1.value == "e2m1"


def test_gemm_type_and_mm_params():
    assert quantization.GEMMType.FPROP.value == "fprop"
    assert quantization.GEMMType.DGRAD.value == "dgrad"
    assert quantization.GEMMType.WGRAD.value == "wgrad"
    defaults = quantization.MMParams()
    assert defaults.out_dtype is None
    assert defaults.use_split_accumulator is True
    custom = quantization.MMParams(out_dtype=torch.bfloat16, use_split_accumulator=False)
    assert custom.out_dtype == torch.bfloat16
    assert custom.use_split_accumulator is False


# ===========================================================================
# Factory tables (quantization_recipes_base + quantization_factory_examples)
# ===========================================================================


def test_recipes_base_factories_exercise_all_roles(nvfp4_rht_safe):
    from transformer_engine.pytorch.constants import DType
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    # delayed scaling -> request object
    assert isinstance(recipes_base.delayed_scaling_quantizer_factory(None), DelayedScalingRequest)
    assert isinstance(
        recipes_base.delayed_scaling_quantizer_factory(
            QuantizerRole(module_type="linear", tensor_type="input")
        ),
        DelayedScalingRequest,
    )

    # current scaling: backward grad_output -> E5M2, forward/None -> E4M3
    fwd = recipes_base.current_scaling_quantizer_factory(
        QuantizerRole(module_type="linear", tensor_type="input")
    )
    bwd = recipes_base.current_scaling_quantizer_factory(
        QuantizerRole(module_type="linear", tensor_type="grad_output")
    )
    none_role = recipes_base.current_scaling_quantizer_factory(None)
    assert isinstance(fwd, Float8CurrentScalingQuantizer)
    assert fwd.dtype == DType.kFloat8E4M3
    assert bwd.dtype == DType.kFloat8E5M2
    assert none_role.dtype == DType.kFloat8E4M3
    assert fwd.force_pow_2_scales is False
    assert fwd.amax_epsilon == 0.0

    # mxfp8
    mx = recipes_base.mxfp8_quantizer_factory(None)
    assert isinstance(mx, MXFP8Quantizer)
    assert mx.dtype == DType.kFloat8E4M3

    # block scaling: weights (linear & grouped_linear) -> 2D, others -> 1D
    w_linear = QuantizerRole(module_type="linear", tensor_type="weight")
    w_grouped = QuantizerRole(module_type="grouped_linear", tensor_type="weight")
    w_other = QuantizerRole(module_type="dpa", tensor_type="weight")
    x_linear = QuantizerRole(module_type="linear", tensor_type="input")
    b_linear = recipes_base.float8_block_scaling_quantizer_factory(w_linear)
    b_grouped = recipes_base.float8_block_scaling_quantizer_factory(w_grouped)
    b_other = recipes_base.float8_block_scaling_quantizer_factory(w_other)
    b_input = recipes_base.float8_block_scaling_quantizer_factory(x_linear)
    b_none = recipes_base.float8_block_scaling_quantizer_factory(None)
    assert all(isinstance(q, Float8BlockQuantizer) for q in (b_linear, b_grouped, b_other))
    assert b_linear.block_scaling_dim == 2
    assert b_grouped.block_scaling_dim == 2
    assert b_other.block_scaling_dim == 1
    assert b_input.block_scaling_dim == 1
    assert b_none.block_scaling_dim == 1
    assert b_linear.force_pow_2_scales is True
    assert b_linear.amax_epsilon == 0.0

    # nvfp4: weight / grad_output are specific; input + unknown roles share defaults
    w_role = QuantizerRole(module_type="linear", tensor_type="weight")
    g_role = QuantizerRole(module_type="linear", tensor_type="grad_output")
    i_role = QuantizerRole(module_type="linear", tensor_type="input")
    gw_role = QuantizerRole(module_type="grouped_linear", tensor_type="weight")
    for role, is_weight, is_grad in (
        (w_role, True, False),
        (gw_role, True, False),
        (g_role, False, True),
        (i_role, False, False),
        (None, False, False),
    ):
        q = recipes_base.nvfp4_quantizer_factory(role)
        assert isinstance(q, NVFP4Quantizer)
        assert q.dtype == DType.kFloat4E2M1
        if is_weight:
            assert q.with_rht is False
            assert q.with_post_rht_amax is False
            assert q.with_2d_quantization is True
            assert q.stochastic_rounding is False
        elif is_grad:
            assert q.with_rht is True
            assert q.with_post_rht_amax is True
            assert q.with_2d_quantization is False
            assert q.stochastic_rounding is True
        else:
            assert q.with_rht is True
            assert q.with_post_rht_amax is True
            assert q.with_2d_quantization is False
            assert q.stochastic_rounding is False
        assert isinstance(q.rht_matrix_random_sign_mask_t, int)


def test_factory_examples_dispatch_matrix(nvfp4_rht_safe):
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
    from transformer_engine.pytorch.constants import DType

    gl = QuantizerRole(module_type="grouped_linear", tensor_type="weight")
    lin_w = QuantizerRole(module_type="linear", tensor_type="weight")
    lin_g = QuantizerRole(module_type="linear", tensor_type="grad_output")
    lin_i = QuantizerRole(module_type="linear", tensor_type="input")
    grouped_w = QuantizerRole(module_type="grouped_linear", tensor_type="weight")

    # nvfp4_linear_mxfp8_grouped_linear_factory
    assert isinstance(examples.nvfp4_linear_mxfp8_grouped_linear_factory(gl), MXFP8Quantizer)
    for role in (lin_w, lin_g, lin_i, None):
        assert isinstance(examples.nvfp4_linear_mxfp8_grouped_linear_factory(role), NVFP4Quantizer)
    # _make_nvfp4_quantizer only treats module_type == "linear" as linear
    assert (
        examples.nvfp4_linear_mxfp8_grouped_linear_factory(
            QuantizerRole(module_type="grouped_linear", tensor_type="weight")
        ).__class__.__name__
        == "MXFP8Quantizer"
    )
    nv_w = examples._make_nvfp4_quantizer(lin_w)
    nv_g = examples._make_nvfp4_quantizer(lin_g)
    nv_i = examples._make_nvfp4_quantizer(lin_i)
    assert nv_w.with_2d_quantization and not nv_w.with_rht
    assert nv_g.stochastic_rounding and nv_g.with_rht
    assert not nv_i.stochastic_rounding and nv_i.with_rht
    assert nv_i.dtype == DType.kFloat4E2M1
    assert examples._make_mxfp8_quantizer().dtype == DType.kFloat8E4M3

    # nvfp4_linear_fp8_dpa_factory
    for tt in ("s", "dp"):
        assert isinstance(
            examples.nvfp4_linear_fp8_dpa_factory(QuantizerRole(module_type="dpa", tensor_type=tt)),
            DelayedScalingRequest,
        )
    for tt in ("qkv", "o", "do", "dqkv"):
        q = examples.nvfp4_linear_fp8_dpa_factory(QuantizerRole(module_type="dpa", tensor_type=tt))
        assert isinstance(q, Float8CurrentScalingQuantizer)
        assert q.dtype == DType.kFloat8E4M3
    for name in ("layer.dpa_output", "layer.dpa_grad_input"):
        q = examples.nvfp4_linear_fp8_dpa_factory(QuantizerRole(name=name))
        assert isinstance(q, Float8CurrentScalingQuantizer)
        assert q.dtype == DType.kFloat8E4M3
    assert isinstance(examples.nvfp4_linear_fp8_dpa_factory(lin_w), NVFP4Quantizer)
    assert isinstance(examples.nvfp4_linear_fp8_dpa_factory(None), NVFP4Quantizer)
    # non-boundary hint roles fall through to NVFP4
    assert isinstance(
        examples.nvfp4_linear_fp8_dpa_factory(QuantizerRole(name="layer.other")),
        NVFP4Quantizer,
    )
    # dpa with an unknown tensor type is still "is_dpa" -> current scaling
    assert isinstance(
        examples.nvfp4_linear_fp8_dpa_factory(QuantizerRole(module_type="dpa", tensor_type="x")),
        Float8CurrentScalingQuantizer,
    )

    # nvfp4_linear_mxfp8_dpa_factory
    assert isinstance(
        examples.nvfp4_linear_mxfp8_dpa_factory(
            QuantizerRole(module_type="dpa", tensor_type="qkv")
        ),
        MXFP8Quantizer,
    )
    for name in ("layer.dpa_output", "layer.dpa_grad_input"):
        assert isinstance(
            examples.nvfp4_linear_mxfp8_dpa_factory(QuantizerRole(name=name)), MXFP8Quantizer
        )
    assert isinstance(examples.nvfp4_linear_mxfp8_dpa_factory(lin_w), NVFP4Quantizer)
    assert isinstance(examples.nvfp4_linear_mxfp8_dpa_factory(None), NVFP4Quantizer)


# ===========================================================================
# CurrentScaling reference implementation
# ===========================================================================


def test_current_scaling_scale_from_amax_math():
    quant_dtype = torch.float8_e4m3fn
    fp8_max = torch.finfo(quant_dtype).max  # 448.0
    # basic
    amax = torch.tensor([4.0], dtype=torch.float32)
    scale, scale_inv, out_amax = cs_ref._scale_from_amax_tensor(
        torch.float32, amax=amax, quant_dtype=quant_dtype, eps=0.0, pow_2_scales=False
    )
    torch.testing.assert_close(scale, torch.tensor([fp8_max / 4.0]))
    torch.testing.assert_close(scale_inv, torch.tensor([4.0 / fp8_max]))
    torch.testing.assert_close(out_amax, amax)
    # eps clamp lifts a tiny amax
    tiny = torch.tensor([1e-12], dtype=torch.float32)
    s_eps, _, clamped_amax = cs_ref._scale_from_amax_tensor(
        torch.float32, amax=tiny, quant_dtype=quant_dtype, eps=1e-3, pow_2_scales=False
    )
    torch.testing.assert_close(clamped_amax, torch.tensor([1e-3]))
    torch.testing.assert_close(s_eps, torch.tensor([fp8_max / 1e-3]))
    # amax == 0 -> scale 1.0
    s_zero, inv_zero, _ = cs_ref._scale_from_amax_tensor(
        torch.float32,
        amax=torch.tensor([0.0]),
        quant_dtype=quant_dtype,
        eps=0.0,
        pow_2_scales=False,
    )
    assert s_zero.item() == 1.0
    assert inv_zero.item() == 1.0
    # pow_2 scales
    s_p2, inv_p2, _ = cs_ref._scale_from_amax_tensor(
        torch.float32, amax=torch.tensor([3.0]), quant_dtype=quant_dtype, eps=0.0, pow_2_scales=True
    )
    # 448/3 = 149.33 -> frexp -> highest power of two <= 149.33 = 128
    assert s_p2.item() == 128.0
    assert abs(inv_p2.item() - 1.0 / 128.0) < 1e-7
    # inf amax with pow_2 -> scale 0, scale_inv inf
    s_inf, inv_inf, _ = cs_ref._scale_from_amax_tensor(
        torch.float32,
        amax=torch.tensor([float("inf")]),
        quant_dtype=quant_dtype,
        eps=0.0,
        pow_2_scales=True,
    )
    assert s_inf.item() == 0.0
    assert inv_inf.item() == float("inf")
    # non-float amax rejected
    with pytest.raises(AssertionError):
        cs_ref._scale_from_amax_tensor(
            torch.float32,
            amax=torch.tensor([1], dtype=torch.int32),
            quant_dtype=quant_dtype,
            eps=0.0,
            pow_2_scales=False,
        )


@requires_float8_cast
def test_current_scaling_compute_scale_and_empty():
    x = torch.tensor([[1.0, -4.0], [2.0, 3.0]], dtype=torch.float32)
    scale, scale_inv, amax = cs_ref.CurrentScalingQuantizerRef.compute_scale(x, torch.float8_e4m3fn)
    assert abs(amax.item() - 4.0) < 1e-6
    assert abs(scale.item() - 448.0 / 4.0) < 1e-4
    assert abs(scale_inv.item() - 4.0 / 448.0) < 1e-6
    # empty tensor path allocates a length-1 amax buffer (uninitialized)
    empty = torch.empty(0, 4, dtype=torch.float32)
    scale_e, inv_e, amax_e = cs_ref.CurrentScalingQuantizerRef.compute_scale(
        empty, torch.float8_e4m3fn
    )
    assert amax_e.shape == (1,) and amax_e.dtype == torch.float32
    assert scale_e.shape == (1,) and inv_e.shape == (1,)


@requires_float8_cast
def test_current_scaling_quantize_dequantize_contract():
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    assert q.custom is True
    assert q.supports_allgather_fp8 is True
    x = torch.tensor([[1.0, -4.0], [2.0, 3.0]], dtype=torch.float32)
    out = q.quantize(x)
    assert isinstance(out, cs_ref.CurrentScalingTensorRef)
    assert out.custom is True
    assert out.dtype == torch.float32
    assert out.quant_dtype == torch.float8_e4m3fn
    assert out.original_shape == (2, 2)
    # data is cast to fp8 with the derived scale
    expected_scale = torch.finfo(torch.float8_e4m3fn).max / 4.0
    expected_q = (x * expected_scale).to(torch.float8_e4m3fn)
    torch.testing.assert_close(out.data.float(), expected_q.float())
    # dequantize round trip
    deq = q.dequantize(out.data, out.scale)
    torch.testing.assert_close(deq, x * expected_scale / expected_scale, atol=0.2, rtol=0.1)
    # explicit dtype
    deq_bf16 = q.dequantize(out.data, out.scale, dtype=torch.bfloat16)
    assert deq_bf16.dtype == torch.bfloat16
    # 3D input flattened to 2D with original_shape preserved
    x3 = torch.randn(2, 3, 4, dtype=torch.float32)
    out3 = q.quantize(x3)
    assert out3.original_shape == (2, 3, 4)
    assert out3.data.shape == (6, 4)
    # unsupported dtype assert
    with pytest.raises(AssertionError):
        q.quantize(torch.zeros(2, 2, dtype=torch.int64))


def test_current_scaling_usage_flags_and_defaults():
    q_t = cs_ref.CurrentScalingQuantizerRef(
        dtype=torch.float8_e4m3fn, rowwise=False, columnwise=True
    )
    assert q_t.rowwise_usage is False
    assert q_t.columnwise_usage is True
    assert q_t.internal is True
    q_r = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn, columnwise=False)
    assert q_r.rowwise_usage is True
    assert q_r.columnwise_usage is False
    assert q_r.pow_2_scales is False
    assert q_r.eps == 0.0
    assert q_r.with_amax_reduction is False
    assert q_r.amax_reduction_group is None


@requires_float8_cast
def test_current_scaling_usage_variants_real_cast():
    x = torch.tensor([[1.0, -4.0], [2.0, 3.0]], dtype=torch.float32)
    # columnwise only -> rowwise outputs None
    q_t = cs_ref.CurrentScalingQuantizerRef(
        dtype=torch.float8_e4m3fn, rowwise=False, columnwise=True
    )
    out_t = q_t.quantize(x)
    assert out_t.data is None
    assert out_t.scale is None
    assert out_t.data_t is not None
    assert out_t.data_t.shape == (2, 2)
    assert out_t.scale_t is not None
    # rowwise only -> transpose None
    q_r = cs_ref.CurrentScalingQuantizerRef(
        dtype=torch.float8_e4m3fn, rowwise=True, columnwise=False
    )
    out_r = q_r.quantize(x)
    assert out_r.data is not None
    assert out_r.data_t is None
    assert out_r.scale_t is None
    # transpose of data equals data_t
    q_both = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    out_b = q_both.quantize(x)
    torch.testing.assert_close(out_b.data_t.float(), out_b.data.float().t())


@requires_float8_cast
def test_current_scaling_pow2_quantize_and_amax_reduction_guard():
    x = torch.tensor([[1.0, -4.0], [2.0, 3.0]], dtype=torch.float32)
    q_p2 = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn, pow_2_scales=True)
    out = q_p2.quantize(x)
    # amax=4 -> 448/4=112 -> power of two 64; scale_inv = 1/64
    assert abs(out.scale.item() - 1.0 / 64.0) < 1e-6
    # with_amax_reduction without a group must assert
    q_red = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    q_red.with_amax_reduction = True
    with pytest.raises(AssertionError):
        q_red.quantize(x)

    # __getstate__ clears the process group
    class _Sentinel:
        pass

    q_red.amax_reduction_group = _Sentinel()
    state = q_red.__getstate__()
    assert state["amax_reduction_group"] is None
    # pickling round trips
    restored = pickle.loads(pickle.dumps(q_red))
    assert restored.amax_reduction_group is None
    assert restored.dtype == torch.float8_e4m3fn


@requires_float8_cast
def test_current_scaling_tensor_storage_helpers():
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    x = torch.randn(3, 5, dtype=torch.float32)
    t = q.quantize(x)
    # compatibility properties
    assert t._data is t.data
    assert t._scale_inv is t.scale
    new_data = torch.ones_like(t.data)
    t._data = new_data
    assert t.data is new_data
    new_scale = torch.tensor([0.25])
    t._scale_inv = new_scale
    assert t.scale is new_scale
    # __repr__ mentions class and fields
    text = repr(t)
    assert "CurrentScalingTensorRef" in text
    assert "quant_dtype" in text
    # size() uses data when present, else reconstructs from data_t
    assert t.size() == torch.Size([3, 5])
    assert t.size(0) == 3
    t_nodata = cs_ref.CurrentScalingTensorRef(data_t=torch.zeros(5, 3), scale_t=torch.ones(1))
    assert t_nodata.size() == torch.Size([3, 5])
    # update_usage: delete rowwise/columnwise
    t2 = q.quantize(x)
    t2.update_usage(rowwise_usage=False)
    assert t2.data is None
    assert t2.data_t is not None
    # generating data from nothing raises
    t3 = q.quantize(x)
    t3.data = None
    t3.data_t = None
    with pytest.raises(RuntimeError):
        t3.update_usage(rowwise_usage=True)
    with pytest.raises(RuntimeError):
        t3.update_usage(columnwise_usage=True)
    # transpose generation when data exists but data_t missing
    t4 = cs_ref.CurrentScalingTensorRef(data=torch.zeros(2, 3), scale=torch.tensor([1.0]))
    t4.update_usage(columnwise_usage=True)
    assert t4.data_t.shape == (3, 2)
    assert t4.scale_t is t4.scale
    # non-contiguous data gets made contiguous
    t5 = cs_ref.CurrentScalingTensorRef(data=torch.zeros(3, 4)[:, ::2], scale=torch.tensor([1.0]))
    t5.update_usage(columnwise_usage=True)
    assert t5.data.is_contiguous()
    assert t5.data_t.shape == (2, 3)


@requires_float8_cast
def test_current_scaling_save_restore_update_quantized_make_empty():
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    x = torch.randn(4, 6, dtype=torch.float32)
    t = q.quantize(x)
    saved, obj = t.prepare_for_saving()
    assert obj is t
    assert len(saved) == 4
    assert t.data is None and t.data_t is None and t.scale is None and t.scale_t is None
    remaining = t.restore_from_saved(saved + ["sentinel"])
    assert remaining == ["sentinel"]
    assert t.data is saved[0]
    assert t.data_t is saved[1]
    assert t.scale is saved[2]
    assert t.scale_t is saved[3]

    # update_quantized: noop_flag non-zero leaves dst untouched
    dst = q.quantize(torch.zeros_like(x))
    before = dst.data.clone()
    q.update_quantized(torch.ones_like(x), dst, noop_flag=torch.tensor([1.0]))
    # float8 lacks torch.equal on some torch builds; compare raw bytes
    assert torch.equal(dst.data.view(torch.uint8), before.view(torch.uint8))
    # actual update: non-contiguous + 3D source
    src = torch.randn(2, 3, 5, dtype=torch.float32).transpose(0, 1)  # [3,2,5] non-contig
    dst2 = q.quantize(torch.zeros_like(x))
    q.update_quantized(src, dst2)
    assert dst2.original_shape == src.shape
    assert dst2.data.shape == (6, 5)
    assert dst2.dtype == torch.float32
    assert dst2.quant_dtype == torch.float8_e4m3fn

    # make_empty
    empty = q.make_empty((4, 8), dtype=torch.bfloat16)
    assert empty.data.shape == (4, 8)
    assert empty.data.dtype == torch.float8_e4m3fn
    assert empty.original_shape == (4, 8)
    assert empty.data_t.shape == (8, 4)
    assert empty.dtype == torch.bfloat16
    assert empty.device.type == te_device_type()
    # explicit device
    empty_dev = q.make_empty((2, 2), device=torch.device("cpu"))
    assert empty_dev.device.type == "cpu"
    # columnwise disabled -> no transpose allocation
    q_r = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn, columnwise=False)
    empty_r = q_r.make_empty((2, 2), device=torch.device("cpu"))
    assert empty_r.data_t is None and empty_r.scale_t is None
    with pytest.raises(AssertionError):
        q.make_empty((2, 2, 2))


@requires_float8_cast
def test_current_scaling_transpose_qresult():
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    t = q.quantize(torch.randn(3, 4))
    # strip data_t so transpose_qresult preconditions hold
    t.data_t = None
    t.scale_t = None
    out = q.transpose_qresult(t)
    assert out is t
    assert t.data_t.shape == (4, 3)
    assert t.scale_t is t.scale
    # calling again fails the assert (data_t already set)
    with pytest.raises(AssertionError):
        q.transpose_qresult(t)


def test_current_scaling_qgemm_zero_sized_and_errors():
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    fp8 = torch.float8_e4m3fn
    m_params = quantization.MMParams()

    # M == 0 returns zeros
    y = q.qgemm(
        torch.empty(0, 4, dtype=fp8),
        torch.empty(2, 4, dtype=fp8),
        m_params,
        torch.float32,
        torch.ones(1),
        torch.ones(1),
    )
    assert y.shape == (0, 2)
    assert y.dtype == torch.float32

    # K == 0 with bias
    y = q.qgemm(
        torch.empty(3, 0, dtype=fp8),
        torch.empty(2, 0, dtype=fp8),
        m_params,
        torch.float32,
        torch.ones(1),
        torch.ones(1),
        bias=torch.tensor([1.0, 2.0]),
    )
    torch.testing.assert_close(y, torch.tensor([[1.0, 2.0]] * 3))

    # accumulate=True with out
    out = torch.full((3, 2), 5.0)
    y_acc = q.qgemm(
        torch.empty(3, 0, dtype=fp8),
        torch.empty(2, 0, dtype=fp8),
        m_params,
        torch.float32,
        torch.ones(1),
        torch.ones(1),
        out=out,
        accumulate=True,
    )
    assert y_acc is out
    torch.testing.assert_close(out, torch.full((3, 2), 5.0))

    # accumulate without out asserts
    with pytest.raises(AssertionError):
        q.qgemm(
            torch.empty(3, 0, dtype=fp8),
            torch.empty(2, 0, dtype=fp8),
            m_params,
            torch.float32,
            torch.ones(1),
            torch.ones(1),
            accumulate=True,
        )

    # zero-sized early return branch creates a fresh output and leaves `out` unused
    provided_out = torch.full((3, 2), 7.0)
    y_early = q.qgemm(
        torch.empty(3, 0, dtype=fp8),
        torch.empty(2, 0, dtype=fp8),
        m_params,
        torch.float32,
        torch.ones(1),
        torch.ones(1),
        out=provided_out,
    )
    assert y_early is not provided_out
    torch.testing.assert_close(y_early, torch.zeros(3, 2))
    torch.testing.assert_close(provided_out, torch.full((3, 2), 7.0))


@requires_float8_cast
def test_current_scaling_qgemm_nonzero_cpu_reference(monkeypatch):
    """Isolate the hardware-only torch._scaled_mm with an exact CPU reference."""
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    fp8 = torch.float8_e4m3fn
    a = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32).to(fp8)
    # b is [N=2, K=4]: rows are weight output channels
    b = torch.tensor([[1.0, 0.0, 1.0, 2.0], [0.0, 1.0, 1.0, -1.0]], dtype=torch.float32).to(fp8)
    sx = torch.tensor([0.5])
    sw = torch.tensor([0.25])
    seen = {}

    def fake_scaled_mm(qx, qw, scale_a, scale_b, out_dtype, use_fast_accum, bias=None):
        seen["bias_arg"] = bias
        seen["use_fast_accum"] = use_fast_accum
        seen["out_dtype"] = out_dtype
        # qw is already transposed by the caller: [K, N] = qw.T; reference (qx*sa) @ (qw*sw)
        ref = (qx.float() * scale_a) @ (qw.float() * scale_b)
        ref = ref.to(out_dtype)
        if bias is not None:
            ref = ref + bias
        return ref

    monkeypatch.setattr(torch, "_scaled_mm", fake_scaled_mm)

    # plain call
    y = q.qgemm(
        a,
        b,
        quantization.MMParams(use_split_accumulator=True),
        torch.float32,
        sx,
        sw,
    )
    expected = (a.float() * sx) @ (b.float().t() * sw)
    torch.testing.assert_close(y, expected.to(torch.float32))
    assert seen["bias_arg"] is None
    assert seen["use_fast_accum"] is False  # split accumulator -> not fast accum

    # non-split accumulator flips use_fast_accum
    q.qgemm(
        a,
        b,
        quantization.MMParams(use_split_accumulator=False),
        torch.float32,
        sx,
        sw,
    )
    assert seen["use_fast_accum"] is True

    # bias in bf16 passes to scaled_mm and is not added again
    bias = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
    y_b = q.qgemm(a, b, quantization.MMParams(), torch.bfloat16, sx, sw, bias=bias)
    torch.testing.assert_close(y_b.float(), (expected.to(torch.bfloat16) + bias).float())
    assert seen["bias_arg"] is bias

    # fp32 bias is added after the gemm (cublas fp8 does not accept fp32 bias)
    bias_f32 = torch.tensor([1.0, -2.0], dtype=torch.float32)
    y_bf = q.qgemm(a, b, quantization.MMParams(), torch.float32, sx, sw, bias=bias_f32)
    assert seen["bias_arg"] is None
    torch.testing.assert_close(y_bf, expected + bias_f32)

    # empty bias tensor is skipped safely
    empty_bias = torch.empty(0, dtype=torch.float32)
    y_eb = q.qgemm(a, b, quantization.MMParams(), torch.float32, sx, sw, bias=empty_bias)
    torch.testing.assert_close(y_eb, expected)

    # accumulate into out
    out = torch.full((1, 2), 10.0)
    y_acc = q.qgemm(a, b, quantization.MMParams(), torch.float32, sx, sw, out=out, accumulate=True)
    assert y_acc is out
    torch.testing.assert_close(out, expected + 10.0)


def test_current_scaling_factory_dtypes():
    fwd = cs_ref.current_scaling_ref_quantizer_factory(None)
    assert isinstance(fwd, cs_ref.CurrentScalingQuantizerRef)
    assert fwd.dtype == torch.float8_e4m3fn
    assert fwd.pow_2_scales is False
    assert fwd.eps == 0.0
    bwd = cs_ref.current_scaling_ref_quantizer_factory(
        QuantizerRole(module_type="linear", tensor_type="grad_output")
    )
    assert bwd.dtype == torch.float8_e5m2
    fwd_role = cs_ref.current_scaling_ref_quantizer_factory(
        QuantizerRole(module_type="linear", tensor_type="input")
    )
    assert fwd_role.dtype == torch.float8_e4m3fn


# ===========================================================================
# NVFP4 reference implementation helpers
# ===========================================================================


def test_nvfp4_cast_to_from_fp4x2_roundtrip():
    # Values centred in each bin so quantization is unambiguous
    row = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    x = torch.tensor([row], dtype=torch.float32)
    packed = nvfp4_ref.cast_to_fp4x2(x)
    assert packed.dtype == torch.uint8
    assert packed.shape == (1, 8)
    # codes: -0.0 falls in no negative bin and stays 0; even cols -> low, odd -> high
    # ([0,1,2,3,4,5,6,7, 0,9,10,11,12,13,14,15])
    expected_lo = [0, 2, 4, 6, 0, 10, 12, 14]
    expected_hi = [1, 3, 5, 7, 9, 11, 13, 15]
    expected_bytes = [lo | (hi << 4) for lo, hi in zip(expected_lo, expected_hi)]
    assert packed[0].tolist() == expected_bytes
    decoded = nvfp4_ref.cast_from_fp4x2(packed, torch.float32)
    torch.testing.assert_close(decoded, torch.tensor([torch.tensor(row).tolist()]))
    # out-of-range saturation
    sat = nvfp4_ref.cast_to_fp4x2(torch.tensor([[100.0, -100.0]], dtype=torch.float32))
    assert sat[0].tolist() == [7 | (15 << 4)]
    assert nvfp4_ref.cast_from_fp4x2(sat, torch.float32)[0].tolist() == [6.0, -6.0]
    # boundary checks on decoded values against independent LUT
    rnd = torch.randn(32, 128, dtype=torch.float32)
    packed_rnd = nvfp4_ref.cast_to_fp4x2(rnd)
    assert packed_rnd.shape == (32, 64)
    dec_rnd = nvfp4_ref.cast_from_fp4x2(packed_rnd, torch.float32)
    assert dec_rnd.shape == (32, 128)
    lut = torch.tensor(_FP4_LUT, dtype=torch.float32)
    lo = (packed_rnd & 0x0F).to(torch.long)
    hi = ((packed_rnd >> 4) & 0x0F).to(torch.long)
    torch.testing.assert_close(dec_rnd[:, ::2], lut[lo])
    torch.testing.assert_close(dec_rnd[:, 1::2], lut[hi])


@requires_float8_cast
def test_nvfp4_cast_to_e8_and_e4m3():
    s = torch.tensor([0.3, 1.0, 2.1, 3.9, 1000.0], dtype=torch.float32)
    e8 = nvfp4_ref.cast_to_e8(s)
    # ceil(log2(s)) clamped to [-127, 127], then 2**exp
    expected = torch.tensor([0.5, 1.0, 4.0, 4.0, 1024.0], dtype=torch.float32)
    torch.testing.assert_close(e8, expected)
    # tiny values clamp to 2**-127 (subnormal-ish float) - just check finite and > 0
    tiny = nvfp4_ref.cast_to_e8(torch.tensor([1e-45], dtype=torch.float32))
    assert torch.isfinite(tiny).all() and (tiny > 0).all()
    # cast_to_e4m3: multiply by global amax and clamp to +-448
    ds = torch.tensor([0.5, 1.0, 500.0], dtype=torch.float32)
    gam = torch.tensor([10.0], dtype=torch.float32)
    out = nvfp4_ref.cast_to_e4m3(ds, gam)
    assert out.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(out.float(), torch.tensor([5.0, 10.0, 448.0]))


def test_nvfp4_high_precision_gemm_ref():
    torch.manual_seed(0)
    a = torch.randn(4, 6, dtype=torch.float32)
    b = torch.randn(6, 5, dtype=torch.float32)
    ref = a @ b
    y = nvfp4_ref.high_precision_gemm_ref(a, b, torch.float32)
    torch.testing.assert_close(y, ref)
    # transposed inputs
    y_tt = nvfp4_ref.high_precision_gemm_ref(
        a.t().contiguous(),
        b.t().contiguous(),
        torch.float32,
        is_a_transposed=True,
        is_b_transposed=True,
    )
    torch.testing.assert_close(y_tt, a @ b)
    # bias path (fp32 uses repeated bias + addmm)
    bias = torch.randn(5, dtype=torch.float32)
    y_b = nvfp4_ref.high_precision_gemm_ref(a, b, torch.float32, bias=bias)
    torch.testing.assert_close(y_b, ref + bias)
    # bf16 out dtype + scale_alpha
    y_bf = nvfp4_ref.high_precision_gemm_ref(
        a, b, torch.bfloat16, bias=bias.bfloat16(), scale_alpha=2.0
    )
    assert y_bf.dtype == torch.bfloat16
    # alpha applies only to scale_alpha on the matrix product; beta=1 keeps bias once
    torch.testing.assert_close(y_bf.float(), bias + (a @ b) * 2.0, atol=0.5, rtol=0.1)
    # accumulate into out
    out = torch.ones(4, 5, dtype=torch.float32)
    y_acc = nvfp4_ref.high_precision_gemm_ref(a, b, torch.float32, accumulate=True, out=out)
    torch.testing.assert_close(y_acc, ref + 1.0)
    # accumulate without out -> starts from zero
    y_acc0 = nvfp4_ref.high_precision_gemm_ref(
        a, b, torch.float32, accumulate=True, scale_alpha=0.5
    )
    torch.testing.assert_close(y_acc0, ref * 0.5)
    # bias + accumulate combination rejected
    with pytest.raises(ValueError):
        nvfp4_ref.high_precision_gemm_ref(a, b, torch.float32, accumulate=True, bias=bias)


def test_nvfp4_tensor_ref_storage_helpers():
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1)
    assert q.custom is True
    assert q.supports_allgather_fp8 is False
    assert q.supports_dequantize is False
    with pytest.raises(NotImplementedError):
        q.transpose_qresult(None)
    with pytest.raises(NotImplementedError):
        _ = q.is_data_t_transposed_in_memory
    with pytest.raises(NotImplementedError):
        q.make_empty((2, 2))

    t = nvfp4_ref.NVFP4TensorRef(
        data=torch.zeros(2, 3, dtype=torch.uint8),
        scale=torch.ones(2, 1),
        data_t=None,
        scale_t=None,
        dtype=torch.float32,
        device=torch.device("cpu"),
        quant_dtype=recipe_utils.Fp4Formats.E2M1,
        original_shape=(2, 6),
    )
    assert t.custom is True
    # compatibility properties
    assert t._data is t.data
    assert t._scale_inv is t.scale
    t._data = torch.ones_like(t.data)
    assert t.data.dtype == torch.uint8 and t.data[0, 0] == 1
    t._scale_inv = torch.full((2, 1), 2.0)
    assert t.scale[0, 0] == 2.0
    # repr
    assert "NVFP4TensorRef(" in repr(t)
    # size() returns logical (original) shape and errors when unset
    assert t.size() == torch.Size([2, 6])
    unset = nvfp4_ref.NVFP4TensorRef()
    with pytest.raises(RuntimeError):
        unset.size()
    # prepare_for_saving / restore_from_saved
    t.data_t = torch.zeros(3, 1, dtype=torch.uint8)
    t.scale_t = torch.ones(2, 1)
    saved, obj = t.prepare_for_saving()
    assert obj is t and len(saved) == 4
    assert t.data is None and t.data_t is None and t.scale is None and t.scale_t is None
    rest = t.restore_from_saved(saved + ["tail"])
    assert rest == ["tail"]
    assert t.data is saved[0] and t.data_t is saved[1]
    assert t.scale is saved[2] and t.scale_t is saved[3]
    # update_usage: generate transpose from data
    t2 = nvfp4_ref.NVFP4TensorRef(data=torch.zeros(2, 3, dtype=torch.uint8), scale=torch.ones(2, 1))
    t2.update_usage(columnwise_usage=True)
    assert t2.data_t.shape == (3, 2)
    assert t2.scale_t is t2.scale
    # delete usages
    t2.update_usage(rowwise_usage=False, columnwise_usage=False)
    assert t2.data is None and t2.data_t is None
    # error when trying to generate data from nothing
    with pytest.raises(RuntimeError):
        t2.update_usage(rowwise_usage=True)
    with pytest.raises(RuntimeError):
        t2.update_usage(columnwise_usage=True)
    # non-contiguous data made contiguous on transpose
    t3 = nvfp4_ref.NVFP4TensorRef(
        data=torch.zeros(3, 4, dtype=torch.uint8)[:, ::2], scale=torch.ones(2, 1)
    )
    t3.update_usage(columnwise_usage=True)
    assert t3.data.is_contiguous() and t3.data_t.shape == (2, 3)


def test_nvfp4_hadamard_rht_and_swizzle_helpers():
    h = nvfp4_ref.NVFP4QuantizerRef._build_hadamard_matrix(
        8, torch.device("cpu"), torch.float32, with_random_sign_mask=False
    )
    # Sylvester construction: H @ H^T == n * I for orthogonal matrix
    torch.testing.assert_close(h @ h.t(), 8.0 * torch.eye(8))
    assert h.shape == (8, 8)
    # non power of two rejected
    with pytest.raises(ValueError):
        nvfp4_ref.NVFP4QuantizerRef._build_hadamard_matrix(
            6, torch.device("cpu"), torch.float32, with_random_sign_mask=False
        )
    # with random sign mask: rows are +-H rows (orthogonal as well)
    h_signed = nvfp4_ref.NVFP4QuantizerRef._build_hadamard_matrix(
        16, torch.device("cpu"), torch.float32, with_random_sign_mask=True
    )
    torch.testing.assert_close(h_signed @ h_signed.t(), 16.0 * torch.eye(16))
    assert torch.all(torch.abs(h_signed) == 1.0)

    # _apply_rht disabled returns input unchanged
    q_norht = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1, with_rht=False)
    x = torch.randn(2, 16)
    assert q_norht._apply_rht(x) is x
    # _apply_rht enabled: norm is preserved (scaled orthonormal transform)
    q_rht = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1, with_rht=True)
    y = q_rht._apply_rht(x)
    assert y.shape == x.shape
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4)
    # inner dim not divisible raises
    with pytest.raises(ValueError):
        q_rht._apply_rht(torch.randn(2, 15))
    # 3D input also handled blockwise
    x3 = torch.randn(2, 3, 16)
    y3 = q_rht._apply_rht(x3)
    assert y3.shape == x3.shape
    torch.testing.assert_close(
        y3.view(-1, 16).norm(dim=-1), x3.view(-1, 16).norm(dim=-1), atol=1e-4, rtol=1e-4
    )

    # _recover_swizzled_scales: identity when swizzled_scale False
    scale = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 4)
    assert nvfp4_ref.NVFP4QuantizerRef._recover_swizzled_scales(False, scale, 3, 4, 1) is scale
    # swizzled round-trip: build swizzled from linear and recover
    m, n, bl = 128, 4, 4
    scale_n = 1  # roundup_div(4, 4)
    linear = torch.arange(128 * 4, dtype=torch.float32).reshape(128, 4)
    # forward swizzle = inverse of the recovery permute (same permute (0,3,2,1,4)):
    # linear -> [1, 4, 32, 1, 4] -> permute -> [1, 1, 32, 4, 4] -> flatten
    swizzled = linear.reshape(1, 4, 32, 1, 4).permute(0, 3, 2, 1, 4).contiguous().reshape(-1)
    rec = nvfp4_ref.NVFP4QuantizerRef._recover_swizzled_scales(True, swizzled, m, n, bl)
    assert rec.shape == (m, scale_n)
    torch.testing.assert_close(rec, linear[:, :scale_n])


def test_nvfp4_padding_helpers():
    pad = nvfp4_ref.NVFP4QuantizerRef._pad_tensor
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    # no padding needed returns same object
    assert pad(x, 2, 3) is x
    # padding both dims
    y = pad(x, 4, 4)
    assert y.shape == (4, 4)
    torch.testing.assert_close(y[:2, :3], x)
    assert (y[2:, :] == 0).all() and (y[:, 3:] == 0).all()
    # None divisors skip padding
    assert pad(x, None, 3) is x
    assert pad(x, 2, None) is x
    # only rows padded
    assert pad(x, 4, None).shape == (4, 3)
    # only cols padded
    assert pad(x, None, 4).shape == (2, 4)
    # non-2D rejected
    with pytest.raises(ValueError):
        pad(torch.zeros(2, 2, 2), 2, 2)
    # _rm_pad_tensor
    rm = nvfp4_ref.NVFP4QuantizerRef._rm_pad_tensor
    assert rm(y, (2, 3)).shape == (2, 3)
    torch.testing.assert_close(rm(y, (2, 3)), x)
    assert rm(y, (2, 3)).is_contiguous()
    with pytest.raises(ValueError):
        rm(torch.zeros(2, 2, 2), (2, 2))


def test_nvfp4_constructor_and_quantize_validation():
    Q = nvfp4_ref.NVFP4QuantizerRef
    F = recipe_utils.Fp4Formats
    # row_scaled constraints
    with pytest.raises(ValueError):
        Q(dtype=F.E2M1, rowwise=False, row_scaled_nvfp4=True)
    with pytest.raises(ValueError):
        Q(dtype=F.E2M1, columnwise=True, row_scaled_nvfp4=True)
    # 4over6 constraints
    with pytest.raises(ValueError):
        Q(dtype=F.E2M1, nvfp4_use_4over6=True, nvfp4_4over6_err_mode="L2")
    with pytest.raises(ValueError):
        Q(dtype=F.E2M1, nvfp4_use_4over6=True, pow_2_scales=True)
    with pytest.raises(ValueError):
        Q(dtype=F.E2M1, nvfp4_use_4over6=True, quant_tile_shape=(1, 32))
    with pytest.raises(ValueError):
        Q(dtype=F.E2M1, nvfp4_use_4over6=True, nvfp4_e4m3_max=512)
    # lowercase error mode normalizes to upper
    q_mode = Q(dtype=F.E2M1, nvfp4_use_4over6=True, nvfp4_4over6_err_mode="mse")
    assert q_mode.nvfp4_4over6_err_mode == "MSE"
    assert q_mode.nvfp4_e4m3_max == 448
    q_mode256 = Q(dtype=F.E2M1, nvfp4_use_4over6=True, nvfp4_e4m3_max=256)
    assert q_mode256.nvfp4_e4m3_max == 256
    # e4m3_max forced to 448 when 4over6 disabled
    q_plain = Q(dtype=F.E2M1, nvfp4_e4m3_max=256)
    assert q_plain.nvfp4_e4m3_max == 448
    # quantize dtype check
    with pytest.raises(TypeError):
        q_plain.quantize(torch.zeros(2, 4, dtype=torch.int32))
    # _quantize tile validation
    q_bad_tile = Q(dtype=F.E2M1, quant_tile_shape=(4, 4))
    with pytest.raises(ValueError):
        q_bad_tile.quantize(torch.randn(4, 4))
    # pow2 requires 1x32 tile and forbids row_scaled; hits the row_input defect first though
    q_pow2_bad_tile = Q(dtype=F.E2M1, pow_2_scales=True, quant_tile_shape=(1, 16))
    with pytest.raises(ValueError):
        q_pow2_bad_tile.quantize(torch.randn(4, 16))
    q_pow2_row = Q(
        dtype=F.E2M1,
        pow_2_scales=True,
        quant_tile_shape=(1, 32),
        row_scaled_nvfp4=True,
        columnwise=False,
    )
    with pytest.raises(ValueError):
        q_pow2_row.quantize(torch.randn(4, 32))
    # row_scaled requires 1x16 tile
    q_rs_bad_tile = Q(
        dtype=F.E2M1, row_scaled_nvfp4=True, columnwise=False, quant_tile_shape=(16, 16)
    )
    with pytest.raises(ValueError):
        q_rs_bad_tile.quantize(torch.randn(32, 32))


@requires_float8_cast
def test_nvfp4_quantize_basic_and_4over6_variants():
    F = recipe_utils.Fp4Formats
    x = torch.randn(16, 32, dtype=torch.float32)

    # basis 1x16 quantization
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1)
    t = q.quantize(x)
    assert t.original_shape == (16, 32)
    assert t.data.shape == (16, 16)
    assert t.data_t is not None and t.data_t.shape == (32, 8)
    assert t.scale.shape == (16, 2)
    assert t.global_amax_row is not None and t.global_amax_col is not None
    # global amax equals max abs
    torch.testing.assert_close(t.global_amax_row, x.abs().max().view(1))
    torch.testing.assert_close(t.global_amax_col, x.abs().max().view(1))
    # decoded scale is within fp8 e4m3 range
    assert t.scale.float().max().item() <= 448.0
    # approximate reconstruction (independent decode using scale/global amax)
    dec = _unpack_fp4x2(t.data)
    assert dec.shape == (16, 32)

    # 2D weight tiles (16x16) on a 32x32 tensor
    q2d = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1, quant_tile_shape=(16, 16))
    x32 = torch.randn(32, 32, dtype=torch.float32)
    t2d = q2d.quantize(x32)
    assert t2d.data.shape == (32, 16)
    assert t2d.scale.shape == (32, 2)

    # with RHT: norm-preserving transform keeps the output finite
    q_rht = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1, with_rht=True)
    t_rht = q_rht.quantize(x)
    assert t_rht.data.shape == (16, 16)

    # row_scaled: columnwise disabled by construction, per-row global amax
    q_rs = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1, row_scaled_nvfp4=True, columnwise=False)
    t_rs = q_rs.quantize(x)
    assert t_rs.data_t is None
    assert t_rs.global_amax_row.shape == (16,)
    assert t_rs.global_amax_col is t_rs.global_amax_row
    torch.testing.assert_close(t_rs.global_amax_row, x.abs().max(dim=1).values)

    # 4over6 MAE / MSE / fast-math / 2D / e4m3_max=256. The candidate selection
    # torch.where()s float8 tensors, which some CPU torch builds (e.g. musa
    # torch 2.5) do not implement; skip those variants there.
    if _HAS_FLOAT8_WHERE:
        for kwargs in (
            dict(nvfp4_4over6_err_mode="MAE"),
            dict(nvfp4_4over6_err_mode="MSE"),
            dict(nvfp4_4over6_err_mode="MSE", nvfp4_4over6_err_use_fast_math=True),
            dict(nvfp4_4over6_err_mode="MAE", nvfp4_4over6_err_use_fast_math=True),
            dict(quant_tile_shape=(16, 16), nvfp4_e4m3_max=256),
            dict(row_scaled_nvfp4=True, columnwise=False),
        ):
            q4 = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1, nvfp4_use_4over6=True, **kwargs)
            inp = x32 if kwargs.get("quant_tile_shape") == (16, 16) else x
            t4 = q4.quantize(inp)
            assert t4.data is not None and t4.data.dtype == torch.uint8
            assert t4.nvfp4_use_4over6 is True
        # 4over6 selection produces the same packed shape as the plain path
        q4 = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1, nvfp4_use_4over6=True)
        t4 = q4.quantize(x)
        q6 = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1)
        t6 = q6.quantize(x)
        assert t4.data.shape == t6.data.shape


def test_nvfp4_quantize_pow2_path_raises_defect():
    """Design defect: row_input is undefined when pow_2_scales=True."""
    q = nvfp4_ref.NVFP4QuantizerRef(
        dtype=recipe_utils.Fp4Formats.E2M1, pow_2_scales=True, quant_tile_shape=(1, 32)
    )
    with pytest.raises(UnboundLocalError):
        q.quantize(torch.randn(16, 32))


@requires_float8_cast
def test_nvfp4_qgemm_cpu_reference():
    F = recipe_utils.Fp4Formats
    torch.manual_seed(1)
    x = torch.randn(32, 32, dtype=torch.float32)
    qx_quant = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1)
    qw_quant = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1, quant_tile_shape=(16, 16))
    qx = qx_quant.quantize(x)
    qw = qw_quant.quantize(x)
    # qgemm expects qw shape [N, K] and qx [M, K]
    y = qx_quant.qgemm(
        qx.data,
        qw.data,
        quantization.MMParams(),
        torch.float32,
        qx.scale,
        qw.scale,
        qresult_x=qx,
        qresult_w=qw,
    )
    assert y.shape == (32, 32)
    assert y.dtype == torch.float32
    # independent reference: per block dequantised inner products with global scale
    hx = _unpack_fp4x2(qx.data)
    hw = _unpack_fp4x2(qw.data)
    # 16-wide blocks along K
    ref = torch.zeros(32, 32, dtype=torch.float32)
    sx_f = qx.scale.float()
    sw_f = qw.scale.float()
    for k in range(2):
        sl = slice(k * 16, (k + 1) * 16)
        ref += torch.outer(sx_f[:, k], sw_f[:, k]) * (hx[:, sl] @ hw[:, sl].t())
    alpha = (qx.global_amax_row * qw.global_amax_row) / (6.0 * 6.0 * 448.0 * 448.0)
    ref = alpha * ref
    torch.testing.assert_close(y, ref, atol=1e-3, rtol=1e-3)

    # accumulate into out
    out = torch.ones(32, 32, dtype=torch.float32)
    y_acc = qx_quant.qgemm(
        qx.data,
        qw.data,
        quantization.MMParams(),
        torch.float32,
        qx.scale,
        qw.scale,
        out=out,
        accumulate=True,
        qresult_x=qx,
        qresult_w=qw,
    )
    torch.testing.assert_close(y_acc, ref + 1.0, atol=1e-3, rtol=1e-3)

    # bias not supported
    with pytest.raises(ValueError):
        qx_quant.qgemm(
            qx.data,
            qw.data,
            quantization.MMParams(),
            torch.float32,
            qx.scale,
            qw.scale,
            bias=torch.zeros(32),
            qresult_x=qx,
            qresult_w=qw,
        )
    # missing qresult validation
    with pytest.raises(ValueError):
        qx_quant.qgemm(qx.data, qw.data, quantization.MMParams(), torch.float32, qx.scale, qw.scale)
    with pytest.raises(ValueError):
        qx_quant.qgemm(
            qx.data,
            qw.data,
            quantization.MMParams(),
            torch.float32,
            qx.scale,
            qw.scale,
            qresult_x=qx,
        )
    # global amax unset validation
    bad_qx = nvfp4_ref.NVFP4TensorRef(global_amax_row=None, global_amax_col=qx.global_amax_col)
    with pytest.raises(ValueError):
        qx_quant.qgemm(
            qx.data,
            qw.data,
            quantization.MMParams(),
            torch.float32,
            qx.scale,
            qw.scale,
            qresult_x=bad_qx,
            qresult_w=qw,
        )
    bad_qw = nvfp4_ref.NVFP4TensorRef(global_amax_row=qw.global_amax_row, global_amax_col=None)
    with pytest.raises(ValueError):
        qx_quant.qgemm(
            qx.data,
            qw.data,
            quantization.MMParams(),
            torch.float32,
            qx.scale,
            qw.scale,
            qresult_x=qx,
            qresult_w=bad_qw,
        )
    # shape validation errors
    with pytest.raises(ValueError):
        qx_quant.qgemm(
            qx.data[:, :8],
            qw.data,
            quantization.MMParams(),
            torch.float32,
            qx.scale,
            qw.scale,
            qresult_x=qx,
            qresult_w=qw,
        )
    with pytest.raises(ValueError):
        # K not divisible by 32
        qx_quant.qgemm(
            torch.zeros(4, 16, dtype=torch.uint8),
            torch.zeros(8, 16, dtype=torch.uint8),
            quantization.MMParams(),
            torch.float32,
            torch.ones(4, 1),
            torch.ones(8, 1),
            qresult_x=qx,
            qresult_w=qw,
        )
    with pytest.raises(ValueError):
        # N not divisible by 8
        qx_quant.qgemm(
            torch.zeros(4, 32, dtype=torch.uint8),
            torch.zeros(4, 32, dtype=torch.uint8),
            quantization.MMParams(),
            torch.float32,
            torch.ones(4, 2),
            torch.ones(4, 2),
            qresult_x=qx,
            qresult_w=qw,
        )
    with pytest.raises(ValueError):
        # sx shape mismatch
        qx_quant.qgemm(
            torch.zeros(4, 32, dtype=torch.uint8),
            torch.zeros(8, 32, dtype=torch.uint8),
            quantization.MMParams(),
            torch.float32,
            torch.ones(4, 1),
            torch.ones(8, 2),
            qresult_x=qx,
            qresult_w=qw,
        )
    with pytest.raises(ValueError):
        # sw shape mismatch
        qx_quant.qgemm(
            torch.zeros(4, 32, dtype=torch.uint8),
            torch.zeros(8, 32, dtype=torch.uint8),
            quantization.MMParams(),
            torch.float32,
            torch.ones(4, 2),
            torch.ones(8, 1),
            qresult_x=qx,
            qresult_w=qw,
        )
    # out provided without accumulate
    with pytest.raises(ValueError):
        qx_quant.qgemm(
            qx.data,
            qw.data,
            quantization.MMParams(),
            torch.float32,
            qx.scale,
            qw.scale,
            out=torch.zeros(32, 32),
            qresult_x=qx,
            qresult_w=qw,
        )
    # accumulate without out
    with pytest.raises(ValueError):
        qx_quant.qgemm(
            qx.data,
            qw.data,
            quantization.MMParams(),
            torch.float32,
            qx.scale,
            qw.scale,
            accumulate=True,
            qresult_x=qx,
            qresult_w=qw,
        )

    # WGRAD uses global_amax_col
    y_wg = qx_quant.qgemm(
        qx.data,
        qw.data,
        quantization.MMParams(),
        torch.float32,
        qx.scale,
        qw.scale,
        gemm_type=quantization.GEMMType.WGRAD,
        qresult_x=qx,
        qresult_w=qw,
    )
    assert y_wg.shape == (32, 32)
    # per-row global_amax_col -> partial alpha becomes row-major [M, 1]
    qx_row = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1, row_scaled_nvfp4=True, columnwise=False)
    tr = qx_row.quantize(x)
    y_row = qx_row.qgemm(
        tr.data,
        qw.data,
        quantization.MMParams(),
        torch.float32,
        tr.scale,
        qw.scale,
        qresult_x=tr,
        qresult_w=qw,
    )
    assert y_row.shape == (32, 32)

    # 4over6 flags influence the factor
    qx4 = qx_quant.quantize(x)
    qx4.nvfp4_use_4over6 = True
    qx4.nvfp4_e4m3_max = 256
    y_4 = qx_quant.qgemm(
        qx4.data,
        qw.data,
        quantization.MMParams(),
        torch.float32,
        qx4.scale,
        qw.scale,
        qresult_x=qx4,
        qresult_w=qw,
    )
    assert torch.isfinite(y_4).all()


def test_nvfp4_qgemm_pow2_scale_branches():
    """Exercise the pow_2_scales scale-decode branches without data-cast dependence."""
    F = recipe_utils.Fp4Formats
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1, pow_2_scales=True, quant_tile_shape=(1, 32))
    # uint8 scaling factor container
    qx = torch.zeros(16, 16, dtype=torch.uint8)
    qw = torch.zeros(16, 16, dtype=torch.uint8)
    sx_u8 = torch.full((16, 1), 127, dtype=torch.uint8)
    sw_u8 = torch.full((16, 1), 127, dtype=torch.uint8)
    y = q.qgemm(qx, qw, quantization.MMParams(), torch.float32, sx_u8, sw_u8)
    assert y.shape == (16, 16)
    assert torch.all(y == 0)
    # non-uint8 scale (e.g. float32) goes through the else branch
    sx_f = torch.ones(16, 1, dtype=torch.float32)
    sw_f = torch.ones(16, 1, dtype=torch.float32)
    y2 = q.qgemm(qx, qw, quantization.MMParams(), torch.float32, sx_f, sw_f)
    assert y2.shape == (16, 16)


# ===========================================================================
# custom_gemm dispatcher (gemm.py)
# ===========================================================================


class _FakeCustomTensor(QuantizedTensorStorage):
    """Minimal custom quantized tensor with controllable fields for dispatch tests."""

    def __init__(
        self,
        *,
        data=None,
        scale=None,
        data_t=None,
        scale_t=None,
        original_shape=None,
        dtype=torch.float32,
        quantizer=None,
    ):
        self.data = data
        self.scale = scale
        self.data_t = data_t
        self.scale_t = scale_t
        self.original_shape = original_shape
        self.dtype = dtype
        self._quantizer = quantizer

    @property
    def custom(self):
        return True


class _RecordingQuantizer:
    def __init__(self):
        self.calls = []

    def qgemm(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        qx = args[0]
        qw = args[1]
        m, k = qx.shape
        n = qw.shape[0]
        return torch.zeros(m, n, dtype=torch.float32)


def test_custom_gemm_fprop_dgrad_wgrad_dispatch():
    quantizer = _RecordingQuantizer()
    a_data = torch.zeros(4, 6, dtype=torch.uint8)
    b_data = torch.zeros(8, 6, dtype=torch.uint8)
    a = _FakeCustomTensor(
        data=a_data,
        scale=torch.ones(1),
        data_t=torch.zeros(6, 4, dtype=torch.uint8),
        scale_t=torch.ones(1),
        original_shape=(4, 6),
        dtype=torch.float32,
        quantizer=quantizer,
    )
    b = _FakeCustomTensor(
        data=b_data,
        scale=torch.ones(1),
        data_t=torch.zeros(6, 8, dtype=torch.uint8),
        scale_t=torch.ones(1),
        original_shape=(8, 6),
        dtype=torch.float32,
        quantizer=quantizer,
    )
    # note: custom_gemm swaps A and B internally: A, B = B, A
    res, none1, none2, none3 = custom_gemm(a, b, workspace=None)
    assert none1 is None and none2 is None and none3 is None
    assert res.shape == (
        8,
        4,
    )  # shapes from swapped A(4,6) -> uses quantizer qgemm(qx=A.data after swap?)
    # after swap: A=b (shape 8x6 rowwise), B=a... let's verify the qgemm args match the swapped call
    args, kwargs = quantizer.calls[-1]
    assert kwargs["gemm_type"] == quantization.GEMMType.FPROP
    assert kwargs["qresult_x"] is b and kwargs["qresult_w"] is a

    # 3D original shape triggers reshape back to 3D
    a3 = _FakeCustomTensor(
        data=a_data,
        scale=torch.ones(1),
        original_shape=(2, 2, 6),
        quantizer=quantizer,
    )
    b3 = _FakeCustomTensor(
        data=b_data,
        scale=torch.ones(1),
        original_shape=(2, 4, 6),
        quantizer=quantizer,
    )
    res3, _, _, _ = custom_gemm(a3, b3, workspace=None)
    assert res3.shape == (2, 4, 4)

    # DGRAD (grad + layout NN): uses data_t / scale_t and no bias
    res_d, _, _, _ = custom_gemm(a, b, workspace=None, grad=True, layout="NN", bias=torch.ones(8))
    assert res_d.shape == (8, 6)  # after swap: qdy = b.data [8, 6], qw_t = a.data_t [6, 4]
    args, kwargs = quantizer.calls[-1]
    assert kwargs["gemm_type"] == quantization.GEMMType.DGRAD
    assert args[6] is None  # bias ignored for DGRAD

    # WGRAD (grad + layout NT)
    res_w, _, _, _ = custom_gemm(a, b, workspace=None, grad=True, layout="NT")
    assert res_w.shape == (6, 6)  # after swap: qdy_t = b.data_t [6, 8], qx_t = a.data_t [6, 4]
    args, kwargs = quantizer.calls[-1]
    assert kwargs["gemm_type"] == quantization.GEMMType.WGRAD
    assert args[6] is None

    # grad with TN layout defaults to FPROP
    res_f, _, _, _ = custom_gemm(a, b, workspace=None, grad=True, layout="TN")
    args, kwargs = quantizer.calls[-1]
    assert kwargs["gemm_type"] == quantization.GEMMType.FPROP

    # out_dtype resolution: None -> A.dtype; explicit overrides
    out_dtype_seen = []

    class _DtypeQuantizer:
        def qgemm(self, *args, **kwargs):
            out_dtype_seen.append(args[3])
            return torch.zeros(args[0].shape[0], args[1].shape[0])

    a_bf16 = _FakeCustomTensor(
        data=a_data,
        scale=torch.ones(1),
        original_shape=(4, 6),
        dtype=torch.bfloat16,
        quantizer=_DtypeQuantizer(),
    )
    b_bf16 = _FakeCustomTensor(
        data=b_data,
        scale=torch.ones(1),
        original_shape=(8, 6),
        dtype=torch.bfloat16,
        quantizer=_DtypeQuantizer(),
    )
    custom_gemm(a_bf16, b_bf16, workspace=None)
    assert out_dtype_seen[-1] == torch.bfloat16
    custom_gemm(a_bf16, b_bf16, workspace=None, out_dtype=torch.float32)
    assert out_dtype_seen[-1] == torch.float32

    # quantizer falls back to B when A has none; error when neither has one
    a_noq = _FakeCustomTensor(data=a_data, scale=torch.ones(1), original_shape=(4, 6))
    res_bq, _, _, _ = custom_gemm(a_noq, b, workspace=None)
    assert res_bq.shape == (8, 4)
    b_noq = _FakeCustomTensor(data=b_data, scale=torch.ones(1), original_shape=(8, 6))
    with pytest.raises(ValueError):
        custom_gemm(a_noq, b_noq, workspace=None)


def test_custom_gemm_validation_errors():
    def _q():
        return _RecordingQuantizer()

    def _t(**kw):
        base = dict(
            data=torch.zeros(8, 6),
            scale=torch.ones(1),
            data_t=torch.zeros(6, 8),
            scale_t=torch.ones(1),
            original_shape=(8, 6),
            quantizer=_q(),
        )
        base.update(kw)
        return _FakeCustomTensor(**base)

    # custom_gemm swaps A and B: after swap A = second arg, B = first arg
    a = _t()  # will serve as activation (arg2)
    b = _t(data=torch.zeros(4, 6), data_t=torch.zeros(6, 4), original_shape=(4, 6))  # weight (arg1)
    # non custom tensors rejected
    with pytest.raises(TypeError):
        custom_gemm(torch.zeros(2, 2), a, workspace=None)
    with pytest.raises(TypeError):
        custom_gemm(b, torch.zeros(2, 2), workspace=None)

    # FPROP: qx = arg2.data (activation), sx = arg2.scale,
    #        qw = arg1.data (weight), sw = arg1.scale, original_shape = arg2.original_shape
    with pytest.raises(ValueError, match="activation data"):
        custom_gemm(b, _t(data=None), workspace=None)
    with pytest.raises(ValueError, match="activation scale"):
        custom_gemm(b, _t(scale=None), workspace=None)
    with pytest.raises(ValueError, match="weight data"):
        custom_gemm(_t(data=None), a, workspace=None)
    with pytest.raises(ValueError, match="weight scale"):
        custom_gemm(_t(scale=None), a, workspace=None)
    with pytest.raises(ValueError, match="original_shape"):
        custom_gemm(b, _t(original_shape=None), workspace=None)

    # DGRAD: qdy = arg2.data, sdy = arg2.scale, qw_t = arg1.data_t, sw_t = arg1.scale_t
    with pytest.raises(ValueError, match="gradient data"):
        custom_gemm(b, _t(data=None), workspace=None, grad=True, layout="NN")
    with pytest.raises(ValueError, match="gradient scale"):
        custom_gemm(b, _t(scale=None), workspace=None, grad=True, layout="NN")
    with pytest.raises(ValueError, match="transposed quantized weight data"):
        custom_gemm(_t(data_t=None), a, workspace=None, grad=True, layout="NN")
    with pytest.raises(ValueError, match="transposed weight scale"):
        custom_gemm(_t(scale_t=None), a, workspace=None, grad=True, layout="NN")

    # WGRAD: qdy_t = arg2.data_t, sdy_t = arg2.scale_t, qx_t = arg1.data_t, sx_t = arg1.scale_t
    with pytest.raises(ValueError, match="transposed quantized gradient data"):
        custom_gemm(b, _t(data_t=None), workspace=None, grad=True, layout="NT")
    with pytest.raises(ValueError, match="transposed gradient scale"):
        custom_gemm(b, _t(scale_t=None), workspace=None, grad=True, layout="NT")
    with pytest.raises(ValueError, match="transposed quantized activation data"):
        custom_gemm(_t(data_t=None), a, workspace=None, grad=True, layout="NT")
    with pytest.raises(ValueError, match="transposed activation scale"):
        custom_gemm(_t(scale_t=None), a, workspace=None, grad=True, layout="NT")


@requires_float8_cast
def test_custom_gemm_end_to_end_with_nvfp4_ref():
    F = recipe_utils.Fp4Formats
    torch.manual_seed(2)
    qx_quant = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1)
    qw_quant = nvfp4_ref.NVFP4QuantizerRef(dtype=F.E2M1, quant_tile_shape=(16, 16))
    x = torch.randn(32, 32, dtype=torch.float32)
    w = torch.randn(32, 32, dtype=torch.float32)
    qx = qx_quant.quantize(x)  # data [32,16] rows=M, cols=K/2, original_shape (32,32)
    qw = qw_quant.quantize(w)  # data [32,16]
    # qgemm expects qw [N, K] (note: the dispatcher passes B.data = qw.data which is [N,K])
    res, _, _, _ = custom_gemm(qx, qw, workspace=None)
    assert res.shape == (32, 32)
    assert torch.isfinite(res).all()
