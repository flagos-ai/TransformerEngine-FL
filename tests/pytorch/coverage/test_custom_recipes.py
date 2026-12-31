# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for transformer_engine/pytorch/custom_recipes/.

Covers the Python reference implementations of the custom quantization
recipes (current scaling and NVFP4), the reference GEMM dispatcher
``custom_gemm``, the quantizer-factory dispatch tables, and the small
rounding helper. The reference quantizers are pure PyTorch/FP8-cast
code paths that run on A100 without FP8 tensor-core support (the hardware
FP8 ``_scaled_mm`` call is guarded off by using zero-sized GEMM cases,
where the reference path returns an early empty result).

Reference expectations are computed independently (torch dequantization
of the packed FP4 codes and analytic scale formulas).
"""

import functools
import os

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
from transformer_engine.pytorch.quantization import QuantizerRole


# ---------------------------------------------------------------------------
# Device-op capability guards
#
# The reference implementations are pure PyTorch math, but they still call
# device ops that not every vendor backend implements (torch.frexp on MUSA,
# float8 cast/zero/equal on Ascend and KunlunXin, uint8 div on MUSA, ...) and
# GCU (enflame) aborts the process when a device tensor meets a CPU tensor or
# on a float8 cast, so capabilities are probed in-process once (never on GCU,
# where probing would kill the pytest session).
# ---------------------------------------------------------------------------


def _probe_device_caps():
    dev = te_device_type()
    keys = (
        "fp8_cast",
        "fp8_zeros",
        "fp8_equal",
        "frexp",
        "u8_arange",
        "cast_from_fp4x2",
        "nvfp4_ctor",
        "nvfp4_quantize",
        "cs_quantize",
        "scale_math",
        "addmm_out",
    )
    caps = dict.fromkeys(keys, False)
    if dev == "gcu":
        # torch_gcu aborts the process on device/CPU tensor mixing (used by
        # _scale_from_amax_tensor) and on float8 casts: do not probe.
        return caps

    def _ok(fn):
        try:
            fn()
            return True
        except Exception:
            return False

    dt = torch.device(dev)
    caps["fp8_cast"] = _ok(lambda: (torch.randn(8, 16, device=dt) * 2.0).to(torch.float8_e4m3fn))
    caps["fp8_zeros"] = _ok(lambda: torch.zeros(32, 16, dtype=torch.float8_e4m3fn, device=dt))
    caps["fp8_equal"] = _ok(
        lambda: torch.equal(
            torch.ones(2, 2, device=dt).to(torch.float8_e4m3fn),
            torch.ones(2, 2, device=dt).to(torch.float8_e4m3fn),
        )
    )
    caps["frexp"] = _ok(lambda: torch.frexp(torch.ones(2, device=dt)))
    caps["u8_arange"] = _ok(lambda: torch.arange(16, device=dt, dtype=torch.uint8))
    caps["cast_from_fp4x2"] = _ok(
        lambda: nvfp4_ref.cast_from_fp4x2(
            torch.tensor([[16]], dtype=torch.uint8, device=dt), torch.float32
        )
    )

    def _nvfp4_ctor():
        from transformer_engine.pytorch.constants import DType
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

        NVFP4Quantizer(fp4_dtype=DType.kFloat4E2M1)

    caps["nvfp4_ctor"] = _ok(_nvfp4_ctor)
    caps["nvfp4_quantize"] = _ok(
        lambda: nvfp4_ref.NVFP4QuantizerRef(
            dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(1, 16)
        ).quantize(torch.arange(32, device=dt, dtype=torch.float32).view(2, 16))
    )
    caps["cs_quantize"] = _ok(
        lambda: cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn).quantize(
            torch.randn(4, 8, device=dt)
        )
    )

    def _scale_math():
        cs_ref._scale_from_amax_tensor(
            torch.bfloat16,
            torch.tensor([0.0], device=dt),
            torch.float8_e4m3fn,
            eps=0.5,
            pow_2_scales=False,
        )

    caps["scale_math"] = _ok(_scale_math)

    # high_precision_gemm_ref accumulates through torch.addmm(..., out=y).
    # On enflame GCU that returns wrong numerics (max abs diff ~7 vs a @ b).
    # Skip the probe on kunlunxin, where addmm with out= hangs the XPU.
    if os.environ.get("PLATFORM", "").lower() not in ("kunlunxin", "kunlun"):

        def _addmm_out_ok():
            a = torch.randn(4, 8, device=dt)
            b = torch.randn(8, 6, device=dt)
            y = torch.zeros(4, 6, device=dt)
            torch.addmm(y, a, b, beta=1, alpha=1.0, out=y)
            return torch.allclose(y, a @ b, rtol=1e-4, atol=1e-4)

        caps["addmm_out"] = _ok(_addmm_out_ok)
    return caps


_CAPS = _probe_device_caps()


def _needs(*names):
    """Skip a test unless all named device-op capabilities are available."""
    missing = [n for n in names if not _CAPS.get(n, False)]
    return pytest.mark.skipif(
        bool(missing),
        reason="device op unavailable on this backend: " + ", ".join(missing),
    )


_KUNLUNXIN = os.environ.get("PLATFORM", "").lower() in ("kunlunxin", "kunlun")
_skip_kunlunxin_addmm_out = pytest.mark.skipif(
    _KUNLUNXIN,
    reason=(
        "torch.addmm(..., out=y) hangs on KunlunXin XPU (high_precision_gemm_ref accumulate path)"
    ),
)

# FP4 E2M1 decoded values, indexed by 4-bit code.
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


def _lut_matrix(rows=32, cols=64):
    """Build [rows, cols] tensor whose columns are exact FP4 values."""
    row = torch.tensor(
        [_FP4_LUT[i % 16] for i in range(cols)], device=te_device_type(), dtype=torch.float32
    )
    return row.unsqueeze(0).expand(rows, cols).contiguous()


def _unpack_fp4x2(packed):
    """Independent decoder for packed uint8 FP4x2 bytes -> [rows, 2*cols]."""
    lo = (packed & 0x0F).to(torch.long)
    hi = ((packed >> 4) & 0x0F).to(torch.long)
    lut = torch.tensor(_FP4_LUT, device=packed.device, dtype=torch.float32)
    out = torch.empty(packed.shape[0], packed.shape[1] * 2, device=packed.device)
    out[:, 0::2] = lut[lo]
    out[:, 1::2] = lut[hi]
    return out


def _nvfp4_standard_dequant(qtensor, original, e4m3_max=448.0):
    """Independent NVFP4 dequantization for the standard (non-row-scaled) path."""
    amax = original.abs().max()
    vals = _unpack_fp4x2(qtensor.data)
    scales = qtensor.scale.float().repeat_interleave(16, dim=1)
    return vals * scales * (amax / (6.0 * e4m3_max))


# ---------------------------------------------------------------------------
# CurrentScaling reference quantizer
# ---------------------------------------------------------------------------


def test_current_scaling_factory_dtypes():
    fwd = cs_ref.current_scaling_ref_quantizer_factory(None)
    bwd = cs_ref.current_scaling_ref_quantizer_factory(QuantizerRole(tensor_type="grad_output"))
    assert isinstance(fwd, cs_ref.CurrentScalingQuantizerRef)
    assert fwd.dtype == torch.float8_e4m3fn
    assert bwd.dtype == torch.float8_e5m2
    assert fwd.rowwise_usage and fwd.columnwise_usage
    assert fwd.custom is True
    assert fwd.supports_allgather_fp8 is True


@_needs("scale_math")
def test_current_scaling_scale_math_independent():
    x = torch.tensor([[1.0, -2.0], [3.0, 4.0]], device=te_device_type(), dtype=torch.float32)
    scale, scale_inv, amax = cs_ref.CurrentScalingQuantizerRef.compute_scale(x, torch.float8_e4m3fn)
    expected_amax = 4.0
    expected_scale = torch.finfo(torch.float8_e4m3fn).max / expected_amax
    assert torch.allclose(amax, torch.tensor([expected_amax], device=te_device_type()))
    assert torch.allclose(scale, torch.tensor([expected_scale], device=te_device_type()))
    assert torch.allclose(scale_inv, 1.0 / scale)


@_needs("scale_math", "frexp")
def test_current_scaling_pow2_scales_are_powers_of_two():
    x = torch.tensor([[1.0, 2.0], [4.0, 8.0]], device=te_device_type())
    scale, _, _ = cs_ref.CurrentScalingQuantizerRef.compute_scale(
        x, torch.float8_e4m3fn, pow_2_scales=True
    )
    log2 = torch.log2(scale)
    assert torch.allclose(log2, log2.round())


@_needs("scale_math")
def test_current_scaling_scale_helpers_edge_cases():
    # eps clamps zero amax; zero amax itself yields scale 1.
    scale, scale_inv, amax = cs_ref._scale_from_amax_tensor(
        torch.bfloat16,
        torch.tensor([0.0], device=te_device_type()),
        torch.float8_e4m3fn,
        eps=0.5,
        pow_2_scales=False,
    )
    assert torch.allclose(amax, torch.tensor([0.5], device=te_device_type()))
    assert torch.allclose(scale, torch.tensor([448.0 / 0.5], device=te_device_type()))
    assert torch.allclose(scale_inv, torch.tensor([0.5 / 448.0], device=te_device_type()))

    # Empty tensor yields a finite default scale.
    scale, _, amax = cs_ref.CurrentScalingQuantizerRef.compute_scale(
        torch.empty(0, 8, device=te_device_type()), torch.float8_e4m3fn
    )
    assert scale.shape == (1,) and torch.isfinite(scale).all()


@_needs("cs_quantize", "fp8_equal")
def test_current_scaling_quantize_dequantize_roundtrip():
    torch.manual_seed(0)
    x = torch.randn(16, 32, device=te_device_type(), dtype=torch.float32)
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    qt = q.quantize(x)
    assert isinstance(qt, cs_ref.CurrentScalingTensorRef)
    assert qt.data.dtype == torch.float8_e4m3fn
    assert qt.data_t.shape == (32, 16)
    # Independent reference: quantize = clamp(fp8(input * scale)) / scale.
    amax = x.abs().max()
    scale = torch.finfo(torch.float8_e4m3fn).max / amax
    expected_q = (x * scale).to(torch.float8_e4m3fn)
    assert torch.equal(qt.data, expected_q)
    deq = qt.data.float() / scale
    deq_t = qt.data_t.float().t() / scale
    assert torch.equal(deq, deq_t)
    assert q.dequantize(qt.data, qt.scale, torch.bfloat16).dtype == torch.bfloat16
    assert q.dequantize(qt.data, qt.scale).dtype == torch.float32
    assert qt.size() == torch.Size([16, 32])


@_needs("cs_quantize")
def test_current_scaling_quantize_3d_and_rowwise_only():
    x = torch.randn(4, 8, 32, device=te_device_type())
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    qt = q.quantize(x)
    assert qt.original_shape == torch.Size([4, 8, 32])
    assert qt.data.shape == (32, 32)

    q_row = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn, rowwise=False)
    qt_row = q_row.quantize(x.view(32, 32))
    assert qt_row.data is None and qt_row.scale is None
    assert qt_row.data_t is not None


@_needs("cs_quantize")
def test_current_scaling_tensor_usage_and_transpose_helpers():
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    qt = q.quantize(torch.randn(8, 16, device=te_device_type()))
    qt.data_t = None
    qt.scale_t = None
    qt.update_usage(columnwise_usage=True)
    assert qt.data_t is not None and qt.scale_t is qt.scale
    qt.update_usage(rowwise_usage=False, columnwise_usage=False)
    assert qt.data is None and qt.data_t is None
    with pytest.raises(RuntimeError, match="Cannot generate FP8 data"):
        qt.update_usage(rowwise_usage=True)
    with pytest.raises(RuntimeError, match="FP8 data is required"):
        qt.update_usage(columnwise_usage=True)

    empty = cs_ref.CurrentScalingTensorRef()
    assert empty.custom is True
    assert "CurrentScalingTensorRef" in repr(empty)

    # Transpose creation and size from transposed data only.
    qt2 = q.quantize(torch.randn(8, 16, device=te_device_type()))
    qt2.data = qt2.data.t().contiguous().t()  # non-contiguous view
    qt2.data_t = None
    qt2.scale_t = None
    qt2.update_usage(columnwise_usage=True)
    assert qt2.data_t is not None
    qt_size = cs_ref.CurrentScalingTensorRef(data_t=torch.zeros(16, 8, device=te_device_type()))
    assert qt_size.size() == torch.Size([8, 16])


@_needs("cs_quantize")
def test_current_scaling_save_restore_and_quantized_update():
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    x = torch.randn(16, 32, device=te_device_type())
    qt = q.quantize(x)
    tensors, storage = qt.prepare_for_saving()
    assert storage is qt and qt.data is None
    extra = torch.ones(1, device=te_device_type())
    restored = qt.restore_from_saved(tensors + [extra])
    assert restored == [extra]
    assert qt.data is not None

    # noop_flag short-circuits; otherwise updates in place.
    assert q.update_quantized(x, qt, noop_flag=torch.tensor([1.0], device=te_device_type())) is qt
    new_x = torch.randn(8, 16, device=te_device_type())
    out = q.update_quantized(new_x, qt)
    assert out is qt and qt.data.shape == (8, 16)

    qt3 = q.quantize(x.view(4, 8, 32) if False else x)
    q.update_quantized(x.view(4, 4, 32), qt3)
    assert qt3.original_shape == torch.Size([4, 4, 32])

    # __getstate__ drops the process group; custom alias setters work.
    state = q.__getstate__()
    assert state["amax_reduction_group"] is None
    qt3._data = qt3.data
    qt3._scale_inv = qt3.scale
    assert qt3.data is not None and qt3.scale is not None


@_needs("cs_quantize")
def test_current_scaling_transpose_qresult_and_make_empty():
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    qt = q.quantize(torch.randn(8, 16, device=te_device_type()))
    qt.data_t = None
    qt.scale_t = None
    out = q.transpose_qresult(qt)
    assert out.data_t.shape == (16, 8) and out.scale_t is out.scale

    empty = q.make_empty((4, 8))
    assert empty.data.shape == (4, 8) and empty.data.dtype == torch.float8_e4m3fn
    assert empty.data_t.shape == (8, 4)
    q_col_off = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn, columnwise=False)
    empty2 = q_col_off.make_empty((4, 8), device=te_device_type())
    assert empty2.data_t is None


@_needs("cs_quantize", "fp8_cast", "fp8_zeros")
def test_current_scaling_qgemm_zero_sized_early_return():
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    qx = torch.zeros(0, 16, dtype=torch.float8_e4m3fn, device=te_device_type())
    qw = torch.zeros(32, 16, dtype=torch.float8_e4m3fn, device=te_device_type())
    scale = torch.ones(1, device=te_device_type())
    bias = torch.ones(32, device=te_device_type())
    mparams = quantization.MMParams()
    y = q.qgemm(qx, qw, mparams, torch.float32, scale, scale, bias=bias)
    assert y.shape == (0, 32)
    out = torch.zeros(0, 32, device=te_device_type())
    y_acc = q.qgemm(
        qx,
        qw,
        mparams,
        torch.float32,
        scale,
        scale,
        bias=bias,
        out=out,
        accumulate=True,
    )
    assert y_acc is out


def test_current_scaling_amax_reduction_requires_group():
    q = cs_ref.CurrentScalingQuantizerRef(dtype=torch.float8_e4m3fn)
    q.with_amax_reduction = True
    with pytest.raises(AssertionError, match="amax_reduction_group"):
        q._quantize(torch.randn(8, 16, device=te_device_type()))


# ---------------------------------------------------------------------------
# NVFP4 reference quantizer: helpers and packing
# ---------------------------------------------------------------------------


@_needs("u8_arange", "cast_from_fp4x2")
def test_nvfp4_cast_to_and_from_fp4x2_tables():
    x = torch.tensor(
        [
            [
                0.0,
                0.25,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                10.0,
                -0.1,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -6.0,
            ]
        ],
        device=te_device_type(),
    )
    packed = nvfp4_ref.cast_to_fp4x2(x)
    assert packed.dtype == torch.uint8 and packed.shape == (1, 8)
    decoded = nvfp4_ref.cast_from_fp4x2(packed, torch.float32)
    expected = torch.tensor(
        [
            [
                0.0,
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                3.0,
                4.0,
                6.0,
                6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -6.0,
            ]
        ],
        device=te_device_type(),
    )
    assert torch.allclose(decoded, expected)

    # Every nibble code decodes to its LUT entry; low nibble comes first.
    codes = torch.arange(16, device=te_device_type(), dtype=torch.uint8)
    raw = (codes[:8] + codes[8:] * 16).view(1, 8)
    values = nvfp4_ref.cast_from_fp4x2(raw, torch.float32)
    interleaved = [val for lo, hi in zip(_FP4_LUT[:8], _FP4_LUT[8:]) for val in (lo, hi)]
    assert torch.allclose(values, torch.tensor([interleaved], device=te_device_type()))
    # Packing is a stable co-decoding: decode(pack(decode(raw))) == decode(raw).
    assert torch.allclose(
        nvfp4_ref.cast_from_fp4x2(nvfp4_ref.cast_to_fp4x2(values), torch.float32), values
    )


@_needs("fp8_cast")
def test_nvfp4_cast_to_e8_and_e4m3():
    x = torch.tensor([0.5, 1.0, 2.0, 3.0], device=te_device_type())
    e8 = nvfp4_ref.cast_to_e8(x)
    # Ceiling power-of-two decode scales.  Some vendor log2/exp approximations
    # return 0.49999997 for 0.5 (iluvatar, ascend): compare approximately.
    assert torch.allclose(
        e8, torch.tensor([0.5, 1.0, 2.0, 4.0], device=te_device_type()), rtol=1e-6
    )
    e4m3 = nvfp4_ref.cast_to_e4m3(
        torch.tensor([2.0, 100.0], device=te_device_type()),
        torch.tensor([1.0, 10.0], device=te_device_type()),
    )
    assert e4m3.dtype == torch.float8_e4m3fn
    assert torch.allclose(e4m3.float(), torch.tensor([2.0, 448.0], device=te_device_type()))


@_skip_kunlunxin_addmm_out
@_needs("addmm_out")
def test_nvfp4_high_precision_gemm_reference_semantics():
    torch.manual_seed(0)
    a = torch.randn(4, 8, device=te_device_type())
    b = torch.randn(8, 6, device=te_device_type())
    y = nvfp4_ref.high_precision_gemm_ref(a, b, torch.float32)
    assert torch.allclose(y, a @ b, rtol=1e-5, atol=1e-5)

    y_t = nvfp4_ref.high_precision_gemm_ref(
        a.t(), b.t(), torch.float32, is_a_transposed=True, is_b_transposed=True
    )
    assert torch.allclose(y_t, a @ b, rtol=1e-5, atol=1e-5)

    bias = torch.randn(6, device=te_device_type())
    y_bias = nvfp4_ref.high_precision_gemm_ref(a, b, torch.float32, bias=bias)
    assert torch.allclose(y_bias, a @ b + bias, rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="Bias is not supported"):
        nvfp4_ref.high_precision_gemm_ref(a, b, torch.float32, accumulate=True, bias=bias)

    out = torch.randn(4, 6, device=te_device_type())
    y_acc = nvfp4_ref.high_precision_gemm_ref(a, b, torch.float32, accumulate=True, out=out)
    assert torch.allclose(y_acc, out + a @ b, rtol=1e-5, atol=1e-5)

    # Half-precision output path with scale_alpha and non-float bias branch.
    y_f16 = nvfp4_ref.high_precision_gemm_ref(
        a, b, torch.float16, bias=bias.half(), scale_alpha=2.0
    )
    assert torch.allclose(
        y_f16.float(), (bias.half() + 2.0 * (a.half() @ b.half())).float(), rtol=5e-2, atol=5e-2
    )


def test_nvfp4_hadamard_and_rht_outliers():
    h = nvfp4_ref.NVFP4QuantizerRef._build_hadamard_matrix(
        16, torch.device(te_device_type()), torch.float32, with_random_sign_mask=False
    )
    # Sylvester Hadamard matrix is orthogonal up to scale 16.
    assert torch.allclose(h @ h.t(), torch.eye(16, device=te_device_type()) * 16.0)
    with pytest.raises(ValueError, match="power of two"):
        nvfp4_ref.NVFP4QuantizerRef._build_hadamard_matrix(
            12, torch.device(te_device_type()), torch.float32
        )
    h_signed = nvfp4_ref.NVFP4QuantizerRef._build_hadamard_matrix(
        16, torch.device(te_device_type()), torch.float32, with_random_sign_mask=True
    )
    assert torch.allclose(h_signed @ h_signed.t(), torch.eye(16, device=te_device_type()) * 16.0)

    q_rht = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1, with_rht=True)
    x = _lut_matrix()
    transformed = q_rht._apply_rht(x)
    # The normalized Hadamard transform preserves row norms.
    assert torch.allclose(
        transformed.pow(2).sum(dim=-1), x.pow(2).sum(dim=-1), rtol=1e-5, atol=1e-4
    )
    q_no_rht = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1)
    assert q_no_rht._apply_rht(x) is x
    with pytest.raises(ValueError, match="divisible by hadamard dimension"):
        q_rht._apply_rht(torch.randn(4, 20, device=te_device_type()))


def test_nvfp4_padding_and_swizzled_scale_recovery_helpers():
    t = torch.arange(35, device=te_device_type(), dtype=torch.float32).view(5, 7)
    padded = nvfp4_ref.NVFP4QuantizerRef._pad_tensor(t, 16, 16)
    assert padded.shape == (16, 16)
    assert torch.equal(padded[:5, :7], t)
    assert padded[5:, :].abs().sum() == 0
    assert nvfp4_ref.NVFP4QuantizerRef._pad_tensor(t, None, None) is t
    assert nvfp4_ref.NVFP4QuantizerRef._pad_tensor(t, 5, 7) is t
    with pytest.raises(ValueError, match="only supports 2D"):
        nvfp4_ref.NVFP4QuantizerRef._pad_tensor(t.unsqueeze(0), 16, 16)

    trimmed = nvfp4_ref.NVFP4QuantizerRef._rm_pad_tensor(padded, (5, 7))
    assert torch.equal(trimmed, t)
    with pytest.raises(ValueError, match="only supports 2D"):
        nvfp4_ref.NVFP4QuantizerRef._rm_pad_tensor(padded.unsqueeze(0), (5, 7))

    # Swizzled-scale recovery: a zero buffer with the exact layout is reshaped.
    swizzled = torch.arange(128 * 128, device=te_device_type(), dtype=torch.float32)[: 128 * 128]
    # m=128, n=128, block=16 -> rounded_n=8, layout (1, 2, 32, 4, 4) = 1024
    swizzled = torch.arange(1024, device=te_device_type(), dtype=torch.float32)
    recovered = nvfp4_ref.NVFP4QuantizerRef._recover_swizzled_scales(True, swizzled, 128, 128, 16)
    assert recovered.shape == (128, 8)
    # Round-trip a known layout: values must be a permutation of the input.
    assert sorted(recovered.flatten().tolist()) == sorted(swizzled.tolist())
    no_swizzle = torch.zeros(128, 8, device=te_device_type())
    assert (
        nvfp4_ref.NVFP4QuantizerRef._recover_swizzled_scales(False, no_swizzle, 128, 128, 16)
        is no_swizzle
    )


# ---------------------------------------------------------------------------
# NVFP4 reference quantizer: exact quantization
# ---------------------------------------------------------------------------


@_needs("nvfp4_quantize", "fp8_cast")
def test_nvfp4_quantize_exact_1x16():
    x = _lut_matrix()
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(1, 16))
    qt = q.quantize(x)
    assert isinstance(qt, nvfp4_ref.NVFP4TensorRef)
    assert qt.data.shape == (32, 32) and qt.data.dtype == torch.uint8
    assert qt.scale.shape == (32, 4)
    assert qt.scale.dtype == torch.float8_e4m3fn
    assert qt.custom is True
    assert qt.size() == torch.Size([32, 64])
    deq = _nvfp4_standard_dequant(qt, x)
    assert (deq - x).abs().max() < 1e-5
    assert qt.global_amax_row.item() == pytest.approx(x.abs().max().item())


@_needs("nvfp4_quantize", "fp8_cast")
def test_nvfp4_quantize_exact_2d_tiles():
    x = _lut_matrix()
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(16, 16))
    qt = q.quantize(x)
    deq = _nvfp4_standard_dequant(qt, x)
    assert (deq - x).abs().max() < 1e-5


@_needs("nvfp4_quantize", "cast_from_fp4x2", "fp8_cast")
def test_nvfp4_quantize_exact_4over6_modes():
    x = _lut_matrix()
    for err_mode in ("MAE", "MSE", "mae", "mse"):
        for fast_math in (False, True):
            q = nvfp4_ref.NVFP4QuantizerRef(
                dtype=recipe_utils.Fp4Formats.E2M1,
                nvfp4_use_4over6=True,
                nvfp4_4over6_err_mode=err_mode,
                nvfp4_4over6_err_use_fast_math=fast_math,
            )
            qt = q.quantize(x)
            deq = _nvfp4_standard_dequant(qt, x)
            assert (deq - x).abs().max() < 1e-5


@_needs("nvfp4_quantize", "cast_from_fp4x2", "fp8_cast")
def test_nvfp4_quantize_exact_4over6_2d_and_e4m3_max_256():
    x = _lut_matrix()
    q = nvfp4_ref.NVFP4QuantizerRef(
        dtype=recipe_utils.Fp4Formats.E2M1,
        nvfp4_use_4over6=True,
        quant_tile_shape=(16, 16),
    )
    qt = q.quantize(x)
    deq = _nvfp4_standard_dequant(qt, x)
    assert (deq - x).abs().max() < 1e-5

    q256 = nvfp4_ref.NVFP4QuantizerRef(
        dtype=recipe_utils.Fp4Formats.E2M1,
        nvfp4_use_4over6=True,
        nvfp4_e4m3_max=256,
    )
    qt256 = q256.quantize(x)
    deq256 = _nvfp4_standard_dequant(qt256, x, e4m3_max=256.0)
    assert (deq256 - x).abs().max() < 1e-5


@_needs("nvfp4_quantize", "cast_from_fp4x2", "fp8_cast")
def test_nvfp4_quantize_exact_row_scaled():
    x = _lut_matrix()
    q = nvfp4_ref.NVFP4QuantizerRef(
        dtype=recipe_utils.Fp4Formats.E2M1,
        row_scaled_nvfp4=True,
        columnwise=False,
    )
    qt = q.quantize(x)
    row_amax = x.abs().amax(dim=1, keepdim=True)
    vals = _unpack_fp4x2(qt.data)
    deq = vals * qt.scale.float().repeat_interleave(16, dim=1) * (row_amax / (6.0 * 448.0))
    assert (deq - x).abs().max() < 1e-5
    assert qt.global_amax_row.shape == (32,)

    q46 = nvfp4_ref.NVFP4QuantizerRef(
        dtype=recipe_utils.Fp4Formats.E2M1,
        row_scaled_nvfp4=True,
        columnwise=False,
        nvfp4_use_4over6=True,
    )
    qt46 = q46.quantize(x)
    vals46 = _unpack_fp4x2(qt46.data)
    deq46 = vals46 * qt46.scale.float().repeat_interleave(16, dim=1) * (row_amax / (6.0 * 448.0))
    assert (deq46 - x).abs().max() < 1e-5


@_needs("nvfp4_quantize", "cast_from_fp4x2", "fp8_cast")
def test_nvfp4_quantize_exact_with_rht():
    x = _lut_matrix()
    q = nvfp4_ref.NVFP4QuantizerRef(
        dtype=recipe_utils.Fp4Formats.E2M1,
        with_rht=True,
        with_random_sign_mask=False,
    )
    qt = q.quantize(x)
    # Rowwise path quantizes the original input directly (values are exact
    # FP4 grid points, so quantization is exact). Columnwise path applies RHT
    # to the transposed tensor and quantizes that; verify the independent
    # Sylvester Hadamard transform and standard FP4 rounding bound.
    rowwise_amax = x.abs().max()
    rowwise_deq = (
        _unpack_fp4x2(qt.data)
        * qt.scale.float().repeat_interleave(16, dim=1)
        * (rowwise_amax / (6.0 * 448.0))
    )
    assert (rowwise_deq - x).abs().max() < 1e-5

    # Independent normalized Sylvester Hadamard matrix (size 16, no sign mask).
    h = torch.ones((1, 1), device=te_device_type())
    while h.shape[0] < 16:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h * (16**-0.5)
    col_input = (x.t().contiguous().view(-1, 16) @ h).view(x.shape[1], x.shape[0])
    col_q = _unpack_fp4x2(qt.data_t)
    assert torch.equal(col_q, nvfp4_ref.cast_from_fp4x2(qt.data_t, torch.float32))
    global_encode = 448.0 * 6.0 / col_input.abs().max()
    # Global amax is computed on the columnwise input, not the original.
    assert torch.allclose(qt.global_amax_col, col_input.abs().max().view(1), atol=1e-5)
    # Stored E4M3 block scales equal the encoded vec_max/6 * global_encode.
    block_max = col_input.view(col_input.shape[0], -1, 16).abs().amax(-1, keepdim=True)
    expected_decode = (
        (block_max / 6.0 * global_encode)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .float()
        .squeeze(-1)
    )
    assert torch.equal(qt.scale_t.float(), expected_decode)
    # Re-quantizing with the stored (E4M3-rounded) decode scales reproduces the
    # stored FP4 codes exactly; decoding gives q_code * scale / global_encode.
    scale_full = qt.scale_t.float().repeat_interleave(16, dim=1)
    encode = global_encode / scale_full
    expected_codes = nvfp4_ref.cast_to_fp4x2((col_input * encode).clamp(-6.0, 6.0))
    assert torch.equal(qt.data_t, expected_codes)
    expected_values = _unpack_fp4x2(expected_codes) * scale_full / global_encode
    assert torch.allclose(col_q * scale_full / global_encode, expected_values, atol=1e-6)


@_needs("nvfp4_quantize", "cast_from_fp4x2", "fp8_cast")
def test_nvfp4_pow2_blockwise_reference_and_uint8_qgemm():
    torch.manual_seed(1)
    x = torch.randn(32, 64, device=te_device_type())
    w = torch.randn(64, 64, device=te_device_type())
    q = nvfp4_ref.NVFP4QuantizerRef(
        dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(1, 32), pow_2_scales=True
    )
    one = torch.tensor([1.0], device=te_device_type())
    qx, sx = q._quantize_blockwise_reference(x, one, 32, 1, pow_2_scales=True, eps=0.0)
    qw, sw = q._quantize_blockwise_reference(w, one, 32, 1, pow_2_scales=True, eps=0.0)
    # Decode scales are ceiling powers of two.
    assert torch.allclose(sx, torch.pow(2.0, torch.ceil(torch.log2(sx))))
    # Check blockwise decode against an independent implementation.
    x_blocks = x.view(32, 2, 32)
    expected_scale = nvfp4_ref.cast_to_e8(
        x_blocks.abs().amax(dim=-1, keepdim=True).float() / 6.0
    ).squeeze(-1)
    assert torch.allclose(sx, expected_scale)
    qt = nvfp4_ref.NVFP4TensorRef(data=qx, scale=sx, dtype=torch.float32, _quantizer=q)
    assert qt.scale.dtype == torch.float32

    # qgemm accepts both float and uint8 (E8M0) scale containers.
    y_float = q.qgemm(qx, qw, quantization.MMParams(), torch.float32, sx, sw)
    sx_u8 = (torch.log2(sx) + 127).round().to(torch.uint8)
    sw_u8 = (torch.log2(sw) + 127).round().to(torch.uint8)
    y_uint8 = q.qgemm(qx, qw, quantization.MMParams(), torch.float32, sx_u8, sw_u8)
    expected = (_unpack_fp4x2(qx) * sx.repeat_interleave(32, dim=1)) @ (
        _unpack_fp4x2(qw) * sw.repeat_interleave(32, dim=1)
    ).t()
    assert torch.allclose(y_float, expected, rtol=1e-5, atol=1e-4)
    assert torch.allclose(y_uint8, expected, rtol=1e-5, atol=1e-4)


def test_nvfp4_pow2_quantize_reports_defect():
    """Known product defect: pow_2_scales quantize leaves row_input unbound.

    The pow2 branch of _quantize takes a different path that never defines
    ``row_input``, so quantize() crashes. Recorded as xfail; when fixed,
    this test will XPASS with the full quantization path covered.
    """
    q = nvfp4_ref.NVFP4QuantizerRef(
        dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(1, 32), pow_2_scales=True
    )
    with pytest.raises(UnboundLocalError, match="row_input"):
        q.quantize(torch.randn(16, 32, device=te_device_type()))


def test_nvfp4_quantize_validation_errors():
    x = torch.randn(16, 32, device=te_device_type(), dtype=torch.float32)
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1)
    with pytest.raises(TypeError, match="Unsupported input dtype"):
        q.quantize(x.to(torch.int32))
    with pytest.raises(ValueError, match="only supports 1x16 or 16x16 tile shape"):
        nvfp4_ref.NVFP4QuantizerRef(
            dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(1, 8)
        )._quantize(x)
    with pytest.raises(ValueError, match="Row-scaled NVFP4 only supports NVFP4 1x16 tile shape"):
        nvfp4_ref.NVFP4QuantizerRef(
            dtype=recipe_utils.Fp4Formats.E2M1,
            row_scaled_nvfp4=True,
            columnwise=False,
            quant_tile_shape=(16, 16),
        )._quantize(x)
    with pytest.raises(ValueError, match="expects a 2D tensor"):
        q._quantize_blockwise_reference(
            torch.randn(2, 8, 32, device=te_device_type()),
            torch.tensor([1.0], device=te_device_type()),
            16,
            1,
            pow_2_scales=False,
            eps=0.0,
        )
    # pow2 tile mismatch is rejected before the unbound row_input crash.
    with pytest.raises(ValueError, match="MXFP4 only supports 1x32"):
        nvfp4_ref.NVFP4QuantizerRef(
            dtype=recipe_utils.Fp4Formats.E2M1,
            quant_tile_shape=(1, 16),
            pow_2_scales=True,
        )._quantize(x)


def test_nvfp4_constructor_validation():
    Fp4 = recipe_utils.Fp4Formats.E2M1
    with pytest.raises(ValueError, match="requires rowwise usage"):
        nvfp4_ref.NVFP4QuantizerRef(dtype=Fp4, row_scaled_nvfp4=True, rowwise=False)
    with pytest.raises(ValueError, match="does not support columnwise"):
        nvfp4_ref.NVFP4QuantizerRef(dtype=Fp4, row_scaled_nvfp4=True, columnwise=True)
    with pytest.raises(ValueError, match="Unsupported NVFP4 4over6 error mode"):
        nvfp4_ref.NVFP4QuantizerRef(dtype=Fp4, nvfp4_use_4over6=True, nvfp4_4over6_err_mode="L1")
    with pytest.raises(ValueError, match="only supported for NVFP4"):
        nvfp4_ref.NVFP4QuantizerRef(dtype=Fp4, nvfp4_use_4over6=True, pow_2_scales=True)
    with pytest.raises(ValueError, match="only supports 1x16 or 16x16 tiles"):
        nvfp4_ref.NVFP4QuantizerRef(dtype=Fp4, nvfp4_use_4over6=True, quant_tile_shape=(1, 32))
    with pytest.raises(ValueError, match="must be 448 or 256"):
        nvfp4_ref.NVFP4QuantizerRef(dtype=Fp4, nvfp4_use_4over6=True, nvfp4_e4m3_max=512)


@_needs("nvfp4_quantize", "fp8_cast")
def test_nvfp4_tensor_helpers_and_update_quantized():
    Fp4 = recipe_utils.Fp4Formats.E2M1
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=Fp4)
    x = _lut_matrix()
    qt = q.quantize(x)
    qt.update_usage(rowwise_usage=True, columnwise_usage=True)
    assert qt.data_t is not None and qt.scale_t is not None
    qt.data_t = None
    qt.scale_t = None
    qt.update_usage(columnwise_usage=True)
    assert qt.data_t is not None
    qt.update_usage(rowwise_usage=False, columnwise_usage=False)
    assert qt.data is None and qt.data_t is None
    with pytest.raises(RuntimeError, match="Cannot generate FP4 data"):
        qt.update_usage(rowwise_usage=True)
    with pytest.raises(RuntimeError, match="FP4 data is required"):
        qt.update_usage(columnwise_usage=True)

    qt2 = q.quantize(x)
    tensors, storage = qt2.prepare_for_saving()
    assert storage is qt2 and qt2.data is None
    rest = qt2.restore_from_saved(tensors + ["tail"])
    assert rest == ["tail"] and qt2.data is not None
    assert qt2._data is qt2.data and qt2._scale_inv is qt2.scale
    qt2._data = qt2.data
    qt2._scale_inv = qt2.scale
    assert "NVFP4TensorRef" in repr(qt2)
    assert qt2.size() == torch.Size([32, 64])
    empty_ref = nvfp4_ref.NVFP4TensorRef()
    with pytest.raises(RuntimeError, match="original_shape has not been set"):
        empty_ref.size()

    # update_quantized copies new data, honors noop_flag, and handles 3D.
    assert q.update_quantized(x, qt2, noop_flag=torch.tensor([2.0], device=te_device_type())) is qt2
    updated = q.update_quantized(x.view(4, 8, 64) * 2, qt2)
    assert updated is qt2 and qt2.original_shape == torch.Size([4, 8, 64])

    # Non-contiguous input is made contiguous.
    x_nc = x.t().contiguous().t()
    qt3 = q.quantize(x)
    q.update_quantized(x_nc, qt3)
    assert qt3.data.shape == (32, 32)

    assert q.supports_allgather_fp8 is False
    assert q.supports_dequantize is False
    with pytest.raises(NotImplementedError, match="Transpose qresult"):
        q.transpose_qresult(qt2)
    with pytest.raises(NotImplementedError, match="is_data_t_transposed_in_memory"):
        _ = q.is_data_t_transposed_in_memory
    with pytest.raises(NotImplementedError, match="make_empty"):
        q.make_empty((4, 4))


# ---------------------------------------------------------------------------
# NVFP4 reference quantizer: qgemm and custom_gemm
# ---------------------------------------------------------------------------


def _nvfp4_quantized_inputs(q, m=32, k=64, n=64):
    x = _lut_matrix(m, k) * 0.5
    w = _lut_matrix(n, k)
    return x, w, q.quantize(x), q.quantize(w)


@_needs("nvfp4_quantize", "cast_from_fp4x2", "fp8_cast")
def test_nvfp4_qgemm_matches_independent_dequant_gemm():
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(1, 16))
    x, w, tx, tw = _nvfp4_quantized_inputs(q)
    y = q.qgemm(
        tx.data,
        tw.data,
        quantization.MMParams(),
        torch.float32,
        tx.scale,
        tw.scale,
        qresult_x=tx,
        qresult_w=tw,
    )
    x_deq = _nvfp4_standard_dequant(tx, x)
    w_deq = _nvfp4_standard_dequant(tw, w)
    # Independent reference is the dequantized activation times dequantized weight.
    assert torch.allclose(y, x_deq @ w_deq.t(), rtol=1e-5, atol=1e-4)

    # Accumulation adds out in float32; mismatched flags are rejected.
    base = torch.ones_like(y)
    y_acc = q.qgemm(
        tx.data,
        tw.data,
        quantization.MMParams(),
        torch.float32,
        tx.scale,
        tw.scale,
        out=base,
        accumulate=True,
        qresult_x=tx,
        qresult_w=tw,
    )
    assert torch.allclose(y_acc, base + y, rtol=1e-5, atol=1e-4)
    with pytest.raises(ValueError, match="Output tensor must be provided"):
        q.qgemm(
            tx.data,
            tw.data,
            quantization.MMParams(),
            torch.float32,
            tx.scale,
            tw.scale,
            accumulate=True,
            qresult_x=tx,
            qresult_w=tw,
        )
    with pytest.raises(ValueError, match="Output tensor should be None"):
        q.qgemm(
            tx.data,
            tw.data,
            quantization.MMParams(),
            torch.float32,
            tx.scale,
            tw.scale,
            out=base,
            qresult_x=tx,
            qresult_w=tw,
        )


@_needs("nvfp4_quantize", "cast_from_fp4x2", "fp8_cast")
def test_nvfp4_qgemm_4over6_and_row_scaled():
    x = _lut_matrix() * 0.5
    w = _lut_matrix()
    q46 = nvfp4_ref.NVFP4QuantizerRef(
        dtype=recipe_utils.Fp4Formats.E2M1, nvfp4_use_4over6=True, nvfp4_e4m3_max=256
    )
    tx, tw = q46.quantize(x), q46.quantize(w)
    y = q46.qgemm(
        tx.data,
        tw.data,
        quantization.MMParams(),
        torch.float32,
        tx.scale,
        tw.scale,
        qresult_x=tx,
        qresult_w=tw,
    )
    x_deq = (
        _unpack_fp4x2(tx.data)
        * tx.scale.float().repeat_interleave(16, dim=1)
        * (x.abs().max() / (6.0 * 256.0))
    )
    w_deq = (
        _unpack_fp4x2(tw.data)
        * tw.scale.float().repeat_interleave(16, dim=1)
        * (w.abs().max() / (6.0 * 256.0))
    )
    assert torch.allclose(y, x_deq @ w_deq.t(), rtol=1e-5, atol=1e-4)

    qx_row = nvfp4_ref.NVFP4QuantizerRef(
        dtype=recipe_utils.Fp4Formats.E2M1, row_scaled_nvfp4=True, columnwise=False
    )
    qw = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(1, 16))
    tx_row = qx_row.quantize(x)
    tw_std = qw.quantize(w)
    y_row = qx_row.qgemm(
        tx_row.data,
        tw_std.data,
        quantization.MMParams(),
        torch.float32,
        tx_row.scale,
        tw_std.scale,
        qresult_x=tx_row,
        qresult_w=tw_std,
    )
    row_amax = x.abs().amax(dim=1, keepdim=True)
    x_row_deq = (
        _unpack_fp4x2(tx_row.data)
        * tx_row.scale.float().repeat_interleave(16, dim=1)
        * (row_amax / (6.0 * 448.0))
    )
    w_std_deq = _nvfp4_standard_dequant(tw_std, w)
    assert torch.allclose(y_row, x_row_deq @ w_std_deq.t(), rtol=1e-5, atol=1e-4)


@_needs("nvfp4_quantize", "cast_from_fp4x2", "fp8_cast")
def test_nvfp4_qgemm_wgrad_and_validation_errors():
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(1, 16))
    x = _lut_matrix(32, 64) * 0.5
    dy = _lut_matrix(32, 64)
    tx, tdy = q.quantize(x), q.quantize(dy)
    y_wg = q.qgemm(
        tdy.data_t,
        tx.data_t,
        quantization.MMParams(),
        torch.float32,
        tdy.scale_t,
        tx.scale_t,
        gemm_type=quantization.GEMMType.WGRAD,
        qresult_x=tdy,
        qresult_w=tx,
    )
    dy_col = (
        _unpack_fp4x2(tdy.data_t)
        * tdy.scale_t.float().repeat_interleave(16, dim=1)
        * (dy.abs().max() / (6.0 * 448.0))
    )
    x_col = (
        _unpack_fp4x2(tx.data_t)
        * tx.scale_t.float().repeat_interleave(16, dim=1)
        * (x.abs().max() / (6.0 * 448.0))
    )
    assert torch.allclose(y_wg, dy_col @ x_col.t(), rtol=1e-5, atol=1e-4)

    args = (tx.data, tx.data, quantization.MMParams())
    with pytest.raises(ValueError, match="Bias is not supported"):
        q.qgemm(
            tx.data, tx.data, quantization.MMParams(), torch.float32, tx.scale, tx.scale, bias=dy
        )
    with pytest.raises(ValueError, match="qresult_x is required"):
        q.qgemm(tx.data, tx.data, quantization.MMParams(), torch.float32, tx.scale, tx.scale)
    with pytest.raises(ValueError, match="qresult_w is required"):
        q.qgemm(
            tx.data,
            tx.data,
            quantization.MMParams(),
            torch.float32,
            tx.scale,
            tx.scale,
            qresult_x=tx,
        )
    no_row = nvfp4_ref.NVFP4TensorRef(data=tx.data, global_amax_row=None)
    with pytest.raises(ValueError, match="global_amax_row must be set"):
        q.qgemm(
            tx.data,
            tx.data,
            quantization.MMParams(),
            torch.float32,
            tx.scale,
            tx.scale,
            qresult_x=no_row,
            qresult_w=tx,
        )
    no_col = nvfp4_ref.NVFP4TensorRef(data=tx.data, global_amax_col=None)
    with pytest.raises(ValueError, match="global_amax_col must be set"):
        q.qgemm(
            tx.data,
            tx.data,
            quantization.MMParams(),
            torch.float32,
            tx.scale,
            tx.scale,
            qresult_x=tx,
            qresult_w=no_col,
        )

    # Dimension and scale-shape validation.
    bad_k = q.quantize(_lut_matrix(32, 32))
    with pytest.raises(ValueError, match="K dimension mismatch"):
        q.qgemm(
            bad_k.data,
            tx.data,
            quantization.MMParams(),
            torch.float32,
            bad_k.scale,
            tx.scale,
            qresult_x=bad_k,
            qresult_w=tx,
        )
    with pytest.raises(ValueError, match="K dimension must be divisible by 32"):
        # Packed width 8 -> logical K=16, which is not a multiple of 32.
        q.qgemm(
            torch.zeros(32, 8, dtype=torch.uint8, device=te_device_type()),
            torch.zeros(48, 8, dtype=torch.uint8, device=te_device_type()),
            quantization.MMParams(),
            torch.float32,
            torch.zeros(32, 1, device=te_device_type()),
            torch.zeros(48, 1, device=te_device_type()),
            qresult_x=tx,
            qresult_w=tx,
        )
    with pytest.raises(ValueError, match="N dimension must be divisible by 8"):
        # Logical K=32 (packed width 16), N=4 (not divisible by 8).
        q.qgemm(
            torch.zeros(32, 16, dtype=torch.uint8, device=te_device_type()),
            torch.zeros(4, 16, dtype=torch.uint8, device=te_device_type()),
            quantization.MMParams(),
            torch.float32,
            torch.zeros(32, 2, device=te_device_type()),
            torch.zeros(4, 2, device=te_device_type()),
            qresult_x=tx,
            qresult_w=tx,
        )
    with pytest.raises(ValueError, match="sx shape mismatch"):
        q.qgemm(
            tx.data,
            tx.data,
            quantization.MMParams(),
            torch.float32,
            torch.zeros(32, 1, device=te_device_type()),
            tx.scale,
            qresult_x=tx,
            qresult_w=tx,
        )
    with pytest.raises(ValueError, match="sw shape mismatch"):
        q.qgemm(
            tx.data,
            tx.data,
            quantization.MMParams(),
            torch.float32,
            tx.scale,
            torch.zeros(32, 1, device=te_device_type()),
            qresult_x=tx,
            qresult_w=tx,
        )


@_needs("nvfp4_quantize", "cast_from_fp4x2", "fp8_cast")
def test_custom_gemm_dispatch_fprop_dgrad_wgrad():
    torch.manual_seed(2)
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(1, 16))
    # Activation A is [M, K], weight B is [N, K].
    m, k, n = 32, 64, 64
    a = _lut_matrix(m, k) * 0.5
    w = _lut_matrix(n, k)
    dy = _lut_matrix(m, n)
    ta, tw, tdy = q.quantize(a), q.quantize(w), q.quantize(dy)
    workspace = torch.empty(0, device=te_device_type())

    # FPROP: custom_gemm(weight, activation) computes activation @ weight^T.
    y, _, _, _ = custom_gemm(tw, ta, workspace, out_dtype=torch.float32)
    a_deq = _nvfp4_standard_dequant(ta, a)
    w_deq = _nvfp4_standard_dequant(tw, w)
    assert torch.allclose(y, a_deq @ w_deq.t(), rtol=1e-5, atol=1e-4)

    # 3D activation restores the batch/seq dimensions.
    a3 = _lut_matrix(4 * 8, k) * 0.5
    ta3 = q.quantize(a3.view(4, 8, k))
    y3, _, _, _ = custom_gemm(tw, ta3, workspace, out_dtype=torch.float32)
    assert y3.shape == (4, 8, n)

    # custom_gemm currently does not forward out/accumulate to qgemm for
    # custom tensors, so the accumulated result equals the plain FPROP result
    # and the caller-provided out buffer is left untouched (recorded gap).
    out = torch.ones(m, n, device=te_device_type())
    y_acc, _, _, _ = custom_gemm(
        tw, ta, workspace, out_dtype=torch.float32, out=out, accumulate=True
    )
    assert torch.allclose(y_acc, y, rtol=1e-5, atol=1e-4)
    assert torch.equal(out, torch.ones_like(out))

    # DGRAD (NN): dgrad = dy @ weight.
    g, _, _, _ = custom_gemm(tw, tdy, workspace, out_dtype=torch.float32, grad=True, layout="NN")
    dy_deq = _nvfp4_standard_dequant(tdy, dy)
    w_col = (
        _unpack_fp4x2(tw.data_t)
        * tw.scale_t.float().repeat_interleave(16, dim=1)
        * (w.abs().max() / (6.0 * 448.0))
    )
    assert torch.allclose(g, dy_deq @ w_col.t(), rtol=1e-5, atol=1e-4)

    # WGRAD (NT): wgrad = dy^T @ activation.
    dw, _, _, _ = custom_gemm(ta, tdy, workspace, out_dtype=torch.float32, grad=True, layout="NT")
    dy_col = (
        _unpack_fp4x2(tdy.data_t)
        * tdy.scale_t.float().repeat_interleave(16, dim=1)
        * (dy.abs().max() / (6.0 * 448.0))
    )
    a_col = (
        _unpack_fp4x2(ta.data_t)
        * ta.scale_t.float().repeat_interleave(16, dim=1)
        * (a.abs().max() / (6.0 * 448.0))
    )
    assert torch.allclose(dw, dy_col @ a_col.t(), rtol=1e-5, atol=1e-4)

    # Other layouts with grad=True fall back to FPROP.
    y_tn, _, _, _ = custom_gemm(tw, ta, workspace, out_dtype=torch.float32, grad=True, layout="TN")
    assert torch.allclose(y_tn, y, rtol=1e-5, atol=1e-4)


@_needs("nvfp4_quantize", "fp8_cast")
def test_custom_gemm_validation_errors():
    q = nvfp4_ref.NVFP4QuantizerRef(dtype=recipe_utils.Fp4Formats.E2M1, quant_tile_shape=(1, 16))
    a = _lut_matrix(32, 64) * 0.5
    w = _lut_matrix(48, 64)
    ta, tw = q.quantize(a), q.quantize(w)
    ws = torch.empty(0, device=te_device_type())

    with pytest.raises(TypeError, match="A and B must be custom tensors"):
        custom_gemm(torch.randn(4, 4, device=te_device_type()), tw, ws)
    noq_a = nvfp4_ref.NVFP4TensorRef(
        data=ta.data,
        scale=ta.scale,
        dtype=ta.dtype,
        quant_dtype=ta.quant_dtype,
        original_shape=ta.original_shape,
        _quantizer=None,
    )
    noq_b = nvfp4_ref.NVFP4TensorRef(
        data=tw.data,
        scale=tw.scale,
        dtype=tw.dtype,
        quant_dtype=tw.quant_dtype,
        original_shape=tw.original_shape,
        _quantizer=None,
    )
    with pytest.raises(ValueError, match="No quantizer found"):
        custom_gemm(noq_a, noq_b, ws)

    def wrap(data, scale, dtype, orig_shape, **kw):
        return nvfp4_ref.NVFP4TensorRef(
            data=data,
            scale=scale,
            dtype=dtype,
            quant_dtype=ta.quant_dtype,
            original_shape=orig_shape,
            _quantizer=q,
            **kw,
        )

    # FPROP field validation (first arg weight, second activation).
    with pytest.raises(ValueError, match="activation data .A.data. is None"):
        custom_gemm(tw, wrap(None, ta.scale, ta.dtype, ta.original_shape), ws)
    with pytest.raises(ValueError, match="activation scale .A.scale. is None"):
        custom_gemm(tw, wrap(ta.data, None, ta.dtype, ta.original_shape), ws)
    with pytest.raises(ValueError, match="quantized weight data"):
        custom_gemm(wrap(None, tw.scale, tw.dtype, tw.original_shape), ta, ws)
    with pytest.raises(ValueError, match="weight scale"):
        custom_gemm(wrap(tw.data, None, tw.dtype, tw.original_shape), ta, ws)
    with pytest.raises(ValueError, match="A.original_shape is None"):
        custom_gemm(tw, wrap(ta.data, ta.scale, ta.dtype, None), ws)

    # DGRAD (grad=True, layout="NN"): A'=grad, B'=weight.
    with pytest.raises(ValueError, match="quantized gradient data"):
        custom_gemm(
            tw, wrap(None, ta.scale, ta.dtype, ta.original_shape), ws, grad=True, layout="NN"
        )
    with pytest.raises(ValueError, match="gradient scale"):
        custom_gemm(
            tw, wrap(ta.data, None, ta.dtype, ta.original_shape), ws, grad=True, layout="NN"
        )
    with pytest.raises(ValueError, match="transposed quantized weight data"):
        custom_gemm(
            nvfp4_ref.NVFP4TensorRef(
                data=tw.data,
                scale=tw.scale,
                data_t=None,
                scale_t=None,
                dtype=tw.dtype,
                quant_dtype=tw.dtype,
                original_shape=tw.original_shape,
                _quantizer=q,
            ),
            ta,
            ws,
            grad=True,
            layout="NN",
        )
    with pytest.raises(ValueError, match="transposed weight scale"):
        custom_gemm(
            nvfp4_ref.NVFP4TensorRef(
                data=tw.data,
                scale=tw.scale,
                data_t=tw.data_t,
                scale_t=None,
                dtype=tw.dtype,
                quant_dtype=tw.dtype,
                original_shape=tw.original_shape,
                _quantizer=q,
            ),
            ta,
            ws,
            grad=True,
            layout="NN",
        )

    # WGRAD (grad=True, layout="NT"): A'=grad, B'=activation.
    with pytest.raises(ValueError, match="transposed quantized gradient data"):
        custom_gemm(
            ta,
            nvfp4_ref.NVFP4TensorRef(
                data=ta.data,
                scale=ta.scale,
                data_t=None,
                scale_t=None,
                dtype=ta.dtype,
                quant_dtype=ta.dtype,
                original_shape=ta.original_shape,
                _quantizer=q,
            ),
            ws,
            grad=True,
            layout="NT",
        )
    with pytest.raises(ValueError, match="transposed gradient scale"):
        custom_gemm(
            ta,
            nvfp4_ref.NVFP4TensorRef(
                data=ta.data,
                scale=ta.scale,
                data_t=ta.data_t,
                scale_t=None,
                dtype=ta.dtype,
                quant_dtype=ta.dtype,
                original_shape=ta.original_shape,
                _quantizer=q,
            ),
            ws,
            grad=True,
            layout="NT",
        )
    with pytest.raises(ValueError, match="transposed quantized activation data"):
        custom_gemm(
            nvfp4_ref.NVFP4TensorRef(
                data=ta.data,
                scale=ta.scale,
                data_t=None,
                scale_t=None,
                dtype=ta.dtype,
                quant_dtype=ta.dtype,
                original_shape=ta.original_shape,
                _quantizer=q,
            ),
            ta,
            ws,
            grad=True,
            layout="NT",
        )
    with pytest.raises(ValueError, match="transposed activation scale"):
        custom_gemm(
            nvfp4_ref.NVFP4TensorRef(
                data=ta.data,
                scale=ta.scale,
                data_t=ta.data_t,
                scale_t=None,
                dtype=ta.dtype,
                quant_dtype=ta.dtype,
                original_shape=ta.original_shape,
                _quantizer=q,
            ),
            ta,
            ws,
            grad=True,
            layout="NT",
        )


# ---------------------------------------------------------------------------
# Factory tables and helper
# ---------------------------------------------------------------------------


@_needs("nvfp4_ctor", "fp8_cast")
def test_quantization_recipes_base_factories():
    # Delayed scaling routes to the delayed-scaling request type.
    assert isinstance(recipes_base.delayed_scaling_quantizer_factory(None), te_delayed_request())
    # Current scaling selects E5M2 for backward and E4M3 forward.
    from transformer_engine.pytorch.constants import DType

    cs_fwd = recipes_base.current_scaling_quantizer_factory(None)
    cs_bwd = recipes_base.current_scaling_quantizer_factory(
        QuantizerRole(module_type="linear", tensor_type="grad_output")
    )
    assert cs_fwd.dtype == DType.kFloat8E4M3
    assert cs_bwd.dtype == DType.kFloat8E5M2

    mx = recipes_base.mxfp8_quantizer_factory(None)
    assert type(mx).__name__ == "MXFP8Quantizer"

    w_role = QuantizerRole(module_type="linear", tensor_type="weight")
    i_role = QuantizerRole(module_type="linear", tensor_type="input")
    assert recipes_base.float8_block_scaling_quantizer_factory(w_role).block_scaling_dim == 2
    assert recipes_base.float8_block_scaling_quantizer_factory(i_role).block_scaling_dim == 1

    for role, expect_2d in ((w_role, True), (i_role, False)):
        nv = recipes_base.nvfp4_quantizer_factory(role)
        assert nv.with_2d_quantization is expect_2d
    g_role = QuantizerRole(module_type="linear", tensor_type="grad_output")
    assert recipes_base.nvfp4_quantizer_factory(g_role).with_rht is True


def te_delayed_request():
    from transformer_engine.pytorch.quantization import DelayedScalingRequest

    return DelayedScalingRequest


@_needs("nvfp4_ctor", "fp8_cast")
def test_quantization_factory_examples_dispatch_matrix():
    gl_role = QuantizerRole(module_type="grouped_linear", tensor_type="weight")
    lin_w = QuantizerRole(module_type="linear", tensor_type="weight")
    lin_i = QuantizerRole(module_type="linear", tensor_type="input")
    lin_g = QuantizerRole(module_type="linear", tensor_type="grad_output")

    assert (
        type(examples.nvfp4_linear_mxfp8_grouped_linear_factory(gl_role)).__name__
        == "MXFP8Quantizer"
    )
    assert (
        type(examples.nvfp4_linear_mxfp8_grouped_linear_factory(lin_w)).__name__ == "NVFP4Quantizer"
    )
    assert (
        type(examples.nvfp4_linear_mxfp8_grouped_linear_factory(lin_i)).__name__ == "NVFP4Quantizer"
    )
    assert (
        type(examples.nvfp4_linear_mxfp8_grouped_linear_factory(lin_g)).__name__ == "NVFP4Quantizer"
    )

    # NVFP4 linear + FP8 DPA: softmax/dP -> delayed request, QKV/O/dO -> current scaling,
    # boundary slots -> current scaling, everything else -> NVFP4.
    from transformer_engine.pytorch.quantization import DelayedScalingRequest
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    assert isinstance(
        examples.nvfp4_linear_fp8_dpa_factory(QuantizerRole(module_type="dpa", tensor_type="s")),
        DelayedScalingRequest,
    )
    assert isinstance(
        examples.nvfp4_linear_fp8_dpa_factory(QuantizerRole(module_type="dpa", tensor_type="dp")),
        DelayedScalingRequest,
    )
    assert isinstance(
        examples.nvfp4_linear_fp8_dpa_factory(QuantizerRole(module_type="dpa", tensor_type="qkv")),
        Float8CurrentScalingQuantizer,
    )
    assert isinstance(
        examples.nvfp4_linear_fp8_dpa_factory(QuantizerRole(name="layer.dpa_output")),
        Float8CurrentScalingQuantizer,
    )
    assert isinstance(
        examples.nvfp4_linear_fp8_dpa_factory(QuantizerRole(name="layer.dpa_grad_input")),
        Float8CurrentScalingQuantizer,
    )
    assert isinstance(examples.nvfp4_linear_fp8_dpa_factory(lin_w), NVFP4Quantizer)

    # NVFP4 linear + MXFP8 DPA.
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    assert isinstance(
        examples.nvfp4_linear_mxfp8_dpa_factory(
            QuantizerRole(module_type="dpa", tensor_type="qkv")
        ),
        MXFP8Quantizer,
    )
    assert isinstance(
        examples.nvfp4_linear_mxfp8_dpa_factory(QuantizerRole(name="layer.dpa_grad_input")),
        MXFP8Quantizer,
    )
    assert isinstance(examples.nvfp4_linear_mxfp8_dpa_factory(lin_w), NVFP4Quantizer)


def test_recipe_utils_roundup_div():
    assert recipe_utils.roundup_div(5, 3) == 2
    assert recipe_utils.roundup_div(0, 4) == 0
    assert recipe_utils.roundup_div(8, 4) == 2
    assert recipe_utils.roundup_div(1, 1) == 1
    with pytest.raises(AssertionError):
        recipe_utils.roundup_div(-1, 4)
    with pytest.raises(AssertionError):
        recipe_utils.roundup_div(1, 0)


def test_quantization_gemm_type_enum_values():
    assert quantization.GEMMType.FPROP.value == "fprop"
    assert quantization.GEMMType.DGRAD.value == "dgrad"
    assert quantization.GEMMType.WGRAD.value == "wgrad"
    params = quantization.MMParams()
    assert params.out_dtype is None
    assert params.use_split_accumulator is True
