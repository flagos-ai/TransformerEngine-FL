# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the FP8 / quantization helper surface in
``transformer_engine.pytorch.attention.dot_product_attention.utils`` and
``...backends``.

Covers combine_and_quantize / combine_and_dequantize (packed, kv-packed and
separate layouts) with an independent dequantize-roundtrip expectation,
get_attention_quantizers / print_quantizers slot resolution, the attention
FP8EmulationFunc autograd wrapper (QKV/S/O/dO/dP/dQKV), UnfusedDotProductAttention
FP8 emulation forward+backward in the unfused backend, onnx_forward paths of
FP8EmulationFunc, and the AttentionLogging / maybe_contiguous / AttentionParams
equality helpers.

Runs on A100 without FP8 tensor cores: quantizers only perform FP8 casts and
dequantize (no hardware FP8 GEMM), which the plugin CUDA cast kernels support.
"""

import io
import contextlib

import pytest
import torch

from transformer_engine import te_device_type


# FP8 emulation/quantizer paths assert CUDA backend semantics
# (metax: Float8CurrentScalingQuantizer.scale missing, DType enum cast fails).
def _cuda_only_platform():
    try:
        return (
            torch.cuda.is_available()
            and torch.cuda.device_count() > 0
            and "nvidia" in torch.cuda.get_device_name(0).lower()
        )
    except Exception:
        return False


_cuda_only = pytest.mark.skipif(
    not _cuda_only_platform(),
    reason="FP8 quantizer/emulation semantics assume the CUDA vendor backend",
)


import transformer_engine.pytorch.attention.dot_product_attention.utils as dpa_utils
from transformer_engine.common import recipe
from transformer_engine.pytorch.attention.dot_product_attention.backends import (
    FP8EmulationFunc,
    UnfusedDotProductAttention,
)
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    AttentionLogging,
    AttentionParams,
    combine_and_dequantize,
    combine_and_quantize,
    get_attention_quantizers,
    maybe_contiguous,
    mxfp8_quantize_fast_path,
    print_quantizers,
    transpose_to_bhsd_htd_pytorch,
)
from transformer_engine.pytorch.cpp_extensions.fused_attn import (
    META_DO,
    META_DP,
    META_DQKV,
    META_O,
    META_QKV,
    META_S,
)
from transformer_engine.pytorch.constants import DType
from transformer_engine.pytorch.quantization import FP8GlobalStateManager
from transformer_engine.pytorch.tensor.float8_tensor import (
    Float8CurrentScalingQuantizer,
    Float8Quantizer,
)
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

_ATMOST = 4
_S = 8
_B = 2
_H = 4
_D = 32


def _cs_quantizer():
    q = Float8CurrentScalingQuantizer(
        fp8_dtype=DType.kFloat8E4M3, device=torch.device(te_device_type())
    )
    q.set_usage(rowwise=True, columnwise=True)
    return q


def _qkv(shape=(_S * 2, _B, _H, _D), dtype=torch.bfloat16):
    return [torch.randn(*shape, device=te_device_type(), dtype=dtype) for _ in range(3)]


# ---------------------------------------------------------------------------
# maybe_contiguous / AttentionLogging / AttentionParams equality
# ---------------------------------------------------------------------------


def test_maybe_contiguous_returns_input_when_last_stride_is_one():
    t = torch.randn(4, 8, device=te_device_type())
    assert maybe_contiguous(t) is t
    transposed = t.t()
    out = maybe_contiguous(transposed)
    assert out.is_contiguous()
    assert torch.equal(out, transposed)


def test_attention_logging_setup_is_idempotent():
    old_flag = AttentionLogging._is_logging_setup
    old_level = AttentionLogging._log_level
    try:
        AttentionLogging._is_logging_setup = False
        AttentionLogging._log_level = 2
        AttentionLogging.setup_logging()
        assert AttentionLogging._is_logging_setup is True
        assert AttentionLogging.fa_logger.level == 10  # logging.DEBUG (from _log_level 2)
        assert AttentionLogging.fa_logger.hasHandlers()
        AttentionLogging.setup_logging()  # second call must not duplicate handlers
        assert AttentionLogging.fa_logger.hasHandlers()
    finally:
        AttentionLogging._is_logging_setup = old_flag
        AttentionLogging._log_level = old_level


def test_attention_params_equality_compares_recipe_only_for_fp8_meta():
    base = AttentionParams(qkv_layout="sbhd_sbhd_sbhd", attn_mask_type="causal")
    other_meta = AttentionParams(
        qkv_layout="sbhd_sbhd_sbhd",
        attn_mask_type="causal",
        fp8_meta={"recipe": recipe.DelayedScaling(), "extra": 1},
    )
    same_meta = AttentionParams(
        qkv_layout="sbhd_sbhd_sbhd",
        attn_mask_type="causal",
        fp8_meta={"recipe": recipe.DelayedScaling(), "unrelated": None},
    )
    diff_recipe = AttentionParams(
        qkv_layout="sbhd_sbhd_sbhd",
        attn_mask_type="causal",
        fp8_meta={"recipe": recipe.Float8CurrentScaling()},
    )
    assert other_meta == same_meta
    assert other_meta != diff_recipe
    assert base != AttentionParams(qkv_layout="bshd_bshd_bshd")
    assert (base == object()) is False


# ---------------------------------------------------------------------------
# get_attention_quantizers / print_quantizers
# ---------------------------------------------------------------------------


def _slot_quantizers(factory):
    return {
        "scaling_fwd": [factory() for _ in range(16)],
        "scaling_bwd": [factory() for _ in range(16)],
    }


def test_get_attention_quantizers_non_fp8_returns_nones():
    assert get_attention_quantizers(False, None) == [None] * 6


def test_get_attention_quantizers_current_scaling_slots():
    q = get_attention_quantizers(True, _slot_quantizers(_cs_quantizer))
    assert len(q) == 6
    assert all(type(x).__name__ == "Float8CurrentScalingQuantizer" for x in q)


def test_get_attention_quantizers_mxfp8_nulls_softmax_slots():
    def mx():
        return MXFP8Quantizer(fp8_dtype=DType.kFloat8E4M3)

    q = get_attention_quantizers(True, _slot_quantizers(mx))
    qkv_q, o_q, s_q, dqkv_q, do_q, dp_q = q
    assert type(qkv_q).__name__ == "MXFP8Quantizer"
    assert s_q is None and dp_q is None
    assert o_q.columnwise_usage is True
    assert qkv_q.columnwise_usage is True and qkv_q.optimize_for_gemm is True
    assert do_q.optimize_for_gemm is True


def test_get_attention_quantizers_delayed_slots():
    def ds():
        return Float8Quantizer(
            scale=torch.ones(1, device=te_device_type()),
            amax=torch.zeros(1, device=te_device_type()),
            fp8_dtype=DType.kFloat8E4M3,
        )

    q = get_attention_quantizers(True, _slot_quantizers(ds))
    assert all(type(x).__name__ == "Float8Quantizer" for x in q)


def test_get_attention_quantizers_rejects_unsupported_slot_quantizer():
    class _Wrong:
        internal = True

        def set_usage(self, **kwargs):
            pass

    quantizers = {
        "scaling_fwd": [_Wrong() for _ in range(16)],
        "scaling_bwd": [_Wrong() for _ in range(16)],
    }
    with pytest.raises(AssertionError, match="FP8-compatible quantizers"):
        get_attention_quantizers(True, quantizers)


def test_print_quantizers_prints_forward_and_backward_slots(monkeypatch):
    monkeypatch.setattr(dpa_utils, "_NVTE_DEBUG", 1)
    monkeypatch.setattr(dpa_utils, "_NVTE_DEBUG_LEVEL", 2)
    monkeypatch.setattr(dpa_utils, "_print_layer", 1)
    monkeypatch.setattr(dpa_utils, "_print_rank", 0)

    ds = Float8Quantizer(
        scale=torch.tensor(1.0, device=te_device_type()),
        amax=torch.tensor(4.0, device=te_device_type()),
        fp8_dtype=DType.kFloat8E4M3,
    )
    cs = _cs_quantizer()
    mx = MXFP8Quantizer(fp8_dtype=DType.kFloat8E4M3)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_quantizers("forward", 1, ds, cs, mx, ds, cs, mx)
        print_quantizers("backward", 1, ds, cs, mx, ds, cs, None)
    text = buf.getvalue()
    assert "forward >> QKV_quantizer" in text
    assert "forward >> O_quantizer" in text
    assert "None" in text
    assert "backward >> dQKV_quantizer" in text
    assert "CS" in text and "MXFP8" in text and "DS" in text


def test_print_quantizers_is_silent_when_debug_disabled(monkeypatch):
    monkeypatch.setattr(dpa_utils, "_NVTE_DEBUG", 0)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print_quantizers("forward", 1, None, None, None, None, None, None)
    assert buf.getvalue() == ""


# ---------------------------------------------------------------------------
# transpose_to_bhsd_htd_pytorch
# ---------------------------------------------------------------------------


def test_transpose_to_bhsd_htd_pytorch_layouts():
    t = torch.randn(4, 6, 8, device=te_device_type())
    assert transpose_to_bhsd_htd_pytorch(t, "bhsd") is t
    assert transpose_to_bhsd_htd_pytorch(t, "htd") is t
    # "sht": 's' is at index 0 -> others [1, 2] -> new order [1, 0, 2].
    out = transpose_to_bhsd_htd_pytorch(t, "sht")
    assert out.shape == (6, 4, 8)
    assert torch.equal(out, t.permute(1, 0, 2).contiguous())
    # "hst": 's' is at index 1 -> others [0, 2] -> new order [0, 1, 2].
    out_mid = transpose_to_bhsd_htd_pytorch(t, "hst")
    assert out_mid.shape == (4, 6, 8)
    assert torch.equal(out_mid, t.contiguous())
    # "hts": 's' is at index 2 -> others [0, 1] -> new order [0, 2, 1].
    out_t = transpose_to_bhsd_htd_pytorch(t, "hts")
    assert out_t.shape == (4, 8, 6)
    assert torch.equal(out_t, t.permute(0, 2, 1).contiguous())


# ---------------------------------------------------------------------------
# combine_and_quantize / combine_and_dequantize (Float8 roundtrips)
# ---------------------------------------------------------------------------


@_cuda_only
def test_combine_and_quantize_separate_layouts_roundtrip():
    q, k, v = _qkv()
    for layout in ("sbhd_sbhd_sbhd", "bshd_bshd_bshd"):
        inputs = [
            x.transpose(0, 1).contiguous() if layout.startswith("bshd") else x for x in (q, k, v)
        ]
        res = combine_and_quantize(layout, *inputs, _cs_quantizer())
        assert res[3] == layout
        restored = combine_and_dequantize(
            res[3], res[0], res[1], res[2], src_nominal_dtype=torch.bfloat16
        )
        for orig, rec in zip(inputs, restored):
            assert rec.shape == orig.shape
            assert (rec.float() - orig.float()).abs().max() <= orig.abs().max().item() * 0.06


@_cuda_only
def test_combine_and_quantize_packed_layout_roundtrip():
    q, k, v = _qkv((_S, _B, _H, _D))
    packed = torch.stack([q, k, v], dim=2)
    qv = packed.unbind(2)
    res = combine_and_quantize("sb3hd", *qv, _cs_quantizer())
    assert res[3] == "sb3hd"
    restored = combine_and_dequantize(
        res[3], res[0], res[1], res[2], src_nominal_dtype=torch.bfloat16
    )
    for orig, rec in zip((q, k, v), restored):
        assert (rec.float() - orig.float()).abs().max() <= orig.abs().max().item() * 0.06


@_cuda_only
def test_combine_and_quantize_kv_packed_layout_roundtrip():
    q = torch.randn(_S, _B, _H, _D, device=te_device_type(), dtype=torch.bfloat16)
    kv = torch.randn(_S, _B, 2, _H, _D, device=te_device_type(), dtype=torch.bfloat16)
    k, v = kv.unbind(2)
    res = combine_and_quantize("sbhd_sb2hd", q, k, v, _cs_quantizer())
    assert res[3] == "sbhd_sb2hd"
    restored = combine_and_dequantize(
        res[3], res[0], res[1], res[2], src_nominal_dtype=torch.bfloat16
    )
    for orig, rec in zip((q, k, v), restored):
        assert (rec.float() - orig.float()).abs().max() <= orig.abs().max().item() * 0.06


def test_combine_and_quantize_rejects_invalid_layouts():
    q, k, v = _qkv((_S, _B, _H, _D))
    with pytest.raises(RuntimeError, match="Invalid qkv_layout"):
        combine_and_quantize("a_b_c_d", q, k, v, _cs_quantizer())
    with pytest.raises(RuntimeError):
        combine_and_quantize("sbhd_sbhd", q, k, v, _cs_quantizer())


def test_combine_and_dequantize_requires_nominal_dtype_for_plain_tensors():
    with pytest.raises(AssertionError, match="nominal dtype of input tensors is required"):
        combine_and_dequantize("sbhd_sbhd_sbhd", None, None, None)


def test_combine_and_quantize_mxfp8_layout_assertions():
    mx = MXFP8Quantizer(fp8_dtype=DType.kFloat8E4M3)
    q, k, v = _qkv((_S * 16, _B, _H, _D))
    with pytest.raises(AssertionError, match="only supports bshd/sbhd"):
        combine_and_quantize("thd_thd_thd", q, k, v, mx)
    # Dimensions must be multiples of 128/32 for MXFP8.
    small = _qkv((_S, _B, _H, _D))
    with pytest.raises(AssertionError, match="MXFP8 quantization requires"):
        combine_and_quantize("sbhd_sbhd_sbhd", *small, mx)


def test_mxfp8_quantize_fast_path_empty_and_layout_errors():
    assert mxfp8_quantize_fast_path([], "sbhd") == ([], "sbhd")
    q = _cs_quantizer()
    with pytest.raises(AssertionError, match="only supports bshd/sbhd"):
        mxfp8_quantize_fast_path([(torch.zeros(4, 4, device=te_device_type()), q)], "thd")


# ---------------------------------------------------------------------------
# FP8EmulationFunc
# ---------------------------------------------------------------------------


def test_qkv_quantizer_type_dispatch():
    from transformer_engine.pytorch.attention.dot_product_attention.backends import (
        _qkv_quantizer_type,
    )

    ds = Float8Quantizer(
        scale=torch.ones(1, device=te_device_type()),
        amax=torch.ones(1, device=te_device_type()),
        fp8_dtype=DType.kFloat8E4M3,
    )
    mx = MXFP8Quantizer(fp8_dtype=DType.kFloat8E4M3)
    assert _qkv_quantizer_type(ds) == "delayed"
    assert _qkv_quantizer_type(_cs_quantizer()) == "current"
    assert _qkv_quantizer_type(mx) == "mxfp8"
    with pytest.raises(TypeError, match="Unsupported FP8 attention QKV quantizer"):
        _qkv_quantizer_type("bogus")


@_cuda_only
def test_fp8_emulation_qkv_forward_and_backward():
    q, k, v = _qkv()
    qg, kg, vg = [t.clone().requires_grad_(True) for t in (q, k, v)]
    qq = _cs_quantizer()
    out = FP8EmulationFunc.apply(qg, kg, vg, qq, "QKV_quantizer", "sbhd_sbhd_sbhd")
    assert len(out) == 3
    for orig, o in zip((q, k, v), out):
        assert o.shape == orig.shape
        # Emulation rounds to FP8 and dequantizes back.
        assert (o.detach().float() - orig.float()).abs().max() <= orig.abs().max().item() * 0.06
    loss = sum(o.float().sum() for o in out)
    loss.backward()
    for g in (qg, kg, vg):
        assert g.grad is not None and torch.isfinite(g.grad).all()


@_cuda_only
def test_fp8_emulation_dqkv_backward_dispatch():
    q, k, v = _qkv()
    qg, kg, vg = [t.clone().requires_grad_(True) for t in (q, k, v)]
    qq = _cs_quantizer()
    out = FP8EmulationFunc.apply(qg, kg, vg, qq, "dQKV_quantizer", "sbhd_sbhd_sbhd")
    out[0].float().sum().backward()
    assert qg.grad is not None and qg.grad.shape == qg.shape


@_cuda_only
def test_fp8_emulation_single_tensor_quantizer_names():
    t = torch.randn(4, 2, 4, 32, device=te_device_type(), dtype=torch.bfloat16)
    qq = _cs_quantizer()
    for name in ("S_quantizer", "O_quantizer", "dO_quantizer", "dP_quantizer"):
        tg = t.clone().requires_grad_(True)
        out = FP8EmulationFunc.apply(tg, None, None, qq, name, None)
        out[0].float().sum().backward()
        assert tg.grad is not None
        # None quantizer takes the pass-through branch.
        tg2 = t.clone().requires_grad_(True)
        out2 = FP8EmulationFunc.apply(tg2, None, None, None, name, None)
        assert torch.equal(out2[0], t)
        out2[0].float().sum().backward()
        assert tg2.grad is not None


def test_fp8_emulation_other_name_passthrough():
    t = torch.randn(4, 2, 4, 32, device=te_device_type(), dtype=torch.bfloat16)
    tg = t.clone().requires_grad_(True)
    out = FP8EmulationFunc.apply(tg, None, None, None, "other", None)
    assert torch.equal(out[0], t)


@_cuda_only
def test_fp8_emulation_onnx_forward_paths():
    q, k, v = _qkv((_S, _B, _H, _D))
    qq = _cs_quantizer()
    outs = FP8EmulationFunc.onnx_forward(q, k, v, qq, "QKV_quantizer")
    assert [x.shape for x in outs] == [x.shape for x in (q, k, v)]
    for orig, o in zip((q, k, v), outs):
        assert (o.float() - orig.float()).abs().max() <= orig.abs().max().item() * 0.06

    single = FP8EmulationFunc.onnx_forward(q, k, v, qq, "S_quantizer")
    assert [x.shape for x in single] == [x.shape for x in (q, k, v)]

    passthrough = FP8EmulationFunc.onnx_forward(q, k, v, qq, "other")
    assert all(p is o for p, o in zip(passthrough, (q, k, v)))

    with pytest.raises(AssertionError, match="only Float8 quantizers"):
        FP8EmulationFunc.onnx_forward(q, k, v, None, "QKV_quantizer")


def test_fp8_emulation_type_error_for_bad_static_outputs():
    # Wrong static_grad_outputs count raises in backward: trigger by calling
    # backward with a mismatched grad count through a second application.
    t = torch.randn(2, 2, device=te_device_type())
    out = FP8EmulationFunc.apply(t, None, None, None, "S_quantizer", None)
    with pytest.raises(RuntimeError):
        torch.autograd.backward(
            out[0],
            (torch.ones(2, 2, device=te_device_type()), torch.ones(2, 2, device=te_device_type())),
        )


# ---------------------------------------------------------------------------
# UnfusedDotProductAttention FP8 emulation forward/backward
# ---------------------------------------------------------------------------


def _fresh_alibi_cache():
    return {
        "_alibi_slopes": None,
        "_alibi_bias": None,
        "_alibi_slopes_require_update": True,
        "_alibi_bias_require_update": True,
        "_num_heads": None,
        "_max_seqlen_q": None,
        "_max_seqlen_kv": None,
        "_bottom_right_alignment": None,
    }


def _attention_quantizer_dict():
    return {
        "scaling_fwd": [_cs_quantizer() for _ in range(16)],
        "scaling_bwd": [_cs_quantizer() for _ in range(16)],
    }


@_cuda_only
def test_unfused_dot_product_attention_fp8_current_scaling_forward_backward():
    s, b, h, d = 16, 2, 4, 32
    q = torch.randn(s, b, h, d, device=te_device_type(), dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(s, b, h, d, device=te_device_type(), dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(s, b, h, d, device=te_device_type(), dtype=torch.bfloat16, requires_grad=True)
    attn = UnfusedDotProductAttention(
        softmax_scale=0.125, attention_type="self", attention_dropout=0.0, layer_number=1
    ).to(te_device_type())
    rec = recipe.Float8CurrentScaling()
    old = FP8GlobalStateManager.quantization_state.fp8_recipe
    FP8GlobalStateManager.quantization_state.fp8_recipe = rec
    try:
        out = attn(
            _fresh_alibi_cache(),
            q,
            k,
            v,
            qkv_layout="sbh3d",
            attn_mask_type="causal",
            fp8=True,
            fp8_meta={"recipe": rec},
            quantizers=_attention_quantizer_dict(),
        )
        assert out.shape == (s, b, h * d)
        out.float().sum().backward()
        assert q.grad is not None and k.grad is not None and v.grad is not None
    finally:
        FP8GlobalStateManager.quantization_state.fp8_recipe = old


@_cuda_only
def test_unfused_dot_product_attention_fp8_local_recipes_and_output():
    s, b, h, d = 8, 2, 4, 32
    q = torch.randn(s, b, h, d, device=te_device_type(), dtype=torch.bfloat16)
    attn = UnfusedDotProductAttention(
        softmax_scale=0.125, attention_type="self", attention_dropout=0.0, layer_number=1
    ).to(te_device_type())
    rec = recipe.Float8CurrentScaling()
    old = FP8GlobalStateManager.quantization_state.fp8_recipe
    FP8GlobalStateManager.quantization_state.fp8_recipe = rec
    try:
        out = attn(
            _fresh_alibi_cache(),
            q,
            q,
            q,
            qkv_layout="sbh3d",
            attn_mask_type="causal",
            fp8=True,
            fp8_meta={"recipe": recipe.DelayedScaling(), "local_recipes": [rec]},
            quantizers=_attention_quantizer_dict(),
        )
        assert out.shape == (s, b, h * d)
        out_fp8 = attn(
            _fresh_alibi_cache(),
            q,
            q,
            q,
            qkv_layout="sbh3d",
            attn_mask_type="causal",
            fp8=True,
            fp8_meta={"recipe": rec},
            quantizers=_attention_quantizer_dict(),
            fp8_output=True,
        )
        assert type(out_fp8).__name__ == "Float8Tensor"
    finally:
        FP8GlobalStateManager.quantization_state.fp8_recipe = old


@_cuda_only
def test_unfused_dot_product_attention_fp8_delayed_scaling_emulation():
    s, b, h, d = 8, 2, 4, 32
    q = torch.randn(s, b, h, d, device=te_device_type(), dtype=torch.bfloat16, requires_grad=True)

    def _dq():
        return Float8Quantizer(
            scale=torch.ones(1, device=te_device_type()),
            amax=torch.zeros(1, device=te_device_type()),
            fp8_dtype=DType.kFloat8E4M3,
        )

    quantizers = {
        "scaling_fwd": [_dq() for _ in range(16)],
        "scaling_bwd": [_dq() for _ in range(16)],
    }
    attn = UnfusedDotProductAttention(
        softmax_scale=0.125, attention_type="self", attention_dropout=0.0, layer_number=1
    ).to(te_device_type())
    rec = recipe.DelayedScaling()
    old = FP8GlobalStateManager.quantization_state.fp8_recipe
    FP8GlobalStateManager.quantization_state.fp8_recipe = rec
    try:
        out = attn(
            _fresh_alibi_cache(),
            q,
            q,
            q,
            qkv_layout="sbh3d",
            attn_mask_type="causal",
            fp8=True,
            fp8_meta={"recipe": rec},
            quantizers=quantizers,
        )
        assert out.shape == (s, b, h * d)
        out.float().sum().backward()
        assert q.grad is not None
    finally:
        FP8GlobalStateManager.quantization_state.fp8_recipe = old


@_cuda_only
def test_unfused_dot_product_attention_fp8_attention_sink():
    s, b, h, d = 8, 2, 4, 32
    q = torch.randn(s, b, h, d, device=te_device_type(), dtype=torch.bfloat16)
    attn = UnfusedDotProductAttention(
        softmax_scale=0.125,
        attention_type="self",
        attention_dropout=0.0,
        layer_number=1,
        softmax_type="learnable",
    ).to(te_device_type())
    offset = torch.zeros(1, h, 1, 1, device=te_device_type())
    rec = recipe.Float8CurrentScaling()
    old = FP8GlobalStateManager.quantization_state.fp8_recipe
    FP8GlobalStateManager.quantization_state.fp8_recipe = rec
    try:
        out = attn(
            _fresh_alibi_cache(),
            q,
            q,
            q,
            qkv_layout="sbh3d",
            attn_mask_type="causal",
            softmax_offset=offset,
            fp8=True,
            fp8_meta={"recipe": rec},
            quantizers=_attention_quantizer_dict(),
        )
        assert out.shape == (s, b, h * d)
    finally:
        FP8GlobalStateManager.quantization_state.fp8_recipe = old


@_cuda_only
def test_unfused_dot_product_attention_fp8_returns_max_logit():
    s, b, h, d = 8, 2, 4, 32
    q = torch.randn(s, b, h, d, device=te_device_type(), dtype=torch.bfloat16)
    attn = UnfusedDotProductAttention(
        softmax_scale=0.125,
        attention_type="self",
        attention_dropout=0.0,
        layer_number=1,
        return_max_logit=True,
    ).to(te_device_type())
    rec = recipe.Float8CurrentScaling()
    old = FP8GlobalStateManager.quantization_state.fp8_recipe
    FP8GlobalStateManager.quantization_state.fp8_recipe = rec
    try:
        out, max_logit = attn(
            _fresh_alibi_cache(),
            q,
            q,
            q,
            qkv_layout="sbh3d",
            attn_mask_type="causal",
            fp8=True,
            fp8_meta={"recipe": rec},
            quantizers=_attention_quantizer_dict(),
        )
        assert out.shape == (s, b, h * d)
        assert max_logit.shape == (h,)
    finally:
        FP8GlobalStateManager.quantization_state.fp8_recipe = old
