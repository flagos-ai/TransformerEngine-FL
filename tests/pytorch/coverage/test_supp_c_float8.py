# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""补充覆盖 (supplementary coverage) tests for Float8Tensor / Float8Quantizer /
Float8CurrentScalingQuantizer and Float8TensorStorage
(transformer_engine/pytorch/tensor/float8_tensor.py and
storage/float8_tensor_storage.py).

Kernel entry points (tex.* and torch.ops.tex.*) are isolated with
monkeypatch stubs; all quantizer state transitions, dispatch branches,
cache management, serialization and FP8/FSDP helpers run unmodified.
Device tensors use te_device_type(); the CPU-only dequantize fallback is
kept on CPU tensors with no device/CPU mixing.
"""

import pickle
import warnings
from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.common.recipe import (
    DelayedScaling,
    Float8CurrentScaling,
    Float8BlockScaling,
)
from transformer_engine.pytorch.constants import DType
from transformer_engine.pytorch.tensor.float8_tensor import (
    Float8CurrentScalingQuantizer,
    Float8Quantizer,
    Float8Tensor,
    _ViewFunc,
    _ReshapeFunc,
    _make_float8_tensor_in_reduce_ex,
)
from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import (
    Float8TensorStorage,
    _FromFloat8Func,
)
from transformer_engine.pytorch.tensor.storage import float8_tensor_storage as f8s_mod
import transformer_engine.pytorch.distributed as te_dist
import transformer_engine_torch as tex

aten = torch.ops.aten


def _dev():
    return torch.device(te_device_type())


def _scalar(v=1.0):
    return torch.tensor([v], dtype=torch.float32, device=_dev())


def _make_quantizer(fp8_dtype=DType.kFloat8E4M3, rowwise=True, columnwise=True):
    return Float8Quantizer(
        scale=_scalar(),
        amax=torch.zeros(1, dtype=torch.float32, device=_dev()),
        fp8_dtype=fp8_dtype,
        rowwise=rowwise,
        columnwise=columnwise,
    )


def _make_tensor(
    shape=(4, 4),
    dtype=torch.float32,
    with_transpose=False,
    fp8_dtype=DType.kFloat8E4M3,
    quantizer=None,
    data=None,
    data_transpose=None,
):
    if data is None:
        data = torch.zeros(shape, dtype=torch.uint8, device=_dev())
    if with_transpose and data_transpose is None:
        data_transpose = torch.zeros((shape[-1],) + shape[:-1], dtype=torch.uint8, device=_dev())
    return Float8Tensor(
        shape=shape,
        dtype=dtype,
        data=data,
        fp8_scale_inv=_scalar(),
        fp8_dtype=fp8_dtype,
        data_transpose=data_transpose,
        quantizer=quantizer,
        device=_dev(),
    )


class _TexRecorder:
    """Recording replacement for tex kernels."""

    def __init__(self):
        self.calls = []
        self.transpose_out = None

    def quantize(self, src, quantizer, dst=None, noop_flag=None):
        self.calls.append(("quantize", src, quantizer, dst, noop_flag))
        if dst is not None:
            if getattr(dst, "_data", None) is not None:
                dst._data.fill_(1)
            return dst
        return Float8Tensor(
            shape=src.shape,
            dtype=src.dtype,
            data=torch.zeros(src.shape, dtype=torch.uint8, device=src.device),
            fp8_scale_inv=_scalar(),
            fp8_dtype=quantizer.dtype,
            quantizer=quantizer,
            device=src.device,
        )

    def dequantize(self, tensor, te_dtype):
        self.calls.append(("dequantize", tensor, te_dtype))
        data = getattr(tensor, "_data", None)
        shape = tensor.shape if hasattr(tensor, "shape") else getattr(tensor, "shape", ())
        if data is not None and data.dim() > 0:
            shape = data.shape
        return torch.ones(
            shape, dtype=torch.float32, device=data.device if data is not None else _dev()
        )

    def fp8_transpose(self, data, fp8_dtype, out=None):
        self.calls.append(("fp8_transpose", data, fp8_dtype, out))
        t = torch.zeros((data.shape[-1],) + data.shape[:-1], dtype=torch.uint8, device=data.device)
        if out is not None and out.shape == t.shape:
            out.copy_(t)
            return out
        return t


@pytest.fixture(autouse=True)
def fake_tex(monkeypatch):
    rec = _TexRecorder()
    monkeypatch.setattr(tex, "quantize", rec.quantize, raising=False)
    monkeypatch.setattr(tex, "dequantize", rec.dequantize, raising=False)
    monkeypatch.setattr(tex, "fp8_transpose", rec.fp8_transpose, raising=False)
    return rec


# ---------------------------------------------------------------------------
# Float8Quantizer
# ---------------------------------------------------------------------------


def test_float8_quantizer_basic_and_copy():
    q = _make_quantizer(rowwise=True, columnwise=False)
    assert q.dtype == DType.kFloat8E4M3
    assert q.rowwise_usage is True and q.columnwise_usage is False
    q.internal = True
    q.optimize_for_gemm = True
    c = q.copy()
    assert c is not q
    assert c.dtype == q.dtype and c.rowwise_usage is True and c.columnwise_usage is False
    assert c.internal is True
    assert c._get_compatible_recipe() is DelayedScaling
    assert q.supports_only_rowwise_all_gather() is True
    # dtype accepts raw tex.DType enum
    q2 = Float8Quantizer(_scalar(), torch.zeros(1, device=_dev()), tex.DType.kFloat8E5M2)
    assert q2.dtype == DType.kFloat8E5M2


def test_float8_quantizer_update_quantized_paths(fake_tex):
    q = _make_quantizer()
    dst = _make_tensor(shape=(4, 4), fp8_dtype=DType.kFloat8E5M2)
    # wrong type raises
    with pytest.raises(ValueError, match="can only update Float8Tensor"):
        q.update_quantized(torch.zeros(4, 4), object())
    # non-contiguous + device-move paths
    src = torch.zeros(4, 4, device=_dev()).t()
    assert not src.is_contiguous()
    out = q.update_quantized(src, dst)
    assert out is dst
    assert dst._fp8_dtype == DType.kFloat8E4M3
    names = [c[0] for c in fake_tex.calls]
    assert "quantize" in names
    quant_call = [c for c in fake_tex.calls if c[0] == "quantize"][-1]
    assert quant_call[1].is_contiguous()
    # CPU source gets moved to dst device when devices differ
    cpu_src = torch.zeros(4, 4)
    q.update_quantized(cpu_src, dst)
    quant_call = [c for c in fake_tex.calls if c[0] == "quantize"][-1]
    assert quant_call[1].device == dst.device


def test_float8_quantizer_quantize_impl_and_calibrate(fake_tex):
    q = _make_quantizer()
    src = torch.randn(4, 4, device=_dev())
    res = q.quantize_impl(src)
    assert isinstance(res, Float8Tensor)
    assert fake_tex.calls[-1][0] == "quantize"
    q.amax.fill_(0)
    q.calibrate(torch.tensor([[-3.0, 2.0], [1.0, -5.0]], device=_dev()))
    assert float(q.amax.cpu().item()) == 5.0
    assert q.get_columnwise_shape((2, 3, 4)) == [4, 2, 3]


def test_float8_quantizer_create_tensor_from_data(fake_tex):
    q = _make_quantizer()
    q.scale.fill_(4.0)
    data = torch.zeros(4, 4, dtype=torch.uint8, device=_dev())
    t = q.create_tensor_from_data(data, fake_dtype=torch.bfloat16)
    assert isinstance(t, Float8Tensor)
    assert t.dtype == torch.bfloat16
    assert float(t._scale_inv.cpu().item()) == pytest.approx(0.25)
    storage = q.create_tensor_from_data(data, internal=True, requires_grad=True)
    assert isinstance(storage, Float8TensorStorage)
    with pytest.raises(AssertionError):
        q.create_tensor_from_data(torch.zeros(4, 4, dtype=torch.int32, device=_dev()))
    # float8-e4m3fn data is accepted (build via uint8 view: vendor runtimes
    # may not implement direct float8 zeros/fill on device)
    import os

    if os.environ.get("PLATFORM", "").lower() in ("enflame", "gcu") or te_device_type() == "gcu":
        pytest.skip("GCU runtime does not support float8 tensor view ops")
    try:
        f8data = torch.zeros(2, 2, dtype=torch.uint8, device=_dev()).view(torch.float8_e4m3fn)
        t2 = q.create_tensor_from_data(f8data)
        assert t2.shape == (2, 2) or tuple(t2._data.shape) == (2, 2)
    except RuntimeError as exc:
        pytest.skip(f"device float8 tensor allocation unsupported: {exc}")


def _patch_op_tex(monkeypatch, name, fn):
    """Override torch.ops.tex.<name>, skipping when the namespace is read-only."""
    try:
        monkeypatch.setattr(torch.ops.tex, name, fn, raising=False)
    except (AttributeError, RuntimeError) as exc:  # pragma: no cover - platform dependent
        pytest.skip(f"torch.ops.tex.{name} cannot be overridden: {exc}")


def test_float8_quantizer_onnx_paths(monkeypatch):
    q = _make_quantizer()
    q.scale.fill_(2.0)
    seen = {}

    def fake_fp8_quantize(tensor, scale):
        seen["q"] = (tensor.dtype, scale)
        return torch.zeros(tensor.shape, dtype=torch.uint8, device=_dev())

    def fake_fp8_dequantize(data, scale_inv):
        seen["dq"] = (data.shape, scale_inv.shape)
        return torch.ones(data.shape, dtype=torch.float32, device=_dev())

    _patch_op_tex(monkeypatch, "fp8_quantize", fake_fp8_quantize)
    _patch_op_tex(monkeypatch, "fp8_dequantize", fake_fp8_dequantize)
    t = q.onnx_quantize(torch.zeros(4, 4, dtype=torch.float16, device=_dev()))
    assert seen["q"] == (torch.float32, 2.0)
    assert isinstance(t, Float8Tensor)
    out = q.onnx_dequantize(t)
    assert out.shape == (4, 4)


# ---------------------------------------------------------------------------
# Float8CurrentScalingQuantizer
# ---------------------------------------------------------------------------


def test_current_scaling_quantizer_init_and_deprecation():
    q = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    assert q.dtype == DType.kFloat8E4M3
    assert q.with_amax_reduction is False and q.amax_reduction_group is None
    assert q.force_pow_2_scales is False and q.amax_epsilon == 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        q2 = Float8CurrentScalingQuantizer(
            DType.kFloat8E4M3,
            device=_dev(),
            use_existing_amax=True,
            scale=_scalar(),
            amax=_scalar(),
        )
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert isinstance(q2, Float8CurrentScalingQuantizer)


def test_current_scaling_quantizer_getstate_and_copy():
    q = Float8CurrentScalingQuantizer(
        DType.kFloat8E4M3,
        device=_dev(),
        rowwise=True,
        columnwise=False,
        with_amax_reduction=True,
        amax_reduction_group="grp",
        force_pow_2_scales=True,
        amax_epsilon=0.1,
    )
    state = q.__getstate__()
    assert state["amax_reduction_group"] is None
    assert q.amax_reduction_group == "grp"  # original untouched
    c = q.copy()
    assert c is not q
    assert c.force_pow_2_scales is True and c.amax_epsilon == 0.1
    assert c.with_amax_reduction is True and c.rowwise_usage is True
    assert q._get_compatible_recipe() is Float8CurrentScaling
    assert q.supports_only_rowwise_all_gather() is True


def test_current_scaling_quantizer_update_calibrate_impl(fake_tex):
    q = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    dst = _make_tensor(shape=(4, 4), fp8_dtype=DType.kFloat8E5M2)
    with pytest.raises(ValueError, match="can only update Float8Tensor"):
        q.update_quantized(torch.zeros(4, 4), object())
    src = torch.zeros(4, 4, device=_dev()).t()
    out = q.update_quantized(src, dst)
    assert out is dst and dst._fp8_dtype == DType.kFloat8E4M3
    assert fake_tex.calls[-1][0] == "quantize"
    assert fake_tex.calls[-1][1].is_contiguous()
    q.calibrate(torch.zeros(4, 4, device=_dev()))  # no-op
    q.quantize_impl(torch.zeros(4, 4, device=_dev()))
    assert fake_tex.calls[-1][0] == "quantize"
    assert q.get_columnwise_shape((2, 3, 4)) == [4, 2, 3]


def test_current_scaling_quantizer_create_tensor_from_data():
    q = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    data = torch.zeros(4, 4, dtype=torch.uint8, device=_dev())
    t = q.create_tensor_from_data(data, fake_dtype=torch.bfloat16)
    assert isinstance(t, Float8Tensor)
    assert t.dtype == torch.bfloat16
    assert t._scale_inv.numel() == 1
    st = q.create_tensor_from_data(data, internal=True)
    assert isinstance(st, Float8TensorStorage)
    with pytest.raises(AssertionError):
        q.create_tensor_from_data(torch.zeros(4, 4, dtype=torch.float32, device=_dev()))
    # onnx paths
    q2 = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    orig = getattr(torch.ops.tex, "fp8_cs_quantize", None)
    orig_dq = getattr(torch.ops.tex, "fp8_dequantize", None)
    try:
        torch.ops.tex.fp8_cs_quantize = lambda tensor: (
            torch.zeros(tensor.shape, dtype=torch.uint8, device=_dev()),
            _scalar(),
        )
        torch.ops.tex.fp8_dequantize = lambda data, scale_inv: torch.ones(
            data.shape, dtype=torch.float32, device=_dev()
        )
    except (AttributeError, RuntimeError):
        pytest.skip("torch.ops.tex namespace is read-only on this platform")
    try:
        t2 = q2.onnx_quantize(torch.zeros(2, 2, dtype=torch.bfloat16, device=_dev()))
        assert isinstance(t2, Float8Tensor) and t2.shape == (2, 2)
        out = q2.onnx_dequantize(t2)
        assert out.shape == (2, 2)
    finally:
        if orig is None:
            try:
                delattr(torch.ops.tex, "fp8_cs_quantize")
            except Exception:
                pass
        else:
            torch.ops.tex.fp8_cs_quantize = orig
        if orig_dq is None:
            try:
                delattr(torch.ops.tex, "fp8_dequantize")
            except Exception:
                pass
        else:
            torch.ops.tex.fp8_dequantize = orig_dq


def test_current_scaling_canonical_amax_group(monkeypatch):
    q = Float8CurrentScalingQuantizer(
        DType.kFloat8E4M3, device=_dev(), amax_reduction_group="my-group"
    )

    def fake_canonical(group):
        assert group == "my-group"
        return "canonical"

    import transformer_engine.pytorch.tensor.float8_tensor as f8_mod

    monkeypatch.setattr(f8_mod, "canonicalize_process_group", fake_canonical)
    assert q._canonicalized_amax_reduction_group() == "canonical"


# ---------------------------------------------------------------------------
# Float8Tensor
# ---------------------------------------------------------------------------


def test_float8_tensor_repr_and_dequantize(fake_tex):
    t = _make_tensor(shape=(4, 4))
    s = repr(t)
    assert "Float8Tensor(" in s and "fp8_dtype=" in s
    # grad-enabled path uses _FromFloat8Func.apply -> fake dequantize
    with torch.enable_grad():
        out = t.dequantize()
    assert out.shape == (4, 4)
    # explicit dtype
    out2 = t.dequantize(dtype=torch.bfloat16)
    assert out2.shape == (4, 4)
    with torch.no_grad():
        out3 = t.dequantize()
    assert out3.shape == (4, 4)
    assert any(c[0] == "dequantize" for c in fake_tex.calls)


def test_from_float8_func_empty_and_cpu_and_transpose_only():
    # empty data returns empty tensor
    empty = Float8TensorStorage(
        data=torch.empty(0, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=_scalar(),
        fp8_dtype=DType.kFloat8E4M3,
    )
    out = _FromFloat8Func.forward(None, empty, torch.float32)
    assert out.shape == (0,) and out.dtype == torch.float32
    # CPU fallback: reinterpret uint8 as fp8, cast to float, scale
    cpu_data = torch.zeros(2, 2, dtype=torch.uint8)
    cpu_scale = torch.tensor([2.0], dtype=torch.float32)
    cpu_storage = Float8TensorStorage(
        data=cpu_data,
        fp8_scale_inv=cpu_scale,
        fp8_dtype=DType.kFloat8E4M3,
    )
    out2 = _FromFloat8Func.forward(None, cpu_storage, torch.float32)
    assert out2.shape == (2, 2) and out2.dtype == torch.float32
    # transpose-only raises
    trans = torch.zeros((4, 4), dtype=torch.uint8, device=_dev())
    t_only_trans = Float8Tensor(
        shape=(4, 4),
        dtype=torch.float32,
        data=None,
        fp8_scale_inv=_scalar(),
        fp8_dtype=DType.kFloat8E4M3,
        data_transpose=trans,
        device=_dev(),
    )
    with pytest.raises(NotImplementedError, match="transpose"):
        _FromFloat8Func.forward(None, t_only_trans, torch.float32)
    # backward passes grad through
    g = torch.ones(2, 2)
    assert _FromFloat8Func.backward(None, g) == (g, None)


def test_float8_tensor_quantize_from_plain_and_quantized(fake_tex):
    q = _make_quantizer()
    t = _make_tensor(shape=(4, 4), quantizer=q)
    src = torch.zeros(4, 4, device=_dev())
    out = t.quantize_(src)
    assert out is t
    # quantized input is dequantized first and then quantized again
    other = _make_tensor(shape=(4, 4))
    t.quantize_(other)
    assert sum(1 for c in fake_tex.calls if c[0] == "dequantize") >= 1
    assert sum(1 for c in fake_tex.calls if c[0] == "quantize") >= 2


def test_float8_tensor_detach_clone_and_caches(fake_tex):
    q = _make_quantizer()
    t = _make_tensor(shape=(4, 4), with_transpose=True, quantizer=q)
    t._data.fill_(5)
    t._transpose.fill_(6)
    d = t.detach()
    assert isinstance(d, Float8Tensor)
    c = t.clone()
    assert isinstance(c, Float8Tensor)
    assert int(c._data.cpu().max().item()) == 5
    assert (
        c._transpose is not None
        and int(c._transpose.cpu().max().item()) == 6
        and c._transpose_invalid is False
    )
    # clone without transpose
    t2 = _make_tensor(shape=(4, 4))
    c2 = t2.clone()
    assert c2._transpose is None
    # cache invalidation and removal
    t._reset_caches()
    assert t._transpose_invalid is True
    t.remove_caches()
    assert t._transpose is None and t._transpose_invalid is True


def test_float8_tensor_view_reshape_forward_and_backward():
    t = _make_tensor(shape=(4, 8), with_transpose=True)
    v = t.view(2, 16)
    assert isinstance(v, Float8Tensor) and tuple(v.shape) == (2, 16)
    # transpose shape doesn't match new rowwise shape -> dropped
    assert v._transpose is None or v._transpose.shape == (16, 2)
    r = t.reshape(2, 16)
    assert isinstance(r, Float8Tensor) and tuple(r.shape) == (2, 16)
    # view keeping last dim and compatible transpose
    t_same = _make_tensor(shape=(4, 8), with_transpose=True)
    v2 = t_same.view(2, 2, 8)
    assert tuple(v2.shape) == (2, 2, 8)
    # backward of _ViewFunc / _ReshapeFunc with plain tensor grad
    ctx = type("Ctx", (), {"shape": (4, 8)})()
    g = torch.ones(2, 16)
    gb, none = _ViewFunc.backward(ctx, g)
    assert tuple(gb.shape) == (4, 8) and none is None
    gb2, _ = _ReshapeFunc.backward(ctx, g)
    assert tuple(gb2.shape) == (4, 8)
    # direct forward with shape=None returns tensor
    ctx2 = type("Ctx", (), {})()
    assert isinstance(_ViewFunc.forward(ctx2, t_same, None), Float8Tensor)
    assert isinstance(_ReshapeFunc.forward(ctx2, t_same, None), Float8Tensor)


def test_float8_tensor_contiguous_paths():
    t = _make_tensor(shape=(4, 4))
    # already contiguous -> returns self
    assert t.contiguous() is t
    # non-contiguous data -> constructs new tensor via _IdentityFunc
    noncontig_data = torch.zeros(4, 8, dtype=torch.uint8, device=_dev())[:, :4]
    t2 = _make_tensor(shape=(4, 4), data=noncontig_data)
    out = t2.contiguous()
    assert isinstance(out, Float8Tensor) and out._data.is_contiguous()
    # non-contiguous transpose triggers second branch
    noncontig_t = torch.zeros(4, 8, dtype=torch.uint8, device=_dev())[:, :4]
    t3 = _make_tensor(shape=(4, 4), with_transpose=True, data_transpose=noncontig_t)
    out3 = t3.contiguous()
    assert out3._transpose is not None and out3._transpose.is_contiguous()


def test_float8_tensor_make_like_and_shape_props():
    t = _make_tensor(shape=(4, 8), with_transpose=True)
    like = Float8Tensor.make_like(t)
    assert isinstance(like, Float8Tensor) and tuple(like.shape) == (4, 8)
    new_data = torch.zeros(2, 16, dtype=torch.uint8, device=_dev())
    like2 = Float8Tensor.make_like(t, data=new_data)
    assert tuple(like2.shape) == (2, 16) and like2._data is new_data
    trans = torch.zeros(16, 2, dtype=torch.uint8, device=_dev())
    like3 = Float8Tensor.make_like(t, data_transpose=trans)
    assert like3._transpose is trans and like3._transpose_invalid is False
    assert t.is_cuda == bool(t._data.is_cuda)
    assert t.is_cpu is False
    # transpose-only properties
    t_trans = _make_tensor(
        shape=(4, 8), data=None, data_transpose=torch.zeros(8, 4, dtype=torch.uint8, device=_dev())
    )
    assert tuple(t_trans.shape) == (4, 8)
    assert t_trans.is_cuda == t_trans._transpose.is_cuda
    assert t_trans.is_cpu is False
    # storage size() with transpose
    st = Float8TensorStorage(
        data=None,
        fp8_scale_inv=_scalar(),
        fp8_dtype=DType.kFloat8E4M3,
        data_transpose=torch.zeros(8, 4, dtype=torch.uint8, device=_dev()),
    )
    assert tuple(st.size()) == (4, 8)
    assert st.device.type == te_device_type()


def test_float8_tensor_dispatch_slice_select(fake_tex):
    t = _make_tensor(shape=(4, 8), with_transpose=True, quantizer=_make_quantizer())
    out = Float8Tensor.__torch_dispatch__(aten.slice.Tensor, (Float8Tensor,), (t, 0, 0, 2, 1), {})
    assert isinstance(out, Float8Tensor) and tuple(out.shape) == (2, 8)
    assert out._transpose is not None
    # select on last dim -> t_dim = 0 branch
    out2 = Float8Tensor.__torch_dispatch__(aten.select.int, (Float8Tensor,), (t, 1, 0), {})
    assert isinstance(out2, Float8Tensor)
    # without transpose cache
    t_notrans = _make_tensor(shape=(4, 8))
    out3 = Float8Tensor.__torch_dispatch__(
        aten.slice.Tensor, (Float8Tensor,), (t_notrans, 0, 1, 3, 1), {}
    )
    assert out3._transpose is None


def test_float8_tensor_dispatch_split_and_new_zeros():
    t = _make_tensor(shape=(4, 8), with_transpose=True, quantizer=_make_quantizer())
    parts = Float8Tensor.__torch_dispatch__(aten.split.Tensor, (Float8Tensor,), (t, 2, 0), {})
    assert len(parts) == 2 and all(isinstance(p, Float8Tensor) for p in parts)
    assert all(p._transpose is not None for p in parts)
    # split along last dimension
    parts2 = Float8Tensor.__torch_dispatch__(aten.split.Tensor, (Float8Tensor,), (t, 4, 1), {})
    assert len(parts2) == 2
    # split without transpose
    t_nt = _make_tensor(shape=(4, 8))
    parts3 = Float8Tensor.__torch_dispatch__(aten.split.Tensor, (Float8Tensor,), (t_nt, 2, 0), {})
    assert all(p._transpose is None for p in parts3)
    # new_zeros with transpose
    nz = Float8Tensor.__torch_dispatch__(aten.new_zeros.default, (Float8Tensor,), (t, [4, 8]), {})
    assert isinstance(nz, Float8Tensor) and nz._transpose is not None
    assert nz._scale_inv is not t._scale_inv
    nz2 = Float8Tensor.__torch_dispatch__(
        aten.new_zeros.default, (Float8Tensor,), (t_nt, [4, 8]), {}
    )
    assert nz2._transpose is None


def test_float8_tensor_dispatch_as_strided_and_aliases():
    t = _make_tensor(shape=(4, 8), with_transpose=True, quantizer=_make_quantizer())
    # matching as_strided
    st = Float8Tensor.__torch_dispatch__(
        aten.as_strided.default, (Float8Tensor,), (t, [4, 8], [8, 1]), {}
    )
    assert isinstance(st, Float8Tensor) and tuple(st.shape) == (4, 8)
    st2 = Float8Tensor.__torch_dispatch__(
        aten.as_strided.default, (Float8Tensor,), (t, [4, 8], [8, 1], 0), {}
    )
    assert tuple(st2.shape) == (4, 8)
    # detach / clone dispatch
    d = Float8Tensor.__torch_dispatch__(aten.detach.default, (Float8Tensor,), (t,), {})
    c = Float8Tensor.__torch_dispatch__(aten.clone.default, (Float8Tensor,), (t,), {})
    assert isinstance(d, Float8Tensor) and isinstance(c, Float8Tensor)
    # view op dispatch
    v = Float8Tensor.__torch_dispatch__(aten.view.default, (Float8Tensor,), (t, [4, 8]), {})
    assert isinstance(v, Float8Tensor) and tuple(v.shape) == (4, 8)
    # view with incompatible transpose shape drops transpose
    v2 = Float8Tensor.__torch_dispatch__(aten.view.default, (Float8Tensor,), (t, [32]), {})
    assert v2._transpose is None


def test_float8_tensor_dispatch_copy_between_float8_tensors(fake_tex):
    q = _make_quantizer()
    dst = _make_tensor(shape=(4, 4), with_transpose=True, quantizer=q)
    src = _make_tensor(shape=(4, 4), with_transpose=True, quantizer=q)
    src._data.fill_(9)
    src._transpose.fill_(8)
    src._scale_inv.fill_(3.0)
    Float8Tensor.__torch_dispatch__(aten.copy_.default, (Float8Tensor,), (dst, src), {})
    assert int(dst._data.cpu().max().item()) == 9
    assert int(dst._transpose.cpu().max().item()) == 8
    assert float(dst._scale_inv.cpu().item()) == 3.0
    # dst has transpose cache, src does not -> dst._create_transpose() called
    src2 = _make_tensor(shape=(4, 4), quantizer=q)
    src2._data.fill_(4)
    dst._transpose.fill_(0)
    Float8Tensor.__torch_dispatch__(aten.copy_.default, (Float8Tensor,), (dst, src2), {})
    assert int(dst._data.cpu().max().item()) == 4
    assert any(c[0] == "fp8_transpose" for c in fake_tex.calls)


def test_float8_tensor_dispatch_fsdp_preserve_warning():
    t = _make_tensor(shape=(4, 4))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Float8Tensor.__torch_dispatch__(aten._to_copy.default, (Float8Tensor,), (t,), {})
    assert any("may not return" in str(w.message) for w in caught)


def test_float8_tensor_dispatch_default_fallback():
    t = _make_tensor(shape=(4, 4))
    out = t + 1.0
    assert isinstance(out, torch.Tensor) and not isinstance(out, Float8Tensor)
    assert tuple(out.shape) == (4, 4)


def test_float8_tensor_fsdp_pre_all_gather(monkeypatch, fake_tex):
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

    q = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    t = _make_tensor(shape=(4, 8), quantizer=q)
    t._quantizer = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())

    class _Mesh:
        def get_group(self):
            return "mesh-group"

    def fake_state(module):
        pg = SimpleNamespace(
            _reshard_after_forward=True,
            _training_state=TrainingState.PRE_BACKWARD,
        )
        return SimpleNamespace(_fsdp_param_group=pg)

    monkeypatch.setattr(te_dist, "_get_module_fsdp_state", fake_state)
    sharded, metadata = t.fsdp_pre_all_gather(_Mesh(), t.shape, t.stride(), object(), None)
    assert sharded == (t._data,)
    scale_inv, rowwise_usage, columnwise_usage, fp8_dtype = metadata
    assert rowwise_usage is False and columnwise_usage is True
    assert fp8_dtype == DType.kFloat8E4M3
    assert t._quantizer.with_amax_reduction is True
    assert t._quantizer.amax_reduction_group == "mesh-group"

    # reshard_after_forward=False path
    def fake_state_no_reshard(module):
        pg = SimpleNamespace(_reshard_after_forward=False, _training_state=TrainingState.FORWARD)
        return SimpleNamespace(_fsdp_param_group=pg)

    monkeypatch.setattr(te_dist, "_get_module_fsdp_state", fake_state_no_reshard)
    _, meta2 = t.fsdp_pre_all_gather(None, t.shape, t.stride(), object(), None)
    assert meta2[1] is True and meta2[2] == t._quantizer.columnwise_usage

    # missing param group raises
    def fake_state_none(module):
        return SimpleNamespace(_fsdp_param_group=None)

    monkeypatch.setattr(te_dist, "_get_module_fsdp_state", fake_state_none)
    with pytest.raises(RuntimeError, match="no parameter group"):
        t.fsdp_pre_all_gather(None, t.shape, t.stride(), object(), None)


def test_float8_tensor_fsdp_post_all_gather(monkeypatch):
    # Non-blackwell path so update_usage creates transpose via fake tex
    monkeypatch.setattr(f8s_mod, "is_non_tn_fp8_gemm_supported", lambda: False)
    q = _make_quantizer()
    t = _make_tensor(shape=(4, 8), with_transpose=False, quantizer=q)
    t._quantizer = q
    data = torch.zeros(8, 8, dtype=torch.uint8, device=_dev())
    metadata = (_scalar(), True, True, DType.kFloat8E4M3)
    out, outputs = t.fsdp_post_all_gather((data,), metadata, torch.float32)
    assert isinstance(out, Float8Tensor)
    assert out._data is data
    assert tuple(out.shape) == (8, 8)
    assert out._transpose is not None  # created locally by update_usage
    assert outputs == (data,)
    # out provided: updates in place
    existing = _make_tensor(shape=(4, 4), with_transpose=True, quantizer=q)
    out2, _ = t.fsdp_post_all_gather(
        (torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),),
        metadata,
        torch.float32,
        out=existing,
    )
    assert out2 is existing
    assert out2._data.shape == (4, 4)
    assert q.rowwise_usage is True and q.columnwise_usage is True


def test_float8_tensor_set_data_paths(fake_tex):
    q = _make_quantizer()
    t = _make_tensor(shape=(4, 4), quantizer=q, dtype=torch.float32)
    # Copy from another Float8Tensor with identical metadata
    src = _make_tensor(shape=(4, 4), quantizer=q)
    src._data.fill_(3)
    t.data = src
    assert int(t._data.cpu().max().item()) == 3
    assert t._quantizer is not src._quantizer
    # Copy from Float8Tensor with different dtype / shape triggers dummy wrapper
    src2 = _make_tensor(shape=(4, 4), quantizer=q, dtype=torch.bfloat16)
    t.data = src2
    assert t._dtype == torch.bfloat16
    # Quantize from a plain tensor
    plain = torch.zeros(4, 4, device=_dev())
    t.data = plain
    assert any(c[0] == "quantize" for c in fake_tex.calls)
    # requires_grad sync
    plain2 = torch.zeros(4, 4, device=_dev(), requires_grad=True)
    t.data = plain2
    assert t.requires_grad is True
    # missing quantizer asserts
    t_noq = _make_tensor(shape=(4, 4))
    with pytest.raises(AssertionError, match="Can't quantize without a quantizer"):
        t_noq.data = torch.zeros(4, 4, device=_dev())


def test_float8_tensor_pickle_and_legacy_reduce(fake_tex):
    t = _make_tensor(shape=(4, 4), with_transpose=False)
    t._data.fill_(2)
    d = pickle.loads(pickle.dumps(t))
    assert isinstance(d, Float8Tensor)
    assert tuple(d.shape) == (4, 4)
    assert int(d._data.cpu().max().item()) == 2
    assert d._fp8_dtype == DType.kFloat8E4M3
    # Legacy classmethod reconstruction path
    rebuilt = Float8Tensor._make_in_reduce_ex(
        torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),
        DType.kFloat8E4M3,
        _scalar(),
        torch.float32,
        torch.Size([4, 4]),
    )
    assert isinstance(rebuilt, Float8Tensor) and tuple(rebuilt.shape) == (4, 4)
    rebuilt2 = _make_float8_tensor_in_reduce_ex(
        None,
        DType.kFloat8E4M3,
        _scalar(),
        torch.float32,
        torch.Size([4, 4]),
    )
    assert isinstance(rebuilt2, Float8Tensor)


# ---------------------------------------------------------------------------
# Float8TensorStorage
# ---------------------------------------------------------------------------


def test_float8_storage_clear_and_copy_from_storage():
    t = _make_tensor(shape=(4, 4), with_transpose=True)
    t.clear()
    assert t._transpose_invalid is True
    # copy_from_storage validation
    a = Float8TensorStorage(
        data=torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=_scalar(),
        fp8_dtype=DType.kFloat8E4M3,
    )
    b = Float8TensorStorage(
        data=torch.ones(4, 4, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=torch.tensor([2.0], device=_dev()),
        fp8_dtype=DType.kFloat8E4M3,
    )
    with pytest.raises(TypeError, match="Float8TensorStorage"):
        a.copy_from_storage(torch.zeros(1))
    c = Float8TensorStorage(
        data=torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=_scalar(),
        fp8_dtype=DType.kFloat8E5M2,
    )
    with pytest.raises(RuntimeError, match="dtype mismatch"):
        a.copy_from_storage(c)
    a.copy_from_storage(b)
    assert int(a._data.cpu().max().item()) == 1
    assert float(a._scale_inv.cpu().item()) == 2.0
    # _copy_optional ignores None src
    b2 = Float8TensorStorage(
        data=None,
        fp8_scale_inv=_scalar(),
        fp8_dtype=DType.kFloat8E4M3,
    )
    a.copy_from_storage(b2)  # src fields None -> untouched


def test_float8_storage_metadata_get_data_tensors_and_usage():
    t = _make_tensor(
        shape=(4, 8), with_transpose=True, quantizer=_make_quantizer(), dtype=torch.bfloat16
    )
    meta = t.get_metadata()
    assert meta["fp8_dtype"] == DType.kFloat8E4M3
    assert meta["fake_dtype"] == torch.bfloat16
    assert meta["data"] is t._data and meta["data_transpose"] is t._transpose
    assert t.get_data_tensors() == (t._data, t._transpose)
    assert t.get_data_tensors(columnwise_data=False) is t._data
    assert t.get_data_tensors(rowwise_data=False) is t._transpose
    with pytest.raises(ValueError, match="No data to get"):
        t.get_data_tensors(rowwise_data=False, columnwise_data=False)
    usages = t.get_usages()
    assert "rowwise" in usages and "columnwise" in usages


def test_float8_storage_update_usage_legacy_and_blackwell(monkeypatch, fake_tex):
    monkeypatch.setattr(f8s_mod, "is_non_tn_fp8_gemm_supported", lambda: False)
    t = _make_tensor(shape=(4, 4), with_transpose=False, quantizer=_make_quantizer())
    # need transpose -> created on demand
    t.update_usage(rowwise_usage=True, columnwise_usage=True)
    assert t._transpose is not None and t._transpose_invalid is False
    # only rowwise requested -> transpose removed
    t.update_usage(rowwise_usage=True, columnwise_usage=False)
    assert t._transpose is None and t._transpose_invalid is True
    # requesting columnwise without transpose creates it again
    t.update_usage(columnwise_usage=True)
    assert t._transpose is not None
    # requesting data when data is None raises
    no_data = Float8TensorStorage(
        data=None,
        fp8_scale_inv=_scalar(),
        fp8_dtype=DType.kFloat8E4M3,
        data_transpose=torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),
    )
    with pytest.raises(RuntimeError, match="Cannot generate FP8 data"):
        no_data.update_usage(rowwise_usage=True)
    # requesting transpose but both missing raises
    bare = Float8TensorStorage(
        data=None,
        fp8_scale_inv=_scalar(),
        fp8_dtype=DType.kFloat8E4M3,
    )
    with pytest.raises(RuntimeError, match="FP8 data is required"):
        bare.update_usage(columnwise_usage=True)
    # non-TN supported path: columnwise reports data presence and transpose removed
    monkeypatch.setattr(f8s_mod, "is_non_tn_fp8_gemm_supported", lambda: True)
    t2 = _make_tensor(shape=(4, 4), with_transpose=True)
    t2.update_usage(rowwise_usage=True, columnwise_usage=True)
    assert t2._transpose is None
    assert t2.get_usages() == {"rowwise": True, "columnwise": True}


def test_float8_storage_prepare_restore_view_repr(fake_tex):
    t = _make_tensor(shape=(4, 8), with_transpose=True)
    tl, obj = t.prepare_for_saving()
    assert len(tl) == 3 and obj is t
    t.restore_from_saved(tl)
    assert t._data is not None and t._transpose is not None
    # view with matching transpose shape kept
    t_view = _make_tensor(shape=(4, 8), with_transpose=True)
    v = t_view.view((2, 2, 8))
    assert tuple(v.shape) == (2, 2, 8)
    assert v._transpose is None  # transpose shape incompatible with new shape
    s = repr(
        Float8TensorStorage(
            data=torch.zeros(2, 2, dtype=torch.uint8, device=_dev()),
            fp8_scale_inv=_scalar(),
            fp8_dtype=DType.kFloat8E4M3,
        )
    )
    assert "Float8TensorStorage(" in s
    # _create_transpose on non-contiguous data
    nc = torch.zeros(4, 8, dtype=torch.uint8, device=_dev()).t()
    t_nc = Float8TensorStorage(
        data=nc,
        fp8_scale_inv=_scalar(),
        fp8_dtype=DType.kFloat8E4M3,
    )
    t_nc._create_transpose()
    assert any(c[0] == "fp8_transpose" for c in fake_tex.calls)
    assert t_nc._transpose_invalid is False
