# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""补充覆盖 (supplementary coverage) tests for MXFP8Tensor / MXFP8Quantizer and
MXFP8TensorStorage (transformer_engine/pytorch/tensor/mxfp8_tensor.py and
tensor/storage/mxfp8_tensor_storage.py).

tex kernels are isolated with monkeypatch stubs; quantizer state, dispatch
branches (view/split/slice/as_strided/new_zeros/copy_/view+reshape autograd),
storage usage transitions, dequantize paths and pickling run unmodified.
"""

import pickle
from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.common.recipe import MXFP8BlockScaling
from transformer_engine.pytorch.constants import DType, MXFP8_BLOCK_SCALING_SIZE
from transformer_engine.pytorch.tensor.mxfp8_tensor import (
    MXFP8Quantizer,
    MXFP8Tensor,
    _ViewFunc,
    _ReshapeFunc,
    _make_mxfp8_tensor_in_reduce_ex,
)
from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import (
    MXFP8TensorStorage,
    _FromMXFP8Func,
)
import transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage as mxs_mod
import transformer_engine.pytorch.distributed as te_dist
import transformer_engine_torch as tex

aten = torch.ops.aten


def _mxfp8_dequantize_supported():
    """_FromMXFP8Func/_FromNVFP4Func hard-code `.to(cuda)` for non-cuda; CUDA runtime only."""
    return te_device_type() == "cuda"


def _dev():
    return torch.device(te_device_type())


def _data(shape, fill=0):
    return torch.full(shape, fill, dtype=torch.uint8, device=_dev())


def _views(*shapes):
    """Create views into one contiguous buffer with the given shapes."""
    total = 0
    for sh in shapes:
        n = 1
        for d in sh:
            n *= d
        total += n
    base = torch.zeros(total, dtype=torch.uint8, device=_dev())
    out, off = [], 0
    for sh in shapes:
        n = 1
        for d in sh:
            n *= d
        out.append(base[off : off + n].view(*sh))
        off += n
    return out


def _scale_shapes(shape):
    import math
    from transformer_engine.pytorch.utils import round_up_to_nearest_multiple as ru

    first = math.prod(shape[:-1])
    last = shape[-1]
    row = (ru(first, 128), ru(last // MXFP8_BLOCK_SCALING_SIZE, 4))
    col = (ru(first // MXFP8_BLOCK_SCALING_SIZE, 4), ru(last, 128))
    return row, col


def _make_storage(
    shape=(64, 64), with_col=True, swizzled=False, fp8_dtype=DType.kFloat8E4M3, with_row=True
):
    row_shape, col_shape = _scale_shapes(shape)
    row_data = _data(shape) if with_row else None
    col_data = _data(shape) if with_col else None
    row_scale = torch.zeros(row_shape, dtype=torch.uint8, device=_dev()) if with_row else None
    col_scale = torch.zeros(col_shape, dtype=torch.uint8, device=_dev()) if with_col else None
    return MXFP8TensorStorage(
        rowwise_data=row_data,
        rowwise_scale_inv=row_scale,
        columnwise_data=col_data,
        columnwise_scale_inv=col_scale,
        fp8_dtype=fp8_dtype,
        quantizer=MXFP8Quantizer(fp8_dtype=fp8_dtype),
        with_gemm_swizzled_scales=swizzled,
        fake_dtype=torch.float32,
    )


def _make_tensor(
    shape=(64, 64),
    with_col=True,
    swizzled=False,
    fp8_dtype=DType.kFloat8E4M3,
    with_row=True,
    quantizer=None,
):
    row_shape, col_shape = _scale_shapes(shape)
    row_data = _data(shape) if with_row else None
    col_data = _data(shape) if with_col else None
    row_scale = torch.zeros(row_shape, dtype=torch.uint8, device=_dev()) if with_row else None
    col_scale = torch.zeros(col_shape, dtype=torch.uint8, device=_dev()) if with_col else None
    if quantizer is None:
        quantizer = MXFP8Quantizer(fp8_dtype=fp8_dtype)
    return MXFP8Tensor(
        shape=shape,
        dtype=torch.float32,
        rowwise_data=row_data,
        rowwise_scale_inv=row_scale,
        columnwise_data=col_data,
        columnwise_scale_inv=col_scale,
        fp8_dtype=fp8_dtype,
        quantizer=quantizer,
        with_gemm_swizzled_scales=swizzled,
        device=_dev(),
    )


class _TexRecorder:
    def __init__(self):
        self.calls = []

    def quantize(self, src, quantizer, dst=None, noop_flag=None):
        self.calls.append(("quantize", src, quantizer, dst, noop_flag))
        if dst is not None:
            return dst
        return _make_tensor(shape=tuple(src.shape), quantizer=quantizer)

    def dequantize(self, tensor, te_dtype):
        self.calls.append(("dequantize", tensor, te_dtype))
        if hasattr(tensor, "_rowwise_data") and tensor._rowwise_data is not None:
            shape = tensor._rowwise_data.shape
        else:
            shape = tuple(tensor.shape)
        return torch.zeros(shape, dtype=torch.float32, device=_dev())


@pytest.fixture(autouse=True)
def fake_tex(monkeypatch):
    rec = _TexRecorder()
    monkeypatch.setattr(tex, "quantize", rec.quantize, raising=False)
    monkeypatch.setattr(tex, "dequantize", rec.dequantize, raising=False)
    return rec


# ---------------------------------------------------------------------------
# MXFP8Quantizer
# ---------------------------------------------------------------------------


def test_mxfp8_quantizer_basic_copy_and_recipe():
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=False)
    assert q.dtype == DType.kFloat8E4M3
    assert q._get_compatible_recipe() is MXFP8BlockScaling
    q.internal = True
    q.optimize_for_gemm = True
    c = q.copy()
    assert c is not q
    assert c.internal is True and c.optimize_for_gemm is True
    assert c.rowwise_usage is True and c.columnwise_usage is False
    assert q.get_columnwise_shape((4, 8)) == (4, 8)
    q.calibrate(torch.zeros(4, 4, device=_dev()))  # no-op


def test_mxfp8_quantizer_is_quantizable():
    q = MXFP8Quantizer(DType.kFloat8E4M3)
    assert q.is_quantizable(torch.zeros(32, 64, device=_dev())) is True
    assert q.is_quantizable(torch.zeros(64, device=_dev())) is False  # ndim<2
    assert q.is_quantizable(torch.zeros(32, 48, device=_dev())) is False  # bad last dim
    assert (
        q.is_quantizable(torch.zeros(16, 64, device=_dev())) is False
    )  # prod(shape[:-1]) not multiple 32


def test_mxfp8_quantizer_get_scale_shape_and_create_tensor():
    q = MXFP8Quantizer(DType.kFloat8E4M3)
    row = q.get_scale_shape((64, 64), False)
    col = q.get_scale_shape((64, 64), True)
    assert row == (128, 4) and col == (4, 128)
    data = _data((64, 64))
    scale = torch.zeros((128, 4), dtype=torch.uint8, device=_dev())
    t = q.create_tensor_from_data(data, scale, torch.bfloat16)
    assert isinstance(t, MXFP8Tensor)
    assert t.dtype == torch.bfloat16
    assert t._columnwise_data is None and t._with_gemm_swizzled_scales is False


def test_mxfp8_quantizer_update_quantized_paths(fake_tex):
    q = MXFP8Quantizer(DType.kFloat8E4M3)
    dst = _make_tensor(shape=(64, 64), fp8_dtype=DType.kFloat8E5M2)
    with pytest.raises(AssertionError, match="Cannot store quantized MXFP8"):
        q.update_quantized(torch.zeros(4, 4), object())
    src = torch.zeros(64, 64, device=_dev()).t()
    out = q.update_quantized(src, dst)
    assert out is dst and dst._fp8_dtype == DType.kFloat8E4M3
    assert fake_tex.calls[-1][0] == "quantize"
    assert fake_tex.calls[-1][1].is_contiguous()
    q.quantize_impl(torch.zeros(4, 4, device=_dev()))
    assert fake_tex.calls[-1][0] == "quantize"


def test_mxfp8_quantizer_onnx_paths(monkeypatch):
    q = MXFP8Quantizer(DType.kFloat8E4M3)
    seen = {}

    def fake_mxfp8_quantize(tensor):
        seen["q"] = tensor.dtype
        return _data((64, 64)), torch.zeros((128, 4), dtype=torch.uint8, device=_dev())

    def fake_mxfp8_dequantize(data, scale):
        seen["dq"] = (data.shape, scale.shape)
        return torch.zeros(64, 64, dtype=torch.float32, device=_dev())

    try:
        monkeypatch.setattr(torch.ops.tex, "mxfp8_quantize", fake_mxfp8_quantize, raising=False)
        monkeypatch.setattr(torch.ops.tex, "mxfp8_dequantize", fake_mxfp8_dequantize, raising=False)
    except (AttributeError, RuntimeError):
        pytest.skip("torch.ops.tex namespace is read-only on this platform")
    t = q.onnx_quantize(torch.zeros(64, 64, dtype=torch.bfloat16, device=_dev()))
    assert seen["q"] == torch.float32
    assert isinstance(t, MXFP8Tensor)
    out = q.onnx_dequantize(t)
    assert out.shape == (64, 64)
    # swizzled scales rejected
    t._with_gemm_swizzled_scales = True
    with pytest.raises(NotImplementedError, match="compact format"):
        q.onnx_dequantize(t)


# ---------------------------------------------------------------------------
# MXFP8TensorStorage
# ---------------------------------------------------------------------------


def test_mxfp8_storage_clear_copy_and_metadata():
    s = _make_storage()
    meta = s.get_metadata()
    assert meta["fp8_dtype"] == DType.kFloat8E4M3
    assert meta["with_gemm_swizzled_scales"] is False
    assert meta["fake_dtype"] == torch.float32
    assert s.get_data_tensors() == (s._rowwise_data, s._columnwise_data)
    assert s.get_data_tensors(columnwise_data=False) is s._rowwise_data
    assert s.get_data_tensors(rowwise_data=False) is s._columnwise_data
    with pytest.raises(ValueError, match="No data to get"):
        s.get_data_tensors(rowwise_data=False, columnwise_data=False)
    dst = _make_storage()
    with pytest.raises(TypeError, match="MXFP8TensorStorage"):
        dst.copy_from_storage(torch.zeros(1))
    other_dtype = _make_storage(fp8_dtype=DType.kFloat8E5M2)
    with pytest.raises(RuntimeError, match="dtype mismatch"):
        dst.copy_from_storage(other_dtype)
    other_swiz = _make_storage(swizzled=True)
    with pytest.raises(RuntimeError, match="Scale layout mismatch"):
        dst.copy_from_storage(other_swiz)
    src = _make_storage(with_col=False)
    src._rowwise_data.fill_(7)
    dst.copy_from_storage(src)
    assert int(dst._rowwise_data.cpu().max().item()) == 7
    # clear
    dst.clear()
    assert dst._rowwise_data.numel() == 0
    usages = s.get_usages()
    assert usages == {"rowwise": True, "columnwise": True}


def test_mxfp8_storage_prepare_restore_and_size_device():

    if not _mxfp8_dequantize_supported():
        pytest.skip("MXFP8 real dequantize path requires CUDA runtime")
    s = _make_storage()
    tl, obj = s.prepare_for_saving()
    assert len(tl) == 4 and obj is s
    assert s._rowwise_data is None and s._columnwise_data is None
    s.restore_from_saved(tl)
    assert s._rowwise_data is not None and s._columnwise_data is not None
    assert tuple(s.size()) == (64, 64)
    assert s.device.type == te_device_type()
    rep = repr(s)
    assert "MXFP8TensorStorage(" in rep
    # columnwise-only storage
    col_only = _make_storage(with_row=False)
    assert col_only.size()[0] == 64
    assert tuple(s.size()) == (64, 64)
    assert len(col_only.get_data_tensors()) == 2
    # device error when empty
    empty = MXFP8TensorStorage(
        rowwise_data=None,
        rowwise_scale_inv=None,
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=None,
        with_gemm_swizzled_scales=False,
    )
    with pytest.raises(RuntimeError, match="has no data"):
        _ = empty.device


def test_mxfp8_storage_dequantize_paths(fake_tex):

    if not _mxfp8_dequantize_supported():
        pytest.skip("MXFP8 real dequantize path requires CUDA runtime")
    s = _make_storage()
    out = s.dequantize()
    assert out.shape == (64, 64) and out.dtype == torch.float32
    out2 = s.dequantize(dtype=torch.bfloat16)
    assert out2.shape == (64, 64)
    # empty data shortcut (rowwise numel == 0) via storage.dequantize
    empty = MXFP8TensorStorage(
        rowwise_data=torch.empty(0, dtype=torch.uint8, device=_dev()),
        rowwise_scale_inv=torch.empty(0, dtype=torch.uint8, device=_dev()),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=None,
        with_gemm_swizzled_scales=False,
        fake_dtype=torch.float32,
    )
    out3 = empty.dequantize()
    assert out3.numel() == 0


def test_from_mxfp8_func_empty_and_no_data_and_non_cuda(monkeypatch, fake_tex):
    # empty rowwise data returns empty tensor
    t_empty = SimpleNamespace(
        _rowwise_data=torch.empty(0, dtype=torch.uint8, device=_dev()),
        _columnwise_data=None,
        device=_dev(),
        size=lambda: torch.Size([0, 4]),
    )
    out = _FromMXFP8Func.forward(None, t_empty, torch.float32)
    assert out.numel() == 0
    # empty columnwise data
    t_col_empty = SimpleNamespace(
        _rowwise_data=None,
        _columnwise_data=torch.empty(0, dtype=torch.uint8, device=_dev()),
        device=_dev(),
        size=lambda: torch.Size([0, 4]),
    )
    out = _FromMXFP8Func.forward(None, t_col_empty, torch.float32)
    assert out.numel() == 0
    # no data raises
    t_none = SimpleNamespace(
        _rowwise_data=None,
        _columnwise_data=None,
        device=_dev(),
        size=lambda: torch.Size([4, 4]),
    )
    with pytest.raises(ValueError, match="no data"):
        _FromMXFP8Func.forward(None, t_none, torch.float32)
    # non-cuda storage moves to cuda then back (stubbed to avoid device mixing)
    s = _make_storage()
    fake_cuda = SimpleNamespace(
        _rowwise_data=s._rowwise_data,
        _columnwise_data=s._columnwise_data,
        _rowwise_scale_inv=s._rowwise_scale_inv,
        _columnwise_scale_inv=s._columnwise_scale_inv,
        _fp8_dtype=s._fp8_dtype,
        _quantizer=s._quantizer,
        _with_gemm_swizzled_scales=s._with_gemm_swizzled_scales,
        device=torch.device("cuda"),
        to=lambda device: fake_cuda,
    )
    orig_device = mxs_mod.MXFP8TensorStorage.__dict__.get("device")
    # Simulate non-cuda source using a wrapper storage instance
    monkeypatch.setattr(
        MXFP8TensorStorage,
        "to",
        lambda self, device=None, **kw: fake_cuda,
        raising=False,
    )
    cpu_like = MXFP8TensorStorage(
        rowwise_data=s._rowwise_data.cpu(),
        rowwise_scale_inv=s._rowwise_scale_inv.cpu(),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=None,
        with_gemm_swizzled_scales=False,
    )
    out2 = _FromMXFP8Func.forward(None, cpu_like, torch.float32)
    assert out2.device.type != "cuda" if te_device_type() != "cuda" else True
    # backward passes grad through
    g = torch.ones(2, 2)
    assert _FromMXFP8Func.backward(None, g) == (g, None)


def test_mxfp8_storage_view_canonicalize_and_update_usage():
    s = _make_storage(shape=(128, 64))
    assert s.view(None) is s
    assert s.view(s.size()) is s
    v = s.view((2, 64, 64))  # last dim stays 64, same numel
    assert isinstance(v, MXFP8TensorStorage) and tuple(v.size()) == (2, 64, 64)
    v3 = s.view([(2, 64, 64)])
    assert tuple(v3.size()) == (2, 64, 64)
    v4 = s.view((-1, 64))
    assert tuple(v4.size()) == (128, 64)
    with pytest.raises(RuntimeError, match="does not support reshaping inner dimension"):
        s.view((64, 128))
    with pytest.raises(RuntimeError, match="does not support reshaping inner dimension"):
        s.view(8192)
    s1d = _make_storage(shape=(64,), with_col=False)
    v1d = s1d.view(64)
    assert tuple(v1d.size()) == (64,)
    # update_usage default based on available data
    s2 = _make_storage()
    s2.update_usage()
    assert s2._rowwise_data is not None and s2._columnwise_data is not None
    s2.update_usage(rowwise_usage=False)
    assert s2._rowwise_data is None and s2._rowwise_scale_inv is None
    s2.update_usage(columnwise_usage=False)
    assert s2._columnwise_data is None and s2._columnwise_scale_inv is None
    nob = _make_storage(with_row=False)
    with pytest.raises(RuntimeError, match="missing row-scaled FP8 data"):
        nob.update_usage(rowwise_usage=True)
    nos = _make_storage(with_col=False)
    nos._rowwise_scale_inv = None
    with pytest.raises(RuntimeError, match="missing row-scaled scale-inverses"):
        nos.update_usage(rowwise_usage=True)
    noc = _make_storage(with_col=False)
    with pytest.raises(RuntimeError, match="missing column-scaled FP8 data"):
        noc.update_usage(columnwise_usage=True)
    nocs = _make_storage()
    nocs._columnwise_scale_inv = None
    with pytest.raises(RuntimeError, match="missing column-scaled scale-inverses"):
        nocs.update_usage(columnwise_usage=True)


# ---------------------------------------------------------------------------
# MXFP8Tensor
# ---------------------------------------------------------------------------


def test_mxfp8_tensor_repr_device_props_and_default_quantizer(fake_tex):

    if not _mxfp8_dequantize_supported():
        pytest.skip("MXFP8 real dequantize path requires CUDA runtime")
    t = _make_tensor()
    assert "MXFP8Tensor(fp8_dtype=" in repr(t)
    assert t.device.type == te_device_type()
    assert tuple(t.shape) == (64, 64)
    assert t.is_cuda == t._rowwise_data.is_cuda
    t_col = _make_tensor(with_row=False)
    assert tuple(t_col.shape) == (64, 64)
    assert t_col.device.type == te_device_type()
    assert t_col.is_cuda == t_col._columnwise_data.is_cuda
    # default quantizer built from fp8 dtype (MXFP8Tensor override)
    s = _make_tensor()
    s._quantizer = None
    dq = s._build_default_quantizer()
    assert isinstance(dq, MXFP8Quantizer) and dq.dtype == DType.kFloat8E4M3
    # but the base QuantizedTensorStorage default builder raises ValueError
    bare = MXFP8TensorStorage(
        rowwise_data=None,
        rowwise_scale_inv=None,
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=None,
        with_gemm_swizzled_scales=False,
    )
    with pytest.raises(ValueError, match="has no quantizer"):
        bare._get_quantizer()
    # both data missing
    empty = MXFP8TensorStorage(
        rowwise_data=None,
        rowwise_scale_inv=None,
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=None,
        with_gemm_swizzled_scales=False,
    )
    # storage-level properties raise via direct class properties
    with pytest.raises(RuntimeError, match="has no data"):
        _ = empty.device


def test_mxfp8_tensor_dequantize_and_quantize_(fake_tex):

    if not _mxfp8_dequantize_supported():
        pytest.skip("MXFP8 real dequantize path requires CUDA runtime")
    t = _make_tensor()
    out = t.dequantize()
    assert out.shape == (64, 64) and out.dtype == torch.float32
    with torch.no_grad():
        out2 = t.dequantize()
    assert out2.shape == (64, 64)
    q = MXFP8Quantizer(DType.kFloat8E4M3)
    t2 = _make_tensor(quantizer=q)
    plain = torch.zeros(64, 64, device=_dev())
    t2.quantize_(plain)
    assert fake_tex.calls[-1][0] == "quantize"
    # quantized input dequantizes first
    t2.quantize_(t)
    assert sum(1 for c in fake_tex.calls if c[0] == "dequantize") >= 1


def test_mxfp8_tensor_detach_clone_contiguous():
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    t = _make_tensor(quantizer=q)
    t._rowwise_data.fill_(5)
    t._columnwise_data.fill_(6)
    d = t.detach()
    assert isinstance(d, MXFP8Tensor)
    c = t.clone()
    assert isinstance(c, MXFP8Tensor)
    assert int(c._rowwise_data.cpu().max().item()) == 5
    assert int(c._columnwise_data.cpu().max().item()) == 6
    # clone without columnwise data
    t2 = _make_tensor(with_col=False, quantizer=q)
    c2 = t2.clone()
    assert c2._columnwise_data is None
    # contiguous fast paths
    assert t.contiguous() is t
    t_ro = _make_tensor(with_col=False, quantizer=q)
    assert t_ro.contiguous() is t_ro
    t_col = _make_tensor(with_row=False, quantizer=q)
    assert t_col.contiguous() is t_col
    # non-contiguous storage raises
    s = SimpleNamespace(
        _rowwise_data=torch.zeros(4, 8, dtype=torch.uint8).t(), _columnwise_data=None
    )
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor as _T

    with pytest.raises(ValueError, match="different memory formats"):
        _T.contiguous(s)


def test_mxfp8_tensor_view_reshape_autograd_and_errors():

    if not _mxfp8_dequantize_supported():
        pytest.skip("MXFP8 real dequantize path requires CUDA runtime")
    t = _make_tensor(shape=(64, 64))
    v = t.view(2, 32, 64)
    assert isinstance(v, MXFP8Tensor) and tuple(v.shape) == (2, 32, 64)
    # view with last dim changed warns and dequantizes to plain tensor
    with pytest.warns(UserWarning, match="does not support reshaping inner dimension"):
        v_bad = t.view(128, 32)
    assert isinstance(v_bad, torch.Tensor) and not isinstance(v_bad, MXFP8Tensor)
    r = t.reshape(2, 32, 64)
    assert isinstance(r, MXFP8Tensor) and tuple(r.shape) == (2, 32, 64)
    with pytest.raises(RuntimeError, match="does not support reshaping inner dimension"):
        t.reshape(128, 32)
    # _ViewFunc canonicalization: nested iterable, -1 inference (inner dim kept)
    ctx = SimpleNamespace()
    v3 = _ViewFunc.forward(ctx, t, [(2, 32, 64)])
    assert tuple(v3.shape) == (2, 32, 64)
    v4 = _ViewFunc.forward(ctx, t, (-1, 64))
    assert tuple(v4.shape) == (64, 64)
    assert _ViewFunc.forward(ctx, t, None) is t
    # single non-iterable shape keeps last dim
    t1d = _make_tensor(shape=(64,), with_col=False)
    ctx3 = SimpleNamespace()
    v6 = _ViewFunc.forward(ctx3, t1d, 64)
    assert tuple(v6.shape) == (64,)
    r6 = _ReshapeFunc.forward(ctx3, t1d, 64)
    assert tuple(r6.shape) == (64,)
    # _ReshapeFunc canonicalization
    ctx2 = SimpleNamespace()
    r3 = _ReshapeFunc.forward(ctx2, t, [(2, 32, 64)])
    assert tuple(r3.shape) == (2, 32, 64)
    r4 = _ReshapeFunc.forward(ctx2, t, (-1, 64))
    assert tuple(r4.shape) == (64, 64)
    assert _ReshapeFunc.forward(ctx2, t, None) is t
    with pytest.raises(RuntimeError, match="does not support reshaping inner dimension"):
        _ReshapeFunc.forward(ctx2, t, (128, 32))
    # _ViewFunc with columnwise data
    t_col = _make_tensor(with_row=False)
    v5 = _ViewFunc.forward(ctx, t_col, (2, 32, 64))
    assert v5._rowwise_data is None and v5._columnwise_data is not None
    # formal error path (shape[-1] mismatch caught by the internal check before warn)
    with pytest.raises(ValueError, match="Attempted to make view"):
        MXFP8Tensor.__torch_dispatch__(aten.view.default, (MXFP8Tensor,), (t, [128, 32]), {})


def test_mxfp8_view_reshape_backward_with_quantized_grad():
    ctx = SimpleNamespace(shape=(64, 64))
    grad = _make_tensor(shape=(2, 32, 64))
    dgrad, none = _ViewFunc.backward(ctx, grad)
    assert isinstance(dgrad, MXFP8Tensor) and tuple(dgrad.shape) == (64, 64) and none is None
    # grad without columnwise data
    grad_ro = _make_tensor(shape=(2, 32, 64), with_col=False)
    dgrad2, _ = _ViewFunc.backward(ctx, grad_ro)
    assert dgrad2._columnwise_data is None
    dgrad3, _ = _ReshapeFunc.backward(ctx, grad)
    assert isinstance(dgrad3, MXFP8Tensor) and tuple(dgrad3.shape) == (64, 64)
    dgrad4, _ = _ReshapeFunc.backward(ctx, grad_ro)
    assert dgrad4._rowwise_data is not None and dgrad4._columnwise_data is None
    # plain grad falls through to view
    plain_g = torch.ones(2, 32, 64, device=_dev())
    out, _ = _ViewFunc.backward(ctx, plain_g)
    assert tuple(out.shape) == (64, 64)
    out2, _ = _ReshapeFunc.backward(ctx, plain_g)
    assert tuple(out2.shape) == (64, 64)


def test_mxfp8_tensor_dispatch_copy_paths():
    if not _mxfp8_dequantize_supported():
        pytest.skip("MXFP8 real dequantize path requires CUDA runtime")
    src = _make_tensor(shape=(64, 64))
    src._rowwise_data.fill_(3)
    src._columnwise_data.fill_(4)
    src._rowwise_scale_inv.fill_(5)
    src._columnwise_scale_inv.fill_(6)
    dst = _make_tensor(shape=(64, 64))
    res = MXFP8Tensor.__torch_dispatch__(aten.copy_.default, (MXFP8Tensor,), (dst, src), {})
    assert res is dst
    assert int(dst._rowwise_data.cpu().max().item()) == 3
    assert int(dst._columnwise_data.cpu().max().item()) == 4
    assert int(dst._rowwise_scale_inv.cpu().max().item()) == 5
    assert int(dst._columnwise_scale_inv.cpu().max().item()) == 6
    # mismatched cases fall through to default dequantize+copy path
    src_ro = _make_tensor(shape=(64, 64), with_col=False)
    dst2 = _make_tensor(shape=(64, 64))
    dst2.copy_(src_ro)
    src_swiz = _make_tensor(shape=(64, 64), swizzled=True)
    dst3 = _make_tensor(shape=(64, 64))
    dst3.copy_(src_swiz)
    # non-quantized src copies into dst via copy_ fallback on bare type
    dst_ro = _make_tensor(shape=(64, 64), with_col=True)
    src_nocol = _make_tensor(shape=(64, 64), with_col=False)
    dst_ro._columnwise_data = None
    MXFP8Tensor.__torch_dispatch__(aten.copy_.default, (MXFP8Tensor,), (dst_ro, src_nocol), {})


def test_mxfp8_tensor_dispatch_split_paths():

    if not _mxfp8_dequantize_supported():
        pytest.skip("MXFP8 real dequantize path requires CUDA runtime")
    t = _make_tensor(shape=(256, 64))
    parts = MXFP8Tensor.__torch_dispatch__(aten.split.Tensor, (MXFP8Tensor,), (t, 64, 0), {})
    assert len(parts) == 4
    assert all(isinstance(p, MXFP8Tensor) for p in parts)
    for p in parts:
        assert p._rowwise_scale_inv.shape[0] % 128 == 0
        assert p._columnwise_scale_inv.shape[0] % 4 == 0
    # split_size 32 (multiple of block) on (64,64): scale row padding path
    t2 = _make_tensor(shape=(64, 64))
    parts2 = MXFP8Tensor.__torch_dispatch__(aten.split.Tensor, (MXFP8Tensor,), (t2, 32, 0), {})
    assert len(parts2) == 2
    # non-trivial split falls back to high precision
    parts3 = MXFP8Tensor.__torch_dispatch__(aten.split.Tensor, (MXFP8Tensor,), (t2, 16, 0), {})
    assert all(not isinstance(p, MXFP8Tensor) for p in parts3)
    # splitting along dim 1 is non-trivial
    parts4 = MXFP8Tensor.__torch_dispatch__(aten.split.Tensor, (MXFP8Tensor,), (t2, 32, 1), {})
    assert all(not isinstance(p, MXFP8Tensor) for p in parts4)
    # swizzled scales fall back
    t_swiz = _make_tensor(shape=(64, 64), swizzled=True)
    parts5 = MXFP8Tensor.__torch_dispatch__(aten.split.Tensor, (MXFP8Tensor,), (t_swiz, 32, 0), {})
    assert all(not isinstance(p, MXFP8Tensor) for p in parts5)
    # Note: splitting a tensor without columnwise data raises TypeError in zip(*out_data)
    # (known product limitation, not exercised here).


def test_mxfp8_tensor_dispatch_as_strided_and_slice_and_new_zeros(fake_tex):

    if not _mxfp8_dequantize_supported():
        pytest.skip("MXFP8 real dequantize path requires CUDA runtime")
    t = _make_tensor(shape=(64, 64))
    # identity as_strided
    out = MXFP8Tensor.__torch_dispatch__(
        aten.as_strided.default, (MXFP8Tensor,), (t, [64, 64], [64, 1]), {}
    )
    assert isinstance(out, MXFP8Tensor)
    # non-identity as_strided falls through to dequantize
    out2 = MXFP8Tensor.__torch_dispatch__(
        aten.as_strided.default, (MXFP8Tensor,), (t, [32, 64], [64, 1]), {}
    )
    assert isinstance(out2, torch.Tensor)
    # slice no-op
    sl = MXFP8Tensor.__torch_dispatch__(aten.slice.Tensor, (MXFP8Tensor,), (t, 0, 0, 64), {})
    assert isinstance(sl, MXFP8Tensor)
    # non-covering slice falls through
    sl2 = MXFP8Tensor.__torch_dispatch__(aten.slice.Tensor, (MXFP8Tensor,), (t, 0, 0, 32), {})
    assert isinstance(sl2, torch.Tensor)
    # new_zeros valid shape (128 rows so rowwise scale dim0 is already aligned)
    nz = MXFP8Tensor.__torch_dispatch__(aten.new_zeros.default, (MXFP8Tensor,), (t, [128, 64]), {})
    assert isinstance(nz, MXFP8Tensor)
    assert nz._rowwise_data is not None and nz._columnwise_data is not None
    assert tuple(nz._rowwise_scale_inv.shape) == (128, 2)
    assert tuple(nz._columnwise_scale_inv.shape) == (4, 64)
    # new_zeros shape not divisible by block size -> falls back
    nz_bad = MXFP8Tensor.__torch_dispatch__(
        aten.new_zeros.default, (MXFP8Tensor,), (t, [64, 48]), {}
    )
    assert not isinstance(nz_bad, MXFP8Tensor)
    # new_zeros on rowwise/columnwise only
    nz_ro = MXFP8Tensor.__torch_dispatch__(
        aten.new_zeros.default, (MXFP8Tensor,), (_make_tensor(with_col=False), [128, 64]), {}
    )
    assert nz_ro._rowwise_data is not None and nz_ro._columnwise_data is None
    nz_col = MXFP8Tensor.__torch_dispatch__(
        aten.new_zeros.default, (MXFP8Tensor,), (_make_tensor(with_row=False), [128, 64]), {}
    )
    assert nz_col._rowwise_data is None and nz_col._columnwise_data is not None
    assert nz_col._columnwise_scale_inv is not None
    # default op falls back to dequantize path
    out3 = MXFP8Tensor.__torch_dispatch__(aten.neg.default, (MXFP8Tensor,), (t,), {})
    assert isinstance(out3, torch.Tensor)


def test_mxfp8_tensor_fsdp_pre_and_post_all_gather(monkeypatch, fake_tex):
    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

    t = _make_tensor()

    def fake_state(module):
        pg = SimpleNamespace(
            _reshard_after_forward=True,
            _training_state=TrainingState.PRE_BACKWARD,
        )
        return SimpleNamespace(_fsdp_param_group=pg)

    # fsdp_pre_all_gather imports _get_module_fsdp_state from distributed at call time
    monkeypatch.setattr(te_dist, "_get_module_fsdp_state", fake_state)
    # swizzled scales unsupported
    t_swiz = _make_tensor(swizzled=True)
    with pytest.raises(
        NotImplementedError, match="only supported for MXFP8Tensors with compact scales"
    ):
        t_swiz.fsdp_pre_all_gather(None, t.shape, t.stride(), object(), None)
    sharded, metadata = t.fsdp_pre_all_gather(None, t.shape, t.stride(), object(), None)
    assert sharded[0] is t._columnwise_data
    assert sharded[1] is not None and sharded[1].shape[0] <= t._columnwise_scale_inv.shape[0]
    assert metadata == (DType.kFloat8E4M3, False, True)

    # forward pass (not backward): rowwise only
    def fake_state_fwd(module):
        pg = SimpleNamespace(_reshard_after_forward=True, _training_state=TrainingState.FORWARD)
        return SimpleNamespace(_fsdp_param_group=pg)

    monkeypatch.setattr(te_dist, "_get_module_fsdp_state", fake_state_fwd)
    sharded2, metadata2 = t.fsdp_pre_all_gather(None, t.shape, t.stride(), object(), None)
    assert sharded2[0] is t._rowwise_data
    assert sharded2[1] is not None and sharded2[1].shape[0] <= t._rowwise_scale_inv.shape[0]
    assert metadata2[1:] == (True, False)

    # no-reshard path includes both when columnwise_usage set
    def fake_state_no_reshard(module):
        pg = SimpleNamespace(_reshard_after_forward=False, _training_state=TrainingState.FORWARD)
        return SimpleNamespace(_fsdp_param_group=pg)

    monkeypatch.setattr(te_dist, "_get_module_fsdp_state", fake_state_no_reshard)
    sharded3, metadata3 = t.fsdp_pre_all_gather(None, t.shape, t.stride(), object(), None)
    assert len(sharded3) == 4
    assert metadata3[1:] == (True, True)
    # scale_inv unpadding: shorter scale rows (unpadded) are left untouched
    t_unpad = _make_tensor(shape=(64, 64))
    t_unpad._rowwise_scale_inv = t_unpad._rowwise_scale_inv[:64]
    t_unpad._columnwise_scale_inv = t_unpad._columnwise_scale_inv[:2]
    sharded4, _ = t_unpad.fsdp_pre_all_gather(None, t.shape, t.stride(), object(), None)
    assert sharded4[1].shape[0] <= 64 and sharded4[3].shape[0] <= 2
    # missing param group raises
    monkeypatch.setattr(
        te_dist, "_get_module_fsdp_state", lambda m: SimpleNamespace(_fsdp_param_group=None)
    )
    with pytest.raises(RuntimeError, match="no parameter group"):
        t.fsdp_pre_all_gather(None, t.shape, t.stride(), object(), None)

    # post_all_gather
    fp8_dtype = DType.kFloat8E4M3
    row_data = _data((64, 64))
    row_scale = torch.zeros((64, 4), dtype=torch.uint8, device=_dev())
    col_data = _data((64, 64))
    col_scale = torch.zeros((2, 128), dtype=torch.uint8, device=_dev())
    meta = (fp8_dtype, True, True)
    out, outputs = t.fsdp_post_all_gather(
        (row_data, row_scale, col_data, col_scale), meta, torch.float32
    )
    assert isinstance(out, MXFP8Tensor)
    assert tuple(out.shape) == (64, 64)
    assert out._rowwise_scale_inv.shape[0] % 128 == 0  # padded
    assert out._columnwise_scale_inv.shape[0] % 4 == 0
    assert out._columnwise_data is not None
    # out given: updated in place
    existing = _make_tensor()
    out2, _ = t.fsdp_post_all_gather(
        (row_data, row_scale), (fp8_dtype, True, False), torch.float32, out=existing
    )
    assert out2 is existing and existing._columnwise_data is None
    # rowwise_usage False (backward only) -> columnwise only
    out3, _ = t.fsdp_post_all_gather(
        (col_data, col_scale),
        (fp8_dtype, False, True),
        torch.float32,
    )
    assert out3._rowwise_data is None and out3._columnwise_data is not None
    assert tuple(out3.shape) == (64, 64)


def test_mxfp8_tensor_set_data_paths(fake_tex):
    q = MXFP8Quantizer(DType.kFloat8E4M3)
    t = _make_tensor(quantizer=q)
    src = _make_tensor(quantizer=q)
    src._rowwise_data.fill_(3)
    t.data = src
    assert int(t._rowwise_data.cpu().max().item()) == 3
    assert t._quantizer is not src._quantizer
    # Different dtype triggers the dummy wrapper subclass path
    src2 = _make_tensor(quantizer=q)
    src2._dtype = torch.bfloat16
    # use a plain torch wrapper comparison via setting dtype directly on target
    t._dtype = torch.float16
    t.data = src2
    assert t._dtype == torch.bfloat16
    # quantize from plain tensor
    plain = torch.zeros(64, 64, device=_dev())
    t.data = plain
    assert any(c[0] == "quantize" for c in fake_tex.calls)
    # requires_grad propagation
    plain2 = torch.zeros(64, 64, device=_dev(), requires_grad=True)
    t.data = plain2
    assert t.requires_grad is True
    # missing quantizer asserts
    t_noq = _make_tensor()
    t_noq._quantizer = None
    with pytest.raises(AssertionError, match="Can't quantize without a quantizer"):
        t_noq.data = torch.zeros(64, 64, device=_dev())


def test_mxfp8_tensor_pickle_and_legacy_reduce(fake_tex):
    t = _make_tensor()
    t._rowwise_data.fill_(2)
    d = pickle.loads(pickle.dumps(t))
    assert isinstance(d, MXFP8Tensor)
    assert tuple(d.shape) == (64, 64)
    assert int(d._rowwise_data.cpu().max().item()) == 2
    assert d._fp8_dtype == DType.kFloat8E4M3
    # legacy classmethod
    rebuilt = MXFP8Tensor._make_in_reduce_ex(
        _data((64, 64)),
        torch.zeros((128, 4), dtype=torch.uint8, device=_dev()),
        None,
        None,
        DType.kFloat8E4M3,
        torch.float32,
        torch.Size([64, 64]),
        MXFP8Quantizer(DType.kFloat8E4M3),
        False,
    )
    assert isinstance(rebuilt, MXFP8Tensor)
    # reduce-ex with columnwise-only data infers device from columnwise
    rebuilt2 = _make_mxfp8_tensor_in_reduce_ex(
        None,
        None,
        _data((64, 64)),
        torch.zeros((4, 128), dtype=torch.uint8, device=_dev()),
        DType.kFloat8E4M3,
        torch.float32,
        torch.Size([64, 64]),
        None,
        False,
    )
    assert isinstance(rebuilt2, MXFP8Tensor)
    assert tuple(rebuilt2.shape) == (64, 64)
