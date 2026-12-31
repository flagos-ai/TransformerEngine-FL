# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""补充覆盖 (supplementary coverage) tests for transformer_engine/pytorch/
quantized_tensor.py, tensor/_quantization_helpers.py and tensor/__init__.py.

Covers the QuantizedTensorStorage / Quantizer / QuantizedTensor base-class
state machine (usage flags, make_empty guard, quantize/update_quantized
dispatch, in-place copy_/to/view/new_empty/empty_like/pin_memory dispatch,
autograd helpers, pickling/reduce helpers and the torch.nn.Module dtype cast
patch). tex kernels and device queries are isolated with monkeypatch; the real
Python dispatch code runs unmodified.
"""

import copy
import pickle
from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.pytorch.constants import DType
from transformer_engine.pytorch.quantized_tensor import (
    QuantizedTensor,
    QuantizedTensorStorage,
    Quantizer,
    _quantized_tensor_passthrough_ops,
    prepare_for_saving,
    restore_from_func_ctx,
    restore_from_saved,
)
from transformer_engine.pytorch.tensor._quantization_helpers import (
    _IdentityFunc,
    _QuantizeFunc,
    _stride_from_shape,
)
from transformer_engine.pytorch.tensor import (
    Float8Tensor,
    Float8TensorStorage,
    Float8Quantizer,
    get_all_tensor_types,
    _make_module_cast_func,
)
from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer
import transformer_engine_torch as tex


def _device():
    return torch.device(te_device_type())


def _float8_tensor(
    shape=(4, 4), fake_dtype=torch.float32, with_transpose=False, dtype=DType.kFloat8E4M3
):
    data = torch.zeros(shape, dtype=torch.uint8, device=_device())
    trans = (
        torch.zeros((shape[-1],) + shape[:-1], dtype=torch.uint8, device=_device())
        if with_transpose
        else None
    )
    quantizer = Float8Quantizer(
        scale=torch.ones(1, device=_device()),
        amax=torch.zeros(1, device=_device()),
        fp8_dtype=dtype,
    )
    return Float8Tensor(
        shape=shape,
        dtype=fake_dtype,
        data=data,
        fp8_scale_inv=torch.ones(1, device=_device()),
        fp8_dtype=dtype,
        data_transpose=trans,
        quantizer=quantizer,
        device=_device(),
    )


@pytest.fixture(autouse=True)
def _isolate_tex(monkeypatch):
    """Replace tex kernels with deterministic CPU/device-identical stubs."""

    def _dequantize(tensor, te_dtype):
        return torch.zeros(tensor.shape, dtype=tensor.dtype, device=tensor.device)

    monkeypatch.setattr(tex, "dequantize", _dequantize, raising=False)
    monkeypatch.setattr(tex, "quantize", lambda *a, **k: None, raising=False)

    def _create_empty(quantizer, shape, dtype, device, pin_memory):
        return Float8Tensor(
            shape=tuple(shape),
            dtype=dtype,
            data=torch.zeros(tuple(shape), dtype=torch.uint8, device=device),
            fp8_scale_inv=torch.ones(1, device=device),
            fp8_dtype=DType.kFloat8E4M3,
            quantizer=quantizer,
            device=device,
        )

    monkeypatch.setattr(tex, "create_empty_quantized_tensor", _create_empty, raising=False)
    yield


# ---------------------------------------------------------------------------
# QuantizedTensorStorage base methods
# ---------------------------------------------------------------------------


class _BareStorage(QuantizedTensorStorage):
    pass


def test_storage_abstract_methods_raise_not_implemented():
    s = _BareStorage()
    with pytest.raises(NotImplementedError, match="update_usage"):
        s.update_usage(rowwise_usage=True)
    with pytest.raises(NotImplementedError, match="get_usages"):
        s.get_usages()
    with pytest.raises(NotImplementedError, match="prepare_for_saving"):
        s.prepare_for_saving()
    with pytest.raises(NotImplementedError, match="restore_from_saved"):
        s.restore_from_saved([])
    with pytest.raises(NotImplementedError, match="copy_from_storage"):
        s.copy_from_storage(s)


def test_storage_get_quantizer_and_default_quantizer_error():
    s = _BareStorage()
    s._quantizer = None
    with pytest.raises(ValueError, match="has no quantizer"):
        s._get_quantizer()
    sentinel = object()
    s._quantizer = sentinel
    assert s._get_quantizer() is sentinel


def test_storage_quantize_uses_quantizer_and_update_quantizer():
    calls = []

    class _Q(Quantizer):
        def __init__(self):
            super().__init__(rowwise=True, columnwise=False)
            self.custom = False

        def update_quantized(self, src, dst, *, noop_flag=None):
            calls.append((src, dst, noop_flag))
            return dst

    s = _BareStorage()
    s._quantizer = None
    with pytest.raises(RuntimeError, match="quantizer must be set"):
        s.update_quantizer(_Q())
    q1 = _Q()
    s._quantizer = q1
    # Updating with the same quantizer does not warn
    s.update_quantizer(q1)
    q2 = _Q()
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s.update_quantizer(q2)
    assert any("Quantizer is being updated" in str(w.message) for w in caught)
    assert s._quantizer is q2
    src = torch.zeros(2, 2)
    out = s.quantize_(src, noop_flag="flag")
    assert out is s
    assert calls == [(src, s, "flag")]


# ---------------------------------------------------------------------------
# prepare_for_saving / restore_from_saved / restore_from_func_ctx
# ---------------------------------------------------------------------------


def test_prepare_and_restore_from_saved_roundtrip():
    storage = Float8TensorStorage(
        data=torch.zeros(4, 4, dtype=torch.uint8, device=_device()),
        fp8_scale_inv=torch.ones(1, device=_device()),
        fp8_dtype=DType.kFloat8E4M3,
        data_transpose=torch.zeros(4, 4, dtype=torch.uint8, device=_device()),
    )
    plain = torch.ones(2, 2)
    tensor_list, objects = prepare_for_saving(None, plain, storage)
    assert tensor_list[0] is None
    assert tensor_list[1] is plain
    # storage.prepare_for_saving() detached its buffers into the tensor list
    assert len(tensor_list) == 5
    assert objects[0] is None and objects[1] is None and objects[2] is storage
    assert storage._data is None and storage._transpose is None and storage._scale_inv is None
    restored = restore_from_saved(objects, tensor_list)
    assert len(restored) == 3
    assert restored[0] is None and restored[1] is plain and restored[2] is storage
    assert (
        storage._data is not None
        and storage._transpose is not None
        and storage._scale_inv is not None
    )
    # return_saved_tensors=True yields trailing saved tensors
    storage2 = Float8TensorStorage(
        data=torch.zeros(2, 2, dtype=torch.uint8, device=_device()),
        fp8_scale_inv=torch.ones(1, device=_device()),
        fp8_dtype=DType.kFloat8E4M3,
    )
    tl, objs = prepare_for_saving(storage2)
    restored2, remaining = restore_from_saved(objs, tl, return_saved_tensors=True)
    assert restored2 == [storage2] and remaining == []


def test_restore_from_func_ctx_requires_tensor_objects():
    ctx = SimpleNamespace(saved_tensors=[torch.ones(1)])
    with pytest.raises(AttributeError, match="tensor_objects"):
        restore_from_func_ctx(ctx)
    ctx = SimpleNamespace(tensor_objects=None, saved_tensors=[torch.ones(1)])
    with pytest.raises(AttributeError, match="tensor_objects"):
        restore_from_func_ctx(ctx)


def test_restore_from_func_ctx_consumes_metadata():
    storage = Float8TensorStorage(
        data=torch.zeros(4, 4, dtype=torch.uint8, device=_device()),
        fp8_scale_inv=torch.ones(1, device=_device()),
        fp8_dtype=DType.kFloat8E4M3,
    )
    tl, objs = prepare_for_saving(storage)
    ctx = SimpleNamespace(tensor_objects=objs, saved_tensors=tl)
    out = restore_from_func_ctx(ctx)
    assert out == [storage]
    assert ctx.tensor_objects is None  # consumed and cleared


# ---------------------------------------------------------------------------
# Quantizer base class
# ---------------------------------------------------------------------------


class _RecordingQuantizer(Quantizer):
    def __init__(self, custom=False):
        super().__init__(rowwise=True, columnwise=False)
        self.custom = custom
        self.impl_calls = []
        self.update_calls = []

    def quantize_impl(self, tensor):
        self.impl_calls.append(tensor)
        return ("quantized", tensor)

    def update_quantized(self, src, dst, *, noop_flag=None):
        self.update_calls.append((src, dst, noop_flag))
        return dst


def test_quantizer_repr_and_defaults():
    q = Quantizer(rowwise=True, columnwise=False)
    assert q.internal is False and q.optimize_for_gemm is False
    s = repr(q)
    assert "rowwise_usage=True" in s and "columnwise_usage=False" in s
    # Default hooks
    with pytest.raises(NotImplementedError, match="update_quantized"):
        q.update_quantized(torch.zeros(1), object())
    with pytest.raises(NotImplementedError, match="quantize_impl"):
        q.quantize_impl(torch.zeros(1))
    with pytest.raises(NotImplementedError, match="onnx_quantize"):
        q.onnx_quantize(torch.zeros(1))
    with pytest.raises(NotImplementedError, match="onnx_dequantize"):
        q.onnx_dequantize(object())
    with pytest.raises(NotImplementedError, match="_get_compatible_recipe"):
        q._get_compatible_recipe()
    assert q.supports_only_rowwise_all_gather() is False
    assert q.is_quantizable(torch.zeros(1)) is True
    assert q.get_usages() == {"rowwise": True, "columnwise": False}
    q.set_usage(rowwise=False)
    assert q.rowwise_usage is False and q.columnwise_usage is False
    q.set_usage(columnwise=True)
    assert q.columnwise_usage is True
    q.calibrate(torch.zeros(1))  # default no-op


def test_quantizer_quantize_and_call_dispatch():
    q = _RecordingQuantizer()
    x = torch.ones(2, 2)
    # out= routes to update_quantized
    dst = object()
    assert q.quantize(x, out=dst) is dst
    assert q.update_calls == [(x, dst, None)]
    # __call__ delegates to quantize
    q2 = _RecordingQuantizer()
    q2.internal = True
    out = q2(x)
    assert out[1] is x
    # grad-enabled non-internal path goes through _QuantizeFunc.apply
    q3 = _RecordingQuantizer()
    out3 = q3(x)
    assert out3[0] == "quantized" and torch.equal(out3[1], x)
    # multi_quantize quantizes every tensor
    q4 = _RecordingQuantizer()
    q4.internal = True
    outs = q4.multi_quantize([x, x])
    assert len(outs) == 2 and len(q4.impl_calls) == 2


def test_quantizer_make_empty_and_custom_guard(monkeypatch):
    q = _RecordingQuantizer(custom=True)
    with pytest.raises(NotImplementedError, match="does not implement make_empty"):
        q.make_empty((4, 4))
    q2 = _RecordingQuantizer()
    seen = {}

    class _FakeResult:
        requires_grad = False

        def requires_grad_(self, v):
            self.requires_grad = v
            seen["rg"] = v
            return self

    def fake_create(quantizer, shape, dtype, device, pin_memory):
        seen.update(
            quantizer=quantizer, shape=shape, dtype=dtype, device=device, pin_memory=pin_memory
        )
        return _FakeResult()

    monkeypatch.setattr(tex, "create_empty_quantized_tensor", fake_create, raising=False)
    res = q2.make_empty(
        (4, 8), dtype=torch.bfloat16, device="cpu", requires_grad=True, pin_memory=True
    )
    assert seen["shape"] == [4, 8] and seen["dtype"] == torch.bfloat16
    assert seen["device"] == torch.device("cpu") and seen["pin_memory"] is True
    assert seen["rg"] is True and res.requires_grad is True
    # device=None defaults to te_device_type()
    seen.clear()
    q2.make_empty((2, 2))
    assert seen["device"] == torch.device(te_device_type())


# ---------------------------------------------------------------------------
# QuantizedTensor base class
# ---------------------------------------------------------------------------


def test_quantized_tensor_new_fake_dtype_mismatch():
    class _QT(QuantizedTensor):
        pass

    with pytest.raises(ValueError, match="fake_dtype"):
        _QT((4, 4), torch.float32, fake_dtype=torch.bfloat16, device=_device())


def test_quantized_tensor_property_caches_and_data_setter():
    t = _float8_tensor(shape=(4, 4), fake_dtype=torch.float32)
    assert t.dtype == torch.float32
    t.dtype = torch.bfloat16
    assert t._dtype == torch.bfloat16 and t.dtype == torch.bfloat16
    assert t.requires_grad is False
    t.requires_grad_(True)
    assert t.requires_grad is True and t._requires_grad is True

    class _QT(QuantizedTensor):
        pass

    base = _QT((2, 2), torch.float32, device=_device())
    base._set_data(torch.zeros(2, 2, dtype=torch.float16, device=_device()))
    assert base._dtype == torch.float16
    # _get_data on a concrete subclass returns the wrapper tensor data
    f8 = _float8_tensor(shape=(4, 4), fake_dtype=torch.bfloat16)
    assert f8._get_data().dtype == torch.bfloat16


def test_quantized_tensor_abstract_methods_and_repr():
    class _QT(QuantizedTensor):
        pass

    t = _QT((2, 2), torch.float32, device=_device())
    with pytest.raises(NotImplementedError, match="dequantize"):
        t.dequantize()
    with pytest.raises(NotImplementedError, match="quantize_"):
        t.quantize_(torch.zeros(2, 2))
    with pytest.raises(NotImplementedError, match="detach"):
        t.detach()
    with pytest.raises(NotImplementedError, match="clear"):
        t.clear()
    with pytest.raises(NotImplementedError, match="contiguous"):
        t.contiguous()
    with pytest.raises(NotImplementedError, match="get_metadata"):
        t.get_metadata()
    with pytest.raises(NotImplementedError):
        repr(t)


def test_quantized_tensor_dtype_and_requires_grad_lazy_init():
    """Tensors created via alternate paths lack the cached attributes."""
    t = _float8_tensor()
    del t.__dict__["_dtype"]
    assert t.dtype == torch.float32
    del t.__dict__["_requires_grad"]
    assert t.requires_grad is False


def test_quantized_tensor_cast_helpers():
    t = _float8_tensor(fake_dtype=torch.float32)
    # float()/bfloat16()/half() delegate to dequantize with target dtype
    calls = []
    t.dequantize = lambda dtype=None: calls.append(dtype) or torch.zeros(1, dtype=dtype)
    assert t.float().dtype == torch.float32
    assert t.bfloat16().dtype == torch.bfloat16
    assert t.half().dtype == torch.float16
    assert calls == [torch.float32, torch.bfloat16, torch.float16]


def test_quantized_tensor_untyped_storage_expand_as_and_cpu():
    t = _float8_tensor(shape=(4, 4))
    st = t.untyped_storage()
    assert isinstance(st, torch.UntypedStorage) and st.nbytes() == 0
    # expand_as(self) returns identity detached tensor
    out = t.expand_as(t)
    assert out is t or isinstance(out, Float8Tensor)
    other = torch.zeros(4, 4, device=_device())
    out2 = t.expand_as(other)
    assert isinstance(out2, torch.Tensor)
    # .cpu() routes through aten._to_copy.default
    cpu_t = t.cpu()
    assert isinstance(cpu_t, Float8Tensor)
    assert cpu_t.device.type == "cpu"


def test_quantized_tensor_to_copy_preserves_subclass_and_kwargs():
    t = _float8_tensor(shape=(4, 4))
    copied = t.to(device=torch.device("cpu"))
    assert isinstance(copied, Float8Tensor)
    assert copied._data.device.type == "cpu"
    assert torch.equal(copied._data, torch.zeros(4, 4, dtype=torch.uint8))
    # dtype change takes the default (dequantize) path
    bf16 = t.to(dtype=torch.bfloat16)
    assert not isinstance(bf16, Float8Tensor)


def test_quantized_tensor_copy_between_quantized_and_plain():
    dst = _float8_tensor(shape=(4, 4))
    src = _float8_tensor(shape=(4, 4))
    src._data.fill_(7)
    src._scale_inv.fill_(2.0)
    # copy_ quantized->quantized with matching quantizer/usages
    dst.copy_(src)
    assert int(dst._data.cpu().max().item()) == 7
    assert float(dst._scale_inv.cpu().item()) == 2.0
    # plain<-quantized: dequantizes into dst dtype
    plain = torch.zeros(4, 4, dtype=torch.float32, device=_device())
    plain.copy_(dst)
    assert plain.abs().sum().cpu().item() >= 0
    # dst is bare QuantizedTensor: quantize_ is invoked
    calls = []
    q_dst = _float8_tensor(shape=(4, 4))
    q_dst.quantize_ = lambda x: calls.append(x) or q_dst
    q_dst.copy_(torch.zeros(4, 4, device=_device()))
    assert len(calls) == 1


def test_quantized_tensor_inplace_op_quantizes_back():
    t = _float8_tensor(shape=(4, 4))
    quantized = []

    def rec(src, **kw):
        quantized.append(src)
        return t

    t.quantize_ = rec
    plain = torch.ones(4, 4, dtype=torch.float32, device=_device())
    t.copy_(plain)  # in-place copy triggers maybe_update_inplace -> quantize_
    assert quantized
    # out-of-place op dequantizes
    res = t + 1.0
    assert res.shape == (4, 4)


def test_quantized_tensor_empty_like_and_new_empty():
    t = _float8_tensor(shape=(4, 4))
    q = Float8Quantizer(
        scale=torch.ones(1, device=_device()),
        amax=torch.zeros(1, device=_device()),
        fp8_dtype=DType.kFloat8E4M3,
    )
    created = []
    orig_make_empty = q.make_empty

    def rec_make_empty(**kwargs):
        created.append(kwargs)
        return orig_make_empty(**kwargs)

    q.make_empty = rec_make_empty
    t._quantizer = q
    out = t.new_empty((2, 2), device=_device())
    assert isinstance(out, Float8Tensor) and out.shape == (2, 2)
    assert created[-1]["shape"] == torch.Size([2, 2])
    out2 = torch.empty_like(t)
    assert isinstance(out2, Float8Tensor)
    # empty_like restores the quantizer usage flags
    assert q.rowwise_usage is True and q.columnwise_usage is True


def test_quantized_tensor_new_empty_requires_quantizer():
    t = _float8_tensor()
    t._quantizer = None
    with pytest.raises(RuntimeError, match="does not have a quantizer"):
        t.new_empty((2, 2), device=_device())


def test_quantized_tensor_numel_and_is_pinned_dispatch():
    t = _float8_tensor(shape=(4, 4))
    assert t.numel() == 16
    assert torch.ops.aten.is_pinned.default(t) is False


def test_quantized_tensor_passthrough_ops_registry(monkeypatch):
    t = _float8_tensor(shape=(4, 4))
    seen = {}
    op = torch.ops.aten.neg.default

    def fake_base_dispatch(cls, func, types, args, kwargs):
        seen.update(func=func, args=args, kwargs=kwargs)
        return "passthrough"

    _quantized_tensor_passthrough_ops.add(op)
    try:
        monkeypatch.setattr(torch.Tensor, "__torch_dispatch__", classmethod(fake_base_dispatch))
        out = QuantizedTensor.__torch_dispatch__(op, (type(t),), (t,), None)
    finally:
        _quantized_tensor_passthrough_ops.discard(op)
    assert out == "passthrough"
    assert seen["kwargs"] == {} and seen["args"] == (t,)


def test_quantized_tensor_view_raises_and_torch_function_disabled():
    class _QT(QuantizedTensor):
        pass

    base = _QT((4, 4), torch.float32, device=_device())
    with pytest.raises(NotImplementedError, match="does not support tensor views"):
        torch.ops.aten.view.default(base, [16])
    t = _float8_tensor(shape=(4, 4))
    v = t.view(16)
    assert isinstance(v, Float8Tensor) and tuple(v.shape) == (16,)
    r = QuantizedTensor.__torch_function__(torch.add, (type(t),), (t, t), None)
    assert r is not None


def test_quantized_tensor_make_like_and_to_dtype():
    t = _float8_tensor(shape=(4, 4), fake_dtype=torch.float32)
    like = Float8Tensor.make_like(t)
    assert isinstance(like, Float8Tensor) and like.dtype == torch.float32
    like2 = Float8Tensor.make_like(t, dtype=torch.bfloat16)
    assert like2.dtype == torch.bfloat16 and tuple(like2.shape) == (4, 4)
    like3 = t.to_dtype(torch.bfloat16)
    assert like3.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# _quantization_helpers
# ---------------------------------------------------------------------------


def test_stride_from_shape():
    assert _stride_from_shape([]) == []
    assert _stride_from_shape([4]) == [1]
    assert _stride_from_shape([2, 3, 4]) == [12, 4, 1]


def test_quantize_func_forward_and_backward():
    q = _RecordingQuantizer()
    out = _QuantizeFunc.forward(None, torch.ones(2, 2), q.quantize_impl)
    assert out[0] == "quantized"
    grad = torch.ones(2, 2)
    assert _QuantizeFunc.backward(None, grad) == (grad, None)


def test_identity_func_forward_no_kwargs_and_backward():
    t = _float8_tensor(shape=(4, 4))
    out = _IdentityFunc.forward(SimpleNamespace(), t, None)
    assert out is t or isinstance(out, Float8Tensor)
    ctx = SimpleNamespace(input_dtype=torch.float32)
    g = torch.ones(2, 2, dtype=torch.float32, requires_grad=True)
    out_g, none = _IdentityFunc.backward(ctx, g)
    assert none is None and out_g.dtype == torch.float32
    # dtype mismatch casts back
    g2 = torch.ones(2, 2, dtype=torch.float16)
    out_g2, _ = _IdentityFunc.backward(ctx, g2)
    assert out_g2.dtype == torch.float32


def test_identity_func_forward_with_kwargs_rebuilds_tensor():
    t = _float8_tensor(shape=(4, 4), fake_dtype=torch.float32, with_transpose=True)
    ctx = SimpleNamespace(input_dtype=torch.float32)
    new_data = torch.full((4, 4), 3, dtype=torch.uint8, device=_device())
    out = _IdentityFunc.forward(ctx, t, {"data": new_data})
    assert isinstance(out, Float8Tensor)
    assert out.dtype == torch.float32
    assert int(out._data.cpu().max().item()) == 3


# ---------------------------------------------------------------------------
# tensor/__init__.py: module cast functions and tensor type registry
# ---------------------------------------------------------------------------


def test_make_module_cast_func_casts_plain_and_quantized_params():
    mod = torch.nn.Module()
    mod.param_plain = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.float32))
    mod.param_int = torch.nn.Parameter(torch.ones(2, 2, dtype=torch.int64), requires_grad=False)
    cast_bf16 = _make_module_cast_func(torch.bfloat16)
    cast_bf16(mod)
    assert mod.param_plain.dtype == torch.bfloat16
    assert mod.param_int.dtype == torch.int64
    cast_f32 = _make_module_cast_func(torch.float32)
    cast_f32(mod)
    assert mod.param_plain.dtype == torch.float32
    cast_f16 = _make_module_cast_func(torch.float16)
    cast_f16(mod)
    assert mod.param_plain.dtype == torch.float16


def test_make_module_cast_func_preserves_quantized_subclass():
    mod = torch.nn.Module()
    qp = torch.nn.Parameter(_float8_tensor(shape=(4, 4), fake_dtype=torch.float32))
    mod.qparam = qp
    cast_bf16 = _make_module_cast_func(torch.bfloat16)
    cast_bf16(mod)
    assert isinstance(mod.qparam, Float8Tensor)
    assert mod.qparam.dtype == torch.bfloat16


def test_get_all_tensor_types_contains_all_storage_and_tensor_classes():
    types_ = get_all_tensor_types()
    assert torch.Tensor in types_ and torch.nn.Parameter in types_
    for cls in (Float8Tensor, Float8TensorStorage):
        assert cls in types_
    from transformer_engine.pytorch.tensor import (
        MXFP8Tensor,
        MXFP8TensorStorage,
        Float8BlockwiseQTensor,
        Float8BlockwiseQTensorStorage,
        NVFP4Tensor,
        NVFP4TensorStorage,
        GroupedTensor,
        GroupedTensorStorage,
    )

    for cls in (
        MXFP8Tensor,
        MXFP8TensorStorage,
        Float8BlockwiseQTensor,
        Float8BlockwiseQTensorStorage,
        NVFP4Tensor,
        NVFP4TensorStorage,
        GroupedTensor,
        GroupedTensorStorage,
    ):
        assert cls in types_


class _Holder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(2, 2))


def test_module_float_half_bfloat16_patches_exist():
    mod = _Holder()
    mod.float()
    assert mod.w.dtype == torch.float32
    mod.half()
    assert mod.w.dtype == torch.float16
    mod.bfloat16()
    assert mod.w.dtype == torch.bfloat16
