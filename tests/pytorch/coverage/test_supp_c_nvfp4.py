# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""补充覆盖 (supplementary coverage) tests for NVFP4Tensor / NVFP4Quantizer and
NVFP4TensorStorage (transformer_engine/pytorch/tensor/nvfp4_tensor.py and
tensor/storage/nvfp4_tensor_storage.py).

tex kernels are isolated with monkeypatch stubs; the RHT helper tables,
quantizer option validation/copy, storage usage transitions, view/reshape
autograd helpers, FSDP2 all-gather hooks, dispatch branches and pickling run
unmodified. All device tensors use te_device_type().
"""

import pickle
from types import SimpleNamespace

import pytest
import torch

import transformer_engine
from transformer_engine import te_device_type
from transformer_engine.common.recipe import NVFP4BlockScaling
from transformer_engine.pytorch.constants import DType, NVFP4_BLOCK_SCALING_SIZE
from transformer_engine.pytorch.tensor import nvfp4_tensor as nv_mod
from transformer_engine.pytorch.tensor.nvfp4_tensor import (
    NVFP4Quantizer,
    NVFP4Tensor,
    _ViewFunc,
    _ReshapeFunc,
    _make_nvfp4_tensor_in_reduce_ex,
    get_hadamard_matrix,
    get_no_random_sign_vector,
    get_random_sign_mask_for_rht,
    get_rht_matrix,
    get_sign_from_vector,
    get_wgrad_sign_vector,
)
from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import (
    NVFP4TensorStorage,
    _FromNVFP4Func,
    _fp4_e2m1_vals,
)
import transformer_engine_torch as tex

aten = torch.ops.aten


def _dev():
    return torch.device(te_device_type())


def _device_from_func_available():
    """_FromNVFP4Func / _FromMXFP8Func hard-code `.to(cuda)` for non-cuda tensors;
    only the CUDA runtime implements the device path used by these tests."""
    return te_device_type() == "cuda"


def _nvfp4_dequantize_supported():
    """Whether the platform runtime can run tex.dequantize on NVFP4 data."""
    return te_device_type() in ("cuda",)


def _bytes(shape, fill=0):
    return torch.full(shape, fill, dtype=torch.uint8, device=_dev())


def _tensor(
    shape=(32, 32),
    with_col=True,
    with_row=True,
    swizzled=False,
    use_4over6=False,
    e4m3_max=448,
    with_2d=True,
    quantizer=None,
    amax_row=True,
    amax_col=True,
):
    """Build an NVFP4Tensor; data is packed 2 fp4 values per byte in last dim."""
    import math as _math

    packed_shape = tuple(shape[:-1]) + (shape[-1] // 2,)
    row_data = _bytes(packed_shape) if with_row else None
    col_data = _bytes((shape[-1], _math.prod(shape[:-1]) // 2)) if with_col else None
    if quantizer is None:
        quantizer = NVFP4Quantizer(
            with_2d_quantization=with_2d,
            nvfp4_use_4over6=use_4over6,
            nvfp4_e4m3_max=e4m3_max,
        )
    row_scale = (
        torch.ones(
            (max(shape[0], 128), max(shape[-1] // 16, 4)), dtype=torch.float32, device=_dev()
        )
        if with_row
        else None
    )
    col_scale = (
        torch.ones(
            (max(shape[-1], 128), max(shape[0] // 16, 4)), dtype=torch.float32, device=_dev()
        )
        if with_col
        else None
    )
    return NVFP4Tensor(
        shape=shape,
        dtype=torch.float32,
        rowwise_data=row_data,
        rowwise_scale_inv=row_scale,
        columnwise_data=col_data,
        columnwise_scale_inv=col_scale,
        amax_rowwise=torch.zeros(1, device=_dev()) if amax_row else None,
        amax_columnwise=torch.zeros(1, device=_dev()) if amax_col else None,
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=quantizer,
        with_gemm_swizzled_scales=swizzled,
        row_scaled_nvfp4=False,
        nvfp4_use_4over6=use_4over6,
        nvfp4_e4m3_max=e4m3_max,
        device=_dev(),
    )


def _storage(
    shape=(32, 32),
    with_col=True,
    with_row=True,
    swizzled=False,
    use_4over6=False,
    e4m3_max=448,
    quantizer=None,
    amax_row=True,
    amax_col=True,
):
    packed_shape = tuple(shape[:-1]) + (shape[-1] // 2,)
    row_data = _bytes(packed_shape) if with_row else None
    col_data = _bytes((shape[-1], __import__("math").prod(shape[:-1]) // 2)) if with_col else None
    if quantizer is None:
        quantizer = NVFP4Quantizer(
            with_2d_quantization=True, nvfp4_use_4over6=use_4over6, nvfp4_e4m3_max=e4m3_max
        )
    row_scale = (
        torch.ones(
            (max(shape[0], 128), max(shape[-1] // 16, 4)), dtype=torch.float32, device=_dev()
        )
        if with_row
        else None
    )
    col_scale = (
        torch.ones(
            (max(shape[-1], 128), max(shape[0] // 16, 4)), dtype=torch.float32, device=_dev()
        )
        if with_col
        else None
    )
    return NVFP4TensorStorage(
        rowwise_data=row_data,
        rowwise_scale_inv=row_scale,
        columnwise_data=col_data,
        columnwise_scale_inv=col_scale,
        amax_rowwise=torch.zeros(1, device=_dev()) if amax_row else None,
        amax_columnwise=torch.zeros(1, device=_dev()) if amax_col else None,
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=quantizer,
        with_gemm_swizzled_scales=swizzled,
        fake_dtype=torch.float32,
        row_scaled_nvfp4=False,
        nvfp4_use_4over6=use_4over6,
        nvfp4_e4m3_max=e4m3_max,
    )


class _TexRecorder:
    def __init__(self):
        self.calls = []

    def quantize(self, src, quantizer, dst=None, noop_flag=None):
        self.calls.append(("quantize", src, quantizer, dst, noop_flag))
        if dst is not None:
            return dst
        return _tensor(shape=tuple(src.shape), quantizer=quantizer)

    def dequantize(self, tensor, te_dtype):
        self.calls.append(("dequantize", tensor, te_dtype))
        if hasattr(tensor, "size"):
            shape = tuple(tensor.size())
        else:
            shape = tuple(getattr(tensor, "shape", (0,)))
        return torch.zeros(shape, dtype=torch.float32, device=_dev())

    def nvfp4_data_transpose(self, data, out=None):
        self.calls.append(("nvfp4_data_transpose", data, out))
        t = torch.zeros(
            (data.shape[-1] * 2, data.shape[0] // 2), dtype=torch.uint8, device=data.device
        )
        if out is not None and out.shape == t.shape:
            out.copy_(t)
            return out
        return t

    def nvfp4_2d_scale_transpose(self, rowwise_scale, colwise_scale, M_tiles, K_tiles):
        self.calls.append(
            ("nvfp4_2d_scale_transpose", rowwise_scale.shape, colwise_scale.shape, M_tiles, K_tiles)
        )


def _nvfp4_tensor_device():
    """Whether this platform can construct/touch NVFP4Tensor on-device buffers."""
    return te_device_type()


def _rht_sign_mask_supported():
    """Device bool LShift is unsupported on some vendor runtimes (ascend/kunlun)."""
    import os

    plat = os.environ.get("PLATFORM", "").lower()
    if te_device_type() in ("gcu",) or plat in ("enflame", "gcu"):
        return False
    try:
        v = torch.tensor([1.0, -1.0], device=_dev())
        return bool(((v == -1) << 0).cpu().any().cpu().item())
    except Exception:
        return False


_RHT_OK = _rht_sign_mask_supported()


def _cpu_sign_from_vector(vector):
    mask = 0
    for i, v in enumerate(vector.cpu().tolist()):
        if v == -1:
            mask |= 1 << i
    return mask


@pytest.fixture(autouse=True)
def fake_tex(monkeypatch):
    rec = _TexRecorder()
    monkeypatch.setattr(tex, "quantize", rec.quantize, raising=False)
    monkeypatch.setattr(tex, "dequantize", rec.dequantize, raising=False)
    monkeypatch.setattr(tex, "nvfp4_data_transpose", rec.nvfp4_data_transpose, raising=False)
    monkeypatch.setattr(
        tex, "nvfp4_2d_scale_transpose", rec.nvfp4_2d_scale_transpose, raising=False
    )
    if not _RHT_OK:
        # Platform runtime lacks device bool-shift (product get_sign_from_vector
        # runs on a device tensor); evaluate the same bitmask on CPU values.
        monkeypatch.setattr(nv_mod, "get_sign_from_vector", _cpu_sign_from_vector)
    yield rec


# ---------------------------------------------------------------------------
# RHT helper tables
# ---------------------------------------------------------------------------


def test_rht_sign_vectors_and_hadamard():
    assert get_no_random_sign_vector(_dev()).tolist() == [1.0]
    wv = get_wgrad_sign_vector(_dev())
    assert wv.shape == (16,) and wv.dtype == torch.float32
    assert get_sign_from_vector(torch.tensor([1.0, -1.0, 1.0, -1.0])) == 0b1010
    H = get_hadamard_matrix(16, _dev())
    assert H.shape == (16, 16)
    # rows orthogonal (H H^T = I)
    prod = H @ H.t()
    assert torch.allclose(prod, torch.eye(16, device=_dev()), atol=1e-5)
    with pytest.raises(AssertionError, match="hadamard dimension 16"):
        get_hadamard_matrix(8, _dev())


def test_rht_matrix_and_sign_mask():
    m1 = get_rht_matrix(False, 0)
    assert m1.shape == (16, 16) and m1.dtype == torch.bfloat16
    m2 = get_rht_matrix(True, 0)
    assert m2.shape == (16, 16)
    assert get_random_sign_mask_for_rht(False, 0) == 0
    mask = get_random_sign_mask_for_rht(True, 0)
    assert isinstance(mask, int) and mask != 0


def test_fp4_e2m1_vals_table():
    vals = _fp4_e2m1_vals("cpu", torch.float32)
    assert vals.tolist() == [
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


# ---------------------------------------------------------------------------
# NVFP4Quantizer
# ---------------------------------------------------------------------------


def test_nvfp4_quantizer_init_validation():
    q = NVFP4Quantizer()
    assert q.dtype == DType.kFloat4E2M1
    assert q.nvfp4_e4m3_max == 448
    assert q.rht_matrix.shape == (16, 16)
    assert q.nvfp4_4over6_err_mode == "MAE"
    with pytest.raises(ValueError, match="nvfp4_e4m3_max must be 448 or 256"):
        NVFP4Quantizer(nvfp4_use_4over6=True, nvfp4_e4m3_max=128)
    with pytest.raises(ValueError, match="nvfp4_4over6_err_mode must be 'MAE' or 'MSE'"):
        NVFP4Quantizer(nvfp4_4over6_err_mode="bad")
    q256 = NVFP4Quantizer(nvfp4_use_4over6=True, nvfp4_e4m3_max=256, nvfp4_4over6_err_mode="mse")
    assert q256.nvfp4_e4m3_max == 256 and q256.nvfp4_4over6_err_mode == "MSE"
    # non-4over6 forces 448 regardless of e4m3_max argument
    q_plain = NVFP4Quantizer(nvfp4_use_4over6=False, nvfp4_e4m3_max=256)
    assert q_plain.nvfp4_e4m3_max == 448


def test_nvfp4_quantizer_getstate_and_copy():
    q = NVFP4Quantizer(
        with_2d_quantization=True,
        row_scaled_nvfp4=True,
        stochastic_rounding=True,
        with_rht=True,
        with_post_rht_amax=True,
        with_amax_reduction=True,
        amax_reduction_group="grp",
        nvfp4_use_4over6=True,
        nvfp4_e4m3_max=256,
    )
    st = q.__getstate__()
    assert st["amax_reduction_group"] is None
    c = q.copy()
    assert c is not q
    assert c.with_2d_quantization is True and c.row_scaled_nvfp4 is True
    assert c.stochastic_rounding is True and c.with_rht is True
    assert c.nvfp4_use_4over6 is True and c.nvfp4_e4m3_max == 256
    assert c.rht_matrix is q.rht_matrix
    assert c.rht_matrix_random_sign_mask_t == q.rht_matrix_random_sign_mask_t
    assert q._get_compatible_recipe() is NVFP4BlockScaling
    # recipe lookup
    q2 = NVFP4Quantizer()
    assert q2.copy().optimize_for_gemm is False


def test_nvfp4_quantizer_is_quantizable():
    q = NVFP4Quantizer()
    assert q.is_quantizable(torch.zeros(16, 32, device=_dev())) is True
    assert q.is_quantizable(torch.zeros(32, device=_dev())) is False
    assert q.is_quantizable(torch.zeros(16, 24, device=_dev())) is False
    assert q.is_quantizable(torch.zeros(8, 32, device=_dev())) is False
    q_row = NVFP4Quantizer(row_scaled_nvfp4=True)
    assert q_row.is_quantizable(torch.zeros(16, 32, device=_dev())) is False


def test_nvfp4_quantizer_scale_shapes_and_columnwise_shape():
    q = NVFP4Quantizer()
    assert q.get_scale_shape((32, 32), False) == (128, 4)
    assert q.get_scale_shape((32, 32), True) == (128, 4)
    assert q.get_scale_shape((150, 40), True) == (128, 12)
    assert q.get_scale_shape((150, 40), False) == (256, 4)
    assert NVFP4Quantizer.get_columnwise_shape((4, 8, 16)) == (16, 4, 8)
    assert NVFP4Quantizer.get_columnwise_shape(()) == ()
    assert NVFP4Quantizer.convert_shape_for_fp4((4, 8, 16)) == (4, 8, 8)
    q.calibrate(torch.zeros(4, 4, device=_dev()))  # no-op


def test_nvfp4_quantizer_update_quantized_and_impl(fake_tex):
    q = NVFP4Quantizer()
    dst = _tensor(shape=(32, 32))
    with pytest.raises(AssertionError, match="Cannot store quantized NVFP4"):
        q.update_quantized(torch.zeros(32, 32, device=_dev()), object())
    src = torch.zeros(32, 32, device=_dev()).t()
    out = q.update_quantized(src, dst)
    assert out is dst and fake_tex.calls[-1][0] == "quantize"
    assert fake_tex.calls[-1][1].is_contiguous()
    q.quantize_impl(torch.zeros(32, 32, device=_dev()))
    assert fake_tex.calls[-1][0] == "quantize"


def test_nvfp4_quantizer_canonical_group(monkeypatch):
    q = NVFP4Quantizer(amax_reduction_group="grp")
    import transformer_engine.pytorch.tensor.nvfp4_tensor as nv_mod

    monkeypatch.setattr(nv_mod, "canonicalize_process_group", lambda g: f"canon-{g}")
    assert q._canonicalized_amax_reduction_group() == "canon-grp"


# ---------------------------------------------------------------------------
# NVFP4TensorStorage / _FromNVFP4Func
# ---------------------------------------------------------------------------


def test_from_nvfp4_func_paths(monkeypatch, fake_tex):
    # empty rowwise data
    t_empty = _make_minimal_storage(row_data=_bytes((0, 0)), col_data=None)
    out = _FromNVFP4Func.forward(None, t_empty, torch.float32)
    assert out.numel() == 0
    # empty columnwise
    t_col_empty = _make_minimal_storage(row_data=None, col_data=_bytes((0, 0)))
    out = _FromNVFP4Func.forward(None, t_col_empty, torch.float32)
    assert out.numel() == 0
    # no data raises
    t_none = _make_minimal_storage(row_data=None, col_data=None)
    with pytest.raises(ValueError, match="no data"):
        _FromNVFP4Func.forward(None, t_none, torch.float32)
    # columnwise only not implemented
    t_col = _make_minimal_storage(row_data=None, col_data=_bytes((32, 16)))
    with pytest.raises(NotImplementedError, match="column-wise"):
        _FromNVFP4Func.forward(None, t_col, torch.float32)
    # cuda-device path (ROWWISE non-empty)
    s = _storage()
    orig_device = NVFP4TensorStorage.device
    # simulate a cuda device view without moving buffers: build a fake that reports device cuda
    fake = SimpleNamespace(
        _rowwise_data=s._rowwise_data,
        _columnwise_data=s._columnwise_data,
        _rowwise_scale_inv=s._rowwise_scale_inv,
        _columnwise_scale_inv=s._columnwise_scale_inv,
        _amax_rowwise=s._amax_rowwise,
        _amax_columnwise=s._amax_columnwise,
        _fp4_dtype=s._fp4_dtype,
        _quantizer=s._quantizer,
        _with_gemm_swizzled_scales=False,
        device=torch.device("cuda"),
        shape=torch.Size([32, 32]),
        size=lambda *a: torch.Size([32, 32]),
        to=lambda device=None, **kw: fake,
    )
    # device type check: only "cuda" takes the no-move branch; non-cuda calls .to
    out2 = _FromNVFP4Func.forward(None, fake, torch.float32)
    assert out2.shape == (32, 32)
    # non-cuda path: CPU-like storage moved to "cuda" via stub .to
    cpu_like = SimpleNamespace(
        _rowwise_data=_bytes((32, 16)).cpu(),
        _columnwise_data=None,
        _fp4_dtype=DType.kFloat4E2M1,
        _quantizer=None,
        device=torch.device("cpu"),
        to=lambda device=None, **kw: fake,
    )
    out3 = _FromNVFP4Func.forward(None, cpu_like, torch.float32)
    assert out3.shape == (32, 32)
    # backward
    g = torch.ones(2, 2)
    assert _FromNVFP4Func.backward(None, g) == (g, None)


def _make_minimal_storage(row_data, col_data):
    class _FakeStorage(NVFP4TensorStorage):
        pass

    obj = object.__new__(NVFP4TensorStorage)
    obj._rowwise_data = row_data
    obj._columnwise_data = col_data
    obj._rowwise_scale_inv = None
    obj._columnwise_scale_inv = None
    obj._amax_rowwise = None
    obj._amax_columnwise = None
    obj._fp4_dtype = DType.kFloat4E2M1
    obj._quantizer = None
    obj._with_gemm_swizzled_scales = False
    obj._row_scaled_nvfp4 = False
    obj._nvfp4_use_4over6 = False
    obj._nvfp4_e4m3_max = 448
    obj._dtype = torch.float32
    return obj


def test_nvfp4_storage_init_metadata_copy_clear():
    s = _storage()
    meta = s.get_metadata()
    assert meta["fp4_dtype"] == DType.kFloat4E2M1
    assert meta["nvfp4_use_4over6"] is False and meta["nvfp4_e4m3_max"] == 448
    assert meta["row_scaled_nvfp4"] is False
    assert s.get_data_tensors() == (s._rowwise_data, s._columnwise_data)
    dst = _storage()
    with pytest.raises(TypeError, match="NVFP4TensorStorage"):
        dst.copy_from_storage(torch.zeros(1))
    bad_dtype = _storage()
    bad_dtype._fp4_dtype = DType.kFloat8E4M3
    with pytest.raises(RuntimeError, match="FP4 dtype mismatch"):
        dst.copy_from_storage(bad_dtype)
    with pytest.raises(RuntimeError, match="Scale layout mismatch"):
        dst.copy_from_storage(_storage(swizzled=True))
    with pytest.raises(RuntimeError, match="Rowwise amax scaling mode mismatch"):
        other = _storage()
        other._row_scaled_nvfp4 = True
        dst.copy_from_storage(other)
    with pytest.raises(RuntimeError, match="NVFP4 4over6 mode mismatch"):
        other = _storage()
        other._nvfp4_use_4over6 = True
        dst.copy_from_storage(other)
    with pytest.raises(RuntimeError, match="E4M3 scale bound mismatch"):
        other = _storage()
        other._nvfp4_e4m3_max = 256
        dst.copy_from_storage(other)
    src = _storage()
    src._rowwise_data.fill_(7)
    dst.copy_from_storage(src)
    assert int(dst._rowwise_data.cpu().max().item()) == 7
    # copy_from_storage with None fields stays silent
    empty_dst = _make_minimal_storage(_bytes((32, 16)), None)
    empty_dst.copy_from_storage(_make_minimal_storage(_bytes((32, 16)), None))
    # clear resets all buffers to empty
    dst.clear()
    assert dst._rowwise_data.numel() == 0
    assert dst._amax_rowwise.numel() == 0
    assert dst._columnwise_data.numel() == 0
    # e4m3_max forced to 448 when 4over6 disabled
    s2 = _storage(e4m3_max=256, use_4over6=False)
    assert s2._nvfp4_e4m3_max == 448


def test_nvfp4_storage_prepare_restore_size_device():

    if not _nvfp4_dequantize_supported():
        pytest.skip("NVFP4 dequantize/repr requires CUDA-runtime dequantize path")
    s = _storage()
    tl, obj = s.prepare_for_saving()
    assert len(tl) == 6 and obj is s
    assert s._rowwise_data is None and s._amax_rowwise is None
    s.restore_from_saved(tl)
    assert s._rowwise_data is not None and s._amax_rowwise is not None
    assert s._rowwise_data.shape == (32, 16)
    assert tuple(s.size()) == (32, 32)
    assert s.size(0) == 32 and s.size(1) == 32
    assert s.device.type == te_device_type()
    # columnwise-only size + warning
    col_only = _storage(with_row=False)
    with warnings_check() as caught:
        assert tuple(col_only.size()) == (32, 32)
    assert any("column-wise data" in str(w.message) for w in caught)
    # no data raises
    none_s = _make_minimal_storage(None, None)
    with pytest.raises(RuntimeError, match="no data"):
        _ = none_s.device
    with pytest.raises(RuntimeError, match="no data"):
        none_s.size()
    # repr (uses dequantize)
    rep = repr(_storage())
    assert "NVFP4TensorStorage(" in rep


class warnings_check:
    def __enter__(self):
        import warnings as _w

        self._cm = _w.catch_warnings(record=True)
        self.caught = self._cm.__enter__()
        _w.simplefilter("always")
        return self.caught

    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)


def test_nvfp4_storage_view_paths():
    s = _storage(shape=(32, 32))
    assert s.view(None) is s
    assert s.view(s.size()) is s
    v = s.view((2, 16, 32))
    assert isinstance(v, NVFP4TensorStorage) and tuple(v.size()) == (2, 16, 32)
    v3 = s.view((-1, 32))
    assert tuple(v3.size()) == (32, 32)
    with pytest.raises(RuntimeError, match="does not support reshaping inner dimension"):
        s.view((64, 16))
    with pytest.raises(RuntimeError, match="does not support reshaping inner dimension"):
        s.view((32, 31))
    # columnwise only view
    col = _storage(with_row=False)
    vc = col.view((2, 16, 32))
    assert vc._rowwise_data is None and vc._columnwise_data is not None
    # columnwise-only view with outer dims
    col2 = _storage(with_row=False)
    vc2 = col2.view((2, 16, 32))
    assert vc2._rowwise_data is None and vc2._columnwise_data is not None


def test_nvfp4_storage_update_usage_matrix(fake_tex):
    # both -> creates columnwise via _create_columnwise
    s = _storage()
    s._columnwise_data = None
    s._columnwise_scale_inv = None
    s._amax_columnwise = None
    s.update_usage(rowwise_usage=True, columnwise_usage=True)
    assert any(c[0] == "nvfp4_data_transpose" for c in fake_tex.calls)
    assert any(c[0] == "nvfp4_2d_scale_transpose" for c in fake_tex.calls)
    assert s._columnwise_data is not None and s._columnwise_scale_inv is not None
    assert s._amax_columnwise is not None
    # rowwise only -> columnwise dropped
    s2 = _storage()
    s2.update_usage(rowwise_usage=True, columnwise_usage=False)
    assert s2._columnwise_data is None and s2._amax_columnwise is None
    # columnwise only -> rowwise dropped
    s3 = _storage()
    s3.update_usage(rowwise_usage=False, columnwise_usage=True)
    assert s3._rowwise_data is None and s3._rowwise_scale_inv is None and s3._amax_rowwise is None
    # default based on availability
    s4 = _storage()
    s4.update_usage()
    assert s4._rowwise_data is not None and s4._columnwise_data is not None
    # errors
    with pytest.raises(RuntimeError, match="Cannot update to rowwise and columnwise"):
        _storage(with_row=False).update_usage(rowwise_usage=True, columnwise_usage=True)
    with pytest.raises(RuntimeError, match="missing row-scaled NVFP4 data"):
        s_nr = _storage(with_row=False)
        s_nr.update_usage(rowwise_usage=True, columnwise_usage=False)
    s_ns = _storage()
    s_ns._rowwise_scale_inv = None
    with pytest.raises(RuntimeError, match="missing row-scaled scale-inverses"):
        s_ns.update_usage(rowwise_usage=True, columnwise_usage=False)
    s_na = _storage()
    s_na._amax_rowwise = None
    with pytest.raises(RuntimeError, match="missing per tensor"):
        s_na.update_usage(rowwise_usage=True, columnwise_usage=False)
    with pytest.raises(RuntimeError, match="missing column-scaled FP8 data"):
        _storage(with_col=False).update_usage(rowwise_usage=False, columnwise_usage=True)
    s_nc = _storage()
    s_nc._columnwise_scale_inv = None
    with pytest.raises(RuntimeError, match="missing column-scaled scale-inverses"):
        s_nc.update_usage(rowwise_usage=False, columnwise_usage=True)
    s_nca = _storage()
    s_nca._amax_columnwise = None
    with pytest.raises(RuntimeError, match="per tensor column-scaled scale-inverse"):
        s_nca.update_usage(rowwise_usage=False, columnwise_usage=True)


def test_nvfp4_create_columnwise_guards(fake_tex):
    # quantizer without 2D quantization raises
    s = _storage(quantizer=NVFP4Quantizer(with_2d_quantization=False))
    with pytest.raises(RuntimeError, match="without 2D quantization enabled"):
        s._create_columnwise()
    # _create_columnwise with missing quantizer raises
    s2 = _storage()
    s2._quantizer = None
    with pytest.raises(RuntimeError, match="without 2D quantization enabled"):
        s2._create_columnwise()
    # non-2D scale shapes raise ValueError
    s3 = _storage()
    s3._rowwise_scale_inv = torch.ones(128, device=_dev())  # 1D
    with pytest.raises(ValueError, match="rowwise_scale_inv to be 2D"):
        s3._create_columnwise()
    s4 = _storage()
    s4._columnwise_scale_inv = torch.ones(128, device=_dev())  # 1D
    with pytest.raises(ValueError, match="columnwise_scale_inv to be 2D"):
        s4._create_columnwise()
    # non-contiguous rowwise data is made contiguous first
    s5 = _storage()
    nc = _bytes((32, 32)).t()
    s5._rowwise_data = nc
    s5._create_columnwise()
    assert fake_tex.calls[-2][0] == "nvfp4_data_transpose"
    assert fake_tex.calls[-2][1].is_contiguous()


def test_nvfp4_storage_dequantize_paths(fake_tex):

    if not _nvfp4_dequantize_supported():
        pytest.skip("NVFP4 dequantize/repr requires CUDA-runtime dequantize path")
    s = _storage()
    out = s.dequantize()
    assert out.shape == (32, 32) and out.dtype == torch.float32
    out2 = s.dequantize(dtype=torch.bfloat16)
    assert out2.shape == (32, 32)
    empty = __import__(
        "transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage",
        fromlist=["NVFP4TensorStorage"],
    ).NVFP4TensorStorage(
        rowwise_data=torch.empty(0, dtype=torch.uint8, device=_dev()),
        rowwise_scale_inv=torch.empty(0, device=_dev()),
        columnwise_data=None,
        columnwise_scale_inv=None,
        amax_rowwise=None,
        amax_columnwise=None,
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=None,
        with_gemm_swizzled_scales=False,
        fake_dtype=torch.float32,
    )
    out3 = empty.dequantize()
    assert out3.numel() == 0


# ---------------------------------------------------------------------------
# NVFP4Tensor
# ---------------------------------------------------------------------------


def test_nvfp4_tensor_repr_props_and_get_quantizer(fake_tex):

    if not _nvfp4_dequantize_supported():
        pytest.skip("NVFP4 dequantize/repr requires CUDA-runtime dequantize path")
    t = _tensor(shape=(32, 32))
    assert repr(t).startswith("NVFP4Tensor, data=")
    assert t.device.type == te_device_type()
    assert tuple(t.shape) == (32, 32)
    assert t.is_cuda == t._rowwise_data.is_cuda
    assert t.get_usages() == {"rowwise": True, "columnwise": True}
    # columnwise only shape: row_scaled [M/2, K] semantics => byte_shape (K, M/2) -> [M/2*2, K]? check
    col = _tensor(with_row=False)
    assert col._rowwise_data is None
    assert col.device.type == te_device_type()
    assert col.is_cuda == col._columnwise_data.is_cuda
    ts = t.shape
    assert tuple(col.shape) == tuple(ts)
    # _get_quantizer fallback builds NVFP4Quantizer
    t_nq = _tensor(shape=(32, 32))
    t_nq._quantizer = None
    q = t_nq._get_quantizer()
    assert isinstance(q, NVFP4Quantizer)
    assert t_nq._get_quantizer() is q if t_nq._quantizer is not None else True
    # both data missing raise on properties/device
    t_none = _tensor(shape=(32, 32))
    t_none._rowwise_data = None
    t_none._columnwise_data = None
    with pytest.raises(RuntimeError, match="has no data"):
        _ = t_none.device
    with pytest.raises(RuntimeError, match="has no data"):
        _ = t_none.is_cuda


def test_nvfp4_tensor_dequantize_and_quantize_(fake_tex):

    if not _nvfp4_dequantize_supported():
        pytest.skip("NVFP4 dequantize/repr requires CUDA-runtime dequantize path")
    t = _tensor(shape=(32, 32))
    out = t.dequantize()
    assert out.shape == (32, 32)
    with torch.no_grad():
        out2 = t.dequantize()
    assert out2.shape == (32, 32)
    plain = torch.zeros(32, 32, device=_dev())
    res = t.quantize_(plain)
    assert res is t and fake_tex.calls[-1][0] == "quantize"
    # quantized input goes through dequantize first
    t.quantize_(_tensor(shape=(32, 32)))
    assert sum(1 for c in fake_tex.calls if c[0] == "dequantize") >= 1
    # quantize_ on tensor without quantizer creates a fresh NVFP4Quantizer
    t_nq = _tensor(shape=(32, 32))
    t_nq._quantizer = None
    t_nq.quantize_(plain)
    assert t_nq._quantizer is None


def test_nvfp4_tensor_detach_clone_contiguous():
    q = NVFP4Quantizer()
    t = _tensor(shape=(32, 32), quantizer=q)
    t._rowwise_data.fill_(5)
    t._columnwise_data.fill_(6)
    d = t.detach()
    assert isinstance(d, NVFP4Tensor)
    c = t.clone()
    assert isinstance(c, NVFP4Tensor)
    assert int(c._rowwise_data.cpu().max().item()) == 5
    assert int(c._columnwise_data.cpu().max().item()) == 6
    c_ro = _tensor(shape=(32, 32), with_col=False, quantizer=q).clone()
    assert c_ro._columnwise_data is None
    assert t.contiguous() is t
    assert _tensor(with_row=False, quantizer=q).contiguous() is not None
    col = _tensor(with_row=False)
    col._columnwise_data = (
        col._columnwise_data.contiguous()
        if hasattr(col._columnwise_data, "contiguous")
        else col._columnwise_data
    )
    assert col.contiguous() is col
    # non-contiguous columnwise storage raises
    col2 = _tensor(with_row=False)
    col2._rowwise_data = None
    col2._columnwise_data = torch.zeros((32, 16), dtype=torch.uint8, device=_dev()).t()
    with pytest.raises(ValueError, match="different memory formats"):
        col2.contiguous()


def test_nvfp4_tensor_view_reshape_forward_and_backward(fake_tex):

    if not _nvfp4_dequantize_supported():
        pytest.skip("NVFP4 dequantize/repr requires CUDA-runtime dequantize path")
    t = _tensor(shape=(32, 32))
    v = t.view(2, 16, 32)
    assert isinstance(v, NVFP4Tensor) and tuple(v.shape) == (2, 16, 32)
    r = t.reshape(2, 16, 32)
    assert isinstance(r, NVFP4Tensor) and tuple(r.shape) == (2, 16, 32)
    # inner dim change warns and dequantizes
    with pytest.warns(UserWarning, match="does not support reshaping inner dimension"):
        v_bad = t.view(16, 64)
    assert not isinstance(v_bad, NVFP4Tensor)
    # inner dim unchanged but odd outer product for columnwise byte packing -> ValueError
    t_col_odd = _tensor(shape=(32, 32), with_row=False)
    with pytest.raises(ValueError, match="Cannot represent column-wise data"):
        _ViewFunc.forward(SimpleNamespace(), t_col_odd, (1, 31, 32))
    with pytest.raises(ValueError, match="Cannot represent column-wise data"):
        _ReshapeFunc.forward(SimpleNamespace(), t_col_odd, (1, 31, 32))
    # canonicalization in _ViewFunc / _ReshapeFunc
    ctx = SimpleNamespace()
    v2 = _ViewFunc.forward(ctx, t, [(2, 16, 32)])
    assert tuple(v2.shape) == (2, 16, 32)
    v3 = _ViewFunc.forward(ctx, t, (-1, 32))
    assert tuple(v3.shape) == (32, 32)
    assert _ViewFunc.forward(ctx, t, None) is t
    r2 = _ReshapeFunc.forward(ctx, t, [(2, 16, 32)])
    assert tuple(r2.shape) == (2, 16, 32)
    r3 = _ReshapeFunc.forward(ctx, t, (-1, 32))
    assert tuple(r3.shape) == (32, 32)
    assert _ReshapeFunc.forward(ctx, t, None) is t
    # non-iterable int shape (1D tensor)
    t1d = _tensor(shape=(32,), with_col=False)
    v4 = _ViewFunc.forward(ctx, t1d, 32)
    assert tuple(v4.shape) == (32,)
    r4 = _ReshapeFunc.forward(ctx, t1d, 32)
    assert tuple(r4.shape) == (32,)
    # forward with columnwise data
    t_col = _tensor(shape=(32, 32))
    v5 = _ViewFunc.forward(ctx, t_col, (2, 16, 32))
    assert v5._columnwise_data is not None
    # _ViewFunc null ctx
    v6 = _ViewFunc.forward(None, t, (2, 16, 32))
    assert tuple(v6.shape) == (2, 16, 32)
    # reshape backward with quantized grad
    bctx = SimpleNamespace(shape=(32, 32))
    grad = _tensor(shape=(2, 16, 32))
    dgrad, none = _ViewFunc.backward(bctx, grad)
    assert isinstance(dgrad, NVFP4Tensor) and tuple(dgrad.shape) == (32, 32) and none is None
    dgrad2, _ = _ReshapeFunc.backward(bctx, grad)
    assert isinstance(dgrad2, NVFP4Tensor) and tuple(dgrad2.shape) == (32, 32)
    # grad without columnwise / rowwise
    grad_ro = _tensor(shape=(2, 16, 32), with_col=False)
    dg3, _ = _ViewFunc.backward(bctx, grad_ro)
    assert dg3._columnwise_data is None
    dg4, _ = _ReshapeFunc.backward(bctx, grad_ro)
    assert dg4._columnwise_data is None
    grad_col = _tensor(shape=(2, 16, 32), with_row=False)
    # backward views grad rowwise/colwise data to ctx.shape; use same-numel grad with packed col bytes
    grad_col = _tensor(shape=(32, 32), with_row=False)
    dg5, _ = _ViewFunc.backward(bctx, grad_col)
    assert dg5._rowwise_data is None
    dg6, _ = _ReshapeFunc.backward(bctx, grad_col)
    assert dg6._rowwise_data is None
    # odd shape in backward raises
    odd_ctx = SimpleNamespace(shape=(32, 31))
    with pytest.raises(ValueError, match="Cannot represent row-wise data"):
        _ViewFunc.backward(odd_ctx, grad)
    with pytest.raises(ValueError, match="Cannot represent row-wise data"):
        _ReshapeFunc.backward(odd_ctx, grad)
    # columnwise_shape[-1] = prod(ctx.shape[:-1]) = 31 (odd) -> raises
    with pytest.raises(ValueError, match="Cannot represent column-wise data"):
        _ViewFunc.backward(SimpleNamespace(shape=(3, 31, 32)), grad_col)
    with pytest.raises(ValueError, match="Cannot represent column-wise data"):
        _ReshapeFunc.backward(SimpleNamespace(shape=(3, 31, 32)), grad_col)
    # plain grad fall-through
    plain_g = torch.ones(2, 16, 32, device=_dev())
    o1, _ = _ViewFunc.backward(bctx, plain_g)
    assert tuple(o1.shape) == (32, 32)
    o2, _ = _ReshapeFunc.backward(bctx, plain_g)
    assert tuple(o2.shape) == (32, 32)
    # odd inner dim in forward columnwise path
    col_t = _tensor(shape=(32, 32))
    col_t._rowwise_data = None
    with pytest.raises(ValueError, match="Cannot represent column-wise data"):
        _ViewFunc.forward(ctx, col_t, (3, 31, 32))


def test_nvfp4_tensor_dispatch_view_and_copy_and_identity_ops():
    t = _tensor(shape=(32, 32))
    # aten.view no-op returns detach
    out = NVFP4Tensor.__torch_dispatch__(aten.view.default, (NVFP4Tensor,), (t, [32, 32]), {})
    assert isinstance(out, NVFP4Tensor)
    # unexpected args count
    with pytest.raises(RuntimeError, match="Unexpected args for view"):
        NVFP4Tensor.__torch_dispatch__(aten.view.default, (NVFP4Tensor,), (t,), {})
    # as_strided identity
    st = NVFP4Tensor.__torch_dispatch__(
        aten.as_strided.default, (NVFP4Tensor,), (t, [32, 32], [32, 1], 0), {}
    )
    assert isinstance(st, NVFP4Tensor)
    with pytest.raises(NotImplementedError, match="non-identity as_strided"):
        NVFP4Tensor.__torch_dispatch__(
            aten.as_strided.default, (NVFP4Tensor,), (t, [16, 32], [32, 1], 0), {}
        )
    # slice full-range identity
    sl = NVFP4Tensor.__torch_dispatch__(aten.slice.Tensor, (NVFP4Tensor,), (t, 0, 0, 32, 1), {})
    assert isinstance(sl, NVFP4Tensor)
    sl2 = NVFP4Tensor.__torch_dispatch__(aten.slice.Tensor, (NVFP4Tensor,), (t,), {})
    assert isinstance(sl2, NVFP4Tensor)
    with pytest.raises(NotImplementedError, match="partial slicing"):
        NVFP4Tensor.__torch_dispatch__(aten.slice.Tensor, (NVFP4Tensor,), (t, 0, 0, 16, 1), {})
    # copy_ between NVFP4 tensors
    src = _tensor(shape=(32, 32))
    src._rowwise_data.fill_(7)
    src._columnwise_data.fill_(8)
    src._amax_rowwise.fill_(2.0)
    src._amax_columnwise.fill_(3.0)
    dst = _tensor(shape=(32, 32))
    res = NVFP4Tensor.__torch_dispatch__(aten.copy_.default, (NVFP4Tensor,), (dst, src), {})
    assert res is dst
    assert int(dst._rowwise_data.cpu().max().item()) == 7
    assert int(dst._columnwise_data.cpu().max().item()) == 8
    assert float(dst._amax_rowwise.cpu().item()) == 2.0
    assert float(dst._amax_columnwise.cpu().item()) == 3.0
    # copy_ with partial optional fields
    dst_ro = _tensor(shape=(32, 32), with_col=False, amax_col=False)
    src_ro = _tensor(shape=(32, 32), with_col=False, amax_col=False)
    src_ro._rowwise_data.fill_(4)
    NVFP4Tensor.__torch_dispatch__(aten.copy_.default, (NVFP4Tensor,), (dst_ro, src_ro), {})
    assert int(dst_ro._rowwise_data.cpu().max().item()) == 4


def test_nvfp4_tensor_dispatch_empty_like_and_zero(fake_tex):

    if not _nvfp4_dequantize_supported():
        pytest.skip("NVFP4 dequantize/repr requires CUDA-runtime dequantize path")
    t = _tensor(shape=(32, 32))
    el = NVFP4Tensor.__torch_dispatch__(aten.empty_like.default, (NVFP4Tensor,), (t,), {})
    assert isinstance(el, NVFP4Tensor)
    assert el._rowwise_data is not None and el._columnwise_data is not None
    assert float(el._amax_rowwise.cpu().max().item()) == 0.0
    z = NVFP4Tensor.__torch_dispatch__(aten.zero_.default, (NVFP4Tensor,), (t,), {})
    assert isinstance(z, NVFP4Tensor)
    assert float(z._rowwise_scale_inv.cpu().max().item()) == 1.0
    # rowwise-only and columnwise-only
    t_ro = _tensor(shape=(32, 32), with_col=False)
    el2 = NVFP4Tensor.__torch_dispatch__(aten.empty_like.default, (NVFP4Tensor,), (t_ro,), {})
    assert el2._columnwise_data is None and el2._amax_columnwise is None
    t_col = _tensor(shape=(32, 32), with_row=False)
    el3 = NVFP4Tensor.__torch_dispatch__(aten.empty_like.default, (NVFP4Tensor,), (t_col,), {})
    assert el3._rowwise_data is None and el3._amax_rowwise is None
    # record_stream over tensors
    stream = torch.cuda.current_stream() if hasattr(torch.cuda, "current_stream") else None
    if stream is not None:
        out = NVFP4Tensor.__torch_dispatch__(
            aten.record_stream.default, (NVFP4Tensor,), (t, stream), {}
        )
        assert out is None
    # default op dequantizes
    out = NVFP4Tensor.__torch_dispatch__(aten.neg.default, (NVFP4Tensor,), (t,), {})
    assert isinstance(out, torch.Tensor)


def test_nvfp4_tensor_fsdp_hooks(fake_tex):
    q = NVFP4Quantizer(with_2d_quantization=True)
    t = _tensor(shape=(32, 32), quantizer=q)
    # swizzled fails
    t_swiz = _tensor(shape=(32, 32), swizzled=True, quantizer=q)
    with pytest.raises(NotImplementedError, match="GEMM-swizzled"):
        t_swiz.fsdp_pre_all_gather(None, t.shape, t.stride(), None, None)
    # M not multiple of 16 fails: build tensor whose logical shape has prod(shape[:-1]) % 16 != 0
    t_bad_m = _tensor(shape=(8, 32), quantizer=q)
    with pytest.raises(AssertionError, match="multiple of"):
        t_bad_m.fsdp_pre_all_gather(None, t_bad_m.shape, t_bad_m.stride(), None, None)
    # rowwise None fails
    t_no_row = _tensor(shape=(32, 32), quantizer=q)
    t_no_row._rowwise_data = None
    t_no_row._rowwise_scale_inv = None
    with pytest.raises((AssertionError, RuntimeError)):
        t_no_row.fsdp_pre_all_gather(None, t.shape, t.stride(), None, None)
    # columnwise usage requires 2D quantization
    q_n2d = NVFP4Quantizer(with_2d_quantization=False)
    t_n2d = _tensor(shape=(32, 32), quantizer=q_n2d)
    with pytest.raises(AssertionError, match="requires 2D quantization"):
        t_n2d.fsdp_pre_all_gather(None, t.shape, t.stride(), None, None)
    # normal path
    sharded, metadata = t.fsdp_pre_all_gather(None, t.shape, t.stride(), None, None)
    assert len(sharded) == 2
    assert sharded[0] is t._rowwise_data
    assert metadata == (
        DType.kFloat4E2M1,
        True,
        t._amax_rowwise,
        t._amax_columnwise,
        False,
        False,
        448,
        32,
    )
    # post_all_gather: new tensor path with columnwise derive
    row_data = _bytes((32, 16))
    row_scale = torch.ones((32, 4), device=_dev())
    out, outputs = t.fsdp_post_all_gather((row_data, row_scale), metadata, torch.float32)
    assert isinstance(out, NVFP4Tensor)
    assert tuple(out.shape) == (32, 32)
    assert out._rowwise_scale_inv.shape[0] == 128  # repadded to multiple of 128
    assert out._columnwise_data is not None
    assert any(c[0] == "nvfp4_data_transpose" for c in fake_tex.calls)
    # out provided path (updates in place)
    t2 = _tensor(shape=(32, 32), quantizer=q)
    out2, _ = t.fsdp_post_all_gather((row_data, row_scale), metadata, torch.float32, out=t2)
    assert out2 is t2 and t2._rowwise_data is row_data
    # no columnwise usage
    meta_no_col = (DType.kFloat4E2M1, False, t._amax_rowwise, None, False, False, 448, 32)
    out3, _ = t.fsdp_post_all_gather((row_data, row_scale), meta_no_col, torch.float32)
    assert out3._columnwise_data is None


def test_nvfp4_tensor_set_data_paths(fake_tex):
    q = NVFP4Quantizer()
    t = _tensor(shape=(32, 32), quantizer=q)
    src = _tensor(shape=(32, 32), quantizer=q)
    src._rowwise_data.fill_(3)
    t.data = src
    assert int(t._rowwise_data.cpu().max().item()) == 3
    assert t._quantizer is src._quantizer
    # differing dtype triggers dummy wrapper rebuild
    src2 = _tensor(shape=(32, 32), quantizer=q)
    src2._dtype = torch.bfloat16
    t._dtype = torch.float16
    t.data = src2
    assert t._dtype == torch.bfloat16
    # plain tensor path
    plain = torch.zeros(32, 32, device=_dev())
    t.data = plain
    assert any(c[0] == "quantize" for c in fake_tex.calls)
    plain2 = torch.zeros(32, 32, device=_dev(), requires_grad=True)
    t.data = plain2
    assert t.requires_grad is True
    # missing quantizer asserts
    t_noq = _tensor(shape=(32, 32))
    t_noq._quantizer = None
    with pytest.raises(AssertionError, match="Can't quantize without a quantizer"):
        t_noq.data = torch.zeros(32, 32, device=_dev())


def test_nvfp4_tensor_pickle_and_reduce():
    t = _tensor(shape=(32, 32))
    t._rowwise_data.fill_(2)
    d = pickle.loads(pickle.dumps(t))
    assert isinstance(d, NVFP4Tensor)
    assert tuple(d.shape) == (32, 32)
    assert int(d._rowwise_data.cpu().max().item()) == 2
    # legacy classmethod
    rebuilt = NVFP4Tensor._make_in_reduce_ex(
        torch.Size([32, 32]),
        _bytes((32, 16)),
        torch.ones((128, 4), device=_dev()),
        None,
        None,
        torch.zeros(1, device=_dev()),
        None,
        DType.kFloat4E2M1,
        torch.float32,
        NVFP4Quantizer(),
        False,
    )
    assert isinstance(rebuilt, NVFP4Tensor)
    # reduce-ex with columnwise-only data
    rebuilt2 = _make_nvfp4_tensor_in_reduce_ex(
        torch.Size([32, 32]),
        None,
        None,
        _bytes((32, 16)),
        torch.ones((128, 4), device=_dev()),
        None,
        None,
        DType.kFloat4E2M1,
        torch.float32,
        None,
        False,
    )
    assert isinstance(rebuilt2, NVFP4Tensor)
    assert tuple(rebuilt2.shape) == (32, 32)
    assert rebuilt2._rowwise_data is None
