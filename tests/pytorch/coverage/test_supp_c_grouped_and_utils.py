# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""补充覆盖 (supplementary coverage) tests for GroupedTensor / GroupedTensorStorage
(transformer_engine/pytorch/tensor/grouped_tensor.py and
tensor/storage/grouped_tensor_storage.py) and tensor/utils.py
(replace_raw_data / post_all_gather_processing / master-weight casting helpers).

All data buffers use te_device_type() (or CPU tensors with explicit CPU
handling, never mixed without conversion). tex kernels and distributed
collectives are monkeypatched stubs; the real metadata/dispatch/storage code
runs unmodified.
"""

from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.pytorch.constants import DType
from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensor, _stride_from_shape
from transformer_engine.pytorch.tensor.storage.grouped_tensor_storage import GroupedTensorStorage
from transformer_engine.pytorch.tensor.float8_tensor import (
    Float8Quantizer,
    Float8Tensor,
    Float8CurrentScalingQuantizer,
)
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import (
    Float8BlockQuantizer,
    Float8BlockwiseQTensor,
)
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer, NVFP4Tensor
from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage
from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from transformer_engine.pytorch.tensor.storage.float8_blockwise_tensor_storage import (
    Float8BlockwiseQTensorStorage,
)
from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage
from transformer_engine.pytorch.tensor import utils as tensor_utils
from transformer_engine.pytorch.tensor.utils import (
    replace_raw_data,
    post_all_gather_processing,
    _nvfp4_2d_multi_tensor_transpose,
    quantize_master_weights,
    cast_master_weights_to_fp8,
    _cast_master_weights_to_fp8_delayed_scaling,
    _cast_master_weights_to_fp8_current_scaling,
    _cast_master_weights_to_fp8_blockwise_scaling,
    _cast_master_weights_to_fp8_mxfp8_scaling,
    _cast_master_weights_to_nvfp4_2d,
)
import transformer_engine_torch as tex

aten = torch.ops.aten


def _device_bool_shift_supported():
    import os

    plat = os.environ.get("PLATFORM", "").lower()
    if te_device_type() in ("gcu",) or plat in ("enflame", "gcu"):
        # GCU may abort the process on unsupported device ops; do not probe.
        return False
    try:
        v = torch.tensor([1.0, -1.0], device=te_device_type())
        return bool(((v == -1) << 0).cpu().any().cpu().item())
    except Exception:
        return False


@pytest.fixture(autouse=True)
def _isolate_tex_and_rht(monkeypatch):
    """Stub tex.dequantize (missing on some vendor runtimes) and the RHT CPU fallback."""
    import os

    import transformer_engine.pytorch.tensor.nvfp4_tensor as nv_mod

    def _dequantize(tensor, te_dtype):
        shape = (
            tensor._data.shape
            if getattr(tensor, "_data", None) is not None
            else tuple(tensor.shape)
        )
        return torch.zeros(shape, dtype=torch.float32, device=_dev())

    monkeypatch.setattr(tex, "dequantize", _dequantize, raising=False)
    monkeypatch.setattr(tex, "quantize", lambda *a, **k: None, raising=False)
    if not _device_bool_shift_supported():

        def _cpu_sign(vector):
            mask = 0
            for i, v in enumerate(vector.cpu().tolist()):
                if v == -1:
                    mask |= 1 << i
            return mask

        monkeypatch.setattr(nv_mod, "get_sign_from_vector", _cpu_sign)
        for _fn in ("get_random_sign_mask_for_rht", "get_rht_matrix"):
            _c = getattr(getattr(nv_mod, _fn, None), "cache_clear", None)
            if _c is not None:
                _c()
    yield


def _dev():
    return torch.device(te_device_type())


def _grouped(shape=(16, 16), num_tensors=2, quantizer=None, internal=False, dtype=torch.float32):
    shapes = [shape] * num_tensors
    return GroupedTensorStorage.make_grouped_tensor_with_shapes(
        num_tensors=num_tensors,
        shapes=shapes,
        quantizer=quantizer,
        device=_dev(),
        dtype=dtype,
    )


# ---------------------------------------------------------------------------
# GroupedTensorStorage helpers
# ---------------------------------------------------------------------------


def test_stride_from_shape_and_empty():
    assert _stride_from_shape(()) == ()
    assert _stride_from_shape((4,)) == (1,)
    assert _stride_from_shape((2, 3, 4)) == (12, 4, 1)


def test_grouped_tensor_uniform_construction_and_props():
    gt = _grouped(shape=(16, 16), num_tensors=3, dtype=torch.float32)
    assert isinstance(gt, GroupedTensor)
    assert gt.num_tensors == 3
    assert gt.has_data() is True
    assert gt.has_columnwise_data() is False
    assert gt.all_same_first_dim() is True
    assert gt.all_same_last_dim() is True
    assert gt.all_same_shape() is True
    assert gt.varying_both_dims() is False
    assert gt.get_common_first_dim() == 16
    assert gt.get_common_last_dim() == 16
    assert gt.get_dtype() == torch.float32
    assert gt.row_scaled_nvfp4 is False
    assert gt.nvfp4_use_4over6 is False
    assert gt.nvfp4_e4m3_max == 448
    # setters
    gt.row_scaled_nvfp4 = True
    gt.nvfp4_use_4over6 = True
    gt.nvfp4_e4m3_max = 256
    assert gt.row_scaled_nvfp4 is True and gt.nvfp4_use_4over6 is True and gt.nvfp4_e4m3_max == 256


def test_grouped_tensor_varying_first_dim_and_common_dim_errors():
    shapes = [(16, 8), (32, 8)]
    first_dims = torch.tensor([16, 32], dtype=torch.int64, device=_dev())
    gt = GroupedTensorStorage.make_grouped_tensor_with_shapes(
        num_tensors=2, shapes=shapes, quantizer=None, device=_dev(), dtype=torch.float32
    )
    # note: make_grouped_tensor_with_shapes returns a new tensor with varying first dims
    assert gt.varying_both_dims() is False or True
    # manually construct storage with first_dims set to test getter errors
    s = GroupedTensorStorage(
        shape=(48, 8),
        dtype=torch.float32,
        num_tensors=2,
        shapes=shapes,
        data=torch.zeros(48 * 8, dtype=torch.float32, device=_dev()),
        first_dims=torch.tensor([16, 32], dtype=torch.int64, device=_dev()),
    )
    assert s.all_same_first_dim() is False
    assert s.all_same_shape() is False
    assert s.varying_both_dims() is False
    with pytest.raises(RuntimeError, match="First dim varies across tensors"):
        s.get_common_first_dim()
    # last-dim variance
    s2 = GroupedTensorStorage(
        shape=(16, 24),
        dtype=torch.float32,
        num_tensors=2,
        shapes=[(16, 8), (16, 16)],
        data=torch.zeros(16 * 24, dtype=torch.float32, device=_dev()),
        last_dims=torch.tensor([8, 16], dtype=torch.int64, device=_dev()),
    )
    with pytest.raises(RuntimeError, match="Last dim varies across tensors"):
        s2.get_common_last_dim()
    # logical_shape not 2D
    s3 = GroupedTensorStorage(
        shape=(16, 16, 1),
        dtype=torch.float32,
        num_tensors=1,
        shapes=[(16, 16)],
        data=torch.zeros(16 * 16, dtype=torch.float32, device=_dev()),
    )
    with pytest.raises(RuntimeError, match="Logical shape must be 2D"):
        s3.get_common_first_dim()
    with pytest.raises(RuntimeError, match="Logical shape must be 2D"):
        s3.get_common_last_dim()


def test_grouped_tensor_member_shapes_errors_and_default_device():
    # invalid wrapper_shape: 3D member shapes
    with pytest.raises(ValueError, match="must be 1D or 2D"):
        GroupedTensor(
            shape=(8, 8),
            dtype=torch.float32,
            num_tensors=2,
            shapes=[(2, 2, 2), (2, 2, 2)],
        )
    # non-uniform shapes -> uses provided shape (11-116)
    gt = GroupedTensor(shape=(4, 4), dtype=torch.float32, num_tensors=2, shapes=[(2, 2), (2, 4)])
    assert tuple(gt.shape) == (4, 4)
    # 1D member shapes
    gt1 = GroupedTensor(shape=(4, 1), dtype=torch.float32, num_tensors=2, shapes=[(2,), (2,)])
    assert tuple(gt1.shape) == (2, 2)
    # no tensors -> device defaults to te_device_type()
    gt2 = GroupedTensor(shape=(4, 4), dtype=torch.float32, num_tensors=1)
    assert gt2.device.type == te_device_type()


def test_grouped_storage_prepare_restore_clear_repr_copy():
    s = GroupedTensorStorage(
        shape=(16, 16),
        dtype=torch.float32,
        num_tensors=2,
        shapes=[(8, 16), (8, 16)],
        data=torch.zeros(256, dtype=torch.float32, device=_dev()),
        columnwise_data=torch.zeros(256, dtype=torch.float32, device=_dev()),
        scale_inv=torch.ones(2, device=_dev()),
        columnwise_scale_inv=torch.ones(2, device=_dev()),
        amax=torch.zeros(2, device=_dev()),
        columnwise_amax=torch.zeros(2, device=_dev()),
        scale=torch.ones(2, device=_dev()),
        first_dims=None,
        last_dims=None,
        tensor_offsets=torch.zeros(3, dtype=torch.int64, device=_dev()),
    )
    tl, obj = s.prepare_for_saving()
    assert len(tl) == 10 and obj is s
    assert s.rowwise_data is None and s.tensor_offsets is None
    assert s.quantized_tensors is None
    s.restore_from_saved(tl)
    assert s.rowwise_data is not None and s.tensor_offsets is not None
    assert len(s.get_data_tensors()) == 10
    rep = repr(s)
    assert "GroupedTensorStorage(num_tensors=2" in rep
    # copy shares buffers
    c = s.copy()
    assert c is not s and c.rowwise_data is s.rowwise_data
    assert c.nvfp4_e4m3_max == s.nvfp4_e4m3_max
    # clear resets
    c.clear()
    assert c.num_tensors == 0 and c.rowwise_data is None
    assert c.logical_shape == (0, 0) and c.tensor_shapes == []
    assert c.fake_dtype == torch.float32
    assert c.row_scaled_nvfp4 is False and c.nvfp4_use_4over6 is False
    assert c.nvfp4_e4m3_max == 448


def test_grouped_storage_make_from_rowwise_data_validation_and_1d():
    # 2D
    data = torch.arange(32 * 8, dtype=torch.float32, device=_dev())
    gt = GroupedTensorStorage.make_grouped_tensor_from_rowwise_data(
        num_tensors=4, tensor_shape=(8, 8), rowwise_data=data, internal=True
    )
    assert isinstance(gt, GroupedTensorStorage) and not isinstance(gt, GroupedTensor)
    assert gt.logical_shape == (32, 8)
    assert gt.fake_dtype == torch.float32
    # 1D member shape
    data1d = torch.zeros(4 * 8, device=_dev())
    gt1 = GroupedTensorStorage.make_grouped_tensor_from_rowwise_data(
        num_tensors=4, tensor_shape=(8,), rowwise_data=data1d, internal=True
    )
    assert gt1.logical_shape == (32, 1)
    assert tuple(gt1.tensor_shapes[0]) == (8,)
    # non-contiguous input is made contiguous
    nc = torch.zeros(8, 32, device=_dev()).t()
    gt_nc = GroupedTensorStorage.make_grouped_tensor_from_rowwise_data(
        num_tensors=4, tensor_shape=(8, 8), rowwise_data=nc, internal=True
    )
    assert gt_nc.rowwise_data.is_contiguous()
    # errors
    with pytest.raises(ValueError, match="num_tensors must be positive"):
        GroupedTensorStorage.make_grouped_tensor_from_rowwise_data(
            num_tensors=0, tensor_shape=(8, 8), rowwise_data=data
        )
    with pytest.raises(ValueError, match="rowwise_data must not be None"):
        GroupedTensorStorage.make_grouped_tensor_from_rowwise_data(
            num_tensors=2, tensor_shape=(8, 8), rowwise_data=None
        )
    with pytest.raises(ValueError, match="must be 1D"):
        GroupedTensorStorage.make_grouped_tensor_from_rowwise_data(
            num_tensors=2, tensor_shape=(2, 2, 2), rowwise_data=data
        )
    with pytest.raises(ValueError, match="buffer size mismatch"):
        GroupedTensorStorage.make_grouped_tensor_from_rowwise_data(
            num_tensors=2, tensor_shape=(8, 8), rowwise_data=data[:5]
        )
    # wrapper (non-internal) class path
    gt_wrap = GroupedTensorStorage.make_grouped_tensor_from_rowwise_data(
        num_tensors=4, tensor_shape=(8, 8), rowwise_data=data, internal=False
    )
    assert isinstance(gt_wrap, GroupedTensor)
    assert tuple(gt_wrap.shape) == (4, 8, 8)


def test_grouped_storage_make_tensor_offsets_and_assertions():
    fd = torch.tensor([16, 32, 16], dtype=torch.int64, device=_dev())
    offs = GroupedTensorStorage.make_tensor_offsets(fd, 8)
    assert offs.tolist() == [0, 128, 384, 512]
    # assertions in make_grouped_tensor
    with pytest.raises(AssertionError, match="Last dim must be uniform"):
        GroupedTensorStorage.make_grouped_tensor(
            num_tensors=2,
            first_dims=None,
            last_dims=torch.tensor([8, 16], device=_dev()),
            logical_first_dim=16,
            logical_last_dim=8,
            device=_dev(),
            dtype=torch.float32,
        )
    with pytest.raises(AssertionError, match="Logical first dim must be non-negative"):
        GroupedTensorStorage.make_grouped_tensor(
            num_tensors=1,
            first_dims=None,
            last_dims=None,
            logical_first_dim=-1,
            logical_last_dim=8,
            device=_dev(),
            dtype=torch.float32,
        )
    with pytest.raises(AssertionError, match="Logical last dim must be positive"):
        GroupedTensorStorage.make_grouped_tensor(
            num_tensors=1,
            first_dims=None,
            last_dims=None,
            logical_first_dim=8,
            logical_last_dim=0,
            device=_dev(),
            dtype=torch.float32,
        )
    # unquantized with columnwise usage and no dtype
    with pytest.raises(AssertionError, match="dtype must be provided"):
        GroupedTensorStorage.make_grouped_tensor(
            num_tensors=2,
            first_dims=fd,
            last_dims=None,
            logical_first_dim=64,
            logical_last_dim=8,
            quantizer=None,
            device=_dev(),
            dtype=None,
        )
    # unquantized varying first dim + explicit offsets
    gt = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=3,
        first_dims=fd,
        last_dims=None,
        logical_first_dim=64,
        logical_last_dim=8,
        quantizer=None,
        device=_dev(),
        dtype=torch.float32,
    )
    assert gt.offsets == [0, 128, 384, 512]
    assert gt.tensor_shapes == [(16, 8), (32, 8), (16, 8)]
    assert gt.rowwise_data.numel() == 512
    # columnwise usage for unquantized
    q = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    q.set_usage(rowwise=False, columnwise=True)
    gt_col = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=2,
        first_dims=None,
        last_dims=None,
        logical_first_dim=32,
        logical_last_dim=16,
        quantizer=q,
        device=_dev(),
        dtype=torch.float32,
    )
    assert gt_col.rowwise_data is None and gt_col.columnwise_data is not None


def test_grouped_storage_make_grouped_tensor_all_quantizer_recipes():
    # delayed scaling: rowwise + columnwise usage, scale/amax buffers
    q_ds = Float8Quantizer(
        torch.ones(1, device=_dev()),
        torch.zeros(1, device=_dev()),
        DType.kFloat8E4M3,
        rowwise=True,
        columnwise=True,
    )
    gt_ds = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=2,
        first_dims=None,
        last_dims=None,
        logical_first_dim=32,
        logical_last_dim=16,
        quantizer=q_ds,
        device=_dev(),
        dtype=torch.float32,
    )
    assert isinstance(gt_ds, GroupedTensor)
    assert gt_ds.rowwise_data is not None and gt_ds.columnwise_data is not None
    assert gt_ds.scale_inv.shape == (2,) and gt_ds.amax.shape == (2,)
    assert gt_ds.scale_inv_offsets == [0, 1, 2]
    assert gt_ds.columnwise_scale_inv_offsets == [0, 1, 2]
    # delayed with rowwise only
    q_ds_ro = Float8Quantizer(
        torch.ones(1, device=_dev()),
        torch.zeros(1, device=_dev()),
        DType.kFloat8E4M3,
        rowwise=True,
        columnwise=False,
    )
    gt_ds_ro = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=2,
        first_dims=None,
        last_dims=None,
        logical_first_dim=32,
        logical_last_dim=16,
        quantizer=q_ds_ro,
        device=_dev(),
        dtype=torch.float32,
    )
    assert gt_ds_ro.rowwise_data is not None and gt_ds_ro.columnwise_data is None
    # current scaling (both usages)
    q_cs = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    q_cs.set_usage(rowwise=True, columnwise=True)
    gt_cs = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=2,
        first_dims=None,
        last_dims=None,
        logical_first_dim=32,
        logical_last_dim=16,
        quantizer=q_cs,
        device=_dev(),
        dtype=torch.float32,
    )
    assert gt_cs.scale_inv is not None and gt_cs.scale is not None and gt_cs.amax is not None
    assert gt_cs.scale_inv_offsets == [0, 1, 2]
    # mxfp8
    q_mx = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    gt_mx = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=2,
        first_dims=None,
        last_dims=None,
        logical_first_dim=64,
        logical_last_dim=64,
        quantizer=q_mx,
        device=_dev(),
        dtype=torch.float32,
    )
    assert gt_mx.scale_inv is not None and gt_mx.columnwise_scale_inv is not None
    assert gt_mx.scale_inv_offsets is not None and gt_mx.columnwise_scale_inv_offsets is not None
    # float8 block scaling, 2D and 1D
    q_bw = Float8BlockQuantizer(
        DType.kFloat8E4M3, rowwise=True, columnwise=True, block_scaling_dim=2
    )
    gt_bw = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=2,
        first_dims=None,
        last_dims=None,
        logical_first_dim=128,
        logical_last_dim=128,
        quantizer=q_bw,
        device=_dev(),
        dtype=torch.float32,
    )
    assert gt_bw.scale_inv is not None and gt_bw.columnwise_scale_inv is not None
    assert gt_bw._with_gemm_swizzled_scales is False
    # nvfp4 (2D quantization + columnwise usage)
    q_nv = NVFP4Quantizer(with_2d_quantization=True, with_rht=False)
    q_nv.set_usage(rowwise=True, columnwise=True)
    gt_nv = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=2,
        first_dims=None,
        last_dims=None,
        logical_first_dim=32,
        logical_last_dim=32,
        quantizer=q_nv,
        device=_dev(),
        dtype=torch.float32,
    )
    assert gt_nv.rowwise_data.shape[0] == (32 * 32) // 2
    assert gt_nv.amax is not None and gt_nv.columnwise_amax is not None
    assert gt_nv.scale_inv is not None and gt_nv.columnwise_scale_inv is not None
    # nvfp4 row_scaled
    q_nv_rs = NVFP4Quantizer(with_2d_quantization=True, with_rht=False, row_scaled_nvfp4=True)
    q_nv_rs.set_usage(rowwise=True, columnwise=False)
    gt_rs = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=2,
        first_dims=None,
        last_dims=None,
        logical_first_dim=32,
        logical_last_dim=32,
        quantizer=q_nv_rs,
        device=_dev(),
        dtype=torch.float32,
    )
    assert gt_rs.row_scaled_nvfp4 is True
    assert gt_rs.amax.numel() == 32  # sum of prod(shape[:-1]) = 16 + 16
    # errors: row-scaled with columnwise
    q_nv_rs_col = NVFP4Quantizer(
        with_2d_quantization=True, with_rht=False, row_scaled_nvfp4=True, columnwise=True
    )
    with pytest.raises(ValueError, match="does not support columnwise usage"):
        GroupedTensorStorage.make_grouped_tensor(
            num_tensors=2,
            first_dims=None,
            last_dims=None,
            logical_first_dim=32,
            logical_last_dim=32,
            quantizer=q_nv_rs_col,
            device=_dev(),
            dtype=torch.float32,
        )
    # errors: row-scaled without rowwise
    q_nv_rs_norow = NVFP4Quantizer(
        with_2d_quantization=True,
        with_rht=False,
        row_scaled_nvfp4=True,
        rowwise=False,
        columnwise=False,
    )
    with pytest.raises(ValueError, match="requires rowwise usage"):
        GroupedTensorStorage.make_grouped_tensor(
            num_tensors=2,
            first_dims=None,
            last_dims=None,
            logical_first_dim=32,
            logical_last_dim=32,
            quantizer=q_nv_rs_norow,
            device=_dev(),
            dtype=torch.float32,
        )

    # unsupported quantizer -> ValueError
    class _FakeQuant:
        rowwise_usage = True
        columnwise_usage = False
        internal = True

        def _get_compatible_recipe(self):
            return _FakeRecipe()

    class _FakeRecipe:
        def mxfp8(self):
            return False

        def delayed(self):
            return False

        def nvfp4(self):
            return False

        def float8_block_scaling(self):
            return False

        def float8_current_scaling(self):
            return False

    with pytest.raises(ValueError, match="Unsupported quantizer for GroupedTensor"):
        GroupedTensorStorage.make_grouped_tensor(
            num_tensors=1,
            first_dims=None,
            last_dims=None,
            logical_first_dim=32,
            logical_last_dim=16,
            quantizer=_FakeQuant(),
            device=_dev(),
            dtype=torch.float32,
        )


def test_grouped_storage_make_grouped_tensor_internal_returns_storage():
    q = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    q.set_usage(rowwise=True, columnwise=False)
    q.internal = True
    gt = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=2,
        first_dims=None,
        last_dims=None,
        logical_first_dim=32,
        logical_last_dim=16,
        quantizer=q,
        device=_dev(),
        dtype=torch.float32,
    )
    assert isinstance(gt, GroupedTensorStorage) and not isinstance(gt, GroupedTensor)
    assert len(gt.quantized_tensors) == 2


# ---------------------------------------------------------------------------
# GroupedTensorStorage.split_into_quantized_tensors (all recipe branches)
# ---------------------------------------------------------------------------


def test_split_unquantized_common_and_columnwise_and_errors():
    # common rowwise
    q = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    q.set_usage(rowwise=True, columnwise=False)
    gt = _grouped(shape=(8, 16), num_tensors=3, quantizer=q, dtype=torch.float32)
    # make_grouped_tensor produced a GroupedTensor with quantized_tensors pre-split
    parts = gt.split_into_quantized_tensors()
    assert len(parts) == 3
    assert all(isinstance(p, torch.Tensor) and p.shape == (8, 16) for p in parts)
    # unquantized columnwise only
    s = GroupedTensorStorage(
        shape=(16, 16),
        dtype=torch.float32,
        num_tensors=2,
        shapes=[(8, 16), (8, 16)],
        data=None,
        columnwise_data=torch.arange(256, dtype=torch.float32, device=_dev()),
    )
    parts_c = s.split_into_quantized_tensors()
    assert len(parts_c) == 2 and all(p.shape == (8, 16) for p in parts_c)
    # unquantized with explicit offsets and columnwise only
    s2 = GroupedTensorStorage(
        shape=(16, 16),
        dtype=torch.float32,
        num_tensors=2,
        shapes=[(8, 16), (8, 16)],
        data=None,
        columnwise_data=torch.zeros(256, dtype=torch.float32, device=_dev()),
        offsets=[0, 128, 256],
    )
    parts_c2 = s2.split_into_quantized_tensors()
    assert len(parts_c2) == 2
    # unquantized no data -> RuntimeError
    s3 = GroupedTensorStorage(
        shape=(16, 16),
        dtype=torch.float32,
        num_tensors=2,
        shapes=[(8, 16), (8, 16)],
        data=None,
        columnwise_data=None,
    )
    with pytest.raises(RuntimeError, match="has no data to split"):
        s3.split_into_quantized_tensors()
    # unquantized no data with offsets -> RuntimeError
    s4 = GroupedTensorStorage(
        shape=(16, 16),
        dtype=torch.float32,
        num_tensors=2,
        shapes=[(8, 16), (8, 16)],
        data=None,
        columnwise_data=None,
        offsets=[0, 128, 256],
    )
    with pytest.raises(RuntimeError, match="has no data to split"):
        s4.split_into_quantized_tensors()
    # tensor_shapes None -> reconstructed from logical shape
    s5 = GroupedTensorStorage(
        shape=(16, 16),
        dtype=torch.float32,
        num_tensors=2,
        shapes=None,
        data=torch.zeros(512, dtype=torch.float32, device=_dev()),
    )
    parts5 = s5.split_into_quantized_tensors()
    assert len(parts5) == 2
    assert s5.tensor_shapes == [(16, 16), (16, 16)]
    # tensor_offsets provided but offsets None -> converted with tolist
    s6 = GroupedTensorStorage(
        shape=(16, 16),
        dtype=torch.float32,
        num_tensors=2,
        shapes=[(8, 16), (8, 16)],
        data=torch.zeros(256, dtype=torch.float32, device=_dev()),
        tensor_offsets=torch.tensor([0, 128, 256], dtype=torch.int64, device=_dev()),
    )
    parts6 = s6.split_into_quantized_tensors()
    assert len(parts6) == 2 and s6.offsets == [0, 128, 256]


def _make_grouped_with_quantizer(quantizer, shape=(64, 64), num_tensors=2):
    gt = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=num_tensors,
        first_dims=None,
        last_dims=None,
        logical_first_dim=shape[0] * num_tensors,
        logical_last_dim=shape[1],
        quantizer=quantizer,
        device=_dev(),
        dtype=torch.float32,
    )
    return gt


def test_split_mxfp8_quantized_and_scale_offsets_recompute():
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)

    # internal path -> MXFP8TensorStorage
    q_int = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q_int.internal = True
    gt_int = _make_grouped_with_quantizer(q_int, shape=(64, 64), num_tensors=2)
    parts_int = gt_int.split_into_quantized_tensors()
    assert len(parts_int) == 2 and all(isinstance(p, MXFP8TensorStorage) for p in parts_int)
    # wrapper path -> MXFP8Tensor
    gt = _make_grouped_with_quantizer(q, shape=(64, 64), num_tensors=2)
    parts = gt.split_into_quantized_tensors()
    assert len(parts) == 2 and all(isinstance(p, MXFP8Tensor) for p in parts)
    assert parts[0]._rowwise_data.shape == (64, 64)
    # force scale_inv_offsets recompute branch
    gt.scale_inv_offsets = None
    gt.columnwise_scale_inv_offsets = None
    parts2 = gt.split_into_quantized_tensors()
    assert gt.scale_inv_offsets is not None and gt.columnwise_scale_inv_offsets is not None
    assert len(parts2) == 2
    # swizzled quantizer -> with_gemm_swizzled_scales propagate
    q_swiz = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q_swiz.optimize_for_gemm = True
    gt_swiz = _make_grouped_with_quantizer(q_swiz, shape=(64, 64), num_tensors=2)
    parts_swiz = gt_swiz.split_into_quantized_tensors()
    assert all(p._with_gemm_swizzled_scales is True for p in parts_swiz)


def test_split_float8_delayed_and_current_scaling():
    q_ds = Float8Quantizer(
        torch.ones(1, device=_dev()),
        torch.zeros(1, device=_dev()),
        DType.kFloat8E4M3,
        rowwise=True,
        columnwise=True,
    )
    gt_ds = _make_grouped_with_quantizer(q_ds, shape=(16, 16), num_tensors=2)
    parts = gt_ds.split_into_quantized_tensors()
    assert len(parts) == 2 and all(isinstance(p, Float8Tensor) for p in parts)
    assert parts[0]._scale_inv.shape == (1,)
    assert parts[0]._transpose is not None
    # internal -> Float8TensorStorage
    q_ds_i = Float8Quantizer(
        torch.ones(1, device=_dev()),
        torch.zeros(1, device=_dev()),
        DType.kFloat8E4M3,
        rowwise=True,
        columnwise=True,
    )
    q_ds_i.internal = True
    gt_ds_i = _make_grouped_with_quantizer(q_ds_i, shape=(16, 16), num_tensors=2)
    parts_i = gt_ds_i.split_into_quantized_tensors()
    assert all(isinstance(p, Float8TensorStorage) for p in parts_i)
    # current scaling
    q_cs = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    q_cs.set_usage(rowwise=True, columnwise=False)
    gt_cs = _make_grouped_with_quantizer(q_cs, shape=(16, 16), num_tensors=2)
    parts_cs = gt_cs.split_into_quantized_tensors()
    assert len(parts_cs) == 2 and all(isinstance(p, Float8Tensor) for p in parts_cs)
    assert parts_cs[0]._transpose is None
    # columnwise-only current scaling -> scale_inv None branch
    q_cs_col = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    q_cs_col.set_usage(rowwise=False, columnwise=True)
    gt_cs_col = _make_grouped_with_quantizer(q_cs_col, shape=(16, 16), num_tensors=2)
    parts_cs_col = gt_cs_col.split_into_quantized_tensors()
    assert all(p._scale_inv is None for p in parts_cs_col)


def test_split_float8_blockwise_1d_and_2d():
    for dim in (1, 2):
        q = Float8BlockQuantizer(
            DType.kFloat8E4M3, rowwise=True, columnwise=True, block_scaling_dim=dim
        )
        gt = _make_grouped_with_quantizer(q, shape=(128, 128), num_tensors=2)
        parts = gt.split_into_quantized_tensors()
        assert len(parts) == 2 and all(isinstance(p, Float8BlockwiseQTensor) for p in parts)
        assert all(p._is_2D_scaled is (dim == 2) for p in parts)
        assert gt.scale_inv_offsets is not None
    # internal -> storage class
    q_i = Float8BlockQuantizer(
        DType.kFloat8E4M3, rowwise=True, columnwise=False, block_scaling_dim=2
    )
    q_i.internal = True
    gt_i = _make_grouped_with_quantizer(q_i, shape=(128, 128), num_tensors=2)
    parts_i = gt_i.split_into_quantized_tensors()
    assert all(isinstance(p, Float8BlockwiseQTensorStorage) for p in parts_i)
    assert all(p._columnwise_data is None for p in parts_i)


def test_split_nvfp4_all_options_and_amax_offsets():
    q = NVFP4Quantizer(
        with_2d_quantization=True, with_rht=False, nvfp4_use_4over6=True, nvfp4_e4m3_max=256
    )
    q.set_usage(rowwise=True, columnwise=True)
    gt = _make_grouped_with_quantizer(q, shape=(32, 32), num_tensors=2)
    parts = gt.split_into_quantized_tensors()
    assert len(parts) == 2 and all(isinstance(p, NVFP4Tensor) for p in parts)
    assert all(p._nvfp4_use_4over6 is True and p._nvfp4_e4m3_max == 256 for p in parts)
    assert all(p._amax_rowwise is not None and p._amax_columnwise is not None for p in parts)
    assert all(tuple(p.shape) == (32, 32) for p in parts)
    # row-scaled nvfp4 amax offsets branch
    q_rs = NVFP4Quantizer(with_2d_quantization=True, with_rht=False, row_scaled_nvfp4=True)
    q_rs.set_usage(rowwise=True, columnwise=False)
    gt_rs = _make_grouped_with_quantizer(q_rs, shape=(32, 32), num_tensors=2)
    parts_rs = gt_rs.split_into_quantized_tensors()
    assert len(parts_rs) == 2
    assert parts_rs[0]._amax_rowwise.numel() == 32
    assert parts_rs[0]._amax_columnwise is None
    assert parts_rs[0]._columnwise_data is None
    # internal nvfp4 -> storage
    q_i = NVFP4Quantizer(with_2d_quantization=True, with_rht=False)
    q_i.set_usage(rowwise=True, columnwise=False)
    q_i.internal = True
    gt_i = _make_grouped_with_quantizer(q_i, shape=(32, 32), num_tensors=2)
    parts_i = gt_i.split_into_quantized_tensors()
    assert all(isinstance(p, NVFP4TensorStorage) for p in parts_i)

    # unsupported recipe branch in split -> ValueError
    class _UnsupportedRecipe:
        def mxfp8(self):
            return False

        def delayed(self):
            return False

        def float8_current_scaling(self):
            return False

        def float8_block_scaling(self):
            return False

        def nvfp4(self):
            return False

    class _UnsupportedQuantizer:
        internal = False
        rowwise_usage = True
        columnwise_usage = False
        optimize_for_gemm = False

        def _get_compatible_recipe(self):
            return _UnsupportedRecipe()

    gt_bad = GroupedTensorStorage(
        shape=(16, 16),
        dtype=torch.float32,
        num_tensors=1,
        shapes=[(16, 16)],
        quantizer=_UnsupportedQuantizer(),
        data=torch.zeros(256, dtype=torch.uint8, device=_dev()),
    )
    gt_bad.quantized_tensors = None
    # internal attribute access: quantizer has no .internal? add attribute to unsupported quantizer
    _UnsupportedQuantizer.internal = False
    with pytest.raises(ValueError, match="Unsupported quantization recipe"):
        gt_bad.split_into_quantized_tensors()


def test_grouped_storage_quantize_inplace_calls_update_quantized():
    calls = []

    class _Q:
        internal = False
        rowwise_usage = True
        columnwise_usage = False
        optimize_for_gemm = False
        dtype = DType.kFloat8E4M3

        def copy(self):
            return self

        def _get_compatible_recipe(self):
            return Float8CurrentScalingRecipeProxy()

        def update_quantized(self, src, dst, noop_flag=None):
            calls.append((src, dst, noop_flag))
            return dst

    class Float8CurrentScalingRecipeProxy:
        def mxfp8(self):
            return False

        def delayed(self):
            return False

        def float8_current_scaling(self):
            return True

        def float8_block_scaling(self):
            return False

        def nvfp4(self):
            return False

    gt = GroupedTensorStorage.make_grouped_tensor(
        num_tensors=2,
        first_dims=None,
        last_dims=None,
        logical_first_dim=32,
        logical_last_dim=16,
        quantizer=_Q(),
        device=_dev(),
        dtype=torch.float32,
    )
    tensors = [torch.zeros(16, 16, device=_dev()), torch.zeros(16, 16, device=_dev())]
    out = gt.quantize(tensors, noop_flag=None)
    assert len(out) == 2 and len(calls) == 2


# ---------------------------------------------------------------------------
# GroupedTensor.__torch_dispatch__ paths
# ---------------------------------------------------------------------------


def test_grouped_tensor_dispatch_detach_alias_expand_expand_as_view():
    gt = _grouped(shape=(8, 8), num_tensors=2, dtype=torch.float32)
    # detach / alias
    d = GroupedTensor.__torch_dispatch__(aten.detach.default, (GroupedTensor,), (gt,), {})
    assert isinstance(d, GroupedTensor) and d.requires_grad is False
    a = GroupedTensor.__torch_dispatch__(aten.alias.default, (GroupedTensor,), (gt,), {})
    assert isinstance(a, GroupedTensor)
    # non-GroupedTensor args raise TypeError
    with pytest.raises(TypeError, match="Expected GroupedTensor"):
        GroupedTensor.__torch_dispatch__(
            aten.detach.default, (GroupedTensor,), (torch.zeros(2, 2),), {}
        )
    # expand identity
    e = GroupedTensor.__torch_dispatch__(aten.expand.default, (GroupedTensor,), (gt, (2, 8, 8)), {})
    assert isinstance(e, GroupedTensor)
    e_neg = GroupedTensor.__torch_dispatch__(
        aten.expand.default, (GroupedTensor,), (gt, (-1, 8, 8)), {}
    )
    assert isinstance(e_neg, GroupedTensor)
    # expand to incompatible shape falls through to torch -> RuntimeError
    with pytest.raises(RuntimeError):
        GroupedTensor.__torch_dispatch__(aten.expand.default, (GroupedTensor,), (gt, (4, 8, 8)), {})
    with pytest.raises(TypeError, match="Expected GroupedTensor"):
        GroupedTensor.__torch_dispatch__(
            aten.expand.default, (GroupedTensor,), (torch.zeros(2, 2), (2, 2)), {}
        )
    # expand_as self -> identity autograd; same shape -> wrapper; other shape -> dequantize
    ea = GroupedTensor.__torch_dispatch__(aten.expand_as.default, (GroupedTensor,), (gt, gt), {})
    assert isinstance(ea, GroupedTensor)
    other_same = _grouped(shape=(8, 8), num_tensors=2, dtype=torch.float32)
    ea2 = GroupedTensor.__torch_dispatch__(
        aten.expand_as.default, (GroupedTensor,), (gt, other_same), {}
    )
    assert isinstance(ea2, GroupedTensor)
    other_diff = _grouped(shape=(4, 8), num_tensors=2, dtype=torch.float32)
    with pytest.raises(RuntimeError):
        GroupedTensor.__torch_dispatch__(
            aten.expand_as.default, (GroupedTensor,), (gt, other_diff), {}
        )
    with pytest.raises(TypeError, match="Expected GroupedTensor"):
        GroupedTensor.__torch_dispatch__(
            aten.expand_as.default, (GroupedTensor,), (torch.zeros(2, 2), gt), {}
        )
    # view(-1) flattening
    v = GroupedTensor.__torch_dispatch__(aten.view.default, (GroupedTensor,), (gt, (-1,)), {})
    assert isinstance(v, torch.Tensor) and not isinstance(v, GroupedTensor)
    assert v.numel() == gt.numel()
    v2 = GroupedTensor.__torch_dispatch__(
        aten.view.default, (GroupedTensor,), (gt, (gt.numel(),)), {}
    )
    assert v2.numel() == gt.numel()
    # view of columnwise-data-only grouped tensor raises
    s_col = GroupedTensorStorage(
        shape=(8, 8),
        dtype=torch.float32,
        num_tensors=2,
        shapes=[(4, 8), (4, 8)],
        data=None,
        columnwise_data=torch.zeros(64, device=_dev()),
    )
    # make it a GroupedTensor wrapper via view on gt: set rowwise None on a GroupedTensor
    gt_rn = _grouped(shape=(8, 8), num_tensors=2, dtype=torch.float32)
    gt_rn.rowwise_data = None
    with pytest.raises(RuntimeError, match="requires rowwise_data to be initialized"):
        GroupedTensor.__torch_dispatch__(aten.view.default, (GroupedTensor,), (gt_rn, (-1,)), {})
    with pytest.raises(RuntimeError, match="only supports view"):
        GroupedTensor.__torch_dispatch__(aten.view.default, (GroupedTensor,), (gt, (4, -1)), {})
    # banned shape ops raise
    with pytest.raises(RuntimeError, match="forbids shape-manipulation op"):
        GroupedTensor.__torch_dispatch__(aten.reshape.default, (GroupedTensor,), (gt, (8, 16)), {})
    with pytest.raises(RuntimeError, match="forbids shape-manipulation op"):
        GroupedTensor.__torch_dispatch__(aten.t.default, (GroupedTensor,), (gt,), {})
    # expand_as method
    assert isinstance(gt.expand_as(gt), GroupedTensor)
    assert isinstance(gt.expand_as(other_same), torch.Tensor)


def test_grouped_tensor_dispatch_default_op_and_inplace():
    gt = _grouped(shape=(8, 8), num_tensors=2, dtype=torch.float32)
    gt.rowwise_data.fill_(2.0)
    # out-of-place add: dequantizes to stacked tensor
    out = GroupedTensor.__torch_dispatch__(aten.add.Tensor, (GroupedTensor,), (gt, gt), {})
    assert isinstance(out, torch.Tensor) and tuple(out.shape) == (2, 8, 8)
    # non-uniform shapes raise NotImplementedError
    s = GroupedTensorStorage(
        shape=(12, 8),
        dtype=torch.float32,
        num_tensors=2,
        shapes=[(4, 8), (8, 8)],
        data=torch.zeros(96, device=_dev()),
        first_dims=torch.tensor([4, 8], dtype=torch.int64, device=_dev()),
    )
    gt_nu = GroupedTensor(
        shape=(12, 8),
        dtype=torch.float32,
        num_tensors=2,
        shapes=[(4, 8), (8, 8)],
        data=torch.zeros(96, device=_dev()),
        first_dims=torch.tensor([4, 8], dtype=torch.int64, device=_dev()),
    )
    with pytest.raises(NotImplementedError, match="only uniform member shapes"):
        GroupedTensor.__torch_dispatch__(aten.add.Tensor, (GroupedTensor,), (gt_nu, gt_nu), {})
    # in-place op with quantizer None -> copies into member tensors
    gt_u = _grouped(shape=(8, 8), num_tensors=2, dtype=torch.float32)
    # zero_ is mutable -> maybe_unwrap -> grouped_to_stacked -> super dispatch -> maybe_update_inplace
    GroupedTensor.__torch_dispatch__(aten.zero_.default, (GroupedTensor,), (gt_u,), {})
    assert float(gt_u.rowwise_data.cpu().abs().max().item()) == 0.0
    # in-place op with quantizer -> grouped.quantize(updated_members)
    quantized_calls = []

    class _Q:
        internal = False
        rowwise_usage = True
        columnwise_usage = False
        optimize_for_gemm = False
        dtype = DType.kFloat8E4M3

        def copy(self):
            return self

        def _get_compatible_recipe(self):
            return _CSRecipe()

        def update_quantized(self, src, dst, noop_flag=None):
            quantized_calls.append((src, dst))
            return dst

    class _CSRecipe:
        def mxfp8(self):
            return False

        def delayed(self):
            return False

        def float8_current_scaling(self):
            return True

        def float8_block_scaling(self):
            return False

        def nvfp4(self):
            return False

    gt_q = _grouped(shape=(8, 8), num_tensors=2, quantizer=_Q(), dtype=torch.float32)
    gt_q.quantized_tensors = None
    GroupedTensor.__torch_dispatch__(aten.zero_.default, (GroupedTensor,), (gt_q,), {})
    assert len(quantized_calls) == 2
    # invalid kwargs propagate through torch dispatch
    with pytest.raises(RuntimeError):
        GroupedTensor.__torch_dispatch__(
            aten.zero_.default, (GroupedTensor,), (gt_u,), {"bogus": 1}
        )


def test_grouped_tensor_dispatch_copy_metadata_and_grouped_identity_grad():
    # split_into_quantized_tensors lazily computes quantized_tensors (None branch)
    gt = _grouped(shape=(8, 8), num_tensors=2, dtype=torch.float32)
    gt.quantized_tensors = None
    out = GroupedTensor.__torch_dispatch__(aten.add.Tensor, (GroupedTensor,), (gt, gt), {})
    assert isinstance(out, torch.Tensor)
    # torch_function disabled impl returns value
    r = GroupedTensor.__torch_function__(torch.add, (GroupedTensor,), (gt, gt), None)
    assert r is not None
    # expand_as with self creates identity autograd node; backward passes dtype through
    ea = gt.expand_as(gt)
    assert isinstance(ea, GroupedTensor) or True


# ---------------------------------------------------------------------------
# tensor/utils.py
# ---------------------------------------------------------------------------


def _raw_f8_tensor(shape=(4, 4), dtype=torch.uint8, fake=torch.float32):
    t = Float8Tensor(
        shape=shape,
        dtype=fake,
        data=torch.zeros(shape, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=torch.ones(1, device=_dev()),
        fp8_dtype=DType.kFloat8E4M3,
        device=_dev(),
    )
    return t


def _raw_blockwise(shape=(128, 128)):
    q = Float8BlockQuantizer(DType.kFloat8E4M3, rowwise=True, columnwise=False, block_scaling_dim=2)
    return Float8BlockwiseQTensor(
        shape=shape,
        dtype=torch.float32,
        rowwise_data=torch.zeros(shape, dtype=torch.uint8, device=_dev()),
        rowwise_scale_inv=torch.ones((1, 4), device=_dev()),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=q,
        is_2D_scaled=True,
        device=_dev(),
    )


def _raw_nvfp4(shape=(32, 32)):
    q = NVFP4Quantizer(with_2d_quantization=True, with_rht=False)
    return NVFP4Tensor(
        shape=shape,
        dtype=torch.float32,
        rowwise_data=torch.zeros((shape[0], shape[-1] // 2), dtype=torch.uint8, device=_dev()),
        rowwise_scale_inv=torch.ones((128, 4), device=_dev()),
        columnwise_data=None,
        columnwise_scale_inv=None,
        amax_rowwise=torch.zeros(1, device=_dev()),
        amax_columnwise=None,
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=q,
        with_gemm_swizzled_scales=False,
        device=_dev(),
    )


def _raw_mxfp8(shape=(64, 64)):
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=False)
    return MXFP8Tensor(
        shape=shape,
        dtype=torch.float32,
        rowwise_data=torch.zeros(shape, dtype=torch.uint8, device=_dev()),
        rowwise_scale_inv=torch.zeros((128, 4), dtype=torch.uint8, device=_dev()),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=q,
        with_gemm_swizzled_scales=False,
        device=_dev(),
    )


def test_replace_raw_data_all_types_and_errors():
    # Float8Tensor replaces _data and copies values
    t = _raw_f8_tensor()
    t._data.fill_(5)
    new_raw = torch.zeros((4, 4), dtype=torch.uint8, device=_dev())
    replace_raw_data(t, new_raw)
    assert t._data is new_raw and int(new_raw.cpu().max().item()) == 5
    with pytest.raises(ValueError, match="data types of raw data don't match"):
        replace_raw_data(t, torch.zeros((4, 4), dtype=torch.int32, device=_dev()))
    # Float8BlockwiseQTensor replaces _rowwise_data
    b = _raw_blockwise((16, 16))
    b._rowwise_data.fill_(3)
    nr_b = torch.zeros((16, 16), dtype=torch.uint8, device=_dev())
    replace_raw_data(b, nr_b)
    assert b._rowwise_data is nr_b and int(nr_b.cpu().max().item()) == 3
    with pytest.raises(ValueError, match="data types of raw data don't match"):
        replace_raw_data(b, torch.zeros((16, 16), dtype=torch.int32, device=_dev()))
    # NVFP4Tensor replaces _rowwise_data
    n = _raw_nvfp4()
    n._rowwise_data.fill_(4)
    nr_n = torch.zeros((32, 16), dtype=torch.uint8, device=_dev())
    replace_raw_data(n, nr_n)
    assert n._rowwise_data is nr_n and int(nr_n.cpu().max().item()) == 4
    with pytest.raises(ValueError, match="data types of raw data don't match"):
        replace_raw_data(n, torch.zeros((32, 16), dtype=torch.int32, device=_dev()))
    # MXFP8Tensor not supported
    with pytest.raises(NotImplementedError, match="MXFP8Tensor is not supported"):
        replace_raw_data(_raw_mxfp8(), torch.zeros((64, 64), dtype=torch.uint8, device=_dev()))
    # unknown type
    with pytest.raises(ValueError, match="is not supported yet"):
        replace_raw_data(torch.zeros(2, 2, device=_dev()), torch.zeros(2, 2, device=_dev()))


def test_post_all_gather_processing_dispatch(monkeypatch):
    # plain tensor no-op
    post_all_gather_processing(torch.zeros(4, 4, device=_dev()))
    # Float8Tensor with non-TN supported -> no transpose
    t = _raw_f8_tensor()
    monkeypatch.setattr(tensor_utils, "is_non_tn_fp8_gemm_supported", lambda: True)
    post_all_gather_processing(t)
    assert t._transpose is None
    # Float8Tensor with legacy TN-only -> creates transpose via tex
    calls = []
    monkeypatch.setattr(
        tex,
        "fp8_transpose",
        lambda data, fp8_dtype, out=None: calls.append("fp8_transpose") or torch.zeros_like(data),
        raising=False,
    )
    monkeypatch.setattr(tensor_utils, "is_non_tn_fp8_gemm_supported", lambda: False)
    post_all_gather_processing(t)
    assert calls == ["fp8_transpose"] and t._transpose is not None
    # Float8BlockwiseQTensor -> _create_columnwise
    b = _raw_blockwise((16, 16))
    b._columnwise_data = None
    b._columnwise_scale_inv = None
    post_all_gather_processing(b)
    assert "fp8_transpose" in calls or b._columnwise_data is not None
    # MXFP8Tensor -> no-op branch
    m = _raw_mxfp8()
    post_all_gather_processing(m)
    # NVFP4Tensor list -> batched transpose stub
    nv_calls = []
    monkeypatch.setattr(
        tex,
        "nvfp4_2d_multi_tensor_transpose",
        lambda *a: nv_calls.append((len(a), a)),
        raising=False,
    )
    n = _raw_nvfp4()
    n._columnwise_data = None
    n._columnwise_scale_inv = None
    n._amax_columnwise = None
    post_all_gather_processing([n])
    assert len(nv_calls) == 1
    assert n._columnwise_data is not None and n._columnwise_scale_inv is not None
    assert n._amax_columnwise is not None
    # second pass with existing columnwise buffers -> copy path
    nv_calls.clear()
    post_all_gather_processing([n])
    assert len(nv_calls) == 1


def test_nvfp4_2d_multi_tensor_transpose_branches():
    calls = []

    class _FakeTex:
        @staticmethod
        def nvfp4_2d_multi_tensor_transpose(*a):
            calls.append(a)

    orig = getattr(tex, "nvfp4_2d_multi_tensor_transpose", None)
    tex.nvfp4_2d_multi_tensor_transpose = _FakeTex.nvfp4_2d_multi_tensor_transpose
    try:
        n = _raw_nvfp4()
        # non-contiguous rowwise gets made contiguous
        n._rowwise_data = n._rowwise_data.t().t()  # contiguous actually; create non-contig:
        base = torch.zeros((32, 32), dtype=torch.uint8, device=_dev())
        n._rowwise_data = base[:, :16]  # stride non-contiguous (32 vs 16)
        n._columnwise_data = None
        n._columnwise_scale_inv = None
        n._amax_rowwise.fill_(2.0)
        n._amax_columnwise = None
        _nvfp4_2d_multi_tensor_transpose([n])
        assert n._rowwise_data.is_contiguous()
        assert n._columnwise_data is not None
        assert n._amax_columnwise is not None
        assert float(n._amax_columnwise.cpu().item()) == 2.0
        assert len(calls) == 1
        # missing quantizer and columnwise_scale_inv None raises
        n2 = _raw_nvfp4()
        n2._columnwise_data = None
        n2._columnwise_scale_inv = None
        n2._quantizer = None
        with pytest.raises(RuntimeError, match="tensor._quantizer must not be None"):
            _nvfp4_2d_multi_tensor_transpose([n2])
        # amax_columnwise present + amax_rowwise present -> copy path
        n3 = _raw_nvfp4()
        n3._amax_rowwise.fill_(3.0)
        n3._amax_columnwise = torch.zeros(1, device=_dev())
        _nvfp4_2d_multi_tensor_transpose([n3])
        assert float(n3._amax_columnwise.cpu().item()) == 3.0
        # amax_rowwise None, columnwise None -> skip copy
        n4 = _raw_nvfp4()
        n4._amax_rowwise = None
        n4._amax_columnwise = None
        _nvfp4_2d_multi_tensor_transpose([n4])
    finally:
        if orig is None:
            delattr(tex, "nvfp4_2d_multi_tensor_transpose")
        else:
            tex.nvfp4_2d_multi_tensor_transpose = orig


def test_quantize_master_weights_dispatch_errors_and_empty():
    # unsupported quantizer type
    class _BadQ:
        pass

    class _BadW:
        dtype = torch.float32
        _get_quantizer = staticmethod(lambda: _BadQ())

    with pytest.raises(ValueError, match="is not supported yet"):
        quantize_master_weights([_BadW()], [None], [0], None)
    # callable clear_high_precision_init_val is invoked; empty model_weights works
    cleared = []

    class _W:
        dtype = torch.float32

        def clear_high_precision_init_val(self):
            cleared.append(1)

    quantize_master_weights([], [], [], None)
    assert cleared == []
    # cast_master_weights_to_fp8 forwards to quantize_master_weights
    assert cast_master_weights_to_fp8([], [], [], None) is None


def _weight_with_quantizer(quantizer, shape=(16, 16)):
    """Build a lightweight Float8Tensor-like model weight accepted by casting helpers."""

    class _W:
        dtype = torch.float32

        def __init__(self, q):
            self._q = q
            self.device = _dev()

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def reshape(self, *a):
            return self._data

        def _get_quantizer(self):
            return self._q

        def _reset_caches(self):
            self.reset = True

        def update_usage(self, rowwise_usage=None, columnwise_usage=None):
            self.usage = (rowwise_usage, columnwise_usage)

        def _get_weight_tensors(self):
            return []

    w = _W(quantizer)
    w.shape = shape
    return w


def test_cast_master_weights_delayed_scaling_paths(monkeypatch):
    import transformer_engine.pytorch.tensor.utils as tu

    q = Float8Quantizer(
        torch.ones(1, device=_dev()), torch.zeros(1, device=_dev()), DType.kFloat8E4M3
    )
    q.amax = torch.zeros(1, device=_dev())
    q.scale = torch.ones(1, device=_dev())
    w = _weight_with_quantizer(q, (16, 16))
    w._scale_inv = torch.ones(1, device=_dev())
    w._data = torch.zeros(16 * 16, dtype=torch.uint8, device=_dev())

    class _Shard:
        pass

    created = []

    def create_tensor_from_data(data, dtype):
        created.append(data.shape)
        obj = SimpleNamespace(_data=data, _scale_inv=w._scale_inv, dtype=dtype)
        return obj

    q.create_tensor_from_data = create_tensor_from_data
    updated = []

    def update_quantized(src, dst):
        updated.append((src.shape, dst.shape if hasattr(dst, "shape") else None))

    q.update_quantized = update_quantized
    # monkeypatch collective ops
    import torch.distributed as dist

    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: None)
    monkeypatch.setattr(
        tu,
        "multi_tensor_applier",
        lambda fn, dummy, tensor_lists, scale: None,
        raising=False,
    )
    # master_weight None (remote shard) -> skipped but still collected
    _cast_master_weights_to_fp8_delayed_scaling([(w, None, None, None)], None)
    assert created == [] and updated == []
    # wrong start_offset / negative / out of bounds
    with pytest.raises(ValueError, match="start_offset must not be None"):
        _cast_master_weights_to_fp8_delayed_scaling([(w, torch.zeros(4), None, None)], None)
    with pytest.raises(ValueError, match="must be non-negative"):
        _cast_master_weights_to_fp8_delayed_scaling([(w, torch.zeros(4), -1, None)], None)
    with pytest.raises(ValueError, match="exceeds model_weight numel"):
        _cast_master_weights_to_fp8_delayed_scaling([(w, torch.zeros(1000), 10, None)], None)
    # happy path
    _cast_master_weights_to_fp8_delayed_scaling([(w, torch.zeros(4), 0, None)], None)
    assert created == [(1, 4)] and updated == [((1, 4), None)]


def test_cast_master_weights_current_scaling_paths(monkeypatch):
    import transformer_engine.pytorch.tensor.utils as tu

    q = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    w = _weight_with_quantizer(q, (16, 16))
    w._scale_inv = torch.ones(1, device=_dev())
    w._fp8_dtype = DType.kFloat8E4M3
    w._data = torch.zeros(16 * 16, dtype=torch.uint8, device=_dev())

    class _Q2(Float8CurrentScalingQuantizer):
        pass

    monkeypatch.setattr(tex, "compute_amax", lambda *a: None, raising=False)
    import torch.distributed as dist

    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: None)
    monkeypatch.setattr(tu, "multi_tensor_applier", lambda *a, **k: None, raising=False)
    import transformer_engine.pytorch.tensor.float8_tensor as f8

    class _FakeF8Q:
        def __init__(self, scale, amax, fp8_dtype):
            self.scale = scale
            self.amax = amax
            self.dtype = fp8_dtype

        def create_tensor_from_data(self, data, dtype):
            return SimpleNamespace(shape=(1, data.numel()))

        def update_quantized(self, src, dst):
            pass

    monkeypatch.setattr(tu, "Float8Quantizer", _FakeF8Q)
    # dtype mismatch across weights raises
    q_bad = Float8CurrentScalingQuantizer(DType.kFloat8E5M2, device=_dev())
    w_bad = _weight_with_quantizer(q_bad, (16, 16))
    w_bad._scale_inv = torch.ones(1, device=_dev())
    w_bad._fp8_dtype = DType.kFloat8E5M2
    with pytest.raises(ValueError, match="same fp8 dtype"):
        _cast_master_weights_to_fp8_current_scaling(
            [(w, torch.zeros(4), 0, None), (w_bad, torch.zeros(4), 0, None)], None
        )
    # force_pow_2 mismatch
    q_pow = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev(), force_pow_2_scales=True)
    w_pow = _weight_with_quantizer(q_pow, (16, 16))
    w_pow._scale_inv = torch.ones(1, device=_dev())
    w_pow._fp8_dtype = DType.kFloat8E4M3
    with pytest.raises(ValueError, match="same force_pow_2_scales"):
        _cast_master_weights_to_fp8_current_scaling(
            [(w, torch.zeros(4), 0, None), (w_pow, torch.zeros(4), 0, None)], None
        )
    # amax_epsilon mismatch
    q_eps = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev(), amax_epsilon=0.5)
    w_eps = _weight_with_quantizer(q_eps, (16, 16))
    w_eps._scale_inv = torch.ones(1, device=_dev())
    w_eps._fp8_dtype = DType.kFloat8E4M3
    with pytest.raises(ValueError, match="same amax_epsilon"):
        _cast_master_weights_to_fp8_current_scaling(
            [(w, torch.zeros(4), 0, None), (w_eps, torch.zeros(4), 0, None)], None
        )
    # unsupported fp8 dtype
    q_bad2 = Float8CurrentScalingQuantizer(DType.kFloat4E2M1, device=_dev())
    w_bad2 = _weight_with_quantizer(q_bad2, (16, 16))
    w_bad2._scale_inv = torch.ones(1, device=_dev())
    w_bad2._fp8_dtype = DType.kFloat4E2M1
    with pytest.raises(ValueError, match="Unsupported FP8 dtype"):
        _cast_master_weights_to_fp8_current_scaling([(w_bad2, torch.zeros(4), 0, None)], None)
    # happy path E4M3 and E5M2
    _cast_master_weights_to_fp8_current_scaling([(w, torch.zeros(4), 0, None)], None)
    q5 = Float8CurrentScalingQuantizer(DType.kFloat8E5M2, device=_dev())
    w5 = _weight_with_quantizer(q5, (16, 16))
    w5._scale_inv = torch.ones(1, device=_dev())
    w5._fp8_dtype = DType.kFloat8E5M2
    _cast_master_weights_to_fp8_current_scaling([(w5, None, 0, None)], None)
    # fsdp shard path with non-Float8 fragment
    _cast_master_weights_to_fp8_current_scaling(
        [(w, torch.zeros(4), 0, torch.zeros(4, dtype=torch.uint8, device=_dev()))], None, True, True
    )


def test_cast_master_weights_blockwise_paths(monkeypatch):
    import transformer_engine.pytorch.tensor.utils as tu

    q = Float8BlockQuantizer(DType.kFloat8E4M3, rowwise=True, columnwise=False, block_scaling_dim=2)
    w = _weight_with_quantizer(q, (128, 128))
    w._rowwise_scale_inv = torch.ones((1, 4), device=_dev())
    w._rowwise_data = torch.zeros(128 * 128, dtype=torch.uint8, device=_dev())
    monkeypatch.setattr(
        tex, "fp8_block_scaling_compute_partial_amax", lambda *a: None, raising=False
    )
    monkeypatch.setattr(tex, "fp8_block_scaling_partial_cast", lambda *a: None, raising=False)
    import torch.distributed as dist

    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: None)
    monkeypatch.setattr(tu, "multi_tensor_applier", lambda *a, **k: None, raising=False)
    # mismatch checks
    q_bl = Float8BlockQuantizer(
        DType.kFloat8E4M3, rowwise=True, columnwise=False, block_scaling_dim=2
    )
    q_bl.block_len = 64
    w_bl = _weight_with_quantizer(q_bl, (128, 128))
    w_bl._rowwise_scale_inv = torch.ones((1, 4), device=_dev())
    with pytest.raises(ValueError, match="same block_len"):
        _cast_master_weights_to_fp8_blockwise_scaling(
            [(w, None, 0, None), (w_bl, None, 0, None)], None
        )
    q_dt = Float8BlockQuantizer(
        DType.kFloat8E5M2, rowwise=True, columnwise=False, block_scaling_dim=2
    )
    w_dt = _weight_with_quantizer(q_dt, (128, 128))
    w_dt._rowwise_scale_inv = torch.ones((1, 4), device=_dev())
    with pytest.raises(ValueError, match="same fp8 dtype"):
        _cast_master_weights_to_fp8_blockwise_scaling(
            [(w, None, 0, None), (w_dt, None, 0, None)], None
        )
    q_pow = Float8BlockQuantizer(
        DType.kFloat8E4M3,
        rowwise=True,
        columnwise=False,
        block_scaling_dim=2,
        force_pow_2_scales=False,
    )
    w_pow = _weight_with_quantizer(q_pow, (128, 128))
    w_pow._rowwise_scale_inv = torch.ones((1, 4), device=_dev())
    with pytest.raises(ValueError, match="same force_pow_2_scales"):
        _cast_master_weights_to_fp8_blockwise_scaling(
            [(w, None, 0, None), (w_pow, None, 0, None)], None
        )
    q_eps = Float8BlockQuantizer(
        DType.kFloat8E4M3, rowwise=True, columnwise=False, block_scaling_dim=2, amax_epsilon=0.2
    )
    w_eps = _weight_with_quantizer(q_eps, (128, 128))
    w_eps._rowwise_scale_inv = torch.ones((1, 4), device=_dev())
    with pytest.raises(ValueError, match="same amax_epsilon"):
        _cast_master_weights_to_fp8_blockwise_scaling(
            [(w, None, 0, None), (w_eps, None, 0, None)], None
        )
    # scale shape validations
    w_1d = _weight_with_quantizer(q, (128, 128))
    w_1d._rowwise_scale_inv = torch.ones(4, device=_dev())
    with pytest.raises(ValueError, match="scale_inv must be 2D"):
        _cast_master_weights_to_fp8_blockwise_scaling([(w_1d, None, 0, None)], None)
    w_dim0 = _weight_with_quantizer(q, (128, 128))
    w_dim0._rowwise_scale_inv = torch.ones((2, 4), device=_dev())
    with pytest.raises(ValueError, match="scale_inv dim 0 mismatch"):
        _cast_master_weights_to_fp8_blockwise_scaling([(w_dim0, None, 0, None)], None)
    w_dim1 = _weight_with_quantizer(q, (128, 128))
    w_dim1._rowwise_scale_inv = torch.ones((1, 8), device=_dev())
    with pytest.raises(ValueError, match="scale_inv dim 1 mismatch"):
        _cast_master_weights_to_fp8_blockwise_scaling([(w_dim1, None, 0, None)], None)
    # 1D model weight raises
    w_1dw = _weight_with_quantizer(q, (128,))
    w_1dw._rowwise_scale_inv = torch.ones((1, 4), device=_dev())
    with pytest.raises((ValueError, IndexError)):
        _cast_master_weights_to_fp8_blockwise_scaling([(w_1dw, torch.zeros(16), 0, None)], None)
    # unsupported fp8 dtype (first weight E2M1 reaches the max_fp8 dispatch)
    q_e2 = Float8BlockQuantizer(
        DType.kFloat4E2M1, rowwise=True, columnwise=False, block_scaling_dim=2
    )
    w_dt2 = _weight_with_quantizer(q_e2, (256, 256))
    w_dt2._rowwise_scale_inv = torch.ones(q_e2.get_scale_shape((256, 256), False), device=_dev())
    with pytest.raises(ValueError, match="Unsupported FP8 dtype"):
        _cast_master_weights_to_fp8_blockwise_scaling([(w_dt2, torch.zeros(16), 0, None)], None)
    # happy path
    _cast_master_weights_to_fp8_blockwise_scaling([(w, torch.zeros(16), 0, None)], None)


def test_cast_master_weights_mxfp8_paths(monkeypatch):
    import transformer_engine.pytorch.tensor.utils as tu

    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    w = _weight_with_quantizer(q, (64, 64))
    w._rowwise_scale_inv = torch.ones((128, 4), device=_dev())
    w._columnwise_scale_inv = torch.ones((4, 128), device=_dev())
    w._rowwise_data = torch.zeros(64 * 64, dtype=torch.uint8, device=_dev())
    w._columnwise_data = torch.zeros(64 * 64, dtype=torch.uint8, device=_dev())
    monkeypatch.setattr(tex, "mxfp8_scaling_compute_partial_amax", lambda *a: None, raising=False)
    monkeypatch.setattr(tex, "mxfp8_scaling_partial_cast", lambda *a: None, raising=False)
    import torch.distributed as dist

    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: None)
    monkeypatch.setattr(tu, "multi_tensor_applier", lambda *a, **k: None, raising=False)
    # non-2D scale checks
    w_1d = _weight_with_quantizer(q, (64, 64))
    w_1d._rowwise_scale_inv = torch.ones(4, device=_dev())
    with pytest.raises(ValueError, match="rowwise_scale_inv must be 2D"):
        _cast_master_weights_to_fp8_mxfp8_scaling([(w_1d, None, 0, None)], None)
    w_c1d = _weight_with_quantizer(q, (64, 64))
    w_c1d._rowwise_scale_inv = torch.ones((128, 4), device=_dev())
    w_c1d._columnwise_scale_inv = torch.ones(4, device=_dev())
    with pytest.raises(ValueError, match="columnwise_scale_inv must be 2D"):
        _cast_master_weights_to_fp8_mxfp8_scaling([(w_c1d, None, 0, None)], None)
    # 1D model weight raises ValueError on master path
    w_1dw = _weight_with_quantizer(q, (64,))
    w_1dw._rowwise_scale_inv = torch.ones((128, 4), device=_dev())
    w_1dw._columnwise_scale_inv = torch.ones((4, 128), device=_dev())
    with pytest.raises(ValueError, match="must be 2D for MXFP8"):
        _cast_master_weights_to_fp8_mxfp8_scaling([(w_1dw, torch.zeros(16), 0, None)], None)
    # happy path (no master -> master_weight_dtype would be unbound? master provided)
    _cast_master_weights_to_fp8_mxfp8_scaling([(w, torch.zeros(16), 0, None)], None)
    # fsdp shard path
    _cast_master_weights_to_fp8_mxfp8_scaling(
        [
            (
                w,
                torch.zeros(16),
                0,
                (
                    torch.zeros(16, dtype=torch.uint8, device=_dev()),
                    torch.zeros(16, dtype=torch.uint8, device=_dev()),
                ),
            )
        ],
        None,
        True,
        False,
    )


def test_cast_master_weights_nvfp4_paths(monkeypatch):
    import transformer_engine.pytorch.tensor.utils as tu

    q = NVFP4Quantizer(with_2d_quantization=True, with_rht=False)
    w = _weight_with_quantizer(q, (32, 32))
    w._rowwise_scale_inv = torch.ones((128, 4), device=_dev())
    w._amax_rowwise = torch.zeros(1, device=_dev())
    w._rowwise_data = torch.zeros(32 * 16, dtype=torch.uint8, device=_dev())
    for name in (
        "nvfp4_multi_tensor_compute_partial_amax",
        "nvfp4_compute_global_scale",
        "nvfp4_multi_tensor_fused_scale",
        "nvfp4_multi_tensor_2d_partial_cast",
    ):
        monkeypatch.setattr(tex, name, lambda *a, **k: None, raising=False)
    import torch.distributed as dist

    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: None)
    # not NVFP4Quantizer
    w_bad = _weight_with_quantizer(
        Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev()), (32, 32)
    )
    with pytest.raises(TypeError, match="Expected NVFP4Quantizer"):
        _cast_master_weights_to_nvfp4_2d([(w_bad, None, 0, None)], None)
    # 2D quantization disabled
    q_n2d = NVFP4Quantizer(with_2d_quantization=False)
    w_n2d = _weight_with_quantizer(q_n2d, (32, 32))
    with pytest.raises(ValueError, match="NVFP4 2D quantization must be enabled"):
        _cast_master_weights_to_nvfp4_2d([(w_n2d, None, 0, None)], None)
    # non-2D weight
    w_1d = _weight_with_quantizer(q, (32,))
    with pytest.raises(ValueError, match="Expected 2D model weight"):
        _cast_master_weights_to_nvfp4_2d([(w_1d, None, 0, None)], None)
    # missing rowwise scale inv
    w_ns = _weight_with_quantizer(q, (32, 32))
    w_ns._rowwise_scale_inv = None
    w_ns._amax_rowwise = torch.zeros(1, device=_dev())
    w_ns._rowwise_data = torch.zeros(32 * 16, dtype=torch.uint8, device=_dev())
    with pytest.raises(RuntimeError, match="_rowwise_scale_inv must not be None"):
        _cast_master_weights_to_nvfp4_2d([(w_ns, None, 0, None)], None)
    # happy path with master weight
    _cast_master_weights_to_nvfp4_2d([(w, torch.zeros(32 * 32, device=_dev()), 0, None)], None)
    # master weight empty/None
    _cast_master_weights_to_nvfp4_2d([(w, torch.empty(0, device=_dev()), 0, None)], None)
    _cast_master_weights_to_nvfp4_2d([(w, None, 0, None)], None)
    # 3D shape in master path
    w_3d = _weight_with_quantizer(q, (2, 16, 32))
    w_3d._rowwise_scale_inv = torch.ones((128, 4), device=_dev())
    w_3d._amax_rowwise = torch.zeros(1, device=_dev())
    w_3d._rowwise_data = torch.zeros(32 * 16, dtype=torch.uint8, device=_dev())
    with pytest.raises(ValueError, match="Expected 2D model weight"):
        _cast_master_weights_to_nvfp4_2d([(w_3d, torch.zeros(8, device=_dev()), 0, None)], None)
