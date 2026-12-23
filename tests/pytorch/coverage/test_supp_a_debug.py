# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】debug 模块（nvdlfw_inspect 集成层）。

目标模块：
    transformer_engine/debug/**/*.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 真实初始化 nvdlfw_inspect（feature_dirs 指向产品 debug/features），
      通过公共 API（inspect_tensor / modify_tensor / step / end_debug）驱动
      各个 feature。
    * 统计计算与缓冲使用真实 torch 张量；量化张量尽量使用 CPU 构造的
      Float8Tensor / NVFP4Tensor（避免依赖各平台 tex 量化内核）。
    * 需要 tex 量化内核的 feature（FakeQuant / PerTensorScaling /
      LogFp8TensorStats 的 what-if 重算）在缺少该能力的平台按
      PLATFORM / te_device_type() 跳过。
    * DebugQuantizer 用真实的小型自定义 Quantizer（CurrentScalingQuantizerRef，
      纯 PyTorch CPU 实现）作为 parent，不 mock 被测逻辑。
"""

import contextlib
import logging
import os
import sys
import tempfile
import warnings

import pytest
import torch

import transformer_engine as te
from transformer_engine import te_device_type
from transformer_engine.debug.features.utils import (
    get_reduction_params,
    next_enabled_iter,
)
from transformer_engine.debug.features.utils.stats_buffer import STATS_BUFFERS
from transformer_engine.debug.features.utils import stats_computation as sc
from transformer_engine.debug.pytorch.debug_state import TEDebugState
from transformer_engine.debug.pytorch.utils import (
    any_feature_enabled,
    next_iter_when_debug_should_be_run,
)
from transformer_engine.pytorch import DType
from transformer_engine.pytorch.custom_recipes import quantization_ref_current_scaling as cs_ref
from transformer_engine.pytorch.custom_recipes import quantization_ref_nvfp4 as nvfp4_ref
from transformer_engine.pytorch.custom_recipes import utils as recipe_utils
from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Tensor

import nvdlfw_inspect.api as debug_api
from nvdlfw_inspect.logging import BaseLogger
from nvdlfw_inspect.registry import Registry

_PLATFORM = (os.environ.get("PLATFORM", "") + " " + str(te_device_type())).lower()


def _tex_quantize_available():
    """Return True only when the backend's FP8 quantize kernel is usable.

    Layer 1 (capability probe): FL's operator registry raises AttributeError
    for ops a backend does not provide (hygon / ppu / iluvatar / kunlunxin /
    ascend expose no `quantize`).
    Layer 2 (environment guard): some vendor builds register the op but the
    call fails or aborts at runtime — musa (vendor `.so` needs the absent
    `transformer_engine.pytorch.tensor._internal` shim) and metax (NVRTC CUDA
    headers missing). This matches the official debug tests' skip matrix.
    """
    if any(
        tok in _PLATFORM
        for tok in (
            "musa",
            "mthreads",
            "metax",
            "ascend",
            "npu",
            "kunlun",
            "iluvatar",
            "hygon",
            "enflame",
            "gcu",
            "ppu",
        )
    ):
        return False
    try:
        import transformer_engine_torch as tex

        return hasattr(tex, "quantize")
    except Exception:
        return False


requires_tex_quantize = pytest.mark.skipif(
    not _tex_quantize_available(),
    reason="backend lacks FP8 quantization operator; tex.quantize-based paths skipped",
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
    """Isolate device bool-shift in NVFP4Quantizer.__init__ on NPU/XPU torch.

    The constructor builds Hadamard/sign-mask constants using `(v == -1) << i`
    on a device tensor, which torch_npu / torch_xmlir reject. Those constants
    are irrelevant to the statistics/dispatch code under test.
    """
    if not _NVFP4_CTOR_OK:
        import transformer_engine.pytorch.tensor.nvfp4_tensor as nv_mod

        monkeypatch.setattr(nv_mod, "get_random_sign_mask_for_rht", lambda *a, **k: 0)
        monkeypatch.setattr(nv_mod, "get_rht_matrix", lambda *a, **k: torch.zeros(16, 16))
    yield


FEATURES_DIR = os.path.join(os.path.dirname(te.__file__), "debug", "features")


# ---------------------------------------------------------------------------
# helpers / fixtures
# ---------------------------------------------------------------------------


class _Collector(BaseLogger):
    def __init__(self):
        self.scalars = []
        self.messages = []

    def log_scalar(self, name, value, iteration, **kwargs):
        try:
            v = float(value)
        except Exception:
            v = value
        self.scalars.append((name, v, iteration))

    def log_message(self, message, **kwargs):
        self.messages.append(message)


@contextlib.contextmanager
def debug_session(config_yaml="", collector=None):
    """Initialize nvdlfw_inspect with product feature dir and a temp log dir."""
    if debug_api.DEBUG_MANAGER is not None:
        debug_api.end_debug()
    tmp = tempfile.mkdtemp(prefix="te_te_debug_supp_")
    cfg_path = ""
    if config_yaml:
        cfg_path = os.path.join(tmp, "cfg.yaml")
        with open(cfg_path, "w") as fh:
            fh.write(config_yaml)
    coll = collector if collector is not None else _Collector()
    debug_api.initialize(
        config_file=cfg_path,
        feature_dirs=[FEATURES_DIR],
        log_dir=tmp,
        statistics_logger=coll,
        default_logging_enabled=False,
    )
    try:
        yield tmp, coll
    finally:
        debug_api.end_debug()
        STATS_BUFFERS.reset()
        TEDebugState._reset()


@pytest.fixture(autouse=True)
def _clean_debug_globals():
    STATS_BUFFERS.reset()
    yield
    if debug_api.DEBUG_MANAGER is not None:
        debug_api.end_debug()
    STATS_BUFFERS.reset()
    TEDebugState._reset()


def _make_cpu_float8_tensor(shape=(4, 16), scale=0.5, transpose=True, data=None, quantizer=None):
    if data is None:
        data = torch.zeros(*shape, dtype=torch.uint8)
        data[:, : min(shape[1], 4)] = 0x38  # 1.0 in E4M3
    data_t = torch.zeros(shape[1], shape[0], dtype=torch.uint8) if transpose else None
    return Float8Tensor(
        shape=shape,
        dtype=torch.float32,
        data=data,
        fp8_scale_inv=torch.tensor([scale], dtype=torch.float32),
        fp8_dtype=DType.kFloat8E4M3,
        data_transpose=data_t,
        quantizer=quantizer,
    )


def _make_nvfp4_tensor(shape=(4, 16)):
    rows, cols = shape
    return NVFP4Tensor(
        shape=shape,
        dtype=torch.float32,
        rowwise_data=torch.full((rows, cols // 2), 0x22, dtype=torch.uint8),
        rowwise_scale_inv=torch.ones(rows, 1),
        columnwise_data=None,
        columnwise_scale_inv=None,
        amax_rowwise=torch.ones(1),
        amax_columnwise=torch.ones(1),
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=None,
        with_gemm_swizzled_scales=False,
    )


def _recording_qtensor(tag):
    """Minimal QuantizedTensor subclass that records update_usage calls.

    Used where the test only checks DebugQuantizedTensor's usage bookkeeping;
    avoids the device fp8_transpose kernel that some backends lack.
    """
    from transformer_engine.pytorch.quantized_tensor import QuantizedTensor

    class _RecQT(QuantizedTensor):
        @staticmethod
        def __new__(cls):
            inst = torch.Tensor._make_subclass(cls, torch.zeros(2, 4))
            inst.tag = tag
            inst.usage_calls = []
            return inst

        def update_usage(self, rowwise_usage=None, columnwise_usage=None):
            self.usage_calls.append((rowwise_usage, columnwise_usage))
            return None

    return _RecQT()


class _DummyQuantized:
    """Duck-typed quantized tensor used to exercise stats lambdas."""

    def __init__(self, scale_inv=None, dequant=None, data=None, numel=8, rowwise_only=False):
        if scale_inv is not None:
            if rowwise_only:
                self._rowwise_scale_inv = scale_inv
            else:
                self._scale_inv = scale_inv
        if dequant is not None:
            self._dequant = dequant
        self._data = data
        self._numel = numel

    def dequantize(self):
        return self._dequant

    def numel(self):
        return self._numel


# ===========================================================================
# stats_computation.py
# ===========================================================================


def test_blockwise_dynamic_range_stat_str():
    s = sc.BlockwiseDynamicRangeStat(block_size=32, dims=1, max_over_orientations=True)
    assert str(s) == "max_blockwise_dynamic_range_block_size_32_dims_1_max_over_orientations"
    s2 = sc.BlockwiseDynamicRangeStat(block_size=128, dims=2, max_over_orientations=False)
    assert str(s2) == "max_blockwise_dynamic_range_block_size_128_dims_2"


def test_dynamic_range_top_bottom_helpers():
    t = torch.tensor([0.0, -2.0, 8.0, 0.0])
    torch.testing.assert_close(sc._compute_dynamic_range_top(t), torch.tensor(3.0))
    torch.testing.assert_close(sc._compute_dynamic_range_bottom(t), torch.tensor(1.0))
    # all-zero tensor: top -> inf (python float), bottom -> 0 (log2(1))
    z = torch.zeros(4)
    assert float(sc._compute_dynamic_range_top(z)) == float("inf")
    assert float(sc._compute_dynamic_range_bottom(z)) == 0.0
    # subnormal-only? use tiny positive value
    tiny = torch.tensor([1e-30])
    assert float(sc._compute_dynamic_range_top(tiny)) < -90
    assert float(sc._compute_dynamic_range_bottom(tiny)) < -90


def test_compute_max_blockwise_dynamic_range_paths():
    # uniform rows -> dynamic range 0
    x = torch.ones(4, 8) * 3.0
    st = sc.BlockwiseDynamicRangeStat(block_size=4, dims=1, max_over_orientations=False)
    assert sc.compute_max_blockwise_dynamic_range(x, st).item() == pytest.approx(0.0)
    # mixed values in a row: [1, 2, 4, 8] -> log2(8/1)=3
    y = torch.tensor([[1.0, 2.0, 4.0, 8.0], [0.0, 0.0, 0.0, 0.0]])
    st1 = sc.BlockwiseDynamicRangeStat(block_size=4, dims=1, max_over_orientations=False)
    assert sc.compute_max_blockwise_dynamic_range(y, st1).item() == pytest.approx(3.0)
    # 2D blocks of 2x2: [[1,2],[3,4]] -> log2(4/1)=2; row-wise blocks are uniform-ish
    z = torch.tensor(
        [[1.0, 2.0, 1.0, 1.0], [3.0, 4.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
    )
    st2 = sc.BlockwiseDynamicRangeStat(block_size=2, dims=2, max_over_orientations=False)
    assert sc.compute_max_blockwise_dynamic_range(z, st2).item() == pytest.approx(2.0)
    # with max_over_orientations takes max of both
    col_mix = torch.tensor([[1.0, 1.0], [8.0, 8.0]])
    st3 = sc.BlockwiseDynamicRangeStat(block_size=2, dims=1, max_over_orientations=True)
    assert sc.compute_max_blockwise_dynamic_range(col_mix, st3).item() == pytest.approx(3.0)
    # all zero blocks -> dynamic range 0
    zz = torch.zeros(4, 4)
    assert sc.compute_max_blockwise_dynamic_range(zz, st2).item() == pytest.approx(0.0)
    # 3D input flattened to 2D
    r3 = sc.compute_max_blockwise_dynamic_range(y.reshape(1, 2, 4), st1)
    assert r3.item() == pytest.approx(3.0)
    # validation assertions
    with pytest.raises(AssertionError):
        sc.compute_max_blockwise_dynamic_range(y, sc.BlockwiseDynamicRangeStat(4, 3, False))
    with pytest.raises(AssertionError):
        sc.compute_max_blockwise_dynamic_range(torch.ones(3, 3), st1)


def test_compute_variance_and_std_welford():
    variances = torch.tensor([1.0, 2.0])
    numels = torch.tensor([2.0, 2.0])
    sums = torch.tensor([2.0, 6.0])
    # mean = 2; means = [1, 3]; var = (2*(1-1) + 2*(2-1)) / 4 = 0.5
    torch.testing.assert_close(sc.compute_variance(variances, numels, sums), torch.tensor(0.5))
    torch.testing.assert_close(sc.compute_std(variances, numels, sums), torch.tensor(0.5) ** 0.5)


def test_fp8_delayed_scaling_overflows_num():
    tensor = torch.tensor([-10.0, -1.0, 0.0, 1.0, 10.0])
    q_e4 = _DummyQuantized(scale_inv=torch.tensor(1.0))
    q_e4._fp8_dtype = DType.kFloat8E4M3  # max 448 -> no overflow
    assert sc.compute_fp8_delayed_scaling_overflows_num(tensor, q_e4).item() == 0
    q_e5 = _DummyQuantized(scale_inv=torch.tensor(1.0))
    q_e5._fp8_dtype = DType.kFloat8E5M2  # max 57344 -> no overflow
    assert sc.compute_fp8_delayed_scaling_overflows_num(tensor, q_e5).item() == 0
    big = torch.tensor([-1000.0, 500.0])
    assert sc.compute_fp8_delayed_scaling_overflows_num(big, q_e4).item() == 2
    # scale_inv scales the comparison threshold
    q_small = _DummyQuantized(scale_inv=torch.tensor(0.001))
    q_small._fp8_dtype = DType.kFloat8E4M3
    assert sc.compute_fp8_delayed_scaling_overflows_num(tensor, q_small).item() == 4
    q_bad = _DummyQuantized(scale_inv=torch.tensor(1.0))
    q_bad._fp8_dtype = DType.kInt32
    with pytest.raises(ValueError):
        sc.compute_fp8_delayed_scaling_overflows_num(tensor, q_bad)


def test_count_nonzero_fp8_and_nvfp4():
    data = torch.tensor([[0, 128, 1, 255]], dtype=torch.uint8)  # 2 nonzero (1 and 255)
    assert sc.count_nonzero_fp8(data).item() == 2
    # fp4 packed: byte 0x00 -> two zeros; 0x88 -> both nibbles 8 (-0) zero; 0x12 -> two non-zero
    packed = torch.tensor([[0x00, 0x88, 0x12, 0x01]], dtype=torch.uint8)
    # total 8 nibbles; zero nibbles: 0x00 has 2, 0x88 has 2, 0x01 has first nibble 1 nonzero, second 0 -> 1 zero
    assert sc.count_nonzero_nvfp4(packed).item() == 8 - 5


def test_stats_registry_and_combinators():
    # every registered stat has lambdas and matching dependencies
    for name, entry in sc.STATS.items():
        assert callable(entry[0]) and callable(entry[1])
        assert name in sc.DEPENDENCIES
    # _get indexes buffers by stat index
    buffers = torch.arange(len(sc.stats_to_num), dtype=torch.float32).reshape(2, -1)
    col = sc._get(buffers, "min")
    assert col.shape == (2,)
    assert col[0].item() == sc.stats_to_num["min"]
    assert col[1].item() == buffers.shape[1] + sc.stats_to_num["min"]

    x = torch.tensor([1.0, -2.0, 3.0])
    aux = {}
    # first lambda inputs & combiners
    assert sc.STATS["min"][0](x, aux).item() == -2.0
    assert sc.STATS["max"][0](x, aux).item() == 3.0
    assert sc.STATS["sum"][0](x, aux).item() == pytest.approx(2.0)
    assert sc.STATS["mean"][0](x, aux).item() == pytest.approx(2.0 / 3)
    assert sc.STATS["numel"][0](x, aux) == 3
    assert sc.STATS["l1_norm"][0](x, aux).item() == pytest.approx(6.0)
    assert sc.STATS["l2_norm_square"][0](x, aux).item() == pytest.approx(14.0)
    assert sc.STATS["l2_norm"][0](x, aux).item() == pytest.approx(14.0**0.5)
    assert sc.STATS["variance"][0](x, aux).item() == pytest.approx(torch.var(x).item())
    assert sc.STATS["std"][0](x, aux).item() == pytest.approx(torch.std(x).item())
    assert sc.STATS["cur_amax"][0](x, aux).item() == 3.0
    assert sc.STATS["dynamic_range"][0](x, aux).item() == pytest.approx(
        sc.STATS["dynamic_range_top"][0](x, aux).item()
        - sc.STATS["dynamic_range_bottom"][0](x, aux).item()
    )
    # numel uses the object's numel() when present
    dq = _DummyQuantized(data=torch.zeros(5), numel=5)
    assert sc.STATS["numel"][0](dq, aux) == 5

    # combiners over 2 buffers
    n = len(sc.stats_to_num)
    buf = torch.zeros(2, n)
    buf[:, sc.stats_to_num["min"]] = torch.tensor([1.0, -3.0])
    buf[:, sc.stats_to_num["max"]] = torch.tensor([2.0, 5.0])
    buf[:, sc.stats_to_num["sum"]] = torch.tensor([2.0, 6.0])
    buf[:, sc.stats_to_num["numel"]] = torch.tensor([2.0, 2.0])
    buf[:, sc.stats_to_num["l1_norm"]] = torch.tensor([1.0, 2.0])
    buf[:, sc.stats_to_num["l2_norm_square"]] = torch.tensor([4.0, 5.0])
    buf[:, sc.stats_to_num["variance"]] = torch.tensor([1.0, 2.0])
    buf[:, sc.stats_to_num["cur_amax"]] = torch.tensor([1.5, 2.5])
    buf[:, sc.stats_to_num["dynamic_range_top"]] = torch.tensor([3.0, 2.0])
    buf[:, sc.stats_to_num["dynamic_range_bottom"]] = torch.tensor([-1.0, 0.0])
    assert sc.STATS["min"][1](buf).item() == -3.0
    assert sc.STATS["max"][1](buf).item() == 5.0
    assert sc.STATS["sum"][1](buf).item() == pytest.approx(8.0)
    assert sc.STATS["mean"][1](buf).item() == pytest.approx(2.0)
    assert sc.STATS["numel"][1](buf).item() == pytest.approx(4.0)
    assert sc.STATS["l1_norm"][1](buf).item() == pytest.approx(3.0)
    assert float(sc.STATS["l2_norm"][1](buf)) == pytest.approx(3.0)
    assert sc.STATS["variance"][1](buf).item() == pytest.approx(0.5)
    assert sc.STATS["std"][1](buf).item() == pytest.approx(0.5**0.5)
    assert sc.STATS["cur_amax"][1](buf).item() == 2.5
    assert sc.STATS["dynamic_range_top"][1](buf).item() == 3.0
    assert sc.STATS["dynamic_range_bottom"][1](buf).item() == -1.0
    assert sc.STATS["dynamic_range"][1](buf).item() == pytest.approx(4.0)

    # max_blockwise_dynamic_range registration is idempotent
    k1 = sc.add_max_blockwise_dynamic_range_stats(4, 1, False)
    k2 = sc.add_max_blockwise_dynamic_range_stats(4, 1, False)
    assert k1 is k2 or k1 == k2
    assert k1 in sc.STATS
    with pytest.raises(AssertionError):
        sc.add_max_blockwise_dynamic_range_stats(4, 5, False)
    # lambda computes value; combiner takes max across buffers
    xb = torch.tensor([[1.0, 2.0, 2.0, 4.0]])
    val = sc.STATS[k1][0](xb, aux)
    assert val.item() == pytest.approx(2.0)
    nb = len(sc.stats_to_num)
    bufb = torch.zeros(2, nb)
    bufb[0, sc.stats_to_num[k1]] = 1.0
    bufb[1, sc.stats_to_num[k1]] = 3.0
    assert sc.STATS[k1][1](bufb).item() == 3.0


def test_recipe_stats_registration_lambdas_and_combinators():
    # Underflows for fp8 recipes use aux_dict[recipe].get_data_tensors(...)
    x = torch.tensor([1.0, 0.0, 2.0, 3.0])
    fp8 = _make_cpu_float8_tensor(
        shape=(4, 1), data=torch.tensor([[0], [0], [1], [1]], dtype=torch.uint8)
    )
    # get_data_tensors for Float8TensorStorage with rowwise_data=True returns _data
    underflow_num = sc.STATS["fp8_delayed_scaling_underflows_num"][0](
        x, {"fp8_delayed_scaling": fp8}
    )
    # nonzero in x = 3; nonzero in fp8 data = 2 -> underflows = 1 (x's non-zero that became zero)
    assert underflow_num.item() == 1
    pct = sc.STATS["fp8_delayed_scaling_underflows%"][0](x, {"fp8_delayed_scaling": fp8})
    assert pct.item() == pytest.approx(25.0)
    # columnwise variant uses get_data_tensors(rowwise_data=False, columnwise_data=True)
    fp8_t = Float8Tensor(
        shape=(1, 4),
        dtype=torch.float32,
        data=torch.tensor([[0, 0, 1, 1]], dtype=torch.uint8),
        fp8_scale_inv=torch.tensor([0.5]),
        fp8_dtype=DType.kFloat8E4M3,
        data_transpose=torch.tensor([[0], [0], [1], [1]], dtype=torch.uint8),
        quantizer=None,
    )
    cw = sc.STATS["fp8_delayed_scaling_underflows_num_columnwise"][0](
        x, {"fp8_delayed_scaling": fp8_t}
    )
    assert cw.item() == 1
    cw_pct = sc.STATS["fp8_delayed_scaling_underflows%_columnwise"][0](
        x, {"fp8_delayed_scaling": fp8_t}
    )
    assert cw_pct.item() == pytest.approx(25.0)
    # default recipe name "" produces no leading underscore
    assert callable(sc.STATS["underflows_num"][0])
    assert callable(sc.STATS["overflows_num"][0])
    # combinators
    n = len(sc.stats_to_num)
    buf = torch.zeros(2, n)
    buf[:, sc.stats_to_num["fp8_delayed_scaling_underflows_num"]] = torch.tensor([1.0, 3.0])
    buf[:, sc.stats_to_num["numel"]] = torch.tensor([4.0, 4.0])
    assert sc.STATS["fp8_delayed_scaling_underflows_num"][1](buf).item() == 4.0
    assert sc.STATS["fp8_delayed_scaling_underflows%"][1](buf).item() == pytest.approx(50.0)
    buf[:, sc.stats_to_num["overflows_num"]] = torch.tensor([2.0, 0.0])
    assert sc.STATS["overflows_num"][1](buf).item() == 2.0
    assert sc.STATS["overflows%"][1](buf).item() == pytest.approx(25.0)

    # scale_inv stats: _scale_inv path, _rowwise_scale_inv / _columnwise_scale_inv fallbacks,
    # nonzero_min ignores padding zeros, all-zero returns 0
    aux = {"mxfp8": _DummyQuantized(scale_inv=torch.tensor([0.0, 2.0, 5.0, 0.0]))}
    assert sc.STATS["mxfp8_scale_inv_min"][0](x, aux).item() == 2.0
    assert sc.STATS["mxfp8_scale_inv_max"][0](x, aux).item() == 5.0
    aux_row = {"mxfp8": _DummyQuantized(scale_inv=torch.tensor([0.0, 4.0]), rowwise_only=True)}
    assert sc.STATS["mxfp8_scale_inv_min"][0](x, aux_row).item() == 4.0
    aux_col = {"mxfp8": type("Col", (), {"_columnwise_scale_inv": torch.tensor([7.0, 0.0])})()}
    assert sc.STATS["mxfp8_scale_inv_min_columnwise"][0](x, aux_col).item() == 7.0
    assert sc.STATS["mxfp8_scale_inv_max_columnwise"][0](x, aux_col).item() == 7.0
    assert sc.STATS["mxfp8_scale_inv_max"][0](x, aux_row).item() == 4.0
    aux_zero = {"mxfp8": _DummyQuantized(scale_inv=torch.zeros(4))}
    assert sc.STATS["mxfp8_scale_inv_min"][0](x, aux_zero).item() == 0.0
    # combinators
    buf2 = torch.zeros(2, len(sc.stats_to_num))
    buf2[:, sc.stats_to_num["mxfp8_scale_inv_min"]] = torch.tensor([3.0, 1.0])
    buf2[:, sc.stats_to_num["mxfp8_scale_inv_max"]] = torch.tensor([3.0, 9.0])
    assert sc.STATS["mxfp8_scale_inv_min"][1](buf2).item() == 1.0
    assert sc.STATS["mxfp8_scale_inv_max"][1](buf2).item() == 9.0

    # mse stats: lambda and combiners
    deq = torch.tensor([1.0, 2.0, 3.0, 4.0])
    aux_m = {"mxfp8": _DummyQuantized(dequant=deq, numel=4)}
    xm = deq + 1.0  # squared error 1 each -> mse 1, sum 4
    mse_val = sc.STATS["mxfp8_mse"][0](xm, aux_m)
    err_val = sc.STATS["mxfp8_total_square_error"][0](xm, aux_m)
    assert mse_val.item() == pytest.approx(1.0)
    assert err_val.item() == pytest.approx(4.0)
    buf3 = torch.zeros(2, len(sc.stats_to_num))
    buf3[:, sc.stats_to_num["mxfp8_total_square_error"]] = torch.tensor([4.0, 6.0])
    buf3[:, sc.stats_to_num["numel"]] = torch.tensor([5.0, 5.0])
    assert sc.STATS["mxfp8_total_square_error"][1](buf3).item() == pytest.approx(10.0)
    assert sc.STATS["mxfp8_mse"][1](buf3).item() == pytest.approx(1.0)

    # nvfp4 underflow stats: aux_dict["nvfp4"]._rowwise_data + numel
    nv_packed = torch.tensor([[0x00, 0x12]], dtype=torch.uint8)  # 4 nibbles, 2 zero
    nv_obj = type("NV", (), {"_rowwise_data": nv_packed, "numel": lambda self: 4})()
    xn = torch.tensor([1.0, 2.0, 0.0, 4.0])
    # nonzero in x = 3; nonzero in packed = 2; underflows = 1; pct = 25
    assert sc.STATS["nvfp4_underflows_num"][0](xn, {"nvfp4": nv_obj}).item() == 1
    assert sc.STATS["nvfp4_underflows%"][0](xn, {"nvfp4": nv_obj}).item() == pytest.approx(25.0)
    # nvfp4 mse reuses add_mse_stats("nvfp4")
    nv_mse_aux = {"nvfp4": _DummyQuantized(dequant=deq, numel=4)}
    assert sc.STATS["nvfp4_mse"][0](xm, nv_mse_aux).item() == pytest.approx(1.0)
    buf4 = torch.zeros(2, len(sc.stats_to_num))
    buf4[:, sc.stats_to_num["nvfp4_underflows_num"]] = torch.tensor([1.0, 1.0])
    buf4[:, sc.stats_to_num["numel"]] = torch.tensor([4.0, 4.0])
    assert sc.STATS["nvfp4_underflows_num"][1](buf4).item() == 2.0
    assert sc.STATS["nvfp4_underflows%"][1](buf4).item() == pytest.approx(25.0)


# ===========================================================================
# stats_buffer.py
# ===========================================================================


def test_buffer_feed_log_and_reduction():
    from transformer_engine.debug.features.utils.stats_buffer import _Buffer

    class _FakeGroup:  # world size 1 via not-distributed -> gather returns input directly
        pass

    coll = _Collector()
    with debug_session("", collector=coll):
        b = _Buffer("layer", "activation", ["min", "max", "mean"], None, True)
        assert b.modified[0].item() is False
        assert b.iteration is None
        # log before feed -> {}
        assert b.log() == {}
        # empty tensor is skipped
        b.feed(torch.empty(0), iteration=0)
        assert b.modified[0].item() is False
        # feed real tensor
        x = torch.tensor([1.0, 2.0, 3.0])
        b.feed(x, iteration=3)
        assert b.modified[0].item() is True
        assert b.iteration == 3
        out = b.log()
        assert out[("layer", "activation", "min", 3)].item() == 1.0
        assert out[("layer", "activation", "max", 3)].item() == 3.0
        assert out[("layer", "activation", "mean", 3)].item() == pytest.approx(2.0)
        # after log, modified reset
        assert b.modified[0].item() is False
        # second microbatch: combinator path (modified True when fed twice)
        b.feed(torch.tensor([5.0]), iteration=4)
        b.feed(torch.tensor([7.0]), iteration=4)
        out2 = b.log()
        assert out2[("layer", "activation", "max", 4)].item() == 7.0
        assert out2[("layer", "activation", "min", 4)].item() == 5.0
        assert out2[("layer", "activation", "mean", 4)].item() == pytest.approx(6.0)
        # reduce_within_microbatch=False: second feed ignored
        b2 = _Buffer("layer", "weight", ["max"], None, False)
        b2.feed(torch.tensor([1.0]), iteration=0)
        b2.feed(torch.tensor([9.0]), iteration=0)
        out3 = b2.log()
        assert out3[("layer", "weight", "max", 0)].item() == 1.0
        # skip_reduction leaves buffer unflagged gather shape
        b2.skip_reduction = True
        b2.feed(torch.tensor([4.0]), iteration=1)
        assert b2._gather_helper_stats().shape[0] == 1

    # logger messages were recorded
    assert any("activation_min" in name for name, _, _ in coll.scalars)


def test_buffer_duck_typed_tensor_paths():
    from transformer_engine.debug.features.utils.stats_buffer import _Buffer

    coll = _Collector()
    with debug_session("", collector=coll):
        # object without numel attribute goes through get_data_tensors branch
        class _NoNumel:
            def get_data_tensors(self):
                return [torch.empty(0)]

        b = _Buffer("layer", "q", ["numel"], None, True)
        b.feed(_NoNumel(), iteration=0)
        assert b.modified[0].item() is False  # all empty -> skipped

        class _NoNumelData:
            def get_data_tensors(self):
                return [torch.tensor([1.0, 2.0])]

        b.feed(_NoNumelData(), iteration=1)
        assert b.modified[0].item() is True
        out = b.log()
        assert out[("layer", "q", "numel", 1)].item() == 2

        # tensor is None (fp8 weight without high precision tensor): stat reads aux_dict
        b3 = _Buffer("layer", "weight", ["mxfp8_scale_inv_min"], None, True)
        aux = {"mxfp8": _DummyQuantized(scale_inv=torch.tensor([0.5, 1.5]))}
        b3.feed(None, iteration=2, aux_dict=aux)
        out3 = b3.log()
        assert out3[("layer", "weight", "mxfp8_scale_inv_min", 2)].item() == 0.5


def test_stats_buffers_registry_and_log_stats():
    coll = _Collector()
    with debug_session("", collector=coll):
        # try_add_buffer is idempotent on (layer, tensor, options)
        STATS_BUFFERS.try_add_buffer(
            "l1", "activation", ["min", "max"], (None, None, None), None, True
        )
        STATS_BUFFERS.try_add_buffer(
            "l1", "activation", ["min", "max"], (None, None, None), None, True
        )
        STATS_BUFFERS.try_add_buffer("l2", "weight", ["max"], (0, 10, None), None, False)
        assert len(STATS_BUFFERS.buffers) == 2
        assert len(STATS_BUFFERS.reduction_group_to_buffer[None]) == 2
        # log_stats with nothing fed -> no reduction
        assert STATS_BUFFERS.log_stats() == {}
        # feed and log
        STATS_BUFFERS.feed(
            "l1", "activation", (None, None, None), torch.tensor([1.0, 3.0]), 5, False
        )
        assert STATS_BUFFERS.at_least_one_layer_fed is True
        out = STATS_BUFFERS.log_stats()
        assert out[("l1", "activation", "min", 5)].item() == 1.0
        assert out[("l1", "activation", "max", 5)].item() == 3.0
        assert STATS_BUFFERS.at_least_one_layer_fed is False
        # _if_run_reduction: layers_to_next_iter future iteration -> True
        STATS_BUFFERS.layers_to_next_iter["l3"] = 5
        debug_api.initialize_training_step(10)
        assert STATS_BUFFERS._if_run_reduction() is True
        # before next iter -> prune None entries and return False
        STATS_BUFFERS.at_least_one_layer_fed = False
        STATS_BUFFERS.layers_to_next_iter = {"l4": 50, "l5": None}
        debug_api.initialize_training_step(10)
        assert STATS_BUFFERS._if_run_reduction() is False
        assert "l5" not in STATS_BUFFERS.layers_to_next_iter
        assert "l4" in STATS_BUFFERS.layers_to_next_iter
        # reset clears everything
        STATS_BUFFERS.reset()
        assert STATS_BUFFERS.buffers == {}
        assert STATS_BUFFERS.layers_to_next_iter == {}
        assert STATS_BUFFERS.at_least_one_layer_fed is False


# ===========================================================================
# features/utils/__init__.py
# ===========================================================================


def test_get_reduction_params_matrix():
    with debug_session("", collector=_Collector()):
        # non-weight: never skip; uses debug_api reduction group (None here)
        skip, group, microbatch = get_reduction_params("activation", "tp-group", 4)
        assert skip is False
        assert group is None
        assert microbatch is True
        # weight & tp_size == 1 -> skip reduction
        assert get_reduction_params("weight", "tp-group", 1) == (True, None, False)
        # weight & tp reduce disabled -> skip
        TEDebugState.set_weight_tensor_tp_group_reduce(False)
        assert get_reduction_params("weight", "tp-group", 4) == (True, None, False)
        TEDebugState.set_weight_tensor_tp_group_reduce(True)
        # weight & tp>1 & tp_group given -> use tp group
        assert get_reduction_params("weight", "tp-group", 4) == (False, "tp-group", False)
        # weight & tp>1 & tp_group None -> skip (not world group)
        assert get_reduction_params("weight", None, 4) == (True, None, False)


def test_next_enabled_iter_schedule():
    # simple interval: freq 2, run_current True only on multiples of freq
    run, nxt = next_enabled_iter(None, None, None, 2, 4)
    assert run is True and nxt == 6
    run, nxt = next_enabled_iter(None, None, None, 2, 3)
    assert run is False and nxt == 4
    # start_step/end_step range
    run, nxt = next_enabled_iter(5, 10, None, 1, 4)
    assert run is False and nxt == 5
    run, nxt = next_enabled_iter(5, 10, None, 1, 10)
    assert run is True and nxt is None  # candidate 11 > end 10 -> None
    run, nxt = next_enabled_iter(5, 7, None, 2, 5)
    assert run is False and nxt == 6
    run, nxt = next_enabled_iter(5, 7, None, 2, 6)
    assert run is True and nxt is None
    # start_end_list takes precedence; picks first interval with a candidate
    run, nxt = next_enabled_iter(99, 0, [[4, 6], [10, 20]], 3, 0)
    assert run is False
    assert nxt == 6
    run, nxt = next_enabled_iter(None, None, [[10, 20]], 1, 12)
    assert run is True and nxt == 13
    # no interval after current iteration -> None
    run, nxt = next_enabled_iter(None, None, [[0, 3]], 1, 5)
    assert run is False and nxt is None


# ===========================================================================
# debug_state.py / debug/pytorch/utils.py
# ===========================================================================


def test_tedebug_state_lifecycle():
    STATS_BUFFERS.try_add_buffer("l", "t", ["min"], (None, None, None), None, True)
    TEDebugState.set_weight_tensor_tp_group_reduce(False)
    assert TEDebugState.weight_tensor_tp_group_reduce is False
    from transformer_engine.debug import set_weight_tensor_tp_group_reduce
    from transformer_engine.debug.pytorch.debug_state import set_weight_tensor_tp_group_reduce as fn

    fn(True)
    assert TEDebugState.weight_tensor_tp_group_reduce is True
    assert set_weight_tensor_tp_group_reduce is fn

    # initialize: DEBUG_MANAGER None -> debug_enabled False
    TEDebugState.debug_enabled = None
    TEDebugState.initialize()
    assert TEDebugState.debug_enabled is False
    # with initialized manager -> True
    with debug_session("", collector=_Collector()):
        TEDebugState.debug_enabled = None
        TEDebugState.initialize()
        assert TEDebugState.debug_enabled is True
        assert TEDebugState.get_iteration() == 0
        debug_api.initialize_training_step(7)
        assert TEDebugState.get_iteration() == 7
        # initializing while debug_enabled False and manager alive raises
        TEDebugState.debug_enabled = False
        with pytest.raises(RuntimeError):
            TEDebugState.initialize()
    # get_layer_count increments
    lc1 = TEDebugState.get_layer_count()
    lc2 = TEDebugState.get_layer_count()
    assert lc2 == lc1 + 1
    # _reset clears buffers and state
    TEDebugState.layers_initialized["x"] = 1
    TEDebugState._reset()
    assert STATS_BUFFERS.buffers == {}
    assert TEDebugState.layers_initialized == {}
    assert TEDebugState.debug_enabled is None
    TEDebugState.set_weight_tensor_tp_group_reduce(True)


def test_debug_utils_quantizer_aggregation():
    class _Q:
        def __init__(self, nxt=None, enabled=False):
            self._nxt = nxt
            self._en = enabled

        def get_next_debug_iter(self):
            return self._nxt

        def any_feature_enabled(self):
            return self._en

    # all None -> None
    assert next_iter_when_debug_should_be_run([_Q(None), _Q(None)]) is None
    # picks min of non-None
    assert next_iter_when_debug_should_be_run([_Q(None), _Q(5), _Q(2)]) == 2
    assert next_iter_when_debug_should_be_run([_Q(4)]) == 4
    # empty list
    assert next_iter_when_debug_should_be_run([]) is None
    assert any_feature_enabled([_Q(enabled=False), _Q(enabled=True)]) is True
    assert any_feature_enabled([_Q(enabled=False)]) is False
    assert any_feature_enabled([]) is False


# ===========================================================================
# features/utils/__init__.py: TEConfigAPIMapper / TransformerEngineAPI (api.py)
# ===========================================================================


def test_config_api_mapper_parsing():
    with debug_session("", collector=_Collector()):
        from transformer_engine.debug.features.api import TEConfigAPIMapper

        class _Mapper(TEConfigAPIMapper):
            def parse_config_and_api(self, config, **kwargs):
                return TEConfigAPIMapper.parse_config_and_api(self, config, **kwargs)

        m = _Mapper()
        # gemms list matching gemm
        cfg = {"enabled": True, "gemms": ["fprop", "dgrad"]}
        ok, out = m.parse_config_and_api(cfg, gemm_parsing=True, tensor_parsing=False, gemm="fprop")
        assert ok is True
        assert out["gemm"] == "fprop"
        assert "gemms" not in out
        assert "enabled" not in out
        # gemm not listed -> False, None
        assert m.parse_config_and_api(
            {"gemms": ["wgrad"]}, gemm_parsing=True, tensor_parsing=False, gemm="fprop"
        ) == (False, None)
        # invalid gemm name in config asserts
        with pytest.raises(AssertionError):
            m.parse_config_and_api(
                {"gemms": ["invalid"]}, gemm_parsing=True, tensor_parsing=False, gemm="fprop"
            )
        # neither gemms nor gemms_struct -> ValueError
        with pytest.raises(ValueError):
            m.parse_config_and_api(
                {"foo": 1}, gemm_parsing=True, tensor_parsing=False, gemm="fprop"
            )
        # gemms_struct with tensor_parsing
        cfg_struct = {
            "enabled": True,
            "gemms_struct": [
                {"gemm": "fprop", "tensors_struct": [{"tensor": "activation", "stats": ["min"]}]},
                {"gemm": "dgrad", "tensors_struct": [{"tensor": "gradient"}]},
            ],
        }
        ok, out = m.parse_config_and_api(
            cfg_struct,
            gemm_parsing=True,
            tensor_parsing=True,
            gemm="fprop",
            tensor_name="activation",
        )
        assert ok is True and out["gemm"] == "fprop" and out["tensor"] == "activation"
        # tensor not in gemm entry -> None
        assert m.parse_config_and_api(
            cfg_struct, gemm_parsing=True, tensor_parsing=True, gemm="fprop", tensor_name="gradient"
        ) == (False, None)
        # gemm not in struct -> None
        assert m.parse_config_and_api(
            cfg_struct,
            gemm_parsing=True,
            tensor_parsing=True,
            gemm="wgrad",
            tensor_name="activation",
        ) == (False, None)
        # enabled inside gemms_struct entry asserts
        bad_struct = {"gemms_struct": [{"gemm": "fprop", "enabled": True}]}
        with pytest.raises(AssertionError):
            m.parse_config_and_api(
                bad_struct, gemm_parsing=True, tensor_parsing=False, gemm="fprop"
            )
        # tensor_parsing only
        cfg_t = {"enabled": True, "tensors": ["activation", "gradient"], "stats": ["max"]}
        ok, out = m.parse_config_and_api(cfg_t, tensor_parsing=True, tensor_name="activation")
        assert ok is True and out["tensor"] == "activation" and out["stats"] == ["max"]
        # tensors_struct form
        cfg_ts = {"tensors_struct": [{"tensor": "weight", "stats": ["min"]}]}
        ok, out = m.parse_config_and_api(cfg_ts, tensor_parsing=True, tensor_name="weight")
        assert ok is True and out["stats"] == ["min"]
        # tensor not matched -> False, None
        assert m.parse_config_and_api({"tensors": ["a"]}, tensor_parsing=True, tensor_name="b") == (
            False,
            None,
        )
        # neither gemm_parsing nor tensor_parsing: processed_config stays None -> False
        assert m.parse_config_and_api(
            {"tensors": ["a"]}, gemm_parsing=False, tensor_parsing=False
        ) == (False, None)
        # missing tensors/tensors_struct logs error and raises
        with pytest.raises(ValueError):
            m.parse_config_and_api({"stats": []}, tensor_parsing=True, tensor_name="a")
        # gemm_parsing=False & tensor_parsing=False -> no processing
        assert m.parse_config_and_api(
            {"enabled": True}, gemm_parsing=False, tensor_parsing=False
        ) == (False, None)
        # _validate_gemm good & bad
        m._validate_gemm("dgrad")
        with pytest.raises(AssertionError):
            m._validate_gemm("nope")


def test_default_features_and_api_class():
    with debug_session("", collector=_Collector()):
        from transformer_engine.debug.features.api import (
            TEDefaultFeatures,
            TransformerEngineAPI,
            required_kwargs,
        )

        default = TEDefaultFeatures()
        assert default.fp8_gemm_enabled({}, "l", gemm="fprop", iteration=0) == (True, None)
        assert default.modify_tensor_enabled(
            {}, "l", gemm="fprop", tensor_name="activation", iteration=0
        ) == (False, None)
        assert default.inspect_tensor_enabled({}, "l", tensor_name="activation", iteration=0) == (
            False,
            None,
        )
        assert default.inspect_tensor_postquantize_enabled(
            {}, "l", gemm="fprop", tensor_name="activation", iteration=0
        ) == (False, None)
        assert (
            default.inspect_tensor(
                {},
                "l",
                tensor_name="a",
                tensor=None,
                rowwise_quantized_tensor=None,
                columnwise_quantized_tensor=None,
                quantizer=None,
                iteration=0,
                tp_group=None,
            )
            is None
        )
        assert (
            default.inspect_tensor_postquantize(
                {}, "l", tensor_name="a", tensor=None, iteration=0, tp_group=None, rowwise=True
            )
            is None
        )
        with pytest.raises(NotImplementedError):
            default.modify_tensor(
                {},
                "l",
                gemm="fprop",
                tensor_name="a",
                tensor=None,
                default_quantizer=None,
                iteration=0,
                out=None,
            )

        api = TransformerEngineAPI()
        assert api.is_multiple_feature_invocation_allowed("inspect_tensor") is True
        assert api.is_multiple_feature_invocation_allowed("modify_tensor") is False
        # input assertions: required kwargs present/absent
        api.input_assertions_hook("fp8_gemm_enabled", gemm="fprop")
        with pytest.raises(AssertionError):
            api.input_assertions_hook("fp8_gemm_enabled")
        api.input_assertions_hook("unknown_api", tensor_name="a", gemm="fprop")
        with pytest.raises(AssertionError):
            api.input_assertions_hook("unknown_api", tensor_name="a")
        assert "default" in required_kwargs
        # output assertions
        api.output_assertions_hook("fp8_gemm_enabled", (True, None))
        api.output_assertions_hook("inspect_tensor", None)
        api.output_assertions_hook("inspect_tensor_postquantize", None)
        with pytest.raises(AssertionError):
            api.output_assertions_hook("inspect_tensor", 123)
        with pytest.raises(AssertionError):
            api.output_assertions_hook("fp8_gemm_enabled", "notbool")
        t = torch.zeros(2)
        api.output_assertions_hook("modify_tensor", t, dtype=None)
        api.output_assertions_hook("modify_tensor", t, dtype=torch.float32)
        with pytest.raises(AssertionError):
            api.output_assertions_hook("modify_tensor", t, dtype=torch.bfloat16)
        with pytest.raises(AssertionError):
            api.output_assertions_hook("modify_tensor", 42)

        # routing_condition delegates to feature_obj.parse_config_and_api
        seen = {}

        class _Feature:
            def parse_config_and_api(self, config, **kwargs):
                seen.update(kwargs)
                return True, {"parsed": True}

        status, out = api.routing_condition(
            "modify_tensor", {"a": 1}, "layer", _Feature(), tensor_name="activation", gemm="fprop"
        )
        assert status is True and out == {"parsed": True}
        assert seen["gemm_parsing"] is True and seen["tensor_parsing"] is True

        # handle_multi_feature_output for *_enabled APIs
        assert api.handle_multi_feature_output("fp8_gemm_enabled", [(True, 3), (False, 2)], {}) == (
            True,
            2,
        )
        assert api.handle_multi_feature_output(
            "fp8_gemm_enabled", [(False, None), (False, 5)], {}
        ) == (False, 5)
        assert api.handle_multi_feature_output(
            "fp8_gemm_enabled", [(False, None), (False, None)], {}
        ) == (False, None)
        assert api.handle_multi_feature_output("fp8_gemm_enabled", [True, False], {}) == (
            True,
            None,
        )
        # non-enabled: parent requires identical outputs
        assert api.handle_multi_feature_output("inspect_tensor", [None, None], {}) is None
        with pytest.raises(AssertionError):
            api.handle_multi_feature_output("inspect_tensor", [None, 1], {})


def test_api_call_feature_compat_wrappers():
    from transformer_engine.debug.features.api import TransformerEngineAPI

    api = TransformerEngineAPI()
    captured = {}

    def inspect_tensor(config, layer_name, tensor_name, tensor=None, iteration=0):  # noqa: ARG001
        captured["kwargs"] = {"tensor_name": tensor_name, "tensor": tensor, "iteration": iteration}
        return None

    inspect_tensor.__name__ = "inspect_tensor"
    api.call_feature(
        inspect_tensor,
        {"a": 1},
        "layer",
        tensor_name="activation",
        tensor=None,
        iteration=0,
        quantizer=None,
        columnwise_quantized_tensor=None,
        rowwise_quantized_tensor=None,
        tp_size=1,
    )
    assert captured["kwargs"]["tensor_name"] == "activation"

    def inspect_tensor_postquantize(
        config, layer_name, tensor_name, tensor=None, rowwise=True
    ):  # noqa: ARG001
        captured["post"] = {"tensor_name": tensor_name, "rowwise": rowwise}
        return None

    inspect_tensor_postquantize.__name__ = "inspect_tensor_postquantize"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        api.call_feature(
            inspect_tensor_postquantize,
            {},
            "layer",
            tensor_name="activation",
            tensor=None,
            rowwise=False,
            tp_size=2,
        )
        assert any(issubclass(x.category, DeprecationWarning) for x in w)
    assert captured["post"]["tensor_name"] == "activation"

    # non-inspect api passes kwargs straight through
    def modify_tensor_enabled(config, layer_name, tensor_name, gemm, iteration):  # noqa: ARG001
        return False, None

    modify_tensor_enabled.__name__ = "modify_tensor_enabled"
    assert api.call_feature(
        modify_tensor_enabled, {}, "layer", tensor_name="a", gemm="fprop", iteration=0
    ) == (False, None)


def test_api_step_and_end_debug_hooks():
    coll = _Collector()
    with debug_session("", collector=coll):
        api = Registry.data["transformer_engine"].api
        STATS_BUFFERS.try_add_buffer("sl", "activation", ["sum"], (None, None, None), None, True)
        STATS_BUFFERS.feed(
            "sl", "activation", (None, None, None), torch.tensor([2.0, 4.0]), 0, False
        )
        api.step()
        assert any(name == "sl_activation_sum" for name, _, _ in coll.scalars)
        TEDebugState.debug_enabled = True
        api.end_debug()
        assert TEDebugState.debug_enabled is None
        assert STATS_BUFFERS.buffers == {}


# ===========================================================================
# disable_* and _test_dummy_feature
# ===========================================================================


def test_disable_features_direct_and_via_api():
    cfg_yaml = """
cfg:
  enabled: True
  layers:
    layer_name_regex_pattern: .*
  transformer_engine:
    DisableQuantizationGEMM:
      enabled: True
      gemms: [wgrad]
    DisableQuantizationLayer:
      enabled: True
    TestDummyFeature:
      enabled: True
"""
    with debug_session(cfg_yaml, collector=_Collector()):
        # routing: DisableQuantizationLayer is layer-wide (fp8_gemm_enabled False for all gemms)
        assert debug_api.transformer_engine.fp8_gemm_enabled(
            "layer", gemm="fprop", iteration=0
        ) == (False, 1)
        assert debug_api.transformer_engine.fp8_gemm_enabled(
            "layer", gemm="wgrad", iteration=0
        ) == (False, 1)

    # DisableQuantizationGEMM alone
    cfg_g = """
cfg:
  enabled: True
  layers:
    layer_name_regex_pattern: .*
  transformer_engine:
    DisableQuantizationGEMM:
      enabled: True
      gemms: [wgrad]
    TestDummyFeature:
      enabled: True
      tensors: [activation]
"""
    with debug_session(cfg_g, collector=_Collector()):
        assert debug_api.transformer_engine.fp8_gemm_enabled(
            "layer", gemm="wgrad", iteration=3
        ) == (False, 4)
        # not selected gemm goes to default api -> True, None
        assert debug_api.transformer_engine.fp8_gemm_enabled(
            "layer", gemm="fprop", iteration=3
        ) == (True, None)
        # invalid gemm name in query is not matched by gemms list -> default True
        assert debug_api.transformer_engine.fp8_gemm_enabled("layer", gemm="bad", iteration=3) == (
            True,
            None,
        )
        # dummy feature counters through inspect path
        import transformer_engine.debug.features._test_dummy_feature as dummy

        before_en = dummy._inspect_tensor_enabled_call_count
        debug_api.transformer_engine.inspect_tensor_enabled(
            "layer", tensor_name="activation", iteration=0
        )
        assert dummy._inspect_tensor_enabled_call_count == before_en + 1

    # direct class behaviour: unexpected config key raises
    from transformer_engine.debug.features.disable_quantization_gemm import DisableQuantizationGEMM
    from transformer_engine.debug.features.disable_quantization_layer import (
        DisableQuantizationLayer,
    )

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        from transformer_engine.debug.features.disable_fp8_gemm import DisableFP8GEMM
        from transformer_engine.debug.features.disable_fp8_layer import DisableFP8Layer

        d1 = DisableFP8GEMM()
        d2 = DisableFP8Layer()
        assert isinstance(d1, DisableQuantizationGEMM)
        assert isinstance(d2, DisableQuantizationLayer)
        assert len([x for x in w if issubclass(x.category, DeprecationWarning)]) >= 2

    with debug_session("", collector=_Collector()):
        with pytest.raises(ValueError):
            DisableQuantizationGEMM().fp8_gemm_enabled(
                {"gemm": "fprop", "extra": 1}, "l", gemm="fprop", iteration=0
            )
        assert DisableQuantizationGEMM().fp8_gemm_enabled(
            {"gemm": "fprop"}, "l", gemm="fprop", iteration=0
        ) == (False, 1)
        assert DisableQuantizationLayer().parse_config_and_api({"enabled": True}) == (True, None)
        assert DisableQuantizationLayer().fp8_gemm_enabled(
            {"enabled": True, "gemm": "fprop"}, "l", gemm="fprop", iteration=0
        ) == (False, 1)
        with pytest.raises(ValueError):
            DisableQuantizationLayer().fp8_gemm_enabled(
                {"bogus": 1}, "l", gemm="fprop", iteration=0
            )


def test_test_dummy_feature_counters_and_inspect_only_once():
    cfg_yaml = """
cfg:
  enabled: True
  layers:
    layer_name_regex_pattern: .*
  transformer_engine:
    TestDummyFeature:
      enabled: True
      tensors: [activation]
      inspect_only_once: True
"""
    with debug_session(cfg_yaml, collector=_Collector()):
        import transformer_engine.debug.features._test_dummy_feature as dummy

        en0 = dummy._inspect_tensor_enabled_call_count
        res = debug_api.transformer_engine.inspect_tensor_enabled(
            "layer", tensor_name="activation", iteration=0
        )
        assert res == (False, None)
        assert dummy._inspect_tensor_enabled_call_count == en0 + 1
        c0 = dummy._inspect_tensor_call_count
        assert (
            debug_api.transformer_engine.inspect_tensor(
                "layer",
                tensor_name="activation",
                iteration=0,
                tp_group=None,
                tensor=torch.zeros(2),
                quantizer=None,
                rowwise_quantized_tensor=None,
                columnwise_quantized_tensor=None,
            )
            is None
        )
        assert dummy._inspect_tensor_call_count == c0 + 1


# ===========================================================================
# LogTensorStats (log_tensor_stats.py)
# ===========================================================================


LOG_STATS_CFG = """
cfg:
  enabled: True
  layers:
    layer_name_regex_pattern: .*
  transformer_engine:
    LogTensorStats:
      enabled: True
      tensors_struct:
        - tensor: activation
          stats: [min, max, mean, l1_norm, l2_norm, cur_amax, dynamic_range, {"max_blockwise_dynamic_range": {"block_size": 4, "dims": 1}}]
          freq: 1
        - tensor: gradient
          stats: [max]
          start_end_list: [[0, 5], [10, 20]]
          freq: 2
        - tensor: weight
          stats: [min]
          start_step: 100
          end_step: 200
          freq: 1
"""


def test_log_tensor_stats_feature_direct():
    with debug_session("", collector=_Collector()):
        from transformer_engine.debug.features.log_tensor_stats import LogTensorStats
        from transformer_engine.debug.features.utils.stats_computation import (
            BlockwiseDynamicRangeStat,
        )

        feat = LogTensorStats()
        # supported stat checks
        assert feat._is_supported_stat("min") is True
        assert feat._is_supported_stat("cur_amax") is True
        assert feat._is_supported_stat("dynamic_range") is True
        assert feat._is_supported_stat("not_a_stat") is False
        assert (
            feat._is_supported_stat({"max_blockwise_dynamic_range": {"block_size": 8, "dims": 2}})
            is True
        )
        assert feat._is_supported_stat({"max_blockwise_dynamic_range": {}}) is True
        assert feat._is_supported_stat({"max_blockwise_dynamic_range": {"block_size": 0}}) is False
        assert feat._is_supported_stat({"max_blockwise_dynamic_range": {"dims": 3}}) is False
        assert feat._is_supported_stat({"max_blockwise_dynamic_range": {"bogus": 1}}) is False
        assert (
            feat._is_supported_stat({"max_blockwise_dynamic_range": {"block_size": "x"}}) is False
        )
        assert feat._is_supported_stat({"max_blockwise_dynamic_range": 5}) is False
        assert feat._is_supported_stat({"other": {}}) is False
        assert "cur_amax" in feat._get_supported_stats_list()
        # parse max_blockwise stats: orientation flag depends on tensor name
        parsed = feat._parse_max_blockwise_dynamic_range_stats(
            ["min", {"max_blockwise_dynamic_range": {"block_size": 16, "dims": 2}}], "activation"
        )
        assert parsed[0] == "min"
        assert parsed[1] == BlockwiseDynamicRangeStat(16, 2, True)
        parsed_g = feat._parse_max_blockwise_dynamic_range_stats(
            [{"max_blockwise_dynamic_range": {}}], "gradient"
        )
        assert parsed_g[0] == BlockwiseDynamicRangeStat(32, 1, False)
        # enabled schedule updates layers_to_next_iter
        STATS_BUFFERS.reset()
        enabled, nxt = feat.inspect_tensor_enabled({}, "lay", tensor_name="activation", iteration=0)
        assert enabled is True and nxt == 1
        assert STATS_BUFFERS.layers_to_next_iter["lay"] == 1
        enabled, nxt = feat.inspect_tensor_enabled(
            {"freq": 5, "start_step": 2, "end_step": 10}, "lay2", tensor_name="a", iteration=0
        )
        assert enabled is False and nxt == 5


def test_log_tensor_stats_end_to_end_via_api():
    coll = _Collector()
    with debug_session(LOG_STATS_CFG, collector=coll):
        x = torch.tensor([[1.0, -2.0, 3.0, 4.0], [0.0, 5.0, -6.0, 8.0]])
        # activation stats at iteration 0
        debug_api.transformer_engine.inspect_tensor(
            "test_layer",
            tensor_name="activation",
            iteration=0,
            tp_group=None,
            tensor=x,
            quantizer=None,
            rowwise_quantized_tensor=None,
            columnwise_quantized_tensor=None,
        )
        # gradient with start_end_list at iteration 4 (run) and 6 (not run)
        debug_api.transformer_engine.inspect_tensor(
            "test_layer",
            tensor_name="gradient",
            iteration=4,
            tp_group=None,
            tensor=x,
            quantizer=None,
            rowwise_quantized_tensor=None,
            columnwise_quantized_tensor=None,
        )
        # weight outside start/end
        debug_api.transformer_engine.inspect_tensor(
            "test_layer",
            tensor_name="weight",
            iteration=50,
            tp_group=None,
            tensor=x,
            quantizer=None,
            rowwise_quantized_tensor=None,
            columnwise_quantized_tensor=None,
        )
        # api-level enabled routing for activation (always on)
        assert (
            debug_api.transformer_engine.inspect_tensor_enabled(
                "test_layer", tensor_name="activation", iteration=0
            )[0]
            is True
        )
        debug_api.step()
    names = {n for n, _, _ in coll.scalars}
    assert "test_layer_activation_min" in names
    assert "test_layer_activation_max" in names
    assert "test_layer_activation_mean" in names
    assert "test_layer_activation_l1_norm" in names
    assert "test_layer_activation_l2_norm" in names
    assert "test_layer_activation_cur_amax" in names
    assert "test_layer_activation_dynamic_range" in names
    # max_blockwise dynamic range stat name comes from BlockwiseDynamicRangeStat.__str__
    assert any("max_blockwise_dynamic_range_block_size_4_dims_1" in n for n in names)
    # numeric assertion
    vals = {n: v for n, v, _ in coll.scalars}
    assert vals["test_layer_activation_min"] == pytest.approx(-6.0)
    assert vals["test_layer_activation_max"] == pytest.approx(8.0)
    assert vals["test_layer_activation_mean"] == pytest.approx(13.0 / 8.0)
    # direct inspect_tensor calls are not gated by start/end; the schedule lives
    # in inspect_tensor_enabled (returns next enabled iteration).
    assert "test_layer_gradient_max" in names
    assert "test_layer_weight_min" in names
    with debug_session(LOG_STATS_CFG, collector=_Collector()):
        assert (
            debug_api.transformer_engine.inspect_tensor_enabled(
                "test_layer", tensor_name="activation", iteration=0
            )[0]
            is True
        )
        assert (
            debug_api.transformer_engine.inspect_tensor_enabled(
                "test_layer", tensor_name="weight", iteration=50
            )[0]
            is False
        )
        assert (
            debug_api.transformer_engine.inspect_tensor_enabled(
                "test_layer", tensor_name="gradient", iteration=5
            )[0]
            is False
        )


def test_log_tensor_stats_weight_from_quantized_tensor_and_fp8_rejection():
    cfg_yaml = """
cfg:
  enabled: True
  layers:
    layer_name_regex_pattern: .*
  transformer_engine:
    LogTensorStats:
      enabled: True
      tensors: [weight]
      stats: [min, max]
      freq: 1
"""
    coll = _Collector()
    with debug_session(cfg_yaml, collector=coll):
        # tensor None -> dequantize rowwise_quantized_tensor (CPU Float8Tensor)
        ft = _make_cpu_float8_tensor(shape=(2, 4), scale=0.5)
        assert isinstance(ft, Float8Tensor)
        debug_api.transformer_engine.inspect_tensor(
            "wl",
            tensor_name="weight",
            iteration=1,
            tp_group=None,
            tensor=None,
            quantizer=None,
            rowwise_quantized_tensor=ft,
            columnwise_quantized_tensor=ft,
        )
        debug_api.step()
    vals = {n: v for n, v, _ in coll.scalars}
    assert vals["wl_weight_max"] == pytest.approx(0.5)  # 0x38 = 1.0 in E4M3 * scale 0.5
    # tensor None requires QuantizedTensor row-wise
    with debug_session(cfg_yaml, collector=_Collector()):
        with pytest.raises(AssertionError):
            debug_api.transformer_engine.inspect_tensor(
                "wl",
                tensor_name="weight",
                iteration=1,
                tp_group=None,
                tensor=None,
                quantizer=None,
                rowwise_quantized_tensor=None,
                columnwise_quantized_tensor=None,
            )
        # FP8 tensor passed as high precision tensor is rejected
        ft = _make_cpu_float8_tensor(shape=(2, 4))
        with pytest.raises(AssertionError):
            debug_api.transformer_engine.inspect_tensor(
                "wl",
                tensor_name="weight",
                iteration=1,
                tp_group=None,
                tensor=ft,
                quantizer=None,
                rowwise_quantized_tensor=ft,
                columnwise_quantized_tensor=ft,
            )
        # uint8 tensor rejected as well
        with pytest.raises(AssertionError):
            debug_api.transformer_engine.inspect_tensor(
                "wl",
                tensor_name="weight",
                iteration=1,
                tp_group=None,
                tensor=torch.zeros(2, 2, dtype=torch.uint8),
                quantizer=None,
                rowwise_quantized_tensor=None,
                columnwise_quantized_tensor=None,
            )


# ===========================================================================
# LogFp8TensorStats (log_fp8_tensor_stats.py)
# ===========================================================================


FP8_STATS_CFG = """
cfg:
  enabled: True
  layers:
    layer_name_regex_pattern: .*
  transformer_engine:
    LogFp8TensorStats:
      enabled: True
      tensors: [weight]
      stats: [underflows%, scale_inv_min, scale_inv_max, mse]
      freq: 1
"""


def test_log_fp8_tensor_stats_stat_validation(monkeypatch, nvfp4_rht_safe):
    with debug_session("", collector=_Collector()):
        from transformer_engine.debug.features.log_fp8_tensor_stats import (
            LogFp8TensorStats,
            _get_new_quantizer,
            _get_recipe_name,
        )
        from transformer_engine.pytorch.tensor.float8_tensor import (
            Float8Quantizer,
            Float8CurrentScalingQuantizer,
        )
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
        from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

        feat = LogFp8TensorStats()
        # recipe extraction
        assert feat.get_recipe_from_stat("mxfp8_underflows%_columnwise", "fp8_delayed_scaling") == (
            "mxfp8",
            True,
        )
        assert feat.get_recipe_from_stat("underflows%", "fp8_current_scaling") == (
            "fp8_current_scaling",
            False,
        )
        assert feat.get_recipe_from_stat("underflows%", "") == ("", False)

        # stat with no recipe and empty current recipe -> ValueError
        with pytest.raises(ValueError):
            feat.check_if_stat_is_supported("underflows%", "", True)
        # unsupported recipe name
        with pytest.raises(ValueError):
            feat.check_if_stat_is_supported("bogus_underflows%", "fp8_delayed_scaling", True)
        # nvfp4 prefix rejected in LogFp8TensorStats
        with pytest.raises(ValueError):
            feat.check_if_stat_is_supported("nvfp4_mse", "fp8_delayed_scaling", True)
        # high precision tensor required for underflows%/mse/overflows%
        with pytest.raises(ValueError):
            feat.check_if_stat_is_supported("underflows%", "fp8_delayed_scaling", False)
        assert (
            feat.check_if_stat_is_supported("scale_inv_min", "fp8_delayed_scaling", False) is True
        )
        # columnwise unsupported for delayed and current scaling
        with pytest.raises(ValueError):
            feat.check_if_stat_is_supported(
                "fp8_delayed_scaling_scale_inv_min_columnwise", "fp8_delayed_scaling", True
            )
        with pytest.raises(ValueError):
            feat.check_if_stat_is_supported(
                "fp8_current_scaling_mse_columnwise", "fp8_current_scaling", True
            )
        # overflows% allowed for delayed scaling
        assert (
            feat.check_if_stat_is_supported(
                "fp8_delayed_scaling_overflows%", "fp8_delayed_scaling", True
            )
            is True
        )
        # block scaling requires Hopper (cap >= 9)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 0))
        with pytest.raises(ValueError):
            feat.check_if_stat_is_supported("fp8_block_scaling_mse", "fp8_block_scaling", True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
        assert (
            feat.check_if_stat_is_supported("fp8_block_scaling_mse", "fp8_block_scaling", True)
            is True
        )
        # mxfp8 requires Blackwell (cap >= 10)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
        with pytest.raises(ValueError):
            feat.check_if_stat_is_supported("mxfp8_underflows%", "mxfp8", True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 0))
        assert feat.check_if_stat_is_supported("mxfp8_underflows%", "mxfp8", True) is True
        assert (
            feat.check_if_stat_is_supported("mxfp8_scale_inv_min_columnwise", "mxfp8", True) is True
        )
        # unsupported stat name
        with pytest.raises(ValueError):
            feat.check_if_stat_is_supported("mxfp8_not_a_stat", "mxfp8", True)

        # _get_recipe_name for each quantizer type
        assert _get_recipe_name(None) == ""
        assert (
            _get_recipe_name(Float8Quantizer(torch.ones(1), torch.ones(1), DType.kFloat8E4M3))
            == "fp8_delayed_scaling"
        )
        assert (
            _get_recipe_name(Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device="cuda"))
            == "fp8_current_scaling"
        )
        assert _get_recipe_name(MXFP8Quantizer(DType.kFloat8E4M3)) == "mxfp8"
        assert (
            _get_recipe_name(Float8BlockQuantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True))
            == "fp8_block_scaling"
        )
        assert _get_recipe_name(NVFP4Quantizer()) == "nvfp4"
        with pytest.raises(ValueError):
            _get_recipe_name(object())

        # _get_new_quantizer constructors
        q_blk = _get_new_quantizer("fp8_block_scaling", DType.kFloat8E4M3)
        assert isinstance(q_blk, Float8BlockQuantizer)
        q_cur = _get_new_quantizer("fp8_current_scaling", DType.kFloat8E4M3)
        assert isinstance(q_cur, Float8CurrentScalingQuantizer)
        assert q_cur.rowwise_usage and q_cur.columnwise_usage
        q_mx = _get_new_quantizer("mxfp8", DType.kFloat8E4M3)
        assert isinstance(q_mx, MXFP8Quantizer)
        with pytest.raises(ValueError):
            _get_new_quantizer("fp8_delayed_scaling", DType.kFloat8E4M3)
        with pytest.raises(ValueError):
            _get_new_quantizer("unknown", DType.kFloat8E4M3)


def test_log_fp8_update_aux_dict_and_inspect_tensor(monkeypatch):
    coll = _Collector()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (9, 0))
    with debug_session(FP8_STATS_CFG, collector=coll):
        from transformer_engine.debug.features.log_fp8_tensor_stats import LogFp8TensorStats

        feat = LogFp8TensorStats()
        # enabled schedule
        en, nxt = feat.inspect_tensor_enabled({}, "lay", tensor_name="weight", iteration=0)
        assert en is True and nxt == 1
        assert STATS_BUFFERS.layers_to_next_iter["lay"] == 1

        x = torch.tensor([[1.0, 0.0, 2.0, 3.0]], dtype=torch.float32)
        ft = _make_cpu_float8_tensor(
            shape=(1, 4),
            scale=0.5,
            transpose=True,
            data=torch.tensor([[0, 0, 0x38, 0x40]], dtype=torch.uint8),
        )
        from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

        quantizer = Float8Quantizer(torch.ones(1), torch.ones(1), DType.kFloat8E4M3)

        # what-if path: isolate _get_new_quantizer (kernel-backed) with a CPU float8 tensor factory
        def _fake_new(recipe_name, fp8_dtype):
            def _q(t):
                return ft

            return _q

        monkeypatch.setattr(
            "transformer_engine.debug.features.log_fp8_tensor_stats._get_new_quantizer",
            _fake_new,
        )
        # inspect via public api; recipe_name derived from Float8Quantizer = fp8_delayed_scaling
        config = {
            "stats": [
                "underflows%",
                "scale_inv_min",
                "scale_inv_max",
                "mse",
                "fp8_block_scaling_scale_inv_min",
            ],
            "start_end_list": [[0, 5]],
            "freq": 1,
        }
        res = feat.inspect_tensor(
            config,
            layer_name="layerA",
            tensor_name="weight",
            iteration=0,
            tp_group=None,
            tensor=x,
            rowwise_quantized_tensor=ft,
            columnwise_quantized_tensor=ft,
            quantizer=quantizer,
            tp_size=1,
        )
        assert res is None
        out = STATS_BUFFERS.log_stats()
        # key layer/tensor/stat/iter; stat names are strings
        keys = {(k[0], k[1], k[3]): v for k, v in out.items()}
        assert ("layerA", "weight", 0) in keys
        stat_vals = {k[2]: v for k, v in out.items() if k[0] == "layerA"}
        # x non-zero = 3; fp8 data has 2 non-zero bytes (cols 2,3) -> (3-2)/3*100
        # 3 non-zero elements in x, 2 non-zero bytes in fp8 data -> 1/4 * 100
        assert stat_vals["underflows%"].item() == pytest.approx(25.0)
        assert stat_vals["scale_inv_min"].item() == pytest.approx(0.5)
        assert stat_vals["scale_inv_max"].item() == pytest.approx(0.5)
        assert stat_vals["fp8_block_scaling_scale_inv_min"].item() == pytest.approx(0.5)
        # mse: independent computation dequantize() = reinterpret uint8 as e4m3 * 0.5
        with torch.no_grad():
            deq = ft.dequantize()
        expected_mse = torch.mean((x - deq) ** 2).item()
        assert stat_vals["mse"].item() == pytest.approx(expected_mse, rel=1e-4, abs=1e-6)

        # quantizer None -> warn skip
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert (
                feat.inspect_tensor(
                    {"stats": []},
                    layer_name="layerA",
                    tensor_name="weight",
                    iteration=1,
                    tp_group=None,
                    tensor=x,
                    rowwise_quantized_tensor=ft,
                    columnwise_quantized_tensor=ft,
                    quantizer=None,
                )
                is None
            )
            assert any("high precision" in str(m.message) for m in w)
        # quantized_tensor not QuantizedTensor -> warn skip
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sentinel = object()
            assert (
                feat.inspect_tensor(
                    {"stats": []},
                    layer_name="layerA",
                    tensor_name="weight",
                    iteration=1,
                    tp_group=None,
                    tensor=x,
                    rowwise_quantized_tensor=sentinel,
                    columnwise_quantized_tensor=sentinel,
                    quantizer=quantizer,
                )
                is None
            )
            assert any("incompatible precision" in str(m.message) for m in w)
        # unsupported stat propagates ValueError
        with pytest.raises(ValueError):
            feat.inspect_tensor(
                {"stats": ["not_a_stat"]},
                layer_name="layerA",
                tensor_name="weight",
                iteration=1,
                tp_group=None,
                tensor=x,
                rowwise_quantized_tensor=ft,
                columnwise_quantized_tensor=ft,
                quantizer=quantizer,
            )

        # update_aux_dict with matching recipe and columnwise / rowwise stat
        # monkeypatch update_usage to track calls on the real object? use real Float8Tensor; it has
        # transpose available so update_usage(columnwise_usage=True) doesn't invoke tex.
        q = Float8Quantizer(torch.ones(1), torch.ones(1), DType.kFloat8E4M3)
        with feat.update_aux_dict(
            {}, "fp8_delayed_scaling", ft, q, x, [("fp8_delayed_scaling", True)]
        ) as aux:
            assert aux[""] is ft
            assert aux["fp8_delayed_scaling"] is ft
        with feat.update_aux_dict(
            {}, "fp8_delayed_scaling", ft, q, x, [("fp8_delayed_scaling", False)]
        ) as aux:
            assert aux["fp8_delayed_scaling"] is ft
        # what-if recipe differs -> fake quantizer invoked
        with feat.update_aux_dict({}, "fp8_delayed_scaling", ft, q, x, [("mxfp8", False)]) as aux:
            assert "mxfp8" in aux
            assert aux["mxfp8"] is ft
        # non-QuantizedTensor quantized_tensor matching recipe: skips update_usage
        with feat.update_aux_dict(
            {}, "fp8_delayed_scaling", object(), q, x, [("fp8_delayed_scaling", False)]
        ) as aux:
            assert aux["fp8_delayed_scaling"] is not None


def test_log_fp8_inspect_tensor_via_api(monkeypatch):
    coll = _Collector()
    with debug_session(FP8_STATS_CFG, collector=coll):
        from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer

        x = torch.tensor([[1.0, 0.0, 2.0, 3.0]], dtype=torch.float32)
        ft = _make_cpu_float8_tensor(
            shape=(1, 4),
            scale=0.5,
            data=torch.tensor([[0, 0, 0x38, 0x40]], dtype=torch.uint8),
        )
        quantizer = Float8Quantizer(torch.ones(1), torch.ones(1), DType.kFloat8E4M3)
        # LogFp8TensorStats api is inspect_tensor (single-feature routed)
        debug_api.transformer_engine.inspect_tensor(
            "layerB",
            tensor_name="weight",
            iteration=0,
            tp_group=None,
            tensor=x,
            rowwise_quantized_tensor=ft,
            columnwise_quantized_tensor=ft,
            quantizer=quantizer,
        )
        debug_api.step()
        vals = {n: v for n, v, _ in coll.scalars}
        assert "layerB_weight_underflows%" in vals
        assert "layerB_weight_scale_inv_min" in vals
        assert "layerB_weight_mse" in vals
        assert vals["layerB_weight_scale_inv_min"] == pytest.approx(0.5)


# ===========================================================================
# LogNvfp4TensorStats (log_nvfp4_tensor_stats.py)
# ===========================================================================


NVFP4_STATS_CFG = """
cfg:
  enabled: True
  layers:
    layer_name_regex_pattern: .*
  transformer_engine:
    LogNvfp4TensorStats:
      enabled: True
      tensors: [gradient]
      stats: [underflows%, mse]
      freq: 1
"""


def test_log_nvfp4_tensor_stats_feature(monkeypatch, nvfp4_rht_safe):
    from transformer_engine.pytorch.tensor.storage import nvfp4_tensor_storage as nv_storage_mod

    coll = _Collector()
    with debug_session(NVFP4_STATS_CFG, collector=coll):
        from transformer_engine.debug.features.log_nvfp4_tensor_stats import LogNvfp4TensorStats
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

        feat = LogNvfp4TensorStats()
        assert feat.check_if_stat_is_supported("underflows%") is True
        assert feat.check_if_stat_is_supported("mse") is True
        with pytest.raises(ValueError):
            feat.check_if_stat_is_supported("bogus")
        assert feat.get_stat_with_prefix("mse") == "nvfp4_mse"

        en, nxt = feat.inspect_tensor_enabled({}, "lay", tensor_name="gradient", iteration=0)
        assert en is True and nxt == 1
        assert STATS_BUFFERS.layers_to_next_iter["lay"] == 1

        nvt = _make_nvfp4_tensor(shape=(4, 16))
        nq = NVFP4Quantizer()
        x = torch.zeros(4, 16, dtype=torch.float32)
        x[0, 0] = 1.0  # one non-zero -> underflows% from packed data
        # packed rowwise data all 0x22 -> every nibble = 2 (nonzero), so nonzero count = 32
        # monkeypatch the tex-backed dequantize to a known tensor (4, 16)
        deq_expected = torch.full((4, 16), 2.0)
        monkeypatch.setattr(
            nv_storage_mod._FromNVFP4Func,
            "forward",
            staticmethod(lambda ctx, t, dt: deq_expected.to(dt)),
        )
        config = {"stats": ["underflows%", "mse"], "start_end_list": [[0, 5]], "freq": 1}
        feat.inspect_tensor(
            config,
            layer_name="nlayer",
            tensor_name="gradient",
            iteration=0,
            tp_group=None,
            tensor=x,
            rowwise_quantized_tensor=nvt,
            columnwise_quantized_tensor=nvt,
            quantizer=nq,
            tp_size=1,
        )
        out = STATS_BUFFERS.log_stats()
        stat_vals = {k[2]: v for k, v in out.items() if k[0] == "nlayer"}
        assert "nvfp4_underflows%" in stat_vals
        assert "nvfp4_mse" in stat_vals
        # packed data: 4x8 bytes = 64 nibbles, all nonzero; x.count_nonzero()=1
        assert stat_vals["nvfp4_underflows%"].item() == pytest.approx((1 - 64) / 64 * 100)
        assert stat_vals["nvfp4_mse"].item() == pytest.approx(
            torch.mean((x - deq_expected) ** 2).item(), rel=1e-4
        )

        # warn branches
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            feat.inspect_tensor(
                {"stats": []},
                layer_name="nlayer",
                tensor_name="gradient",
                iteration=1,
                tp_group=None,
                tensor=x,
                rowwise_quantized_tensor=nvt,
                columnwise_quantized_tensor=nvt,
                quantizer=None,
            )
            assert any("high precision" in str(m.message) for m in w)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            feat.inspect_tensor(
                {"stats": []},
                layer_name="nlayer",
                tensor_name="gradient",
                iteration=1,
                tp_group=None,
                tensor=x,
                rowwise_quantized_tensor=nvt,
                columnwise_quantized_tensor=nvt,
                quantizer=object(),
            )
            assert any("incompatible precision" in str(m.message) for m in w)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            sentinel = object()
            feat.inspect_tensor(
                {"stats": []},
                layer_name="nlayer",
                tensor_name="gradient",
                iteration=1,
                tp_group=None,
                tensor=x,
                rowwise_quantized_tensor=sentinel,
                columnwise_quantized_tensor=sentinel,
                quantizer=nq,
            )
            assert any("incompatible precision" in str(m.message) for m in w)
        with pytest.raises(ValueError):
            feat.inspect_tensor(
                {"stats": ["bogus"]},
                layer_name="nlayer",
                tensor_name="gradient",
                iteration=1,
                tp_group=None,
                tensor=x,
                rowwise_quantized_tensor=nvt,
                columnwise_quantized_tensor=nvt,
                quantizer=nq,
            )
        with feat.update_aux_dict({}, nvt, nq, x) as aux:
            assert aux["nvfp4"] is nvt
            assert aux["original_tensor"] is x


# ===========================================================================
# DumpTensors (dump_tensors.py)
# ===========================================================================


def test_dump_tensors_feature_direct_and_files(tmp_path):
    from transformer_engine.debug.features.dump_tensors import DumpTensors, TensorLogger

    TensorLogger._instance = None
    TensorLogger._initialized = False
    coll = _Collector()
    with debug_session("", collector=coll) as (session_dir, _):
        feat = DumpTensors()
        # enabled schedule
        en, nxt = feat.inspect_tensor_enabled({}, "lay", tensor_name="activation", iteration=0)
        assert en is True and nxt == 1
        en, nxt = feat.inspect_tensor_enabled(
            {"freq": 2, "start_step": 1}, "lay", tensor_name="activation", iteration=0
        )
        assert en is False and nxt == 2

        x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        # both quantized tensors provided but different -> ValueError
        a, b = torch.zeros(2), torch.ones(2)
        with pytest.raises(ValueError):
            feat.inspect_tensor(
                {"high_precision_tensor": True},
                layer_name="l",
                tensor_name="activation",
                iteration=0,
                tp_group=None,
                tensor=x,
                rowwise_quantized_tensor=a,
                columnwise_quantized_tensor=b,
            )
        # neither flag -> no file
        feat.inspect_tensor(
            {}, layer_name="l", tensor_name="activation", iteration=0, tp_group=None, tensor=x
        )
        dump_root = os.path.join(session_dir, "tensor_dumps", "rank_0")
        assert not os.path.exists(dump_root)
        # hp only
        feat.inspect_tensor(
            {"high_precision_tensor": True},
            layer_name="l",
            tensor_name="activation",
            iteration=3,
            tp_group=None,
            tensor=x,
        )
        path = os.path.join(dump_root, "iter_000003", "l_activation.pt")
        assert os.path.isfile(path)
        data = torch.load(path, weights_only=False)
        assert set(data.keys()) == {"high_precision"}
        torch.testing.assert_close(data["high_precision"], x)
        # dumping again overwrites and logs
        feat.inspect_tensor(
            {"high_precision_tensor": True},
            layer_name="l",
            tensor_name="activation",
            iteration=3,
            tp_group=None,
            tensor=x * 2,
        )
        data2 = torch.load(path, weights_only=False)
        torch.testing.assert_close(data2["high_precision"], x * 2)
        # overwrite message goes to the inspect file logger; verify via log file content
        log_file = os.path.join(
            session_dir, "nvdlfw_inspect_logs", "nvdlfw_inspect_globalrank-0.log"
        )
        with open(log_file) as fh:
            assert "Overwriting existing dump file" in fh.read()
        # quantized only (columnwise only accepted)
        ft = _make_cpu_float8_tensor(shape=(2, 3))
        feat.inspect_tensor(
            {"quantized_tensor": True},
            layer_name="a/b.c",
            tensor_name="weight",
            iteration=0,
            tp_group=None,
            tensor=None,
            columnwise_quantized_tensor=ft,
        )
        qpath = os.path.join(dump_root, "iter_000000", "a_b_c_weight.pt")
        assert os.path.isfile(qpath)
        qdata = torch.load(qpath, weights_only=False)
        assert set(qdata.keys()) == {"quantized"}
        # hp flag true but tensor None -> skipped; quant true but tensor None -> skipped; nothing written
        feat.inspect_tensor(
            {"high_precision_tensor": True, "quantized_tensor": True},
            layer_name="empty",
            tensor_name="activation",
            iteration=0,
            tp_group=None,
            tensor=None,
            rowwise_quantized_tensor=None,
            columnwise_quantized_tensor=None,
        )
        assert not os.path.exists(os.path.join(dump_root, "iter_000000", "empty_activation.pt"))
        # sanitize_name replaces special chars
        assert TensorLogger._sanitize_name('a/b\\c:d*e?f"g<h>i|j k.l') == "a_b_c_d_e_f_g_h_i_j_k_l"
        # TensorLogger.ensure_initialized switches when root log dir changes
        new_dir = str(tmp_path)
        TensorLogger().ensure_initialized(new_dir)
        expected = os.path.join(new_dir, "tensor_dumps", "rank_0")
        assert TensorLogger().root_dir == expected
        assert os.path.isdir(expected)
        # save_tensor raises when uninitialized
        old_root = TensorLogger().root_dir
        TensorLogger().root_dir = None
        with pytest.raises(RuntimeError):
            TensorLogger().save_tensor(x, "l", "t", 0)
        TensorLogger().root_dir = old_root
        # direct _expected_root_dir without distributed -> rank_0
        assert TensorLogger()._expected_root_dir("/tmp/x") == os.path.join(
            "/tmp/x", "tensor_dumps", "rank_0"
        )


def test_dump_tensors_via_api_and_log_directory(tmp_path):
    from transformer_engine.debug.features.dump_tensors import TensorLogger

    TensorLogger._instance = None
    TensorLogger._initialized = False
    cfg = """
cfg:
  enabled: True
  layers:
    layer_name_regex_pattern: .*
  transformer_engine:
    DumpTensors:
      enabled: True
      tensors_struct:
        - tensor: activation
          high_precision_tensor: True
          quantized_tensor: True
          freq: 1
"""
    coll = _Collector()
    with debug_session(cfg, collector=coll) as (session_dir, _):
        x = torch.randn(2, 4)
        ft = _make_cpu_float8_tensor(shape=(2, 4))
        debug_api.transformer_engine.inspect_tensor(
            "dlayer",
            tensor_name="activation",
            iteration=2,
            tp_group=None,
            tensor=x,
            quantizer=None,
            rowwise_quantized_tensor=ft,
            columnwise_quantized_tensor=ft,
        )
        path = os.path.join(
            session_dir, "tensor_dumps", "rank_0", "iter_000002", "dlayer_activation.pt"
        )
        assert os.path.isfile(path)
        data = torch.load(path, weights_only=False)
        assert "high_precision" in data and "quantized" in data
        torch.testing.assert_close(data["high_precision"], x)
        debug_api.step()


# ===========================================================================
# FakeQuant / PerTensorScaling (need tex.quantize kernel)
# ===========================================================================


@requires_tex_quantize
def test_fake_quant_feature_and_helper():
    from transformer_engine.debug.features.fake_quant import FakeQuant, fake_quantize
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor

    dev = te_device_type()
    with debug_session("", collector=_Collector()):
        feat = FakeQuant()
        assert feat.fp8_gemm_enabled({}, "l", gemm="fprop", iteration=0) == (False, None)
        assert feat.modify_tensor_enabled(
            {}, "l", tensor_name="activation", gemm="fprop", iteration=2
        ) == (True, 3)
        assert feat._supported_formats() == ["FP8E4M3", "FP8E5M2", "MXFP8E4M3", "MXFP8E5M2"]

        x = torch.randn(32, 64, device=dev, dtype=torch.bfloat16)
        for fmt in ("FP8E4M3", "FP8E5M2"):
            q = fake_quantize(x, fmt)
            assert q.shape == x.shape and q.dtype == x.dtype
        # defect: fake_quantize passes the format string directly to MXFP8Quantizer,
        # whose DType.cast expects an enum/int -> ValueError.
        for fmt in ("MXFP8E4M3", "MXFP8E5M2"):
            with pytest.raises(ValueError):
                fake_quantize(x, fmt)
        # out parameter returns None and fills out
        out = torch.empty_like(x)
        assert fake_quantize(x, "FP8E4M3", out=out) is None
        assert torch.equal(out, fake_quantize(x, "FP8E4M3"))
        # validation
        with pytest.raises(AssertionError):
            fake_quantize(x.to(torch.int32), "FP8E4M3")
        with pytest.raises(AssertionError):
            fake_quantize(x.cpu(), "FP8E4M3")  # wrong device
        with pytest.raises(AssertionError):
            fake_quantize(x, "FP8E3M4")

        # modify_tensor validation and execution
        base_cfg = {"gemm": "fprop", "tensor": "activation", "quant_format": "FP8E4M3"}
        q = feat.modify_tensor(
            base_cfg,
            "l",
            gemm="fprop",
            tensor_name="activation",
            tensor=x,
            iteration=0,
            default_quantizer=None,
        )
        assert isinstance(q, torch.Tensor) and q.shape == x.shape
        # dtype conversion applied
        q_bf = feat.modify_tensor(
            base_cfg,
            "l",
            gemm="fprop",
            tensor_name="activation",
            tensor=x,
            iteration=0,
            default_quantizer=None,
            dtype=torch.float32,
        )
        assert q_bf.dtype == torch.float32
        # unexpected key
        with pytest.raises(ValueError):
            feat.modify_tensor(
                {**base_cfg, "bogus": 1},
                "l",
                gemm="fprop",
                tensor_name="activation",
                tensor=x,
                iteration=0,
                default_quantizer=None,
            )
        # missing quant_format
        with pytest.raises(ValueError):
            feat.modify_tensor(
                {"gemm": "fprop"},
                "l",
                gemm="fprop",
                tensor_name="activation",
                tensor=x,
                iteration=0,
                default_quantizer=None,
            )
        # unsupported format
        with pytest.raises(ValueError):
            feat.modify_tensor(
                {**base_cfg, "quant_format": "FP4"},
                "l",
                gemm="fprop",
                tensor_name="activation",
                tensor=x,
                iteration=0,
                default_quantizer=None,
            )
        # out param
        out2 = torch.empty_like(x)
        r = feat.modify_tensor(
            base_cfg,
            "l",
            gemm="fprop",
            tensor_name="activation",
            tensor=x,
            iteration=0,
            default_quantizer=None,
            out=out2,
        )
        assert r is None
        assert torch.equal(out2, fake_quantize(x, "FP8E4M3"))


@requires_tex_quantize
def test_per_tensor_scaling_feature_and_helper():
    from transformer_engine.debug.features.per_tensor_scaling import (
        PerTensorScaling,
        per_tensor_cast,
    )
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Quantizer, Float8Tensor

    dev = te_device_type()
    with debug_session("", collector=_Collector()):
        feat = PerTensorScaling()
        # PerTensorScaling exposes the API under the legacy name fp8_gemm
        assert feat.fp8_gemm({}, "l", gemm="fprop", iteration=0) == (False, None)
        assert feat.modify_tensor_enabled(
            {}, "l", tensor_name="weight", gemm="dgrad", iteration=1
        ) == (True, 2)

        x = torch.randn(32, 32, device=dev, dtype=torch.bfloat16)
        q_e4 = per_tensor_cast(x, DType.kFloat8E4M3)
        assert isinstance(q_e4, Float8Tensor)
        q_e5 = per_tensor_cast(x, DType.kFloat8E5M2)
        assert q_e5._fp8_dtype == DType.kFloat8E5M2
        # out parameter -> None, fills out
        out = per_tensor_cast(x, DType.kFloat8E4M3)
        r = per_tensor_cast(x, DType.kFloat8E4M3, out=out)
        assert r is None
        # contiguous conversion path
        xt = x.t()
        assert per_tensor_cast(xt, DType.kFloat8E4M3) is not None
        # validation
        with pytest.raises(AssertionError):
            per_tensor_cast(x.to(torch.int32), DType.kFloat8E4M3)
        with pytest.raises(AssertionError):
            per_tensor_cast(x.cpu(), DType.kFloat8E4M3)
        with pytest.raises(AssertionError):
            per_tensor_cast(x, DType.kFloat16)

        dq = Float8Quantizer(
            torch.ones(1, device=dev), torch.ones(1, device=dev), DType.kFloat8E4M3
        )
        q = feat.modify_tensor(
            {"gemm": "dgrad", "tensor": "weight"},
            "l",
            gemm="dgrad",
            tensor_name="weight",
            tensor=x,
            iteration=0,
            default_quantizer=dq,
        )
        assert isinstance(q, Float8Tensor)
        with pytest.raises(ValueError):
            feat.modify_tensor(
                {"gemm": "dgrad", "tensor": "weight", "extra": 1},
                "l",
                gemm="dgrad",
                tensor_name="weight",
                tensor=x,
                iteration=0,
                default_quantizer=dq,
            )
        with pytest.raises(AssertionError):
            feat.modify_tensor(
                {"gemm": "dgrad", "tensor": "weight"},
                "l",
                gemm="dgrad",
                tensor_name="weight",
                tensor=x,
                iteration=0,
                default_quantizer=None,
            )


# ===========================================================================
# DebugQuantizer / DebugQuantizedTensor (debug/pytorch/debug_quantization.py)
# ===========================================================================


def _cpu_quantizer_with_fixed_output(quant_tensor):
    """Real Quantizer whose quantize_impl returns a given CPU float8 tensor.

    The returned tensor is produced by a CPU Float8TensorStorage; only the
    hardware quantize kernel is replaced so the debug wrapper runs everywhere.
    """
    from transformer_engine.pytorch.quantized_tensor import Quantizer

    class _FixedQuantizer(Quantizer):
        def __init__(self, rowwise=True, columnwise=True):
            super().__init__(rowwise=rowwise, columnwise=columnwise)
            self.dtype = DType.kFloat8E4M3
            self.updated = 0

        def copy(self):
            return _FixedQuantizer(self.rowwise_usage, self.columnwise_usage)

        def quantize_impl(self, tensor):
            return quant_tensor

        def update_quantized(self, src, dst, *, noop_flag=None):
            self.updated += 1
            return dst

        def make_empty(
            self, shape, *, dtype=torch.float32, device=None, requires_grad=False, pin_memory=False
        ):
            return ("empty", tuple(shape), dtype)

    return _FixedQuantizer()


def test_debug_quantizer_plans_and_output_tensor():
    cfg = """
cfg:
  enabled: True
  layers:
    layer_name_regex_pattern: .*
  transformer_engine:
    TestDummyFeature:
      enabled: True
      tensors: [activation, weight, gradient, output, wgrad, dgrad]
      gemms: [fprop, dgrad, wgrad]
"""
    with debug_session(cfg, collector=_Collector()):
        from transformer_engine.debug.pytorch.debug_quantization import DebugQuantizer

        ft = _make_cpu_float8_tensor()
        parent = _cpu_quantizer_with_fixed_output(ft)
        dq = DebugQuantizer("layer", "activation", parent, None, 1)
        assert dq.layer_name == "layer" and dq.tensor_name == "activation"
        assert dq.parent_quantizer is parent
        assert parent.internal is False
        assert parent.optimize_for_gemm is False
        assert dq.rowwise_gemm_name == "fprop"
        assert dq.columnwise_gemm_name == "wgrad"
        assert dq.output_tensor is False
        assert dq.inspect_tensor_enabled is True
        # with a parent quantizer and fp8_gemm_enabled defaulting to True,
        # both plans use the parent quantizer.
        assert dq.rowwise_tensor_plan == "Quantize"
        assert dq.columnwise_tensor_plan == "Quantize"
        assert dq.next_debug_iter == 1
        assert dq.any_feature_enabled() is True
        assert dq.get_next_debug_iter() == 1
        assert dq._get_compatible_recipe() is None
        assert dq.supports_only_rowwise_all_gather() is False
        # usage propagation toggles parent usage flags
        dq.set_usage(rowwise=False, columnwise=True)
        assert dq.rowwise_usage is False and dq.columnwise_usage is True
        assert parent.rowwise_usage is False and parent.columnwise_usage is True
        # calibrate not supported
        with pytest.raises(RuntimeError):
            dq.calibrate(torch.zeros(2))

        # no parent -> High Precision plans
        dq_hp = DebugQuantizer("layer", "activation", None, None, 1)
        assert dq_hp.rowwise_tensor_plan == "High Precision"
        assert dq_hp.columnwise_tensor_plan == "High Precision"
        assert dq_hp.any_feature_enabled() is True  # inspect enabled by dummy feature

        # Output tensor quantizer (output/wgrad/dgrad)
        for tensor_name in ("output", "wgrad", "dgrad"):
            oq = DebugQuantizer("layer", tensor_name, None, None, 1)
            assert oq.output_tensor is True
            assert oq.rowwise_tensor_plan == "High Precision"
            out = torch.zeros(2, 3)
            res = oq.process_gemm_output(out)
            assert res is out
            assert oq.any_feature_enabled() is True

    cfg_off = """
cfg:
  enabled: True
  layers:
    layer_name_regex_pattern: .*
  transformer_engine:
    TestDummyFeature:
      enabled: True
      tensors: [output]
      gemms: [fprop]
      inspect_only_once: True
"""
    with debug_session(cfg_off, collector=_Collector()):
        from transformer_engine.debug.pytorch.debug_quantization import DebugQuantizer

        oq = DebugQuantizer("layer", "output", None, None, 1)
        assert oq.inspect_tensor_enabled is False
        assert oq.any_feature_enabled() is False
        assert oq.get_next_debug_iter() is None
        t = torch.ones(2)
        assert oq.process_gemm_output(t) is t


def test_debug_quantizer_quantize_and_plans_without_features():
    with debug_session("", collector=_Collector()):
        from transformer_engine.debug.pytorch.debug_quantization import (
            DebugQuantizer,
            DebugQuantizedTensor,
        )

        # Empty config: all APIs take default implementations.
        # parent None -> High Precision
        dq_hp = DebugQuantizer("layer", "activation", None, None, 1)
        assert dq_hp.rowwise_tensor_plan == "High Precision"
        assert dq_hp.columnwise_tensor_plan == "High Precision"
        assert dq_hp.inspect_tensor_enabled is False
        assert dq_hp.any_feature_enabled() is False
        # next_debug_iter stays None when all calls return (False, None)
        assert dq_hp.next_debug_iter is None
        assert dq_hp.get_next_debug_iter() is None

        x = torch.randn(2, 4)
        res = dq_hp.quantize(x)
        assert isinstance(res, DebugQuantizedTensor)
        # dtype=None -> tensor.to(None) returns the same object for both slots
        assert res.rowwise_gemm_tensor is res.columnwise_gemm_tensor
        torch.testing.assert_close(res.rowwise_gemm_tensor, x)
        # out != None calls update_quantized(tensor, self); dst=self lacks quantized
        # tensor attributes -> AttributeError (current contract of the method).
        with pytest.raises(AttributeError):
            dq_hp.quantize(x, out=object())
        # dtype conversion in High Precision plan
        res_bf = dq_hp.quantize(x, dtype=torch.bfloat16)
        assert res_bf.rowwise_gemm_tensor.dtype == torch.bfloat16

        # parent present -> STANDARD_QUANTIZE
        ft = _make_cpu_float8_tensor(shape=(2, 4))
        parent = _cpu_quantizer_with_fixed_output(ft)
        parent.set_usage(rowwise=False, columnwise=True)
        dq_q = DebugQuantizer("layer", "activation", parent, None, 1)
        assert dq_q.rowwise_tensor_plan == "Quantize"
        assert dq_q.columnwise_tensor_plan == "Quantize"
        # any_feature_enabled: no inspect/modify and both plans Quantize -> False
        assert dq_q.any_feature_enabled() is False
        out = dq_q.quantize(torch.randn(2, 4))
        # parent usage is updated to match the requested plans
        assert parent.rowwise_usage is True and parent.columnwise_usage is True
        assert out.rowwise_gemm_tensor is ft
        assert out.columnwise_gemm_tensor is ft
        assert out.quantizer is dq_q
        assert out.size() == torch.Size([2, 4])
        assert out.get_tensor(False) is ft
        assert out.get_tensor(True) is ft

        # DebugQuantizedTensor save / restore
        dt = out
        tl, obj = dt.prepare_for_saving()
        assert obj is dt
        assert len(tl) == 1 and tl[0] is ft
        rest = dt.restore_from_saved(tl)
        assert rest == []
        assert dt.rowwise_gemm_tensor is ft
        assert dt.columnwise_gemm_tensor is ft

        row = _make_cpu_float8_tensor(shape=(2, 4))
        col = _make_cpu_float8_tensor(shape=(4, 2), transpose=True)
        dt2 = DebugQuantizedTensor(row, col, dq_q, layer_name="l", tensor_name="a")
        tl2, obj2 = dt2.prepare_for_saving()
        assert obj2 is dt2
        assert len(tl2) == 2 and tl2[0] is row and tl2[1] is col
        dt2.restore_from_saved(tl2)
        assert dt2.rowwise_gemm_tensor is row
        assert dt2.columnwise_gemm_tensor is col

        # update_usage bookkeeping: distinct objects delete requested side.
        # Recording stubs avoid device fp8_transpose kernels absent on vendors.
        rq, cq = _recording_qtensor("row"), _recording_qtensor("col")
        dt2u = DebugQuantizedTensor(rq, cq, dq_q)
        dt2u.update_usage(rowwise_usage=False)
        assert dt2u.rowwise_gemm_tensor is None
        assert dt2u.columnwise_gemm_tensor is cq
        # the deleted side is cleared before forwarding, so only the kept side is updated
        assert rq.usage_calls == []
        assert cq.usage_calls == [(False, None)]
        with pytest.raises(RuntimeError):
            dt2u.update_usage(rowwise_usage=True)
        rq3, cq3 = _recording_qtensor("row"), _recording_qtensor("col")
        dt3 = DebugQuantizedTensor(rq3, cq3, dq_q)
        dt3.update_usage(columnwise_usage=False)
        assert dt3.columnwise_gemm_tensor is None
        with pytest.raises(RuntimeError):
            dt3.update_usage(columnwise_usage=True)
        # same object: no deletion, update_usage forwarded once
        rq_same = _recording_qtensor("same")
        same = DebugQuantizedTensor(rq_same, rq_same, dq_q)
        same.update_usage(rowwise_usage=True, columnwise_usage=True)
        assert same.rowwise_gemm_tensor is rq_same
        # both branches forward to the shared tensor
        assert rq_same.usage_calls == [(True, True), (True, True)]

        # device property
        assert row.device.type == "cpu"
        assert DebugQuantizedTensor(None, col, dq_q).device.type == "cpu"
        assert DebugQuantizedTensor(rq_same, None, dq_q).device.type == "cpu"
        with pytest.raises(RuntimeError):
            _ = DebugQuantizedTensor(None, None, dq_q).device

        # dequantize via CPU fallback of Float8Tensor
        dq_none = DebugQuantizedTensor(row, row, dq_q)
        with torch.no_grad():
            d = dq_none.dequantize(dtype=torch.float32)
            assert d.dtype == torch.float32 and d.shape == (2, 4)
            d2 = dq_none.dequantize()
        assert d2.dtype == row.dtype

        # quantize_ override asserts noop_flag None and delegates to update_quantized
        called = {}

        class _Q:
            def update_quantized(self, tensor, dt, noop_flag=None):
                called["args"] = (tensor, dt)

        dt_q = DebugQuantizedTensor(row, row, _Q())
        dt_q.quantize_(torch.zeros(2, 4))
        assert called["args"][1] is dt_q
        with pytest.raises(AssertionError):
            dt_q.quantize_(torch.zeros(2, 4), noop_flag=torch.tensor(1))


def test_debug_quantizer_update_quantized_paths():
    with debug_session("", collector=_Collector()):
        from transformer_engine.debug.pytorch.debug_quantization import (
            DebugQuantizer,
            DebugQuantizedTensor,
        )

        # High Precision plan copies into destination tensors
        dq_hp = DebugQuantizer("layer", "activation", None, None, 1)
        src = torch.randn(2, 4)
        hp = DebugQuantizedTensor(torch.zeros(2, 4), torch.zeros(2, 4), dq_hp)
        assert dq_hp.update_quantized(src, hp) is None
        torch.testing.assert_close(hp.rowwise_gemm_tensor, src)
        torch.testing.assert_close(hp.columnwise_gemm_tensor, src)
        same = torch.zeros(2, 4)
        hp_same = DebugQuantizedTensor(same, same, dq_hp)
        dq_hp.update_quantized(src, hp_same)
        torch.testing.assert_close(same, src)

        # Quantize plan: calls dst tensor quantize_, which uses its attached quantizer
        ft = _make_cpu_float8_tensor(shape=(2, 4))
        parent = _cpu_quantizer_with_fixed_output(ft)
        dq = DebugQuantizer("layer", "activation", parent, None, 1)
        assert dq.rowwise_tensor_plan == "Quantize"
        q_attached = _cpu_quantizer_with_fixed_output(ft)
        dst_r = _make_cpu_float8_tensor(shape=(2, 4), quantizer=q_attached)
        dst_c = _make_cpu_float8_tensor(shape=(2, 4), quantizer=q_attached)
        dt_quant = DebugQuantizedTensor(dst_r, dst_c, dq)
        dq.update_quantized(src, dt_quant)
        # Float8Tensor.quantize_ -> attached quantizer copy update_quantized (once,
        # because after the row-wise update the columnwise branch is skipped)
        assert dst_r._quantizer.updated == 1
        assert dst_c._quantizer.updated == 0
        # only columnwise destination present
        q_attached2 = _cpu_quantizer_with_fixed_output(ft)
        dst_c2 = _make_cpu_float8_tensor(shape=(2, 4), quantizer=q_attached2)
        dt_col_only = DebugQuantizedTensor(None, dst_c2, dq)
        dq.update_quantized(src, dt_col_only)
        assert dst_c2._quantizer.updated == 1
        # noop_flag not None asserts (CUDA graphs unsupported)
        with pytest.raises(AssertionError):
            dq.update_quantized(src, dt_quant, noop_flag=torch.tensor(1))


def test_debug_quantizer_wrap_empty_and_multi_tensor_quantize():
    with debug_session("", collector=_Collector()):
        from transformer_engine.debug.pytorch.debug_quantization import (
            DebugQuantizer,
            DebugQuantizedTensor,
        )

        ft = _make_cpu_float8_tensor(shape=(2, 4))
        parent = _cpu_quantizer_with_fixed_output(ft)
        dq = DebugQuantizer("layer", "activation", parent, None, 1)
        wrapped = dq.wrap_quantized_tensor(ft)
        assert isinstance(wrapped, DebugQuantizedTensor)
        assert wrapped.rowwise_gemm_tensor is ft
        assert wrapped.columnwise_gemm_tensor is ft
        # High Precision plan fails the assert
        dq_hp = DebugQuantizer("layer", "activation", None, None, 1)
        with pytest.raises(AssertionError):
            dq_hp.wrap_quantized_tensor(ft)
        # make_empty delegates to parent when present, else torch.empty
        e = dq.make_empty((2, 3), dtype=torch.bfloat16, device=torch.device("cpu"))
        assert e == ("empty", (2, 3), torch.bfloat16)
        t = dq_hp.make_empty((2, 3), dtype=torch.bfloat16, device=torch.device("cpu"))
        assert t.shape == (2, 3) and t.dtype == torch.bfloat16
        # multi_tensor_quantize splits and quantizes with each quantizer
        x = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        outs = DebugQuantizer.multi_tensor_quantize(x, [dq, dq], [1, 3], torch.float32)
        assert len(outs) == 2
        assert outs[0].rowwise_gemm_tensor is ft
        assert outs[1].rowwise_gemm_tensor is ft


def test_debug_quantizer_process_enabled_api_call():
    with debug_session("", collector=_Collector()):
        from transformer_engine.debug.pytorch.debug_quantization import DebugQuantizer

        dq = DebugQuantizer.__new__(DebugQuantizer)
        dq.iteration = 5
        dq.next_debug_iter = None
        assert dq.process_enabled_api_call(True) is True
        assert dq.next_debug_iter == 6
        dq2 = DebugQuantizer.__new__(DebugQuantizer)
        dq2.iteration = 5
        dq2.next_debug_iter = None
        assert dq2.process_enabled_api_call((False, None)) is False
        assert dq2.next_debug_iter is None
        dq3 = DebugQuantizer.__new__(DebugQuantizer)
        dq3.iteration = 5
        dq3.next_debug_iter = 10
        assert dq3.process_enabled_api_call((True, 3)) is True
        assert dq3.next_debug_iter == 3
        assert dq3.process_enabled_api_call((False, None)) is False
        assert dq3.next_debug_iter == 3  # unchanged when next_iter is None
        with pytest.raises(AssertionError):
            dq3.process_enabled_api_call((True, 1, 2))
        dq4 = DebugQuantizer.__new__(DebugQuantizer)
        dq4.iteration = 2
        dq4.next_debug_iter = 8
        dq4.process_enabled_api_call(False)  # bool -> next_iter = iteration + 1 = 3
        assert dq4.next_debug_iter == 3
        dq5 = DebugQuantizer.__new__(DebugQuantizer)
        dq5.parent_quantizer = type(
            "P", (), {"supports_only_rowwise_all_gather": lambda self: True}
        )()
        assert dq5.supports_only_rowwise_all_gather() is True
        dq5.parent_quantizer = None
        assert dq5.supports_only_rowwise_all_gather() is False
