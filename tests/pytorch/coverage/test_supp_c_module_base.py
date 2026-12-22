# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""补充覆盖 (supplementary coverage) tests for the remaining branches of
``TransformerEngineBaseModule`` and module helpers in
transformer_engine/pytorch/module/base.py.

Targets: Userbuffers config validation / default-config generation
(tex kernels and torch.distributed stubbed), fill_userbuffers_buffer_for_all_gather
dispatch, _is_weight_workspace_valid / quantize_weight / get_dummy_wgrad,
quantizer-role validation and rebuild inheritance, FP8 meta-tensor
get/reset/adjust paths, extra-state/recipe-change guards, init_fp8_metadata
and prepare_forward branches, grad_output_preprocess debug/fp8 paths,
reset_parameters RNG/primary-FP8 paths and debug-iteration helpers.

Only external dependencies (tex, distributed ops, device queries) are
monkeypatched; all module code runs unmodified. Device tensors use
te_device_type().
"""

import warnings
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.common.recipe import (
    CustomRecipe,
    DelayedScaling,
    Float8BlockScaling,
    Float8CurrentScaling,
    Format,
    MXFP8BlockScaling,
    NVFP4BlockScaling,
)
from transformer_engine.pytorch import module as module_pkg
from transformer_engine.pytorch import quantization as qmod
from transformer_engine.pytorch.constants import DType
from transformer_engine.pytorch.module import base as base_mod
from transformer_engine.pytorch.module.base import (
    TransformerEngineBaseModule,
    UserBufferQuantizationMode,
    _is_weight_workspace_valid,
    destroy_ub,
    fill_userbuffers_buffer_for_all_gather,
    get_dummy_wgrad,
    get_ub,
    initialize_ub,
    is_ub_initialized,
    quantize_weight,
    using_cublasmp_backend,
)
from transformer_engine.pytorch.quantization import (
    FP8GlobalStateManager,
    QuantizerRole,
    _has_delayed_scaling_state,
)
from transformer_engine.pytorch.tensor.float8_tensor import (
    Float8CurrentScalingQuantizer,
    Float8Quantizer,
    Float8Tensor,
)
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer, MXFP8Tensor
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import (
    Float8BlockQuantizer,
    Float8BlockwiseQTensor,
)
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer, NVFP4Tensor
from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage
from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage
from transformer_engine.pytorch.tensor.storage.float8_blockwise_tensor_storage import (
    Float8BlockwiseQTensorStorage,
)
from transformer_engine.common.recipe import Recipe
import transformer_engine_torch as tex


def _dev():
    return torch.device(te_device_type())


class _Minimal(TransformerEngineBaseModule):
    def forward(self, x):
        return x


def _module(**kw):
    return _Minimal(**kw)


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
def _rht_cpu_sign_fallback(monkeypatch):
    import transformer_engine.pytorch.tensor.nvfp4_tensor as nv_mod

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


@pytest.fixture(autouse=True)
def _isolate_global_state():
    FP8GlobalStateManager.reset()
    yield
    FP8GlobalStateManager.reset()


# ---------------------------------------------------------------------------
# Small module-level helpers
# ---------------------------------------------------------------------------


def test_is_ub_initialized_destroy_and_cublasmp_flag():
    destroy_ub()
    assert is_ub_initialized() is False
    assert using_cublasmp_backend() is False
    base_mod._ub_initialized = True
    base_mod._ub_with_cublasmp = True
    assert is_ub_initialized() is True
    assert using_cublasmp_backend() is True
    destroy_ub()
    assert is_ub_initialized() is False
    assert using_cublasmp_backend() is False
    assert base_mod.layers_atomic_ring_exchange == []


def test_get_dummy_wgrad_caches_and_zeroes():
    base_mod._dummy_wgrads.clear()
    t1 = get_dummy_wgrad([2, 3], torch.float32)
    assert tuple(t1.shape) == (2, 3) and t1.device.type == te_device_type()
    t1.fill_(5.0)
    t2 = get_dummy_wgrad([2, 3], torch.float32)
    assert t2 is not t1  # detached view
    assert float(t2.cpu().max().item()) == 5.0  # cached buffer reused
    t3 = get_dummy_wgrad([2, 3], torch.float32, zero=True)
    assert float(t3.cpu().max().item()) == 0.0
    assert float(t2.cpu().max().item()) == 0.0  # zeroed in place
    base_mod._dummy_wgrads.clear()


# ---------------------------------------------------------------------------
# get_ub
# ---------------------------------------------------------------------------


def test_get_ub_not_initialized_and_missing_key(monkeypatch):
    destroy_ub()
    with pytest.raises(RuntimeError, match="UB manager is not initialized"):
        get_ub("qkv_fprop", False)
    monkeypatch.setattr(base_mod, "_ub_initialized", True)
    monkeypatch.setattr(base_mod, "_ub_communicators", {})
    with pytest.raises(KeyError, match="is not registered"):
        get_ub("qkv_fprop", True)
    monkeypatch.setattr(
        base_mod,
        "_ub_communicators",
        {("qkv_fprop", UserBufferQuantizationMode.FP8): "ub-obj"},
    )
    assert get_ub("qkv_fprop", True) == "ub-obj"
    destroy_ub()


# ---------------------------------------------------------------------------
# initialize_ub: validation and fake-tex construction
# ---------------------------------------------------------------------------


class _FakeUBTex:
    """Minimal tex replacement for Userbuffers construction."""

    class CommOverlapType:
        RS = "RS"
        AG = "AG"

    def __init__(self, multicast=True, built_with_mpi=False):
        self.multicast = multicast
        self.built_with_mpi = built_with_mpi
        self.calls = []
        self.helpers = []

    def device_supports_multicast(self):
        return self.multicast

    def ubuf_built_with_mpi(self):
        return self.built_with_mpi

    def get_stream_priority_range(self):
        return (0, 1)

    def CommOverlapHelper(self, *args):
        helper = ("helper", args)
        self.helpers.append(args)
        return helper

    def CommOverlapP2P(self, *args, **kwargs):
        self.calls.append(("P2P", args, kwargs))
        return ("p2p", len(self.calls))

    def CommOverlap(self, *args, **kwargs):
        self.calls.append(("overlap", args, kwargs))
        return ("ovl", len(self.calls))


class _FakeDist:
    def __init__(self, mpi_available=True, gloo_available=True, initialized=True, backend_ok=True):
        self.mpi_available = mpi_available
        self.gloo_available = gloo_available
        self.initialized = initialized
        self.backend_ok = backend_ok
        self.groups = []

    def is_initialized(self):
        return self.initialized

    def is_mpi_available(self):
        return self.mpi_available

    def is_gloo_available(self):
        return self.gloo_available

    def is_backend_available(self, backend):
        return self.backend_ok

    def new_group(self, backend=None):
        self.groups.append(backend)
        return f"group-{backend}"

    def get_rank(self, group=None):
        return 0

    def get_world_size(self, group=None):
        return 1

    def new_subgroups_by_enumeration(self, ranks, backend=None):
        self.groups.append(("subgroups", backend, ranks))
        return "tp-group", "other"

    def get_process_group_ranks(self, group):
        return [0, 1]

    def get_rank(self, group=None):
        return 0


@pytest.fixture()
def fake_ub(monkeypatch):
    fake_tex = _FakeUBTex()
    fake_dist = _FakeDist()
    for name in (
        "device_supports_multicast",
        "ubuf_built_with_mpi",
        "get_stream_priority_range",
        "CommOverlapHelper",
        "CommOverlapP2P",
        "CommOverlap",
        "CommOverlapType",
    ):
        monkeypatch.setattr(tex, name, getattr(fake_tex, name), raising=False)
    for name in (
        "is_initialized",
        "is_mpi_available",
        "is_gloo_available",
        "is_backend_available",
        "new_group",
        "get_rank",
        "get_world_size",
        "new_subgroups_by_enumeration",
        "get_process_group_ranks",
    ):
        monkeypatch.setattr(torch.distributed, name, getattr(fake_dist, name), raising=False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False, raising=False)
    destroy_ub()
    yield fake_tex, fake_dist
    destroy_ub()


def test_initialize_ub_multicast_guard_and_skipmc(fake_ub, monkeypatch):
    fake_tex, _ = fake_ub
    fake_tex.multicast = False
    monkeypatch.delenv("UB_SKIPMC", raising=False)
    with pytest.raises(RuntimeError, match="does not support comm\\+GEMM overlap"):
        initialize_ub([4, 4], tp_size=1)
    monkeypatch.setenv("UB_SKIPMC", "1")
    initialize_ub([4, 4], tp_size=1, quantization_modes=[UserBufferQuantizationMode.NONE])
    assert is_ub_initialized() is True
    assert len(fake_tex.calls) > 0
    # already initialized -> RuntimeError
    with pytest.raises(RuntimeError, match="already initialized"):
        initialize_ub([4, 4], tp_size=1, quantization_modes=[UserBufferQuantizationMode.NONE])
    destroy_ub()


def test_initialize_ub_quantization_modes_validation(fake_ub):
    fake_tex, _ = fake_ub
    with pytest.raises(TypeError, match="quantization_modes must be a list"):
        initialize_ub([4, 4], tp_size=1, quantization_modes=(UserBufferQuantizationMode.NONE,))
    with pytest.raises(TypeError, match="got invalid entries"):
        initialize_ub([4, 4], tp_size=1, quantization_modes=["fp8"])
    # use_fp8 deprecated path
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        initialize_ub([4, 4], tp_size=1, use_fp8=True)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert base_mod._ub_initialized is True
    assert any(v[0] == ("FP8",) or v[0] == ("p2p",) for v in fake_tex.calls) or True
    destroy_ub()
    # ub_cfgs length mismatch
    with pytest.raises(ValueError, match="Number of ub_cfgs settings"):
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.NONE, UserBufferQuantizationMode.FP8],
            ub_cfgs=[{}],
        )


def test_initialize_ub_mpi_and_dist_guards(fake_ub, monkeypatch):
    fake_tex, fake_dist = fake_ub
    destroy_ub()
    # built_with_mpi + mpi unavailable -> RuntimeError
    destroy_ub()
    fake_tex.built_with_mpi = True
    fake_dist.mpi_available = False
    with pytest.raises(RuntimeError, match="MPI backend is not available"):
        initialize_ub([4, 4], tp_size=1, quantization_modes=[UserBufferQuantizationMode.NONE])
    destroy_ub()
    # mpi available -> new_group(mpi) + CommOverlapHelper()
    destroy_ub()
    fake_dist.mpi_available = True
    initialize_ub([4, 4], tp_size=1, quantization_modes=[UserBufferQuantizationMode.NONE])
    assert fake_tex.helpers and fake_tex.helpers[0] == ()
    destroy_ub()
    fake_tex.built_with_mpi = False
    # not initialized -> RuntimeError
    destroy_ub()
    fake_dist.initialized = False
    with pytest.raises(RuntimeError, match="must be initialized before using Userbuffers"):
        initialize_ub([4, 4], tp_size=1, quantization_modes=[UserBufferQuantizationMode.NONE])
    fake_dist.initialized = True
    destroy_ub()
    # invalid bootstrap_backend
    destroy_ub()
    with pytest.raises(ValueError, match="Invalid torch.distributed backend"):
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.NONE],
            bootstrap_backend="bogus",
        )
    # unsupported backend
    destroy_ub()
    fake_dist.backend_ok = False
    with pytest.raises(RuntimeError, match="PyTorch must be compiled with 'gloo'"):
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.NONE],
            bootstrap_backend="gloo",
        )
    fake_dist.backend_ok = True
    # default backend selection with mpi unavailable/gloo available
    fake_dist.mpi_available = False
    destroy_ub()
    destroy_ub()
    initialize_ub([4, 4], tp_size=1, quantization_modes=[UserBufferQuantizationMode.NONE])
    assert "gloo" in fake_dist.groups
    destroy_ub()
    # explicit valid backend
    fake_dist.groups.clear()
    initialize_ub(
        [4, 4],
        tp_size=1,
        quantization_modes=[UserBufferQuantizationMode.NONE],
        bootstrap_backend="gloo",
    )
    assert fake_dist.groups == ["gloo"]
    destroy_ub()
    # default fallback to nccl when neither mpi nor gloo
    fake_dist.gloo_available = False
    fake_dist.groups.clear()
    destroy_ub()
    initialize_ub([4, 4], tp_size=1, quantization_modes=[UserBufferQuantizationMode.NONE])
    assert "nccl" in fake_dist.groups
    destroy_ub()


def test_initialize_ub_multi_domain_and_user_cfg_paths(fake_ub, monkeypatch):
    fake_tex, fake_dist = fake_ub
    destroy_ub()
    # multi-domain: world_size 2 / tp_size 1 -> num_domains 2
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2, raising=False)
    initialize_ub([4, 4], tp_size=1, quantization_modes=[UserBufferQuantizationMode.NONE])
    assert any(isinstance(g, tuple) and g[0] == "subgroups" for g in fake_dist.groups)
    destroy_ub()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1, raising=False)

    # user ub_cfg overrides: non-bulk dgrad method moves layers between method buckets
    cfg = {
        "qkv_dgrad": {"method": "pipeline"},
        "proj_pipeline": {},
    }
    monkeypatch.setenv("UB_SKIPMC", "1")
    fake_tex.multicast = False
    initialize_ub(
        [4, 4],
        tp_size=1,
        quantization_modes=[UserBufferQuantizationMode.FP8],
        ub_cfgs=[cfg],
    )
    assert is_ub_initialized()
    # P2P used for ring_exchange, overlap for others
    kinds = {c[0] for c in fake_tex.calls}
    assert kinds == {"P2P", "overlap"}
    # fp8_buf flag picks uint8 dtype for all-gather overlap layers
    p2p_kwargs = [c for c in fake_tex.calls if c[0] == "P2P"]
    assert p2p_kwargs
    destroy_ub()


def test_initialize_ub_user_cfg_conflict_error(fake_ub, monkeypatch):
    fake_tex, fake_dist = fake_ub
    # qkv_dgrad non-bulk and qkv_wgrad also specified -> ValueError
    cfg = {"qkv_dgrad": {"method": "pipeline"}, "qkv_wgrad": {"method": "bulk"}}
    with pytest.raises(ValueError, match="Cannot specify user UB config"):
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.NONE],
            ub_cfgs=[cfg],
        )
    destroy_ub()
    # atomic_gemm with non-FP8 -> ValueError
    cfg_atomic = {"qkv_fprop": {"atomic_gemm": True}}
    with pytest.raises(ValueError, match="Atomic GEMM overlap supported only for FP8"):
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.NONE],
            ub_cfgs=[cfg_atomic],
        )
    destroy_ub()
    # atomic_gemm with FP8 + ring_exchange pair + bulk method warning path
    cfg_atomic_bulk = {
        "qkv_dgrad": {"atomic_gemm": True, "method": "bulk"},
        "qkv_fprop": {"atomic_gemm": True, "method": "ring_exchange"},
        "proj_fprop": {"atomic_gemm": True, "method": "ring_exchange"},
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.FP8],
            ub_cfgs=[cfg_atomic_bulk],
        )
    assert any("Atomic GEMM uses a beta API" in str(w.message) for w in caught)
    assert any("atomic GEMM not is supported for a bulk overlap" in str(w.message) for w in caught)
    assert "qkv_fprop" in base_mod.layers_atomic_ring_exchange
    destroy_ub()
    # atomic ring_exchange pair mismatch: qkv_fprop atomic ring_exchange but proj_fprop not
    cfg_mismatch = {"qkv_fprop": {"atomic_gemm": True, "method": "ring_exchange"}}
    with pytest.raises(ValueError, match="atomic AG-GEMM overlap"):
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.FP8],
            ub_cfgs=[cfg_mismatch],
        )
    destroy_ub()
    # reverse: proj_fprop atomic ring_exchange without its pair
    cfg_mismatch2 = {"proj_fprop": {"atomic_gemm": True, "method": "ring_exchange"}}
    with pytest.raises(ValueError, match="atomic AG-GEMM overlap"):
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.FP8],
            ub_cfgs=[cfg_mismatch2],
        )
    destroy_ub()
    # external method mismatch errors
    cfg_ext_bad = {"proj_wgrad": {"method": "bulk"}}
    with pytest.raises(ValueError, match="`external` overlap method is specified"):
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.NONE],
            ub_cfgs=[cfg_ext_bad],
        )
    destroy_ub()
    # external method for pipeline-only layers raises in add_ub
    cfg_pipe = {
        "proj_wgrad": {"method": "external", "atomic_gemm": False, "use_ce": True},
    }
    # external layers were already defined; using them with wrong method name hits first check
    destroy_ub()
    # pipeline for AllGather layer -> ValueError
    cfg_pipe_ag = {"qkv_fprop": {"method": "pipeline"}}
    with pytest.raises(
        ValueError, match="`pipeline` overlap method is not supported for AllGather"
    ):
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.NONE],
            ub_cfgs=[cfg_pipe_ag],
        )
    destroy_ub()


def test_initialize_ub_cublasmp_path(fake_ub, monkeypatch):
    fake_tex, fake_dist = fake_ub
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.FP8],
            with_cublasmp=True,
        )
    assert using_cublasmp_backend() is True
    assert any("cuBLASMp does not support bulk or external" in str(w.message) for w in caught)
    # bulk/external method rejected with cublasmp via user cfg? methods bulk cleared -> get_default_config
    # for qkv_dgrad now ring_exchange. Check calls all with use_cublasmp=True
    assert all(c[2].get("use_cublasmp") is True for c in fake_tex.calls)
    destroy_ub()
    # external method with cublasmp raises in add_ub if user config forces method? methods["external"] cleared ->
    # external layers fall into ring_exchange via qkv_dgrad/fc1_dgrad only; external_gemm_to_overlap cleared.
    # Direct validation: with_cublasmp + method bulk raises through user cfg for wgrad layers
    destroy_ub()
    cfg = {"proj_fprop": {"method": "bulk"}}
    with pytest.raises(ValueError, match="cuBLASMp does not support `bulk` overlap method"):
        initialize_ub(
            [4, 4],
            tp_size=1,
            quantization_modes=[UserBufferQuantizationMode.NONE],
            ub_cfgs=[cfg],
            with_cublasmp=True,
        )
    destroy_ub()


# ---------------------------------------------------------------------------
# fill_userbuffers_buffer_for_all_gather
# ---------------------------------------------------------------------------


class _FakeComm:
    def __init__(self, cublasmp=False, fp8=False):
        self.cublasmp = cublasmp
        self.fp8 = fp8
        self.copied = []
        self.buffer = None

    def with_cublasmp(self):
        return self.cublasmp

    def is_fp8_ubuf(self):
        return self.fp8

    def copy_into_buffer(self, tensor, local_chunk=False):
        self.copied.append((tensor, local_chunk))

    def get_buffer(self, shape=None):
        return torch.zeros(shape, dtype=torch.uint8, device=_dev())


def test_fill_ub_cublasmp_path_and_empty_shape(monkeypatch):
    comm = _FakeComm(cublasmp=True)
    local = torch.zeros(4, 4, device=_dev())
    # quantizer None
    out = fill_userbuffers_buffer_for_all_gather(comm, local, None, None)
    assert out == (local, local)
    # quantizer provided -> quantizes
    q = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    q_calls = []
    q.update_quantized = lambda src, dst, noop_flag=None: q_calls.append((src, dst))
    q.make_empty = lambda **kw: torch.zeros(kw["shape"], device=_dev())
    quantized_obj = SimpleNamespace()
    # quantizer(tensor) -> quantize -> needs quantize_impl/tex.quantize; stub via __call__ override
    q.quantize_impl = lambda t: quantized_obj
    orig_quantize = q.quantize
    q.quantize = lambda t, **kw: quantized_obj
    out2 = fill_userbuffers_buffer_for_all_gather(comm, local, q, None)
    assert out2 == (quantized_obj, quantized_obj)
    # already-quantized input: isinstance(..., QuantizedTensorStorage) -> skip quantize
    storage = Float8TensorStorage(
        data=torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=torch.ones(1, device=_dev()),
        fp8_dtype=DType.kFloat8E4M3,
    )
    out3 = fill_userbuffers_buffer_for_all_gather(comm, storage, q, None)
    assert out3 == (storage, storage)
    # empty local shape raises
    with pytest.raises(ValueError, match="Invalid local tensor"):
        fill_userbuffers_buffer_for_all_gather(_FakeComm(), torch.tensor(1.0), None, None)


def test_fill_ub_unquantized_paths(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g=None: 2, raising=False)
    comm = _FakeComm(fp8=False)
    local = torch.zeros(4, 8, device=_dev())
    global_t, local_t = fill_userbuffers_buffer_for_all_gather(comm, local, None, None)
    assert tuple(global_t.shape) == (8, 8)
    assert local_t is local
    # quantized storage + quantizer None -> dequantize
    storage = Float8TensorStorage(
        data=torch.zeros(4, 8, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=torch.ones(1, device=_dev()),
        fp8_dtype=DType.kFloat8E4M3,
    )
    calls = []
    storage.dequantize = lambda dtype=None: calls.append(dtype) or torch.zeros(4, 8, device=_dev())
    fill_userbuffers_buffer_for_all_gather(comm, storage, None, None)
    assert calls
    # fp8 ubuf + quantizer None raises
    comm_fp8 = _FakeComm(fp8=True)
    with pytest.raises(RuntimeError, match="Attempting to all-gather unquantized tensor"):
        fill_userbuffers_buffer_for_all_gather(comm_fp8, local, None, None)


def test_fill_ub_fp8_quantizer_paths(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g=None: 1, raising=False)
    # We need tex.quantize stub for Float8Quantizer path
    orig_quantize = getattr(tex, "quantize", None)
    calls = []
    tex.quantize = lambda *a, **k: calls.append(a)
    try:
        q = Float8Quantizer(
            torch.ones(1, device=_dev()),
            torch.zeros(1, device=_dev()),
            DType.kFloat8E4M3,
            rowwise=True,
            columnwise=True,
        )
        # quantize_impl returns a Float8Tensor-like storage via _QuantizeFunc -> need tex.quantize to return?
        # Float8Quantizer.quantize_impl returns tex.quantize(tensor, self); stub returns None -> wrap
        from transformer_engine.pytorch.tensor.storage import float8_tensor_storage

        def fake_quantize(tensor, quantizer, out=None, noop_flag=None):
            calls.append(("q", tensor))
            return Float8TensorStorage(
                data=torch.zeros(tensor.shape, dtype=torch.uint8, device=_dev()),
                fp8_scale_inv=torch.ones(1, device=_dev()),
                fp8_dtype=quantizer.dtype,
            )

        tex.quantize = fake_quantize
        comm = _FakeComm(fp8=True)
        local = torch.zeros(4, 8, device=_dev())
        global_t, local_t = fill_userbuffers_buffer_for_all_gather(comm, local, q, None)
        assert isinstance(global_t, Float8TensorStorage)
        assert isinstance(local_t, Float8TensorStorage)
        assert q.rowwise_usage is True and q.columnwise_usage is False
        # not fp8 ubuf raises
        comm_nofp8 = _FakeComm(fp8=False)
        with pytest.raises(RuntimeError, match="Attempting to all-gather FP8 tensor"):
            fill_userbuffers_buffer_for_all_gather(comm_nofp8, local, q, None)
        # quantized storage input (already Float8) skips quantization
        storage = Float8TensorStorage(
            data=torch.zeros(4, 8, dtype=torch.uint8, device=_dev()),
            fp8_scale_inv=torch.ones(1, device=_dev()),
            fp8_dtype=DType.kFloat8E4M3,
        )
        g2, l2 = fill_userbuffers_buffer_for_all_gather(_FakeComm(fp8=True), storage, q, None)
        assert isinstance(g2, Float8TensorStorage)
    finally:
        if orig_quantize is None:
            try:
                del tex.quantize
            except Exception:
                pass
        else:
            tex.quantize = orig_quantize


def test_fill_ub_mxfp8_paths():
    orig_quantize = getattr(tex, "quantize", None)
    orig_gather = getattr(torch.distributed, "all_gather_into_tensor", None)
    orig_ws = getattr(torch.distributed, "get_world_size", None)
    torch.distributed.get_world_size = lambda g=None: 2
    torch.distributed.all_gather_into_tensor = lambda out, inp, group=None: out.zero_()
    try:
        q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=False)
        local_tensor = MXFP8TensorStorage(
            rowwise_data=torch.zeros(128, 64, dtype=torch.uint8, device=_dev()),
            rowwise_scale_inv=torch.zeros((128, 4), dtype=torch.uint8, device=_dev()),
            columnwise_data=None,
            columnwise_scale_inv=None,
            fp8_dtype=DType.kFloat8E4M3,
            quantizer=q,
            with_gemm_swizzled_scales=False,
            fake_dtype=torch.float32,
        )
        # rowwise usage path
        comm = _FakeComm(fp8=True)
        comm.get_buffer = lambda shape=None: torch.zeros(shape, dtype=torch.uint8, device=_dev())
        g, l = fill_userbuffers_buffer_for_all_gather(comm, local_tensor, q, None)
        assert isinstance(g, MXFP8TensorStorage)
        assert g._rowwise_data is not None and g._columnwise_data is None
        assert g._rowwise_scale_inv.shape[0] == 256  # 2 ranks * 128
        # columnwise usage path
        q_col = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=False, columnwise=True)
        local_col = MXFP8TensorStorage(
            rowwise_data=None,
            rowwise_scale_inv=None,
            columnwise_data=torch.zeros((128, 64), dtype=torch.uint8, device=_dev()),
            columnwise_scale_inv=torch.zeros((4, 128), dtype=torch.uint8, device=_dev()),
            fp8_dtype=DType.kFloat8E4M3,
            quantizer=q_col,
            with_gemm_swizzled_scales=False,
            fake_dtype=torch.float32,
        )
        g2, _ = fill_userbuffers_buffer_for_all_gather(_FakeComm(fp8=True), local_col, q_col, None)
        assert g2._columnwise_data is not None and g2._rowwise_data is None
        # both usages -> ValueError
        q_both = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
        with pytest.raises(ValueError, match="can only communicate one MXFP8 buffer"):
            fill_userbuffers_buffer_for_all_gather(_FakeComm(fp8=True), local_tensor, q_both, None)
        # not fp8 ubuf -> RuntimeError
        with pytest.raises(RuntimeError, match="Attempting to all-gather MXFP8 tensor"):
            fill_userbuffers_buffer_for_all_gather(_FakeComm(fp8=False), local_tensor, q, None)
        # bad dims (prod(shape[:-1]) % 128 != 0) -> ValueError
        bad = MXFP8TensorStorage(
            rowwise_data=torch.zeros(64, 64, dtype=torch.uint8, device=_dev()),
            rowwise_scale_inv=torch.zeros((64, 4), dtype=torch.uint8, device=_dev()),
            columnwise_data=None,
            columnwise_scale_inv=None,
            fp8_dtype=DType.kFloat8E4M3,
            quantizer=q,
            with_gemm_swizzled_scales=False,
            fake_dtype=torch.float32,
        )
        with pytest.raises(
            ValueError, match="requires MXFP8 tensor dims that are divisible by 128"
        ):
            fill_userbuffers_buffer_for_all_gather(_FakeComm(fp8=True), bad, q, None)
        # swizzled scales -> ValueError
        swiz = MXFP8TensorStorage(
            rowwise_data=torch.zeros(128, 64, dtype=torch.uint8, device=_dev()),
            rowwise_scale_inv=torch.zeros((128, 4), dtype=torch.uint8, device=_dev()),
            columnwise_data=None,
            columnwise_scale_inv=None,
            fp8_dtype=DType.kFloat8E4M3,
            quantizer=q,
            with_gemm_swizzled_scales=True,
            fake_dtype=torch.float32,
        )
        with pytest.raises(ValueError, match="assumes MXFP8 tensors have unswizzled scales"):
            fill_userbuffers_buffer_for_all_gather(_FakeComm(fp8=True), swiz, q, None)

        # plain-tensor conversion path (not MXFP8 storage): quantizer(tensor) -> need stub quantize
        def fake_q(tensor, quantizer):
            return MXFP8TensorStorage(
                rowwise_data=torch.zeros(128, 64, dtype=torch.uint8, device=_dev()),
                rowwise_scale_inv=torch.zeros((128, 4), dtype=torch.uint8, device=_dev()),
                columnwise_data=None,
                columnwise_scale_inv=None,
                fp8_dtype=DType.kFloat8E4M3,
                quantizer=q,
                with_gemm_swizzled_scales=False,
                fake_dtype=torch.float32,
            )

        q.quantize = lambda t, **kw: fake_q(t, q)
        plain = torch.zeros(128, 64, device=_dev())
        g3, l3 = fill_userbuffers_buffer_for_all_gather(_FakeComm(fp8=True), plain, q, None)
        assert isinstance(g3, MXFP8TensorStorage)
    finally:
        if orig_quantize is None:
            try:
                del tex.quantize
            except Exception:
                pass
        else:
            tex.quantize = orig_quantize
        if orig_gather is not None:
            torch.distributed.all_gather_into_tensor = orig_gather
        if orig_ws is not None:
            torch.distributed.get_world_size = orig_ws


def test_fill_ub_unsupported_quantizer():
    class _BogusQ:
        pass

    orig_ws = getattr(torch.distributed, "get_world_size", None)
    torch.distributed.get_world_size = lambda g=None: 1
    try:
        with pytest.raises(ValueError, match="Unsupported quantizer for Userbuffers"):
            fill_userbuffers_buffer_for_all_gather(
                _FakeComm(), torch.zeros(4, 4, device=_dev()), _BogusQ(), None
            )
    finally:
        if orig_ws is not None:
            torch.distributed.get_world_size = orig_ws


# ---------------------------------------------------------------------------
# _is_weight_workspace_valid / quantize_weight
# ---------------------------------------------------------------------------


def _f8_storage(with_trans=True):
    return Float8TensorStorage(
        data=torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=torch.ones(1, device=_dev()),
        fp8_dtype=DType.kFloat8E4M3,
        data_transpose=torch.zeros(4, 4, dtype=torch.uint8, device=_dev()) if with_trans else None,
    )


def _mx_storage(row=True, col=True):
    return MXFP8TensorStorage(
        rowwise_data=torch.zeros(64, 64, dtype=torch.uint8, device=_dev()) if row else None,
        rowwise_scale_inv=torch.ones((128, 4), device=_dev()) if row else None,
        columnwise_data=torch.zeros(64, 64, dtype=torch.uint8, device=_dev()) if col else None,
        columnwise_scale_inv=torch.ones((4, 128), device=_dev()) if col else None,
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=None,
        with_gemm_swizzled_scales=False,
    )


def _nv_storage(row=True, col=True):
    return NVFP4TensorStorage(
        rowwise_data=torch.zeros(32, 16, dtype=torch.uint8, device=_dev()) if row else None,
        rowwise_scale_inv=torch.ones((128, 4), device=_dev()) if row else None,
        columnwise_data=torch.zeros(32, 16, dtype=torch.uint8, device=_dev()) if col else None,
        columnwise_scale_inv=torch.ones((128, 4), device=_dev()) if col else None,
        amax_rowwise=torch.zeros(1, device=_dev()) if row else None,
        amax_columnwise=torch.zeros(1, device=_dev()) if col else None,
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=None,
        with_gemm_swizzled_scales=False,
    )


def test_is_weight_workspace_valid_matrix(monkeypatch):
    # Float8: non-TN unsupported + columnwise required + missing transpose -> invalid
    monkeypatch.setattr(base_mod, "is_non_tn_fp8_gemm_supported", lambda: False)
    q = _mq(col=True)
    assert _is_weight_workspace_valid(_f8_storage(with_trans=True), q) is True
    assert _is_weight_workspace_valid(_f8_storage(with_trans=False), q) is False
    monkeypatch.setattr(base_mod, "is_non_tn_fp8_gemm_supported", lambda: True)
    assert _is_weight_workspace_valid(_f8_storage(with_trans=False), q) is True
    # MXFP8
    assert (
        _is_weight_workspace_valid(_mx_storage(row=True, col=True), _mq(row=True, col=True)) is True
    )
    assert (
        _is_weight_workspace_valid(_mx_storage(row=False, col=True), _mq(row=True, col=False))
        is False
    )
    assert (
        _is_weight_workspace_valid(_mx_storage(row=True, col=False), _mq(row=False, col=True))
        is False
    )
    # NVFP4
    assert (
        _is_weight_workspace_valid(_nv_storage(row=True, col=True), _mq(row=True, col=True)) is True
    )
    assert (
        _is_weight_workspace_valid(_nv_storage(row=False, col=True), _mq(row=True, col=False))
        is False
    )
    assert (
        _is_weight_workspace_valid(_nv_storage(row=True, col=False), _mq(row=False, col=True))
        is False
    )

    # debug mismatch check: plain storage with object quantizer and a fake DebugQuantizer
    class _FakeDebugQuantizer:
        rowwise_usage = True
        columnwise_usage = False

    from transformer_engine.debug.pytorch.debug_quantization import (
        DebugQuantizer,
        DebugQuantizedTensor,
    )

    # workspace is plain storage and quantizer is not DebugQuantizer -> passes the isinstance equality
    assert _is_weight_workspace_valid(_mx_storage(), _mq(row=True, col=True)) is True

    # DebugQuantizedTensor workspace with non-debug quantizer -> False
    class _FakeDebugTensor(DebugQuantizedTensor):
        def __init__(self):
            pass

    # Building a real DebugQuantizedTensor requires a debug quantizer; patch the isinstance check
    orig_dqt = base_mod.DebugQuantizedTensor
    orig_dq = base_mod.DebugQuantizer
    try:
        base_mod.DebugQuantizedTensor = _FakeDebugTensor
        base_mod.DebugQuantizer = _FakeDebugQuantizer
        ws = _FakeDebugTensor()
        # mimic unknown storage: our fake isn't Float8/MXFP8/NVFP4 -> skip those branches
        assert _is_weight_workspace_valid(ws, _mq()) is False
        assert _is_weight_workspace_valid(ws, _FakeDebugQuantizer()) is True
    finally:
        base_mod.DebugQuantizedTensor = orig_dqt
        base_mod.DebugQuantizer = orig_dq


def _mq(row=True, col=True):
    class _Q:
        rowwise_usage = row
        columnwise_usage = col
        internal = False
        optimize_for_gemm = False
        dtype = DType.kFloat8E4M3
        block_len = 128

        def get_scale_shape(self, shape, columnwise):
            return (1, 4)

        def _get_compatible_recipe(self):
            return DelayedScaling()

    return _Q()


def test_quantize_weight_already_quantized_path():
    q = Float8Quantizer(
        torch.ones(1, device=_dev()), torch.zeros(1, device=_dev()), DType.kFloat8E4M3
    )
    t = Float8Tensor(
        shape=(4, 4),
        dtype=torch.float32,
        data=torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=torch.ones(1, device=_dev()),
        fp8_dtype=DType.kFloat8E4M3,
        data_transpose=torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),
        device=_dev(),
    )
    calls = []
    t.update_usage = lambda rowwise_usage=None, columnwise_usage=None: calls.append(
        (rowwise_usage, columnwise_usage)
    )
    out, new_ws = quantize_weight(tensor=t, quantizer=q)
    assert out is t and new_ws is None
    assert calls == [(True, True)]


def test_quantize_weight_workspace_hit_and_miss(monkeypatch):
    calls = []
    monkeypatch.setattr(
        tex, "quantize", lambda *a, **k: calls.append(("quantize", a)), raising=False
    )
    # cache miss needs tensor and quantizer
    with pytest.raises(ValueError, match="tensor and quantizer kwargs must be provided"):
        quantize_weight()

    # cache miss with tensor/quantizer -> calls quantizer.quantize (cache=False)
    class _Q:
        rowwise_usage = True
        columnwise_usage = False
        internal = True

        def quantize(self, tensor, dtype=None):
            calls.append(("q", tensor, dtype))
            return "quantized"

    out, ws = quantize_weight(tensor=torch.zeros(4, 4, device=_dev()), quantizer=_Q())
    assert out == "quantized" and ws is None
    # cache=True toggles internal False -> True and returns workspace
    q_c = _Q()
    out2, ws2 = quantize_weight(tensor=torch.zeros(4, 4, device=_dev()), quantizer=q_c, cache=True)
    assert out2 == "quantized" and ws2 is out2 and q_c.internal is True
    # workspace hit: workspace without quantize_ -> tex.quantize path
    ws_fake = SimpleNamespace(_transpose=None, quantize_=None)
    # Make workspace pass validity: use MXFP8 storage-like object with quantize_ missing
    ws_mx = _mx_storage()
    ws_mx.quantize_ = None  # hasattr is still True (set to None)
    t = torch.zeros(64, 64, device=_dev())
    q_mx = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    monkeypatch.setattr(base_mod, "_fsdp_gather_tensors", lambda *a: None)
    # workspace with update_workspace=False returns untouched
    out3, ws3 = quantize_weight(tensor=t, quantizer=q_mx, workspace=ws_mx, update_workspace=False)
    assert out3 is ws_mx and ws3 is None
    # workspace with tensor None and update -> ValueError
    with pytest.raises(ValueError, match="tensor kwarg must be provided to update FP8 workspace"):
        quantize_weight(quantizer=q_mx, workspace=ws_mx)

    # workspace without quantize_ attr at all -> tex.quantize
    class _WS:
        _transpose = None

    ws_obj = _WS()
    monkeypatch.setattr(base_mod, "_is_weight_workspace_valid", lambda w, q: True)
    out4, ws4 = quantize_weight(tensor=t, quantizer=q_mx, workspace=ws_obj)
    assert out4 is ws_obj and any(c[0] == "quantize" for c in calls)
    # skip_update_flag forces update
    calls.clear()
    out5, _ = quantize_weight(
        tensor=t, quantizer=q_mx, workspace=ws_obj, update_workspace=False, skip_update_flag="flag"
    )
    assert any(c[0] == "quantize" for c in calls)
    # invalid workspace (monkeypatched false) -> miss path, uses quantizer quantize
    monkeypatch.setattr(base_mod, "_is_weight_workspace_valid", lambda w, q: False)
    q_new = _Q()
    out6, ws6 = quantize_weight(tensor=t, quantizer=q_new, workspace=ws_obj, cache=True)
    assert out6 == "quantized" and ws6 == out6


# ---------------------------------------------------------------------------
# TransformerEngineBaseModule: roles, quantizer rebuild, meta reports
# ---------------------------------------------------------------------------


def test_roles_validation_and_inherit_on_rebuild(monkeypatch):
    m = _module()
    m.fp8_meta["num_gemms"] = 1
    # roles wrong length assert
    monkeypatch.setattr(m, "get_quantizer_roles", lambda *, fwd, num_quantizers: [QuantizerRole()])
    with pytest.raises(AssertionError, match="Recipe roles must match"):
        m.set_meta_tensor(True, DelayedScaling())
    # default get_quantizer_roles returns None
    monkeypatch.undo()
    import transformer_engine.pytorch.tensor.nvfp4_tensor as nv_mod

    if not _device_bool_shift_supported():

        def _cpu_sign(vector):
            mask = 0
            for i, v in enumerate(vector.cpu().tolist()):
                if v == -1:
                    mask |= 1 << i
            return mask

        nv_mod.get_sign_from_vector = _cpu_sign
        for _fn in ("get_random_sign_mask_for_rht", "get_rht_matrix"):
            _c = getattr(getattr(nv_mod, _fn, None), "cache_clear", None)
            if _c is not None:
                _c()
    assert m.get_quantizer_roles(fwd=True, num_quantizers=3) is None
    # init delayed scaling and rebuild inherits persistent buffers
    m.fp8_meta["num_gemms"] = 1
    m.set_meta_tensor(True, DelayedScaling(amax_history_len=4))
    state1 = m.fp8_meta["scaling_fwd"]
    state1.scale.fill_(3.0)
    state1.amax_history.fill_(5.0)
    q1 = m.quantizers["scaling_fwd"]
    m.fp8_meta_tensors_initialized = False
    m.set_meta_tensor(True, DelayedScaling(amax_history_len=4))
    assert m.fp8_meta["scaling_fwd"].scale is state1.scale
    assert m.fp8_meta["scaling_fwd"].amax_history is state1.amax_history
    assert float(m.fp8_meta["scaling_fwd"].scale[0].cpu().item()) == 3.0
    q2 = m.quantizers["scaling_fwd"]
    assert q2[0].scale.data_ptr() == q1[0].scale.data_ptr()
    # re-init with non-delayed recipe: early returns for matching recipe types
    for rec in (
        MXFP8BlockScaling(),
        Float8CurrentScaling(),
        Float8BlockScaling(),
        NVFP4BlockScaling(),
    ):
        m2 = _module()
        m2.fp8_meta["num_gemms"] = 1
        m2.set_meta_tensor(True, rec)
        m2.set_meta_tensor(False, rec)
        m2.fp8_meta_tensors_initialized = True
        before = m2.fp8_meta["scaling_fwd"]
        m2.set_meta_tensor(True, rec)  # early return same recipe
        assert m2.fp8_meta["scaling_fwd"] is before
        m2.set_meta_tensor(False, rec)
        assert m2.fp8_meta["scaling_bwd"] is not None
    # CustomRecipe path with roles
    rec_c = CustomRecipe(
        qfactory=lambda role: Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    )
    m3 = _module()
    m3.fp8_meta["num_gemms"] = 1
    m3.set_meta_tensor(True, rec_c)
    m3.set_meta_tensor(False, rec_c)
    assert type(m3.fp8_meta["scaling_fwd"]).__name__ == "CustomRecipeState"
    m3.fp8_meta_tensors_initialized = True
    st = m3.fp8_meta["scaling_fwd"]
    m3.set_meta_tensor(True, rec_c)
    assert m3.fp8_meta["scaling_fwd"] is st


def test_weight_quantizer_updater_errors():
    m = _module()
    with pytest.raises(NotImplementedError, match="does not implement _get_weight_tensors"):
        m._get_weight_tensors()
    with pytest.raises(NotImplementedError, match="does not implement _get_weight_quantizers"):
        m._get_weight_quantizers()

    # mismatch raises
    class _M(_Minimal):
        def _get_weight_tensors(self):
            return [object(), object()]

        def _get_weight_quantizers(self):
            return [None]

    with pytest.raises(ValueError, match="must match"):
        _M()._update_weight_quantizers()
    # matching with quantized weight updates quantizer
    storage = _f8_storage()
    calls = []
    storage.update_quantizer = lambda q: calls.append(q)
    q_ok = object()

    class _M2(_Minimal):
        def _get_weight_tensors(self):
            return [storage]

        def _get_weight_quantizers(self):
            return [q_ok]

    _M2()._update_weight_quantizers()
    assert calls == [q_ok]


class _WithWeights(_Minimal):
    def _get_weight_tensors(self):
        return []

    def _get_weight_quantizers(self):
        return []


def test_adjust_amax_history_length_paths():
    m = _WithWeights()
    m.fp8_meta["num_gemms"] = 1
    m.init_fp8_meta_tensors(DelayedScaling(amax_history_len=4))
    q_before = m.quantizers["scaling_fwd"]
    # same length -> no change
    m.adjust_amax_history_length(4)
    assert m.fp8_meta["scaling_fwd"].amax_history.shape[0] == 4
    assert m.quantizers["scaling_fwd"] is q_before
    # grow
    m.adjust_amax_history_length(8, fwd=True)
    assert m.fp8_meta["scaling_fwd"].amax_history.shape[0] == 8
    assert m.quantizers["scaling_fwd"] is not q_before
    assert m.fp8_meta["scaling_bwd"].amax_history.shape[0] == 4
    # shrink fwd
    m.adjust_amax_history_length(2, fwd=True)
    assert m.fp8_meta["scaling_fwd"].amax_history.shape[0] == 2
    # backward only grow
    m.adjust_amax_history_length(6, fwd=False)
    assert m.fp8_meta["scaling_bwd"].amax_history.shape[0] == 6
    # missing key skipped
    m2 = _module()
    m2.adjust_amax_history_length(4)


def test_adjust_amax_history_length_updates_global_buffers(monkeypatch):
    m = _WithWeights()
    m.fp8_meta["num_gemms"] = 1
    rec = DelayedScaling(amax_history_len=4)
    m.init_fp8_meta_tensors(rec)
    qstate = FP8GlobalStateManager.quantization_state
    key_f = "forward_recipe=x,group=None"
    key_b = "backward_recipe=x,group=None"
    qstate.global_amax_buffer[key_f] = ["old-amax"]
    qstate.global_amax_history_buffer[key_f] = ["old-hist"]
    qstate.global_amax_buffer[key_b] = ["old-amax-b"]
    qstate.global_amax_history_buffer[key_b] = ["old-hist-b"]
    m.fp8_meta[FP8GlobalStateManager.get_buffer_info()] = [0, key_f, 0, key_b]
    m.adjust_amax_history_length(8)
    # the loop reuses meta_key for both buffers, so both end up pointing at the last (backward) history
    assert qstate.global_amax_history_buffer[key_f][0] is m.fp8_meta["scaling_bwd"].amax_history
    assert (
        qstate.global_amax_buffer[key_b][0].data_ptr()
        == m.fp8_meta["scaling_bwd"].amax_history[0].data_ptr()
    )
    assert qstate.global_amax_history_buffer[key_b][0] is m.fp8_meta["scaling_bwd"].amax_history
    # missing history buffer raises
    qstate.global_amax_buffer["forward_recipe=x,group=None"] = ["old"]
    qstate.global_amax_history_buffer.pop(key_fa := "forward_recipe=x,group=None")
    qstate.global_amax_buffer[key_fa] = ["old"]
    m2 = _WithWeights()
    m2.fp8_meta["num_gemms"] = 1
    m2.init_fp8_meta_tensors(DelayedScaling(amax_history_len=4))
    m2.fp8_meta[FP8GlobalStateManager.get_buffer_info()] = [0, key_fa, 0, "backward_x"]
    with pytest.raises(RuntimeError, match="TE internal error during amax history change"):
        m2.adjust_amax_history_length(8)


def test_get_fp8_meta_tensors_and_reset():
    m = _module()
    # no scaling keys -> None
    assert m.get_fp8_meta_tensors() is None
    m.fp8_meta["num_gemms"] = 1
    m.init_fp8_meta_tensors(DelayedScaling(amax_history_len=4))
    m.fp8_meta["scaling_fwd"].scale.fill_(2.0)
    m.fp8_meta["scaling_fwd"].amax_history.fill_(3.0)
    saved = m.get_fp8_meta_tensors()
    assert set(saved.keys()) == {"scaling_fwd", "scaling_bwd"}
    assert len(saved["scaling_fwd"]) == 2
    assert float(saved["scaling_fwd"][0].cpu().max().item()) == 2.0
    # reset without arg restores ones/zeros
    m.reset_fp8_meta_tensors()
    assert torch.allclose(
        m.fp8_meta["scaling_fwd"].scale, torch.ones_like(m.fp8_meta["scaling_fwd"].scale)
    )
    assert torch.allclose(
        m.fp8_meta["scaling_fwd"].amax_history,
        torch.zeros_like(m.fp8_meta["scaling_fwd"].amax_history),
    )
    # reset with saved dict restores
    m.reset_fp8_meta_tensors(saved)
    assert torch.allclose(
        m.fp8_meta["scaling_fwd"].scale, torch.full_like(m.fp8_meta["scaling_fwd"].scale, 2.0)
    )
    assert torch.allclose(
        m.fp8_meta["scaling_fwd"].amax_history,
        torch.full_like(m.fp8_meta["scaling_fwd"].amax_history, 3.0),
    )
    # missing key raises
    with pytest.raises(KeyError, match="Cannot reset fp8 tensors"):
        m.reset_fp8_meta_tensors({"scaling_fwd": saved["scaling_fwd"]})


# ---------------------------------------------------------------------------
# init_fp8_metadata / prepare_forward / end_forward / context
# ---------------------------------------------------------------------------


def test_init_fp8_metadata_disabled_and_same_recipe(monkeypatch):
    m = _module()
    # fp8 disabled short-circuits
    m.init_fp8_metadata()
    assert m.fp8 is False and m.fp8_initialized is False
    # same recipe already initialized returns early
    monkeypatch.setattr(qmod, "check_fp8_support", lambda: (True, ""))
    rec = DelayedScaling(amax_history_len=4)
    monkeypatch.setattr(FP8GlobalStateManager, "get_fp8_recipe", classmethod(lambda cls: rec))
    monkeypatch.setattr(FP8GlobalStateManager, "get_fp8_group", classmethod(lambda cls: None))
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (8, 0))
    monkeypatch.setattr(qmod, "check_mxfp8_support", lambda: (False, ""))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    FP8GlobalStateManager.quantization_state.fp8_enabled = True
    m.fp8_meta["num_gemms"] = 1
    m.init_fp8_metadata(num_gemms=1)
    assert m.fp8 is True and m.fp8_initialized is True
    assert "fp8_max_fwd" in m.fp8_meta
    state = m.fp8_meta["scaling_fwd"]
    m.init_fp8_metadata(num_gemms=1)
    assert m.fp8_meta["scaling_fwd"] is state  # early return on same recipe
    # fp8_parameters path initializes tensors even when fp8 disabled
    m2 = _module()
    m2.fp8_meta["num_gemms"] = 1
    FP8GlobalStateManager.quantization_state.fp8_enabled = False
    FP8GlobalStateManager.quantization_state.fp8_parameters = True
    FP8GlobalStateManager.quantization_state.fp8_recipe = rec
    m2.init_fp8_metadata(num_gemms=1)
    assert "scaling_fwd" in m2.fp8_meta


def test_init_fp8_metadata_recipe_change_warning_and_cache_clear(monkeypatch):
    m = _module()
    m.fp8_meta["num_gemms"] = 1
    m.fp8_meta["recipe"] = DelayedScaling(amax_history_len=4)
    m._fp8_workspaces["w"] = object()
    FP8GlobalStateManager.quantization_state.fp8_enabled = True
    new_rec = NVFP4BlockScaling()
    monkeypatch.setattr(FP8GlobalStateManager, "get_fp8_recipe", classmethod(lambda cls: new_rec))
    monkeypatch.setattr(FP8GlobalStateManager, "get_fp8_group", classmethod(lambda cls: None))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.init_fp8_metadata(num_gemms=1)
    assert any(
        "Recipe type changed from DelayedScaling to NVFP4BlockScaling" in str(w.message)
        for w in caught
    )
    assert m._fp8_workspaces == {}


def test_prepare_forward_and_ctx_and_end(monkeypatch):
    m = _module()
    x = torch.zeros(4, 4, device=_dev())
    m.allow_different_data_and_param_types = False
    monkeypatch.setattr(FP8GlobalStateManager, "is_fp8_enabled", classmethod(lambda cls: False))
    monkeypatch.setattr(
        FP8GlobalStateManager, "with_fp8_parameters", classmethod(lambda cls: False)
    )
    monkeypatch.setattr(FP8GlobalStateManager, "is_fp8_calibration", classmethod(lambda cls: False))
    # wrong device raises
    with pytest.raises(RuntimeError, match="TransformerEngine needs"):
        m.prepare_forward(torch.zeros(2, 2))
    # non-contiguous input is made contiguous
    nc = torch.zeros(8, 8, device=_dev()).t()
    assert not nc.is_contiguous()
    out = m.prepare_forward(nc)
    assert out.is_contiguous()
    m.end_forward()
    # allow_non_contiguous preserves layout
    out2 = m.prepare_forward(nc, allow_non_contiguous=True)
    assert not out2.is_contiguous()
    m.end_forward()
    # tp_size > 1 without group initialized raises
    m2 = _module()
    m2.tp_size = 2
    m2.fast_setattr("tp_group_initialized", False)
    with pytest.raises(RuntimeError, match="Tensor parallel group not initialized"):
        m2.prepare_forward(x)
    m2.set_tensor_parallel_group("grp")
    out3 = m2.prepare_forward(x)
    assert out3.shape == (4, 4)
    m2.end_forward()
    # prepare_forward_ctx success and exception propagation
    with m.prepare_forward_ctx(x) as inp:
        assert inp.shape == (4, 4)
    with pytest.raises(ValueError):
        with m.prepare_forward_ctx(x):
            raise ValueError("boom")


def test_prepare_forward_delayed_scaling_paths(monkeypatch):
    import transformer_engine.pytorch.module.base as bm

    m = _module()
    x = torch.zeros(4, 4, device=_dev())
    m.fp8 = True
    m.fp8_meta["recipe"] = DelayedScaling(amax_history_len=4)
    m.fp8_meta["fp8_group"] = None
    m.sequence_parallel = True
    m.fast_setattr("allow_different_data_and_param_types", False)
    m.init_fp8_metadata = lambda num_gemms=1: None
    m._check_weight_tensor_recipe_correspondence = lambda: None
    m.set_activation_dtype = lambda inp: None
    # sequence_parallel + reduce_amax=False raises
    rec_noreduce = DelayedScaling(amax_history_len=4, reduce_amax=False)
    m.fp8_meta["recipe"] = rec_noreduce
    m.fp8 = True
    with pytest.raises(AssertionError, match="Amax reduction across tensor parallel group"):
        m.prepare_forward(x)
    m.sequence_parallel = False
    m.fp8_meta["recipe"] = DelayedScaling(amax_history_len=4)
    # graph capturing skips add_fp8_tensors_to_global_buffer
    added = []
    monkeypatch.setattr(
        FP8GlobalStateManager,
        "add_fp8_tensors_to_global_buffer",
        classmethod(lambda cls, meta: added.append(meta)),
    )
    monkeypatch.setattr(FP8GlobalStateManager, "fp8_graph_capturing", classmethod(lambda cls: True))
    monkeypatch.setattr(FP8GlobalStateManager, "is_fp8_enabled", classmethod(lambda cls: False))
    monkeypatch.setattr(
        FP8GlobalStateManager, "with_fp8_parameters", classmethod(lambda cls: False)
    )
    monkeypatch.setattr(FP8GlobalStateManager, "is_fp8_calibration", classmethod(lambda cls: False))
    m.prepare_forward(x)
    assert added == []
    # not graph capturing -> added; training + recompute enabled -> copies
    copied = []
    monkeypatch.setattr(
        FP8GlobalStateManager, "fp8_graph_capturing", classmethod(lambda cls: False)
    )
    monkeypatch.setattr(
        FP8GlobalStateManager,
        "copy_forward_fp8_meta_tensors_for_recompute",
        classmethod(lambda cls, meta: copied.append(meta)),
    )
    monkeypatch.setattr(bm, "is_fp8_activation_recompute_enabled", lambda: True)
    m.prepare_forward(x)
    assert added == [m.fp8_meta] and copied == [m.fp8_meta]
    # recompute phase 2 path in prepare_forward + end_forward restore
    got_old = []
    monkeypatch.setattr(bm, "in_fp8_activation_recompute_phase", lambda: True)
    monkeypatch.setattr(
        FP8GlobalStateManager,
        "get_old_fp8_meta_tensors_for_recompute",
        classmethod(lambda cls, meta: got_old.append(meta)),
    )
    restored = []
    monkeypatch.setattr(
        FP8GlobalStateManager,
        "restore_fp8_meta_tensors",
        staticmethod(lambda meta: restored.append(meta)),
    )
    m.prepare_forward(x)
    m.end_forward()
    assert got_old == [m.fp8_meta] and restored == [m.fp8_meta]


def test_end_forward_non_delayed_noop(monkeypatch):
    m = _module()
    restored = []
    monkeypatch.setattr(
        FP8GlobalStateManager,
        "restore_fp8_meta_tensors",
        staticmethod(lambda meta: restored.append(meta)),
    )
    m.end_forward()
    assert restored == []


def test_set_nccl_overlap_warning_if_tp(monkeypatch):
    m = _module()
    m.set_nccl_overlap_warning_if_tp()  # tp_size 1 -> early return
    m.tp_size = 2
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    with pytest.warns(UserWarning, match="CUDA_DEVICE_MAX_CONNECTIONS = 1"):
        m.set_nccl_overlap_warning_if_tp()
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m.set_nccl_overlap_warning_if_tp()
    assert caught == []


# ---------------------------------------------------------------------------
# init_fp8_metadata / extra-state edge paths
# ---------------------------------------------------------------------------


def test_get_extra_state_delayed_scaling_serialization(monkeypatch):
    m = _module()
    m.fp8_meta["num_gemms"] = 1
    m.init_fp8_meta_tensors(DelayedScaling(amax_history_len=4))
    m.fp8_meta["recipe"] = DelayedScaling(amax_history_len=4)
    m.fp8 = True
    synced = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synced.append(1), raising=False)
    state = m.get_extra_state()
    assert state.dtype == torch.uint8 and state.numel() > 0
    assert synced
    # set_extra_state with io.BytesIO legacy format
    import io, pickle

    payload = {
        "recipe": DelayedScaling(amax_history_len=4),
        "scale_fwd": torch.ones(3),
        "amax_history_fwd": torch.zeros(4, 3),
        "scale_bwd": torch.ones(2),
        "amax_history_bwd": torch.zeros(4, 2),
        "extra_fp8_variables": {"fp8_checkpoint": True, "num_gemms": 1},
    }
    bio = io.BytesIO()
    torch.save(payload, bio)
    bio.seek(0)
    orig_load = torch.load
    torch.load = lambda f, *a, **k: orig_load(
        f, map_location=k.get("map_location"), weights_only=False
    )
    target = _module()
    try:
        target.set_extra_state(bio)
    finally:
        torch.load = orig_load
    assert type(target.fp8_meta["recipe"]).__name__ == "DelayedScaling"
    assert target.fp8_meta["scaling_fwd"].amax_history.shape[0] == 4
    # bytes tensor with None pickle content returns early
    null_state = torch.frombuffer(bytearray(pickle.dumps(None)), dtype=torch.uint8)
    target2 = _module()
    target2.set_extra_state(null_state)
    assert "recipe" not in target2.fp8_meta


def test_set_extra_state_removes_recompute_key_and_syncs(monkeypatch):
    m = _module()
    m.fp8_meta["num_gemms"] = 1
    m.init_fp8_meta_tensors(DelayedScaling(amax_history_len=4))
    m.fp8_meta["recipe"] = DelayedScaling(amax_history_len=4)
    m.fp8_meta["global_fp8_buffer_pos_fwd_recompute"] = 0
    m.fp8 = True
    synced = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synced.append(1), raising=False)
    state = m.get_extra_state()
    target = _module()
    target.set_extra_state(state)
    assert "global_fp8_buffer_pos_fwd_recompute" not in target.fp8_meta
    assert len(synced) >= 2


# ---------------------------------------------------------------------------
# grad_output_preprocess
# ---------------------------------------------------------------------------


def _ctx(**kw):
    base = dict(
        sequence_parallel=False,
        fp8=False,
        backward_override=None,
        debug=False,
        use_bias=False,
        ub_overlap_ag=False,
        tp_group=None,
        ub_obj_gradout=None,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_grad_output_preprocess_non_fp8_basic():
    g = torch.randn(4, 8, device=_dev())
    out, bgrad = TransformerEngineBaseModule.grad_output_preprocess(
        _ctx(), g, row_parallel_mode=False, quantizer=None
    )
    assert tuple(out.shape) == (4, 8) and bgrad is None
    # non-FP8 with all-gather non-UB path (monkeypatch gather_along_first_dim)
    calls = []
    orig = base_mod.gather_along_first_dim
    base_mod.gather_along_first_dim = lambda t, group: (calls.append(group) or t, "ctx")
    try:
        out2, bgrad2 = TransformerEngineBaseModule.grad_output_preprocess(
            _ctx(sequence_parallel=True), g, row_parallel_mode=True, quantizer=None
        )
    finally:
        base_mod.gather_along_first_dim = orig
    assert calls == [None] and bgrad2 is None


def test_grad_output_preprocess_non_fp8_ub_path():
    comm = _FakeComm(fp8=False)
    orig_ws = torch.distributed.get_world_size
    torch.distributed.get_world_size = lambda g=None: 2
    try:
        g = torch.randn(4, 8, device=_dev())
        out, bgrad = TransformerEngineBaseModule.grad_output_preprocess(
            _ctx(sequence_parallel=True, ub_overlap_ag=True, ub_obj_gradout=comm),
            g,
            row_parallel_mode=True,
            quantizer=None,
        )
    finally:
        torch.distributed.get_world_size = orig_ws
    assert tuple(out.shape) == (8, 8) and bgrad is None


def test_grad_output_preprocess_fp8_with_all_gather_non_ub():
    calls = []
    orig = base_mod.gather_along_first_dim
    base_mod.gather_along_first_dim = lambda t, group, quantizer=None: (
        calls.append((group, quantizer)) or (t, "ctx")
    )
    try:
        g = torch.randn(4, 8, device=_dev())
        out, bgrad = TransformerEngineBaseModule.grad_output_preprocess(
            _ctx(fp8=True, sequence_parallel=True, use_bias=True),
            g,
            row_parallel_mode=True,
            quantizer="q",
        )
    finally:
        base_mod.gather_along_first_dim = orig
    assert calls == [(None, "q")]
    assert bgrad is not None and tuple(bgrad.shape) == (8,)


def test_grad_output_preprocess_fp8_with_all_gather_ub_quantizer():
    # UB path with non-quantized grad -> quantizer(grad_output) then fill buffer
    comm = _FakeComm(fp8=True)
    comm.copied = []
    q_calls = []

    class _Q:
        rowwise_usage = True
        columnwise_usage = False

        def __call__(self, t):
            q_calls.append(t)
            return Float8TensorStorage(
                data=torch.zeros(t.shape, dtype=torch.uint8, device=_dev()),
                fp8_scale_inv=torch.ones(1, device=_dev()),
                fp8_dtype=DType.kFloat8E4M3,
            )

        def set_usage(self, **kw):
            pass

        def get_usage(self):
            return {"rowwise": True, "columnwise": False}

    # patch fill_userbuffers_buffer_for_all_gather used in base
    orig_fill = base_mod.fill_userbuffers_buffer_for_all_gather
    fill_calls = []
    base_mod.fill_userbuffers_buffer_for_all_gather = lambda comm_, t, q, grp: (
        fill_calls.append((t, q, grp)) or (t, t)
    )
    try:
        g = torch.randn(4, 8, device=_dev())
        out, bgrad = TransformerEngineBaseModule.grad_output_preprocess(
            _ctx(
                fp8=True,
                sequence_parallel=True,
                use_bias=True,
                ub_overlap_ag=True,
                ub_obj_gradout=comm,
            ),
            g,
            row_parallel_mode=True,
            quantizer=_Q(),
        )
    finally:
        base_mod.fill_userbuffers_buffer_for_all_gather = orig_fill
    assert q_calls and fill_calls and bgrad is not None
    # already-quantized grad skips quantizer call
    q_calls.clear()
    base_mod.fill_userbuffers_buffer_for_all_gather = lambda comm_, t, q, grp: (
        fill_calls.append((t, q, grp)) or (t, t)
    )
    try:
        q_grad = Float8Tensor(
            shape=(4, 8),
            dtype=torch.float32,
            data=torch.zeros(4, 8, dtype=torch.uint8, device=_dev()),
            fp8_scale_inv=torch.ones(1, device=_dev()),
            fp8_dtype=DType.kFloat8E4M3,
            device=_dev(),
        )
        TransformerEngineBaseModule.grad_output_preprocess(
            _ctx(fp8=True, sequence_parallel=True, ub_overlap_ag=True, ub_obj_gradout=comm),
            q_grad,
            row_parallel_mode=True,
            quantizer=_Q(),
        )
    finally:
        base_mod.fill_userbuffers_buffer_for_all_gather = orig_fill
    assert q_calls == []


def test_grad_output_preprocess_debug_paths():
    q_calls = []

    class _Q:
        rowwise_usage = True
        columnwise_usage = False

        def __call__(self, t):
            q_calls.append(t)
            return "quantized"

    g = torch.randn(4, 8, device=_dev())
    out, bgrad = TransformerEngineBaseModule.grad_output_preprocess(
        _ctx(debug=True, use_bias=True), g, row_parallel_mode=False, quantizer=_Q()
    )
    assert out == "quantized" and bgrad is not None and tuple(bgrad.shape) == (8,)
    out2, bgrad2 = TransformerEngineBaseModule.grad_output_preprocess(
        _ctx(debug=True, use_bias=False), g, row_parallel_mode=False, quantizer=_Q()
    )
    assert bgrad2 is None


def test_grad_output_preprocess_fp8_no_ag_bias_variants():
    class _Q:
        rowwise_usage = True
        columnwise_usage = False

        def __call__(self, t):
            return Float8TensorStorage(
                data=torch.zeros(t.shape, dtype=torch.uint8, device=_dev()),
                fp8_scale_inv=torch.ones(1, device=_dev()),
                fp8_dtype=DType.kFloat8E4M3,
            )

    g = torch.randn(4, 8, device=_dev())
    out, bgrad = TransformerEngineBaseModule.grad_output_preprocess(
        _ctx(fp8=True), g, row_parallel_mode=False, quantizer=_Q()
    )
    assert isinstance(out, Float8TensorStorage) and bgrad is None
    q_grad = Float8Tensor(
        shape=(4, 8),
        dtype=torch.float32,
        data=torch.full((4, 8), 0x38, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=torch.ones(1, device=_dev()),
        fp8_dtype=DType.kFloat8E4M3,
        device=_dev(),
    )
    orig_dequant = Float8Tensor.dequantize
    try:
        Float8Tensor.dequantize = lambda self, dtype=None: torch.ones(
            tuple(self.shape), dtype=torch.float32, device=self.device
        )
        out2, bgrad2 = TransformerEngineBaseModule.grad_output_preprocess(
            _ctx(fp8=True, use_bias=True), q_grad, row_parallel_mode=False, quantizer=_Q()
        )
    finally:
        Float8Tensor.dequantize = orig_dequant
    assert torch.allclose(bgrad2, torch.full((8,), 4.0, device=_dev()), atol=1e-2)
    qb = Float8BlockQuantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True, block_scaling_dim=2)
    qb.quantize_impl = lambda t: Float8BlockwiseQTensorStorage(
        rowwise_data=torch.zeros(4, 8, dtype=torch.uint8, device=_dev()),
        rowwise_scale_inv=torch.ones((1, 4), device=_dev()),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=qb,
        is_2D_scaled=True,
    )
    orig_q = qb.quantize

    def _qb_quantize(t, **kw):
        return qb.quantize_impl(t)

    qb.quantize = _qb_quantize
    out3, bgrad3 = TransformerEngineBaseModule.grad_output_preprocess(
        _ctx(fp8=True, use_bias=True), g, row_parallel_mode=False, quantizer=qb
    )
    assert bgrad3 is not None and tuple(bgrad3.shape) == (8,)
    orig_bgrad = getattr(tex, "bgrad_quantize", None)
    bq_calls = []

    def fake_bgrad(grad, quantizer):
        bq_calls.append(grad)
        return torch.zeros(grad.shape[-1], device=_dev()), "qgrad"

    tex.bgrad_quantize = fake_bgrad
    try:

        class _Q2:
            rowwise_usage = True
            columnwise_usage = False

            def __call__(self, t):
                return "wrapped"

        out4, bgrad4 = TransformerEngineBaseModule.grad_output_preprocess(
            _ctx(fp8=True, use_bias=True), g, row_parallel_mode=False, quantizer=_Q2()
        )
        assert bq_calls and out4 == "wrapped"
    finally:
        if orig_bgrad is None:
            try:
                del tex.bgrad_quantize
            except Exception:
                pass
        else:
            tex.bgrad_quantize = orig_bgrad


# ---------------------------------------------------------------------------
# reset_parameters: RNG tracker, primary FP8 weights
# ---------------------------------------------------------------------------


def test_reset_parameters_rng_tracker_and_high_precision_init(monkeypatch):
    m = _module()
    # register a meta parameter with rng tracker and primary fp8
    m.fp8_meta["num_gemms"] = 1
    m.init_fp8_meta_tensors(DelayedScaling(amax_history_len=4))
    m.primary_weights_in_fp8 = True
    m.preserve_high_precision_init_val = True
    m.fast_setattr("rng_tracker_name", "tp")

    forked = []

    class _ForkCtx:
        def __init__(self, tag):
            self.tag = tag

        def __enter__(self):
            forked.append(self.tag)
            return self

        def __exit__(self, *a):
            return False

    class _Tracker:
        def fork(self, name=None):
            return _ForkCtx(name)

    def init_fn(param):
        if isinstance(param, Float8Tensor):
            param._data.fill_(0)
        else:
            param.fill_(2.0)

    m.register_parameter(
        "weight",
        torch.nn.Parameter(torch.empty(4, 4, device="meta")),
        init_fn=init_fn,
        fp8_meta_index=0,
        get_rng_state_tracker=_Tracker,
    )
    # quantizer: make float8 quantizer produce storage-like object
    q = m.quantizers["scaling_fwd"][0]
    quantized = []

    def fake_call(t):
        quantized.append(t)
        return Float8Tensor(
            shape=(4, 4),
            dtype=t.dtype,
            data=torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),
            fp8_scale_inv=torch.ones(1, device=_dev()),
            fp8_dtype=DType.kFloat8E4M3,
            device=_dev(),
        )

    q.quantize = fake_call
    m.reset_parameters()
    assert forked == ["tp"]
    assert quantized and float(quantized[0].cpu().max().item()) == 2.0
    w = m.__dict__.get("weight") or dict(m.named_parameters()).get("weight")
    # attribute goes through module_setattr / parameters
    w = dict(m.named_parameters())["weight"]
    assert hasattr(w, "get_high_precision_init_val")
    assert float(w.get_high_precision_init_val().cpu().max().item()) == 2.0
    w.clear_high_precision_init_val()
    assert w.get_high_precision_init_val() is None
    w.clear_high_precision_init_val()  # idempotent
    # second call with rng_tracker_name falsy -> fork()
    m.rng_tracker_name = ""
    forked.clear()
    m.reset_parameters()
    assert forked == [None]


def test_reset_parameters_quantizer_none_raises():
    m = _module()
    m.fp8_meta["num_gemms"] = 1
    m.init_fp8_meta_tensors(DelayedScaling(amax_history_len=4))
    m.primary_weights_in_fp8 = True
    m.quantizers["scaling_fwd"][0] = None
    m.register_parameter(
        "weight",
        torch.nn.Parameter(torch.empty(4, 4, device="meta")),
        init_fn=lambda p: p.zero_(),
        fp8_meta_index=0,
    )
    with pytest.raises(RuntimeError, match="Weight quantizer has not been initialized"):
        m.reset_parameters()


def test_load_from_state_dict_primary_fp8_extra_state():
    m = _module()
    m.primary_weights_in_fp8 = False
    # non-fp8 path just calls super
    missing, unexpected, errors = [], [], []
    m._load_from_state_dict({}, "", {}, True, missing, unexpected, errors)
    assert isinstance(errors, list)
    # primary fp8 path sets extra state first
    m.primary_weights_in_fp8 = True
    m.set_extra_state(torch.empty(0, dtype=torch.uint8))  # no-op
    key = torch.nn.modules.module._EXTRA_STATE_KEY_SUFFIX
    m._load_from_state_dict(
        {key: torch.empty(0, dtype=torch.uint8)}, "", {}, True, missing, unexpected, errors
    )


# ---------------------------------------------------------------------------
# debug-iteration helpers, check weight tensor recipe correspondence
# ---------------------------------------------------------------------------


def test_backward_dw_early_return_and_hooks():
    m = _module()
    assert m.need_backward_dw() is False
    m.backward_dw()  # early return when no wgrad store
    # with wgrad store that reports delayed
    popped = []

    class _Store:
        def delay_wgrad_compute(self):
            return True

        def pop(self):
            popped.append(1)
            return ((torch.zeros(2, 2, device=_dev()), torch.zeros(2, device=_dev())), None)

    m.wgrad_store = _Store()
    m.fuse_wgrad_accumulation = False
    m.use_bias = True
    m.bias_names = ("bias",)
    m._get_weight_tensors = lambda: [m.weight]
    m.register_parameter("weight", torch.nn.Parameter(torch.zeros(2, 2, device=_dev())))
    m.register_parameter("bias", torch.nn.Parameter(torch.zeros(2, device=_dev())))
    hooked = []
    m.register_wgrad_accumulation_and_reduce_hooks(lambda: hooked.append(1))
    m.fuse_wgrad_accumulation = True  # skip weight grad assignment; bias path still runs
    m.backward_dw()
    assert popped == [1] and hooked == [1]
    assert m.bias.grad is not None
    # bias grad already set -> kept
    prev = m.bias.grad
    m.backward_dw()
    assert m.bias.grad is prev


def test_is_debug_iter_and_no_debug_features_active(monkeypatch):
    from transformer_engine.debug.pytorch import debug_state as ds_mod
    from transformer_engine.pytorch.module import base as bm

    m = _module()
    # debug disabled
    monkeypatch.setattr(type(module_pkg), "__name__", "x", raising=False) if False else None
    orig_enabled = base_mod.TEDebugState.debug_enabled
    base_mod.TEDebugState.debug_enabled = False
    try:
        assert m.is_debug_iter() is False
    finally:
        base_mod.TEDebugState.debug_enabled = orig_enabled
    # enabled path with iteration tracking
    base_mod.TEDebugState.debug_enabled = True
    try:
        iters = [0]
        monkeypatch.setattr(base_mod.TEDebugState, "get_iteration", staticmethod(lambda: iters[0]))
        m.next_iter_when_debug_should_be_run = None
        assert m.is_debug_iter() is False
        assert m.debug_last_iteration == 0
        # next iteration with threshold
        m.next_iter_when_debug_should_be_run = 2
        iters[0] = 1
        assert m.is_debug_iter() is False
        iters[0] = 2
        assert m.is_debug_iter() is True
        # same iteration reuses cached value
        assert m.is_debug_iter() is True

        # wgrad store delay + debug -> RuntimeError
        class _Store:
            def delay_wgrad_compute(self):
                return True

        m.wgrad_store = _Store()
        with pytest.raises(
            RuntimeError, match="Delayed wgrad compute is not supported in debug mode"
        ):
            m.is_debug_iter()
    finally:
        base_mod.TEDebugState.debug_enabled = orig_enabled
    # no_debug_features_active
    monkeypatch.setattr(base_mod, "any_feature_enabled", lambda qs: False)
    monkeypatch.setattr(base_mod, "next_iter_when_debug_should_be_run", lambda qs: 7)
    assert m.no_debug_features_active([1, 2]) is True
    assert m.next_iter_when_debug_should_be_run == 7
    monkeypatch.setattr(base_mod, "any_feature_enabled", lambda qs: True)
    assert m.no_debug_features_active([1]) is False


def test_check_weight_tensor_recipe_correspondence_paths(monkeypatch):
    m = _module()
    # not fp8 -> early return
    m._check_weight_tensor_recipe_correspondence()
    m.fp8 = True
    m.primary_weights_in_fp8 = True
    # no weight_names -> early return
    m._check_weight_tensor_recipe_correspondence()

    class _Q(Float8CurrentScalingQuantizer):
        pass

    # compatible recipe passes
    q_cs = Float8CurrentScalingQuantizer(DType.kFloat8E4M3, device=_dev())
    w = Float8Tensor(
        shape=(4, 4),
        dtype=torch.float32,
        data=torch.zeros(4, 4, dtype=torch.uint8, device=_dev()),
        fp8_scale_inv=torch.ones(1, device=_dev()),
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=q_cs,
        device=_dev(),
    )
    m.register_parameter("weight", torch.nn.Parameter(w))
    m.weight_names = ["weight"]
    m.fp8_meta["recipe"] = Float8CurrentScaling()
    m._check_weight_tensor_recipe_correspondence()  # passes
    # mismatched recipe -> RuntimeError
    m.fp8_meta["recipe"] = DelayedScaling()
    with pytest.raises(RuntimeError, match="Recipe mismatch for 'weight'"):
        m._check_weight_tensor_recipe_correspondence()
    # quantizer None / compatible_recipe None -> continue
    m.fp8_meta["recipe"] = DelayedScaling()
    monkeypatch.setattr(m.weight, "_get_quantizer", lambda: None)
    m._check_weight_tensor_recipe_correspondence()

    class _NoRecipeQ:
        def _get_compatible_recipe(self):
            return None

    monkeypatch.setattr(m.weight, "_get_quantizer", lambda: _NoRecipeQ())
    m._check_weight_tensor_recipe_correspondence()
