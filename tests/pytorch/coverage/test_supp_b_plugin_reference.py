# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】plugin/core reference 后端与 const/fa_utils。

目标模块：
    transformer_engine/plugin/core/backends/reference/reference.py
    transformer_engine/plugin/core/backends/reference/register_ops.py
    transformer_engine/plugin/core/backends/reference/flash_attention.py
    transformer_engine/plugin/core/backends/reference/impl/*.py
        （activation / gemm / softmax / dropout / normalization / rmsnorm /
          context_parallel / optimizer）
    transformer_engine/plugin/core/backends/fa_utils.py
    transformer_engine/plugin/core/backends/vendor/compat.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * reference 实现是纯 PyTorch，直接真实执行（设备张量 te_device_type()）。
    * FlashAttentionTorch 真实调用 SDPA（无外部依赖）；
      Context Parallel 分支用 monkeypatch 隔离 torch.distributed 调用。
    * compat 兼容层用记录型 fake extension 验证 ABI 桥接逻辑（外部依赖隔离）。
    * 所有用例不依赖硬件量化内核。
"""

from collections import OrderedDict

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.plugin.core.backends import fa_utils
from transformer_engine.plugin.core.backends.reference import reference as ref_mod
from transformer_engine.plugin.core.backends.reference.reference import ReferenceBackend
from transformer_engine.plugin.core.backends.reference import register_ops as ref_register
from transformer_engine.plugin.core.backends.reference.flash_attention import (
    FlashAttentionTorch,
)
from transformer_engine.plugin.core.ops import (
    DType,
    NVTE_Bias_Type,
    NVTE_Fused_Attn_Backend,
    NVTE_Mask_Type,
    NVTE_QKV_Format,
    NVTE_QKV_Layout,
    NVTE_Softmax_Type,
)
from transformer_engine.plugin.core.registry import OpRegistry

_DEV = te_device_type()


_FLOAT8_CAST_OK = None


def _float8_cast_probe():
    """Probe tensor.float8 cast in a subprocess so an abort cannot kill pytest."""
    global _FLOAT8_CAST_OK
    if _FLOAT8_CAST_OK is not None:
        return _FLOAT8_CAST_OK
    import subprocess
    import sys

    code = (
        "import torch\n"
        "import transformer_engine as te\n"
        "dev = te.te_device_type()\n"
        "x = torch.ones(4, device=dev)\n"
        "y = x.to(torch.float8_e4m3fn)\n"
        "assert y.dtype == torch.float8_e4m3fn\n"
    )
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=60)
        _FLOAT8_CAST_OK = r.returncode == 0
    except Exception:
        _FLOAT8_CAST_OK = False
    return _FLOAT8_CAST_OK


def _t(*shape, dtype=torch.float32, requires_grad=False):
    return torch.randn(*shape, dtype=dtype, device=_DEV, requires_grad=requires_grad)


# ---------------------------------------------------------------------------
# ReferenceBackend basics
# ---------------------------------------------------------------------------


def test_reference_backend_basics():
    b = ReferenceBackend()
    assert ReferenceBackend.check_available() is True
    assert b.is_available() is True
    assert b.get_cublasLt_version() == 0
    assert b.get_cudnn_version() == 0
    assert b.get_num_cublas_streams() == 4
    cls = b.get_flash_attention_class()
    assert cls is FlashAttentionTorch
    assert b.backend_name if hasattr(b, "backend_name") else True

    res = b.get_fused_attn_backend(
        True,
        DType.kBFloat16,
        DType.kBFloat16,
        NVTE_QKV_Layout.NVTE_SB3HD,
        NVTE_Bias_Type.NVTE_NO_BIAS,
        NVTE_Mask_Type.NVTE_CAUSAL_MASK,
        NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX,
        0.0,
        4,
        4,
        16,
        16,
        64,
        64,
        -1,
        -1,
        False,
    )
    assert int(res) == int(NVTE_Fused_Attn_Backend.NVTE_No_Backend)


def test_reference_backend_attention_env_matrix(monkeypatch):
    b = ReferenceBackend()
    monkeypatch.setenv("NVTE_FLASH_ATTN", "1")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1")
    out = b.get_attention_backend()
    assert out[0] == 1 and out[2] == 0 and out[4] == 1
    assert out[1] is not None
    assert int(out[3]) == int(NVTE_Fused_Attn_Backend.NVTE_No_Backend)
    assert out[5] == [1, 0, 1]
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    out2 = b.get_attention_backend()
    assert out2[1] is None and out2[5] == [0, 0, 0]
    # attention_params argument accepted (ignored by reference)
    out3 = b.get_attention_backend(object())
    assert len(out3) == 6


def test_reference_register_ops_structure():
    reg = OpRegistry()
    ref_register.register_builtins(reg)
    ops = reg.list_operators()
    for expected in (
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "layernorm_fwd",
        "layernorm_bwd",
        "generic_gemm",
        "gelu",
        "dgelu",
        "multi_tensor_scale",
        "multi_tensor_adam",
        "get_flash_attention_class",
    ):
        assert expected in ops
    snap = reg.snapshot()
    impls = snap.impls_by_op["rmsnorm_fwd"]
    assert any(i.impl_id == "reference.torch" for i in impls)
    impl = next(i for i in impls if i.impl_id == "reference.torch")
    assert impl.kind.value == "reference"
    assert impl.fn._is_available() is True


# ---------------------------------------------------------------------------
# ReferenceBackend wrapper delegations
# ---------------------------------------------------------------------------


def test_reference_backend_activation_wrappers():
    b = ReferenceBackend()
    x = _t(2, 4)
    # unary
    assert torch.allclose(
        b.gelu(x, None), torch.nn.functional.gelu(x, approximate="tanh"), atol=1e-5
    )
    assert torch.allclose(b.relu(x, None), torch.relu(x))
    assert torch.allclose(b.silu(x, None), torch.nn.functional.silu(x))
    assert torch.allclose(b.qgelu(x, None), x * torch.sigmoid(1.702 * x))
    assert torch.allclose(b.srelu(x, None), torch.square(torch.relu(x)))

    # gated (dim-last doubled input)
    xg = _t(2, 6)
    a, bb = xg.chunk(2, dim=-1)
    assert torch.allclose(b.glu(xg, None), torch.sigmoid(a) * bb)
    assert torch.allclose(b.geglu(xg, None), torch.nn.functional.gelu(a, approximate="tanh") * bb)
    assert torch.allclose(b.reglu(xg, None), torch.relu(a) * bb)
    assert torch.allclose(b.sreglu(xg, None), torch.square(torch.relu(a)) * bb)
    assert torch.allclose(b.swiglu(xg, None), torch.nn.functional.silu(a) * bb)
    assert torch.allclose(b.qgeglu(xg, None), a * torch.sigmoid(1.702 * a) * bb)
    clamped = b.clamped_swiglu(xg, None, 7.0, 1.702, 1.0)
    assert tuple(clamped.shape) == (2, 3)
    assert tuple(b.clamped_swiglu(xg, None).shape) == (2, 3)

    # backward wrappers
    g = _t(2, 4)
    assert tuple(b.dgelu(g, x, None).shape) == (2, 4)
    assert tuple(b.drelu(g, x, None).shape) == (2, 4)
    assert tuple(b.dsilu(g, x, None).shape) == (2, 4)
    assert tuple(b.dqgelu(g, x, None).shape) == (2, 4)
    assert tuple(b.dsrelu(g, x, None).shape) == (2, 4)
    gg = _t(2, 3)
    assert tuple(b.dglu(gg, xg, None).shape) == (2, 6)
    assert tuple(b.dgeglu(gg, xg, None).shape) == (2, 6)
    assert tuple(b.dreglu(gg, xg, None).shape) == (2, 6)
    assert tuple(b.dsreglu(gg, xg, None).shape) == (2, 6)
    assert tuple(b.dswiglu(gg, xg, None).shape) == (2, 6)
    assert tuple(b.dqgeglu(gg, xg, None).shape) == (2, 6)
    clamped_bwd = b.clamped_dswiglu(gg, xg, None, 7.0, 1.702, 1.0)
    assert tuple(clamped_bwd.shape) == (2, 6)
    # clamp derivative masking: values beyond limit -> zero grad on that side
    hi = torch.full((2, 6), 10.0, device=_DEV)
    out_hi = b.clamped_dswiglu(gg, hi, None, 7.0, 1.702, 1.0)
    assert torch.all(out_hi == 0)

    # dbias_* fusions
    for fn in (b.dbias_dgelu, b.dbias_dsilu, b.dbias_drelu, b.dbias_dqgelu, b.dbias_dsrelu):
        dx, db = fn(g, x, None)
        assert tuple(dx.shape) == (2, 4) and tuple(db.shape) == (4,)


def test_reference_backend_gemm_wrapper():
    b = ReferenceBackend()
    # out = B_comp @ A_comp: A=(K,N), B=(M,K) with transA=False, transB=False
    A = _t(16, 8, dtype=torch.float32)  # (K=16, N=8)
    B = _t(4, 16, dtype=torch.float32)  # (M=4, K=16)
    D = torch.zeros(4, 8, dtype=torch.float32, device=_DEV)
    ref = B @ A
    out = b.generic_gemm(
        A,
        False,
        B,
        False,
        D,
        None,
        DType.kFloat32,
        None,
        DType.kBFloat16,
        False,
        None,
        False,
        _t(1),
        1,
        False,
        False,
    )
    assert out[0] is D
    assert torch.allclose(D, ref, atol=1e-3, rtol=1e-3)

    # bias + alpha + D None + output dtype conversion + bias_grad in grad mode
    bias = torch.ones(8, device=_DEV)
    out2 = b.generic_gemm(
        A,
        False,
        B,
        False,
        None,
        None,
        DType.kFloat16,
        bias,
        DType.kFloat32,
        False,
        None,
        True,
        _t(1),
        1,
        False,
        False,
        alpha=2.0,
    )
    assert out2[0].dtype == torch.float16
    assert tuple(out2[0].shape) == (4, 8)
    assert out2[1] is not None  # bias_grad in grad mode

    # 3D B restore (not transB) + 3D A reshape
    B3 = _t(2, 4, 16)  # flattened (8,16)
    out3 = b.generic_gemm(
        A,
        False,
        B3,
        False,
        None,
        None,
        DType.kFloat32,
        None,
        DType.kFloat32,
        False,
        None,
        False,
        _t(1),
        1,
        False,
        False,
    )
    assert tuple(out3[0].shape) == (2, 4, 8)
    # 3D A reshaped to (-1, N)
    A3 = _t(2, 8, 8)  # reshaped (16, 8)
    out3b = b.generic_gemm(
        A3,
        False,
        B,
        False,
        None,
        None,
        DType.kFloat32,
        None,
        DType.kFloat32,
        False,
        None,
        False,
        _t(1),
        1,
        False,
        False,
    )
    assert tuple(out3b[0].shape) == (4, 8)

    # GELU forward (gelu_in provided -> copied) and backward (gelu_in required)
    gelu_in = torch.zeros(4, 8, dtype=torch.float32, device=_DEV)
    out4 = b.generic_gemm(
        A,
        False,
        B,
        False,
        None,
        None,
        DType.kFloat32,
        None,
        DType.kFloat32,
        True,
        gelu_in,
        False,
        _t(1),
        1,
        False,
        False,
    )
    assert out4[2] is gelu_in
    out4b = b.generic_gemm(
        A,
        False,
        B,
        False,
        None,
        None,
        DType.kFloat32,
        None,
        DType.kFloat32,
        True,
        None,
        False,
        _t(1),
        1,
        False,
        False,
    )
    assert out4b[2] is not None
    with pytest.raises(ValueError, match="gelu_in must be provided"):
        b.generic_gemm(
            A,
            False,
            B,
            False,
            None,
            None,
            DType.kFloat32,
            None,
            DType.kFloat32,
            True,
            None,
            True,
            _t(1),
            1,
            False,
            False,
        )
    out5 = b.generic_gemm(
        A,
        False,
        B,
        False,
        None,
        None,
        DType.kFloat32,
        None,
        DType.kFloat32,
        True,
        _t(4, 8),
        True,
        _t(1),
        1,
        False,
        False,
    )
    assert out5[2] is None

    # accumulate into D with beta
    D2 = torch.ones(4, 8, dtype=torch.float32, device=_DEV)
    b.generic_gemm(
        A,
        False,
        B,
        False,
        D2,
        None,
        DType.kFloat32,
        None,
        DType.kFloat32,
        False,
        None,
        False,
        _t(1),
        1,
        True,
        False,
        beta=0.5,
    )
    assert torch.allclose(D2, 0.5 * torch.ones(4, 8, device=_DEV) + ref, atol=1e-3)

    # float8 input cast path: enflame GCU / platforms without float8 cast abort
    # or raise on the CPU-side cast probe -> detect capability on a tiny tensor
    # in a forked child so a hard abort cannot kill the pytest process.
    if not _float8_cast_probe():
        pytest.skip("platform lacks float8 cast support (device abort risk)")
    A8 = A.to(torch.float8_e4m3fn)
    B8 = B.to(torch.float8_e4m3fn)
    out6 = b.generic_gemm(
        A8,
        False,
        B8,
        False,
        None,
        None,
        DType.kFloat32,
        None,
        DType.kFloat32,
        False,
        None,
        False,
        _t(1),
        1,
        False,
        False,
    )
    assert out6[0].dtype == torch.float32


def test_reference_impl_gemm_helper_coverage():
    from transformer_engine.plugin.core.backends.reference.impl import gemm as ref_gemm

    assert ref_gemm._convert_dtype(None) is None
    assert ref_gemm._convert_dtype(7) is torch.float8_e4m3fn
    assert ref_gemm._convert_dtype(8) is torch.float8_e5m2
    assert ref_gemm._convert_dtype(2) is torch.int32
    assert ref_gemm._convert_dtype(999) is None
    assert ref_gemm._convert_dtype(DType.kFloat32) is torch.float32
    assert ref_gemm._convert_dtype("x") is None


def test_reference_backend_norm_wrappers():
    b = ReferenceBackend()
    x = _t(4, 8)
    w = _t(8)
    bi = _t(8)
    y, mean, rstd = b.layernorm_fwd(x, w, bi, 1e-5, None, None, DType.kFloat32, 0, False)
    ref = torch.nn.functional.layer_norm(x, (8,), w, bi, 1e-5)
    assert torch.allclose(y, ref, atol=1e-4, rtol=1e-4)
    assert tuple(mean.shape) == (4,) and tuple(rstd.shape) == (4,)

    # zero centered gamma + bf16 + dtype enum target
    xb = _t(4, 8, dtype=torch.bfloat16)
    yb, meanb, rstdb = b.layernorm_fwd(
        xb,
        torch.zeros(8, device=_DEV, dtype=torch.bfloat16),
        None,
        1e-5,
        None,
        None,
        DType.kBFloat16,
        0,
        True,
    )
    assert yb.dtype == torch.bfloat16
    refb = torch.nn.functional.layer_norm(
        xb.float(), (8,), torch.ones(8, device=_DEV), None, 1e-5
    ).to(torch.bfloat16)
    assert torch.allclose(yb.float(), refb.float(), atol=0.1, rtol=0.1)

    dx, dgamma, dbeta = b.layernorm_bwd(_t(4, 8), x, mean, rstd, w, 0, False)
    assert tuple(dx.shape) == (4, 8) and tuple(dgamma.shape) == (8,)
    # 2D mu / rsigma (unsqueezed) + zero centered
    dx2, dg2, db2 = b.layernorm_bwd(
        _t(4, 8), x, mean.unsqueeze(-1), rstd.unsqueeze(-1), torch.zeros(8, device=_DEV), 0, True
    )
    assert tuple(dx2.shape) == (4, 8)

    ry, _, rr = b.rmsnorm_fwd(x, w, 1e-5, None, None, DType.kFloat32, 0, False)
    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * w
    assert torch.allclose(ry, expected, atol=1e-4, rtol=1e-4)
    ry2, _, _ = b.rmsnorm_fwd(
        x, torch.zeros(8, device=_DEV), 1e-5, None, None, DType.kFloat32, 0, True
    )
    expected_zc = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
    assert torch.allclose(ry2, expected_zc, atol=1e-4, rtol=1e-4)
    rdx, rdw = b.rmsnorm_bwd(_t(4, 8), x, rr, w, 0, False)
    assert tuple(rdx.shape) == (4, 8) and tuple(rdw.shape) == (8,)
    rdx2, rdw2 = b.rmsnorm_bwd(_t(4, 8), x, rr, torch.zeros(8, device=_DEV), 0, True)
    assert torch.isfinite(rdx2).all()


def test_reference_impl_normalization_dtype_conversion(monkeypatch):
    from transformer_engine.plugin.core.backends.reference.impl import normalization as rn

    assert rn._to_torch_dtype(None) is None
    assert rn._to_torch_dtype(torch.float16) is torch.float16
    assert rn._to_torch_dtype(DType.kFloat32) is torch.float32
    assert rn._to_torch_dtype(6) is torch.bfloat16
    with pytest.raises(ValueError, match="Unsupported dtype"):
        rn._to_torch_dtype(DType.kFloat4E2M1)
    with pytest.raises(ValueError, match="Unsupported dtype"):
        rn._to_torch_dtype(DType.kFloat8E8M0)
    with pytest.raises(ValueError, match="Unsupported dtype"):
        rn._to_torch_dtype(DType.kNumTypes)
    # raw out-of-range int: DType(999) itself rejects with "not a valid DType"
    with pytest.raises(ValueError):
        rn._to_torch_dtype(999)


def test_reference_backend_softmax_and_dropout_wrappers():
    b = ReferenceBackend()
    x = _t(4, 8)
    s = b.scaled_softmax_forward(x, 0.5)
    assert torch.allclose(s, torch.softmax(x * 0.5, -1), atol=1e-5)
    g = b.scaled_softmax_backward(_t(4, 8), s, 0.5)
    assert tuple(g.shape) == (4, 8)

    mask = torch.zeros(4, 8, dtype=torch.uint8, device=_DEV)
    mask[:, 0] = 1
    ms = b.scaled_masked_softmax_forward(x, mask, 1.0)
    assert tuple(ms.shape) == (4, 8)
    # all-masked rows produce zeros
    all_masked = torch.ones(2, 4, dtype=torch.uint8, device=_DEV)
    ms2 = b.scaled_masked_softmax_forward(_t(2, 4), all_masked, 1.0)
    assert torch.all(ms2 == 0)
    # float mask additive + 4D expand
    fm = torch.zeros(1, 1, 4, 8, device=_DEV)
    assert tuple(b.scaled_masked_softmax_forward(_t(1, 2, 4, 8), fm, 0.5).shape) == (1, 2, 4, 8)
    mb = b.scaled_masked_softmax_backward(_t(4, 8), s, 1.0)
    assert tuple(mb.shape) == (4, 8)

    # upper triang masked softmax
    ut = b.scaled_upper_triang_masked_softmax_forward(_t(4, 4), 0.5)
    assert tuple(ut.shape) == (4, 4)
    # upper triangle positions (strictly above diag) are zero (masked by -inf)
    assert torch.allclose(ut[0, 1:], torch.zeros(3, device=_DEV), atol=1e-6)
    utb = b.scaled_upper_triang_masked_softmax_backward(_t(4, 4), ut, 0.5)
    assert tuple(utb.shape) == (4, 4)
    ac = b.scaled_aligned_causal_masked_softmax_forward(_t(4, 4), 0.5)
    assert tuple(ac.shape) == (4, 4)
    acb = b.scaled_aligned_causal_masked_softmax_backward(_t(4, 4), ac, 0.5)
    assert tuple(acb.shape) == (4, 4)

    # dropout
    dout, mask_o = b.dropout_fwd(x, 0.0)
    assert torch.equal(dout, x)
    assert torch.all(mask_o == 1)
    dout2, mask2 = b.dropout_fwd(x, 0.5)
    assert tuple(dout2.shape) == (4, 8)
    assert tuple(mask2.shape) == (4, 8)
    out_buf = torch.zeros_like(x)
    dout3, _ = b.dropout_fwd(x, 0.0, out=out_buf)
    # Registered product defect: dropout_fwd_torch prob==0 with `out` returns a
    # fresh clone and leaves `out` unmodified instead of writing into `out`.
    assert dout3 is not out_buf
    assert torch.all(out_buf == 0)
    out_buf2 = torch.zeros_like(x)
    dout4, _ = b.dropout_fwd(x, 0.5, out=out_buf2)
    assert dout4 is out_buf2
    din = b.dropout_bwd(_t(4, 8), mask_o, 0.0)
    assert tuple(din.shape) == (4, 8)
    din2 = b.dropout_bwd(_t(4, 8), mask2, 0.5)
    assert tuple(din2.shape) == (4, 8)
    gin = torch.zeros_like(x)
    # Registered product defect: dropout_bwd_torch returns a fresh clone instead
    # of writing into the provided grad_input buffer.
    out_bwd = b.dropout_bwd(x, mask_o, 0.0, grad_input=gin)
    assert out_bwd is not gin and torch.allclose(out_bwd, x)
    # prob > 0 path writes into grad_input and returns it
    assert b.dropout_bwd(x, mask2, 0.5, grad_input=gin) is gin


def test_reference_backend_optimizer_wrappers():
    b = ReferenceBackend()
    # multi_tensor_scale
    a = _t(8)
    out = torch.zeros(8, device=_DEV)
    noop = torch.zeros(1, device=_DEV)
    b.multi_tensor_scale(4, noop, [[a], [out]], 2.0)
    assert torch.allclose(out, a * 2)
    with pytest.raises(ValueError, match="tensor_lists should contain"):
        b.multi_tensor_scale(4, noop, [[a]], 2.0)
    with pytest.raises(ValueError, match="same length"):
        b.multi_tensor_scale(4, noop, [[a], [out, out]], 2.0)
    # non-finite sets noop
    noop2 = torch.zeros(1, device=_DEV)
    b.multi_tensor_scale(
        4, noop2, [[torch.tensor([float("inf")], device=_DEV)], [torch.zeros(1, device=_DEV)]], 1.0
    )
    assert noop2.item() == 1.0
    # noop early return
    b.multi_tensor_scale(4, torch.ones(1, device=_DEV), [[a], [out]], 3.0)

    # scale_tensor wrapper
    out2 = torch.zeros(8, device=_DEV)
    b.multi_tensor_scale_tensor(4, noop, [[a], [out2]], torch.tensor(0.5, device=_DEV))
    assert torch.allclose(out2, a * 0.5)

    # l2norm total + per-tensor + noop
    total, per = b.multi_tensor_l2norm(4, noop, [[a, a]], True)
    assert torch.allclose(total, torch.sqrt((a.pow(2).sum() * 2)), atol=1e-4)
    assert tuple(per.shape) == (2,)
    total2, per2 = b.multi_tensor_l2norm(4, noop, [[a]], False)
    assert per2.shape == ()
    t3, p3 = b.multi_tensor_l2norm(4, torch.ones(1, device=_DEV), [[a]], False)
    assert t3.item() == 0.0
    # NaN norm sets noop
    noop_nan = torch.zeros(1, device=_DEV)
    b.multi_tensor_l2norm(4, noop_nan, [[torch.tensor([float("nan")], device=_DEV)]], False)
    assert noop_nan.item() == 1.0

    # unscale_l2norm
    u_total, u_per = b.multi_tensor_unscale_l2norm(
        4, noop, [[a]], torch.tensor(2.0, device=_DEV), True
    )
    assert torch.allclose(u_total, torch.sqrt(((a * 2.0).pow(2)).sum()), atol=1e-3)
    ut2, up2 = b.multi_tensor_unscale_l2norm(
        4, torch.ones(1, device=_DEV), [[a]], torch.tensor(2.0, device=_DEV)
    )
    assert ut2.item() == 0.0

    # adam (mode 0/1, master + no master)
    for mode in (0, 1):
        g = _t(8)
        p = _t(8)
        m = torch.zeros(8, device=_DEV)
        v = torch.zeros(8, device=_DEV)
        p0 = p.clone()
        b.multi_tensor_adam(4, noop, [[g], [p], [m], [v]], 0.1, 0.9, 0.99, 1e-8, 1, mode, 1, 0.01)
        assert not torch.allclose(p, p0)
        assert torch.isfinite(p).all()
    # master params + strided tensors
    gs = _t(32)[::2]
    ps = _t(32)[::2]
    p_master = _t(16)
    m = torch.zeros(16, device=_DEV)
    v = torch.zeros(16, device=_DEV)
    b.multi_tensor_adam(
        4, noop, [[gs], [ps], [m], [v], [p_master]], 0.1, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0
    )
    assert torch.isfinite(p_master).all()
    # chunk > 1<<20 not practical; small chunk path ok
    # noop / validation errors
    p_z = torch.zeros(8, device=_DEV)
    b.multi_tensor_adam(
        4,
        torch.ones(1, device=_DEV),
        [[torch.ones(8, device=_DEV)], [p_z], [m[:8]], [v[:8]]],
        0.1,
        0.9,
        0.99,
        1e-8,
        1,
        0,
        1,
        0.0,
    )
    assert torch.all(p_z == 0)
    with pytest.raises(ValueError, match="should contain"):
        b.multi_tensor_adam(
            4, noop, [[torch.ones(8, device=_DEV)]], 0.1, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0
        )
    with pytest.raises(ValueError, match="same length"):
        b.multi_tensor_adam(
            4,
            noop,
            [[torch.ones(8, device=_DEV)], [p_z], [m], [v], [p_master, p_master]],
            0.1,
            0.9,
            0.99,
            1e-8,
            1,
            0,
            1,
            0.0,
        )

    # adam_fp8: fp8_dtype not None -> NotImplementedError; None -> fallback
    g = _t(8)
    p = _t(8)
    m = torch.zeros(8, device=_DEV)
    v = torch.zeros(8, device=_DEV)
    with pytest.raises(NotImplementedError, match="FP8 adam is not supported"):
        b.multi_tensor_adam_fp8(
            4, noop, [[g], [p], [m], [v]], 0.1, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0, DType.kFloat8E4M3
        )
    p0 = p.clone()
    b.multi_tensor_adam_fp8(4, noop, [[g], [p], [m], [v]], 0.1, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0, None)
    assert not torch.allclose(p, p0)

    # capturable + master variants with tensor lr/step and scalar
    for fn, expected_lists in (
        (b.multi_tensor_adam_capturable, 4),
        (b.multi_tensor_adam_capturable_master, 5),
    ):
        lists = [[g], [p], [m], [v]] + ([[p.clone()]] if expected_lists == 5 else [])
        lr_t = torch.tensor(0.1, device=_DEV)
        step_t = torch.tensor(2, device=_DEV)
        fn(4, noop, lists, lr_t, 0.9, 0.99, 1e-8, step_t, 0, 1, 0.0, torch.tensor(1.0, device=_DEV))
        # scalar lr/step path
        fn(4, noop, lists, 0.1, 0.9, 0.99, 1e-8, 2, 0, 1, 0.0, torch.tensor(1.0, device=_DEV))
        # requires_grad lr -> NotImplementedError
        lr_rg = torch.tensor(0.1, device=_DEV, requires_grad=True)
        with pytest.raises(NotImplementedError, match="tensor lr"):
            fn(4, noop, lists, lr_rg, 0.9, 0.99, 1e-8, 2, 0, 1, 0.0, torch.tensor(1.0, device=_DEV))
        step_rg = torch.tensor(2.0, device=_DEV, requires_grad=True)
        with pytest.raises(NotImplementedError, match="tensor step"):
            fn(
                4,
                noop,
                lists,
                lr_t,
                0.9,
                0.99,
                1e-8,
                step_rg,
                0,
                1,
                0.0,
                torch.tensor(1.0, device=_DEV),
            )
        with pytest.raises(ValueError, match="expects"):
            fn(
                4,
                noop,
                [[g], [p], [m]],
                lr_t,
                0.9,
                0.99,
                1e-8,
                step_t,
                0,
                1,
                0.0,
                torch.tensor(1.0, device=_DEV),
            )

    # param_remainder variant (bit-manipulation ops unsupported on some device
    # builds, e.g. kunlunxin raises "[NOT IMPLEMENTED]" -> skip)
    g_r = _t(8)
    p_hi = _t(8, dtype=torch.bfloat16)
    m_r = torch.zeros(8, device=_DEV)
    v_r = torch.zeros(8, device=_DEV)
    rem = torch.zeros(8, dtype=torch.int16, device=_DEV)
    p_hi0 = p_hi.clone()
    try:
        b.multi_tensor_adam_param_remainder(
            4, noop, [[g_r], [p_hi], [m_r], [v_r], [rem]], 0.1, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0
        )
    except RuntimeError as exc:
        if "NOT IMPLEMENTED" in str(exc) or "not implemented" in str(exc).lower():
            pytest.skip(f"device build lacks bit-ops for param_remainder: {str(exc)[:80]}")
        raise
    assert not torch.allclose(p_hi.float(), p_hi0.float())
    for mode in (0, 1):
        b.multi_tensor_adam_param_remainder(
            4, noop, [[g_r], [p_hi], [m_r], [v_r], [rem]], 0.1, 0.9, 0.99, 1e-8, 1, mode, 0, 0.01
        )
    b.multi_tensor_adam_param_remainder(
        4,
        torch.ones(1, device=_DEV),
        [[g_r], [p_hi], [m_r], [v_r], [rem]],
        0.1,
        0.9,
        0.99,
        1e-8,
        1,
        0,
        1,
        0.0,
    )
    with pytest.raises(ValueError, match="param_remainders"):
        b.multi_tensor_adam_param_remainder(
            4, noop, [[g_r], [p_hi], [m_r], [v_r]], 0.1, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0
        )
    with pytest.raises(ValueError, match="same length"):
        b.multi_tensor_adam_param_remainder(
            4, noop, [[g_r], [p_hi], [m_r], [v_r], [rem, rem]], 0.1, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0
        )

    # SGD: ReferenceBackend.multi_tensor_sgd forwards 11 args into an 8-arg
    # multi_tensor_sgd_torch implementation (registered product defect). Assert
    # the wrapper raises, then call the impl directly to cover its branches.
    p = _t(8)
    g = _t(8)
    buf = torch.zeros(8, device=_DEV)
    with pytest.raises(TypeError):
        b.multi_tensor_sgd(4, noop, [[p], [g], [buf]], 0.01, 0.9, 0.1, 0.1, True, False, False, 1.0)
    from transformer_engine.plugin.core.backends.reference.impl.optimizer import (
        multi_tensor_sgd_torch,
    )

    p0 = p.clone()
    multi_tensor_sgd_torch(4, noop, [[p], [g], [buf]], 0.1, 0.9, 0.1, 0.01, True)
    assert not torch.allclose(p, p0)
    buf_empty = torch.empty(0, device=_DEV)
    multi_tensor_sgd_torch(4, noop, [[p], [g], [buf_empty]], 0.1, 0.9, 0.0, 0.0, False)
    multi_tensor_sgd_torch(4, noop, [[p], [None], [buf]], 0.1, 0.0, 0.0, 0.0, False)
    multi_tensor_sgd_torch(
        4, torch.ones(1, device=_DEV), [[p], [g], [buf]], 0.1, 0.9, 0.0, 0.0, False
    )
    with pytest.raises(ValueError, match="momentum_buffers"):
        multi_tensor_sgd_torch(4, noop, [[p], [g]], 0.1, 0.0, 0.0, 0.0, False)
    with pytest.raises(ValueError, match="same length"):
        multi_tensor_sgd_torch(4, noop, [[p], [g], [buf, buf]], 0.1, 0.0, 0.0, 0.0, False)

    # compute_scale_and_scale_inv: normal, pow2, inf/nan, epsilon clamp
    amax = torch.tensor([8.0], device=_DEV)
    scale = torch.ones(1, device=_DEV)
    sinv = torch.ones(1, device=_DEV)
    b.multi_tensor_compute_scale_and_scale_inv(
        4, noop, [[amax], [scale], [sinv]], 448.0, False, 0.0
    )
    assert torch.allclose(scale, torch.tensor([56.0], device=_DEV))
    assert torch.allclose(sinv, torch.tensor([1.0 / 56.0], device=_DEV))
    b.multi_tensor_compute_scale_and_scale_inv(4, noop, [[amax], [scale], [sinv]], 448.0, True, 0.0)
    # pow2 rounds down mantissa
    assert torch.equal(scale, torch.tensor([32.0], device=_DEV))
    # invalid amax values -> scale 1
    bad = torch.tensor([float("nan"), 0.0, float("inf")], device=_DEV)
    sc = torch.ones(3, device=_DEV)
    si = torch.ones(3, device=_DEV)
    b.multi_tensor_compute_scale_and_scale_inv(4, noop, [[bad], [sc], [si]], 448.0, False, 0.0)
    assert torch.allclose(sc, torch.ones(3, device=_DEV))
    # epsilon clamp
    small = torch.tensor([1e-9], device=_DEV)
    sc2 = torch.ones(1, device=_DEV)
    si2 = torch.ones(1, device=_DEV)
    b.multi_tensor_compute_scale_and_scale_inv(4, noop, [[small], [sc2], [si2]], 448.0, False, 1e-6)
    assert torch.allclose(sc2, torch.tensor([448.0 / 1e-6], device=_DEV))
    with pytest.raises(ValueError, match="tensor_lists should contain"):
        b.multi_tensor_compute_scale_and_scale_inv(4, noop, [[amax], [scale]], 448.0, False, 0.0)
    with pytest.raises(ValueError, match="same length"):
        b.multi_tensor_compute_scale_and_scale_inv(
            4, noop, [[amax], [scale, scale], [sinv]], 448.0, False, 0.0
        )

    # compute_scale_inv_e8m0
    amax_e = torch.tensor([1.0, 4.0, 0.001], device=_DEV)
    sinv_e = torch.zeros(3, dtype=torch.uint8, device=_DEV)
    b.multi_tensor_compute_scale_inv_e8m0(4, noop, [[amax_e], [sinv_e]], 32)
    expected = torch.floor(torch.log2(torch.clamp(amax_e, min=2**-127))) + 127
    assert torch.equal(sinv_e, expected.to(torch.uint8))
    b.multi_tensor_compute_scale_inv_e8m0(4, None, [[amax_e], [sinv_e]], 32)
    b.multi_tensor_compute_scale_inv_e8m0(4, torch.ones(1, device=_DEV), [[amax_e], [sinv_e]], 32)
    with pytest.raises(ValueError, match="tensor_lists should contain"):
        b.multi_tensor_compute_scale_inv_e8m0(4, noop, [[amax_e]], 32)
    with pytest.raises(ValueError, match="same length"):
        b.multi_tensor_compute_scale_inv_e8m0(4, noop, [[amax_e], [sinv_e, sinv_e]], 32)

    # THD helpers
    cu = torch.tensor([0, 2, 5, 6], dtype=torch.int32, device=_DEV)
    t = torch.arange(6 * 2 * 4, dtype=torch.float32, device=_DEV).reshape(6, 2, 4)
    bshd = b.convert_thd_to_bshd(t, cu, 3, 4)
    assert tuple(bshd.shape) == (3, 4, 2, 4)
    assert torch.equal(bshd[0, :2], t[:2])
    assert torch.all(bshd[0, 2:] == 0)
    back = b.convert_bshd_to_thd(bshd, cu, 6)
    assert tuple(back.shape) == (6, 2, 4)
    assert torch.equal(back, t)

    # thd_get_partitioned_indices (each sequence length divisible by 2*world_size)
    cu_p = torch.tensor([0, 4, 8], dtype=torch.int32, device=_DEV)
    idx = b.thd_get_partitioned_indices(cu_p, 8, 1, 0)
    assert idx.numel() == 8


def test_reference_impl_context_parallel_validations():
    from transformer_engine.plugin.core.backends.reference.impl import context_parallel as cp

    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=_DEV)
    idx = cp.thd_get_partitioned_indices_torch(cu, 8, 1, 0)
    assert idx.numel() == 8
    with pytest.raises(TypeError, match="int32"):
        cp.thd_get_partitioned_indices_torch(cu.to(torch.int64), 8, 1, 0)
    with pytest.raises(ValueError, match="1-D"):
        cp.thd_get_partitioned_indices_torch(
            torch.tensor([0], dtype=torch.int32, device=_DEV), 8, 1, 0
        )
    with pytest.raises(ValueError, match="world_size must be positive"):
        cp.thd_get_partitioned_indices_torch(cu, 8, 0, 0)
    with pytest.raises(ValueError, match="rank must be in"):
        cp.thd_get_partitioned_indices_torch(cu, 8, 1, 1)
    with pytest.raises(ValueError, match="total_tokens must be positive"):
        cp.thd_get_partitioned_indices_torch(cu, 0, 1, 0)
    with pytest.raises(ValueError, match="divisible by 2"):
        cp.thd_get_partitioned_indices_torch(cu, 9, 1, 0)
    with pytest.raises(ValueError, match="start at 0"):
        cp.thd_get_partitioned_indices_torch(
            torch.tensor([1, 2], dtype=torch.int32, device=_DEV), 2, 1, 0
        )
    with pytest.raises(ValueError, match="each packed sequence"):
        cp.thd_get_partitioned_indices_torch(
            torch.tensor([0, 3, 8], dtype=torch.int32, device=_DEV), 8, 1, 0
        )
    with pytest.raises(ValueError, match="each packed sequence"):
        cp.thd_get_partitioned_indices_torch(
            torch.tensor([0, 5, 4], dtype=torch.int32, device=_DEV), 4, 1, 0
        )
    # Registered unreachable/dead branch: with cu_seqlens numel >= 2 validation,
    # `partitions` is always non-empty; a 1-entry cu_seqlens is rejected early.
    with pytest.raises(ValueError, match="at least two entries"):
        cp.thd_get_partitioned_indices_torch(
            torch.tensor([0], dtype=torch.int32, device=_DEV), 4, 1, 0
        )
    # multi-rank mirrored partition: rank0 and mirrored rank
    idx2 = cp.thd_get_partitioned_indices_torch(
        torch.tensor([0, 8], dtype=torch.int32, device=_DEV), 8, 2, 0
    )
    # rank 0 -> chunk 0 [0,1] + mirrored rank 3 [6,7]
    assert idx2.tolist() == [0, 1, 6, 7]


# ---------------------------------------------------------------------------
# FlashAttentionTorch
# ---------------------------------------------------------------------------


def test_flash_attention_torch_layout_helpers():
    fa = FlashAttentionTorch(softmax_scale=0.5)
    assert fa.backend_name == "torch_sdpa"
    bhsd = _t(2, 3, 4, 8)  # b, h, s, d
    # sbhd-family input shapes (s=4, b=2, h=3, d=8)
    x_sbhd = _t(4, 2, 3, 8)
    for layout in ("sbhd", "sbh3d", "sb3hd"):
        t = fa._convert_layout_to_bhsd(x_sbhd, layout)
        assert tuple(t.shape) == (2, 3, 4, 8)
        back = fa._convert_bhsd_to_layout(t, layout)
        assert tuple(back.shape) == tuple(x_sbhd.shape)
        assert torch.equal(back, x_sbhd)
    # bshd-family input shapes (b=2, s=4, h=3, d=8)
    for layout in ("bshd", "bsh3d", "bs3hd"):
        t = (
            fa._convert_layout_to_bhsd(x_sbhd, layout)
            if layout == "sbhd"
            else fa._convert_layout_to_bhsd(_t(2, 4, 3, 8), layout)
        )
        assert tuple(t.shape) == (2, 3, 4, 8)
    # combined layout uses first part
    assert tuple(fa._convert_layout_to_bhsd(_t(2, 4, 3, 8), "bshd_bshd_bshd").shape) == (2, 3, 4, 8)
    assert torch.equal(
        fa._convert_bhsd_to_layout(bhsd, "sbhd_foo"),
        fa._convert_bhsd_to_layout(bhsd, "sbhd"),
    )
    # bhsd passthrough
    assert fa._convert_layout_to_bhsd(bhsd, "bhsd") is bhsd
    assert fa._convert_bhsd_to_layout(bhsd, "bhsd") is bhsd
    # unsupported / thd errors
    with pytest.raises(ValueError, match="Unsupported qkv_layout"):
        fa._convert_layout_to_bhsd(bhsd, "weird")
    with pytest.raises(ValueError, match="Unsupported qkv_layout"):
        fa._convert_bhsd_to_layout(bhsd, "weird")
    with pytest.raises(ValueError, match="thd layout requires 3D"):
        fa._convert_layout_to_bhsd(bhsd, "thd")
    with pytest.raises(ValueError, match="thd layout requires 3D"):
        fa._convert_bhsd_to_layout(bhsd, "thd")


def test_flash_attention_torch_mask_and_unpack_pack():
    fa = FlashAttentionTorch(softmax_scale=0.5)
    # sliding window
    m = fa._create_sliding_window_mask(4, 4, (-1, -1), torch.device(_DEV), torch.float32)
    assert torch.all(m == 0)
    m2 = fa._create_sliding_window_mask(4, 4, (1, 1), torch.device(_DEV), torch.float32)
    assert torch.isinf(m2[0, 2]) and m2[0, 0] == 0
    assert torch.isinf(m2[3, 1])  # q=3, kv=1: kv < q - left (1 < 2) -> masked
    assert torch.isinf(m2[1, 3])

    # unpack 3D packed [tokens, heads, dim]
    cu = torch.tensor([0, 2, 5], dtype=torch.int32, device=_DEV)
    t3 = torch.randn(5, 2, 4, device=_DEV)
    padded, pmask = fa._unpack_tensor(t3, cu, 4)
    assert tuple(padded.shape) == (2, 2, 4, 4)
    assert pmask[0, :2].sum() == 0 and pmask[0, 2:].all()
    back = fa._pack_tensor(padded, cu)
    assert tuple(back.shape) == (5, 2, 4)
    assert torch.allclose(back, t3, atol=1e-6)

    # 4D with seq=1 squeezed
    t4 = t3.unsqueeze(1)  # [5, 1, 2, 4]
    padded2, _ = fa._unpack_tensor(t4, cu, 4)
    assert tuple(padded2.shape) == (2, 2, 4, 4)
    # 4D with seq != 1 -> error
    with pytest.raises(ValueError, match="Unexpected 4D tensor shape"):
        fa._unpack_tensor(torch.randn(5, 2, 2, 4, device=_DEV), cu, 4)
    # wrong dim
    with pytest.raises(ValueError, match="after processing"):
        fa._unpack_tensor(torch.randn(5, 4, device=_DEV), cu, 4)
    # token mismatch
    with pytest.raises(ValueError, match="tokens but cu_seqlens"):
        fa._unpack_tensor(torch.randn(4, 2, 4, device=_DEV), cu, 4)


def test_flash_attention_torch_forward_paths():
    fa = FlashAttentionTorch(softmax_scale=0.5)
    # standard 4D sbhd
    q = _t(4, 2, 2, 8, dtype=torch.bfloat16)
    out = fa(q, q, q, qkv_layout="sbh3d", attn_mask_type="causal")
    assert tuple(out.shape) == (4, 2, 16)
    # bshd
    qb = q.permute(1, 0, 2, 3).contiguous()
    out_b = fa(qb, qb, qb, qkv_layout="bshd", attn_mask_type="no_mask")
    assert tuple(out_b.shape) == (2, 4, 16)
    # fp8 not supported
    with pytest.raises(NotImplementedError, match="FP8 is not supported"):
        fa(q, q, q, fp8=True)
    # alibi not supported
    with pytest.raises(NotImplementedError, match="ALiBi slopes"):
        fa(q, q, q, alibi_slopes=_t(2, 2))
    # GQA mismatch not divisible -> error
    k_bad = _t(4, 2, 3, 8, dtype=torch.bfloat16)  # sbhd heads_q=2, heads_kv=3
    with pytest.raises(ValueError, match="must be divisible"):
        fa(q, k_bad, k_bad)
    # GQA divisible -> repeat_interleave
    k_gqa = _t(4, 2, 1, 8, dtype=torch.bfloat16)  # sbhd heads_kv=1
    out_gqa = fa(q, k_gqa, k_gqa, qkv_layout="sbh3d", attn_mask_type="causal")
    assert tuple(out_gqa.shape) == (4, 2, 16)

    # packed THD path with cu_seqlens
    cu = torch.tensor([0, 2, 5], dtype=torch.int32, device=_DEV)
    qp = _t(5, 2, 8, dtype=torch.bfloat16)
    kp = _t(5, 2, 8, dtype=torch.bfloat16)
    vp = _t(5, 2, 8, dtype=torch.bfloat16)
    out_p = fa(
        qp,
        kp,
        vp,
        qkv_layout="sbh3d",
        attn_mask_type="causal",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=4,
        max_seqlen_kv=4,
    )
    # 3D packed input stays (total_tokens, heads, head_dim)
    assert tuple(out_p.shape) == (5, 2, 8)
    # 4D packed (tokens, 1, heads, dim) preserves 4D shape
    qp4 = qp.unsqueeze(1)
    kp4 = kp.unsqueeze(1)
    vp4 = vp.unsqueeze(1)
    out_p4 = fa(
        qp4,
        kp4,
        vp4,
        qkv_layout="sbh3d",
        attn_mask_type="causal",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=4,
        max_seqlen_kv=4,
    )
    assert tuple(out_p4.shape) == (5, 1, 16)
    # packed without cu_seqlens_kv: 4D [tokens, 1, heads, dim] key converted via layout
    out_pk = fa(
        qp4,
        kp4,
        vp4,
        qkv_layout="sbh3d",
        attn_mask_type="causal",
        cu_seqlens_q=cu,
        cu_seqlens_kv=None,
        max_seqlen_q=4,
    )
    assert tuple(out_pk.shape) == (5, 1, 16)
    # packed without cu_seqlens_q: 4D query kept via layout conversion
    out_pq = fa(
        qp4,
        kp4,
        vp4,
        qkv_layout="sbh3d",
        attn_mask_type="causal",
        cu_seqlens_q=None,
        cu_seqlens_kv=cu,
        max_seqlen_kv=4,
    )
    assert tuple(out_pq.shape) == (5, 1, 16)

    # explicit attention mask variants (bool, 2D, 3D, tuple)
    mask_bool = torch.ones(4, 4, dtype=torch.bool, device=_DEV)
    mask_bool[0, 3] = False
    out_m = fa(q, q, q, attention_mask=mask_bool, qkv_layout="sbh3d", attn_mask_type="no_mask")
    assert tuple(out_m.shape) == (4, 2, 16)
    mask_f = torch.zeros(4, 4, device=_DEV, dtype=torch.bfloat16)
    out_mf = fa(q, q, q, attention_mask=mask_f, qkv_layout="sbh3d", attn_mask_type="no_mask")
    assert tuple(out_mf.shape) == (4, 2, 16)
    mask_3d = torch.zeros(2, 4, 4, device=_DEV, dtype=torch.bfloat16)
    out_m3 = fa(q, q, q, attention_mask=mask_3d, qkv_layout="sbh3d", attn_mask_type="no_mask")
    assert tuple(out_m3.shape) == (4, 2, 16)
    out_mt = fa(
        q, q, q, attention_mask=(mask_f, mask_f), qkv_layout="sbh3d", attn_mask_type="no_mask"
    )
    assert tuple(out_mt.shape) == (4, 2, 16)

    # sliding window (non-cp)
    out_w = fa(q, q, q, qkv_layout="sbh3d", attn_mask_type="causal", window_size=(2, 0))
    assert tuple(out_w.shape) == (4, 2, 16)
    # causal + explicit mask combined (mask dims 2/3 branch)
    out_cm = fa(q, q, q, attention_mask=mask_f, qkv_layout="sbh3d", attn_mask_type="causal")
    assert tuple(out_cm.shape) == (4, 2, 16)
    mask_b2 = torch.zeros(1, 1, 4, 4, dtype=torch.bool, device=_DEV)
    out_cm2 = fa(
        q,
        q,
        q,
        attention_mask=mask_b2,
        qkv_layout="sbh3d",
        attn_mask_type="causal",
        window_size=(1, 1),
    )
    assert tuple(out_cm2.shape) == (4, 2, 16)
    # padding mask kv path (use_packed_format + explicit mask already covered)


def test_flash_attention_torch_cp_paths(monkeypatch):
    fa = FlashAttentionTorch(softmax_scale=0.5)
    q = _t(4, 2, 2, 8, dtype=torch.bfloat16)

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)

    def fake_all_gather(x, cp_group, seq_dim=2):
        return torch.cat([x, x], dim=seq_dim)

    monkeypatch.setattr(
        "transformer_engine.plugin.core.backends.reference.flash_attention.all_gather_along_seq",
        fake_all_gather,
    )
    # CP causal mask path
    out = fa(q, q, q, qkv_layout="sbh3d", attn_mask_type="causal", cp_group=object())
    assert tuple(out.shape) == (4, 2, 16)
    # CP window mask path
    out_w = fa(
        q, q, q, qkv_layout="sbh3d", attn_mask_type="no_mask", cp_group=object(), window_size=(1, 1)
    )
    assert tuple(out_w.shape) == (4, 2, 16)
    # CP with explicit attn_mask + causal combination (2D and 3D attn_mask)
    # Note: with packed format attn_mask could be 2D/3D; standard 4D path attn_mask stays 2D
    mask2 = torch.zeros(4, 8, device=_DEV)
    out2 = fa(
        q,
        q,
        q,
        attention_mask=mask2,
        qkv_layout="sbh3d",
        attn_mask_type="causal",
        cp_group=object(),
        window_size=(1, 0),
    )
    assert tuple(out2.shape) == (4, 2, 16)


# ---------------------------------------------------------------------------
# vendor/compat.py
# ---------------------------------------------------------------------------


class _FakeExt:
    def __init__(self, fail_kwargs=True, fail_new_abi=True):
        self.calls = []
        self.fail_kwargs = fail_kwargs
        self.fail_new_abi = fail_new_abi

    def __getattr__(self, name):
        def fn(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if self.fail_kwargs and kwargs:
                raise TypeError("got an unexpected keyword argument")
            if name == "generic_gemm" and "enflame" in str(self).lower():
                pass
            if self.fail_new_abi:
                # detect v2.17 call shapes by argument count heuristics per op
                if name == "generic_gemm":
                    raise TypeError("incompatible function arguments")
                if name == "clamped_swiglu" and len(args) == 5:
                    raise TypeError("incompatible function arguments")
                if name == "clamped_dswiglu" and len(args) == 6:
                    raise TypeError("incompatible function arguments")
            return ("ok", name, args, kwargs)

        return fn


def test_compat_helpers():
    from transformer_engine.plugin.core.backends.vendor import compat

    compat._WARNED_OPERATIONS.clear()
    assert compat._is_argument_mismatch(TypeError("incompatible function arguments")) is True
    assert compat._is_argument_mismatch(TypeError("takes exactly 2 arguments")) is True
    assert compat._is_argument_mismatch(ValueError("other")) is False
    assert compat._legacy_arguments("Cuda", "unknown_op", (1, 2)) == ()
    assert compat._legacy_arguments("Enflame", "generic_gemm", tuple(range(20))) == (
        tuple(range(12)) + (14,) + tuple(range(18, 20)),
    )
    assert compat._legacy_arguments("Hygon", "group_quantize", (1, 2, None)) == ((1, 2),)
    assert compat._legacy_arguments("MetaX", "group_quantize", (1, 2, None)) == ((1, 2),)
    assert compat._legacy_arguments("Iluvatar", "bgrad_group_quantize", (1, 2, None)) == ((1, 2),)
    assert compat._legacy_arguments("MUSA", "group_quantize", (1, 2, None)) == ((1, 2),)
    assert compat._legacy_arguments("Enflame", "group_quantize", (1, 2, None)) == ((1, 2),)
    assert compat._legacy_arguments("Hygon", "group_quantize", (1, 2, 3)) == ()
    assert compat._legacy_arguments("X", "clamped_swiglu", (1, 2, 3, 4, 1.0)) == ((1, 2, 3, 4),)
    assert compat._legacy_arguments("X", "clamped_swiglu", (1, 2, 3, 4, 2.0)) == ()
    assert compat._legacy_arguments("X", "clamped_dswiglu", (1, 2, 3, 4, 5, 1.0)) == (
        (1, 2, 3, 4, 5),
    )
    assert compat._legacy_arguments("X", "fused_topk_with_score_function_fwd", (1, 2, 0)) == (
        (1, 2),
    )
    assert compat._legacy_arguments("X", "fused_topk_with_score_function_fwd", (1, 2, 1)) == ()
    assert compat._legacy_arguments("X", "fused_score_for_moe_aux_loss_fwd", (1, 2, 0)) == ((1, 2),)
    grad_logits = torch.zeros(2, 3)
    res = compat._legacy_arguments(
        "X", "fused_topk_with_score_function_bwd", (1, 2, 3, grad_logits, 0)
    )
    assert res == ((2, 3, 1, 2, 3, grad_logits),)
    res2 = compat._legacy_arguments("X", "fused_score_for_moe_aux_loss_bwd", (1, 2, grad_logits, 0))
    assert res2 == ((2, 3, 1, 2, grad_logits, 0),)
    assert (
        compat._legacy_arguments(
            "X", "fused_topk_with_score_function_bwd", (1, 2, 3, grad_logits, 1)
        )
        == ()
    )


def test_compat_vendor_te_compat_passthrough_and_fallback():
    from transformer_engine.plugin.core.backends.vendor import compat

    compat._WARNED_OPERATIONS.clear()
    ext = _FakeExt(fail_kwargs=False, fail_new_abi=False)
    wrapped = compat.vendor_te_compat(ext, "CUDA")
    assert wrapped.rmsnorm_fwd(1, 2) == ("ok", "rmsnorm_fwd", (1, 2), {})
    # attribute (non-callable) passthrough
    ext.some_attr = 42
    assert wrapped.some_attr == 42

    # kwargs + argument-mismatch TypeError from extension -> re-raised
    ext_kw = _FakeExt(fail_kwargs=True, fail_new_abi=False)
    wrapped_kw = compat.vendor_te_compat(ext_kw, "CUDA")
    with pytest.raises(TypeError):
        wrapped_kw.clamped_swiglu(1, 2, 3, 4, 5, limit=1.0)

    # legacy fallback for clamped_swiglu: first call with 5 args fails, legacy 4-arg succeeds
    class _LegacyExt:
        def __init__(self):
            self.calls = []

        def clamped_swiglu(self, *args, **kwargs):
            self.calls.append(args)
            if len(args) == 5:
                raise TypeError("incompatible function arguments")
            return ("legacy", args)

    le = _LegacyExt()
    w2 = compat.vendor_te_compat(le, "X")
    with pytest.warns(RuntimeWarning, match="does not yet provide"):
        out = w2.clamped_swiglu(1, 2, 3, 4, 1.0)
    assert out == ("legacy", (1, 2, 3, 4))
    # second call does not warn again (cached)
    import warnings

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        w2.clamped_swiglu(1, 2, 3, 4, 1.0)
    assert not any("does not yet provide" in str(r.message) for r in rec)

    # legacy fallback raising again propagates
    class _AlwaysFail:
        def clamped_swiglu(self, *args, **kwargs):
            raise TypeError("incompatible function arguments")

    w3 = compat.vendor_te_compat(_AlwaysFail(), "Y")
    with pytest.warns(RuntimeWarning):
        with pytest.raises(TypeError):
            w3.clamped_swiglu(1, 2, 3, 4, 1.0)

    # legacy_candidates empty -> re-raises original TypeError
    class _FailGeneric:
        def fused_attn_fwd(self, *args, **kwargs):
            raise TypeError("incompatible function arguments")

    w4 = compat.vendor_te_compat(_FailGeneric(), "Z")
    with pytest.warns(RuntimeWarning):
        with pytest.raises(TypeError):
            w4.fused_attn_fwd(1, 2)

    # enflame generic_gemm legacy shape
    class _EnflameExt:
        def __init__(self):
            self.seen = None

        def generic_gemm(self, *args, **kwargs):
            if len(args) == 22:
                raise TypeError("incompatible function arguments")
            self.seen = args
            return "legacy_gemm"

    ee = _EnflameExt()
    w5 = compat.vendor_te_compat(ee, "Enflame")
    with pytest.warns(RuntimeWarning):
        out5 = w5.generic_gemm(*range(22))
    assert out5 == "legacy_gemm" and len(ee.seen) == 17


def test_compat_non_typeerror_propagates():
    from transformer_engine.plugin.core.backends.vendor import compat

    class _ValueErr:
        def fused_attn_bwd(self, *args, **kwargs):
            raise ValueError("real error")

    w = compat.vendor_te_compat(_ValueErr(), "X")
    with pytest.raises(ValueError, match="real error"):
        w.fused_attn_bwd(1)
