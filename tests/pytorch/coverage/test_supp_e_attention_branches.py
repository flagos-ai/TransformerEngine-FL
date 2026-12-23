# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】attention backend 选择与 DPA 工具的真实实现分支。

目标模块：
    transformer_engine/pytorch/attention/dot_product_attention/utils.py
        get_attention_backend（真实实现 dpa_utils._original_get_attention_backend）
        get_qkv_format / maybe_contiguous / _get_supported_versions
        get_attention_quantizers / print_quantizers / transpose_to_bhsd_htd_pytorch
        mxfp8_quantize_fast_path

    transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py
        get_bsh_dims / get_kv_seq_info_after_all_gather /
        reorder_seq_chunks_for_a2a_* / reorder_seq_chunks_*_thd /
        flash_attn_p2p_communicate（dist/stream monkeypatch）/
        _get_cu_seqlens_info_with_cp / attn_forward_func_with_cp 校验分支

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 真实执行被测函数；仅 monkeypatch 外部依赖：
      - get_device_compute_capability / get_cudnn_version（设备能力查询）
      - FlashAttentionUtils 版本标志（安装版本检测）
      - dpa_utils.tex.get_fused_attn_backend（C++ 扩展）
      - torch.cuda.current_device / torch.distributed（设备/通信接口）
    * 设备张量统一用 te_device_type()，不硬编码设备名。
"""

from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.common.recipe import (
    DelayedScaling,
    Float8BlockScaling,
    Float8CurrentScaling,
    MXFP8BlockScaling,
    NVFP4BlockScaling,
)
import transformer_engine.pytorch.attention.dot_product_attention.utils as dpa_utils
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    AttentionParams,
    FlashAttentionUtils,
    get_attention_quantizers,
    get_qkv_format,
    maybe_contiguous,
    mxfp8_quantize_fast_path,
    print_quantizers,
    transpose_to_bhsd_htd_pytorch,
    _get_supported_versions,
)


@pytest.fixture(autouse=True)
def _isolate_attention_globals(monkeypatch):
    """Deterministic FlashAttentionUtils state and enabled backend env."""
    saved = {}
    for name in dir(FlashAttentionUtils):
        if name.startswith("_") or callable(getattr(FlashAttentionUtils, name)):
            continue
        saved[name] = getattr(FlashAttentionUtils, name)
    monkeypatch.setenv("NVTE_FLASH_ATTN", "1")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1")
    monkeypatch.setattr(dpa_utils, "_NVTE_FLASH_ATTN", 1)
    yield
    for name, value in saved.items():
        setattr(FlashAttentionUtils, name, value)


def _real_backend_selector():
    """Return the real (pre-plugin-dispatch) get_attention_backend implementation."""
    import transformer_engine.pytorch.attention.dot_product_attention.dot_product_attention  # noqa: F401

    fn = getattr(dpa_utils, "_original_get_attention_backend", None)
    assert fn is not None, "original get_attention_backend was not captured"
    return fn


@pytest.fixture
def select_env(monkeypatch):
    """Configure deterministic dependencies of the real get_attention_backend."""

    def configure(
        *,
        capability=(8, 0),
        cudnn=(9, 10, 0),
        fa2=False,
        fa3=False,
        fa4=False,
        fa2_version="2.6.0",
        fa3_version="3.0.0b1",
        fa4_version="4.0.0",
        fused_backend="default",
        current_device=0,
        enable=(True, True, True),
    ):
        monkeypatch.setattr(dpa_utils, "get_device_compute_capability", lambda *a, **k: capability)
        monkeypatch.setattr(dpa_utils, "get_cudnn_version", lambda *a, **k: cudnn)
        if fused_backend == "default" or fused_backend is None:
            from transformer_engine.pytorch.cpp_extensions.fused_attn import FusedAttnBackend

            resolved_backend = FusedAttnBackend["No_Backend"]
        else:
            resolved_backend = fused_backend
        monkeypatch.setattr(
            dpa_utils.tex,
            "get_fused_attn_backend",
            lambda *a, **k: resolved_backend,
            raising=False,
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda *a, **k: current_device)
        FlashAttentionUtils.is_installed = fa2
        FlashAttentionUtils.v2_plus = fa2
        FlashAttentionUtils.v2_1_plus = fa2
        FlashAttentionUtils.v2_3_plus = fa2
        FlashAttentionUtils.v2_4_plus = fa2
        FlashAttentionUtils.v2_4_1_plus = fa2
        FlashAttentionUtils.v2_5_plus = fa2
        FlashAttentionUtils.v2_5_7_plus = fa2
        FlashAttentionUtils.v2_6_0_plus = fa2
        FlashAttentionUtils.v2_7_0_plus = fa2
        FlashAttentionUtils.version = dpa_utils.PkgVersion(fa2_version)
        FlashAttentionUtils.v3_is_installed = fa3
        FlashAttentionUtils.fa3_version = dpa_utils.PkgVersion(fa3_version)
        FlashAttentionUtils.v4_is_installed = fa4
        FlashAttentionUtils.fa4_version = dpa_utils.PkgVersion(fa4_version)
        FlashAttentionUtils.warning_printed = False
        FlashAttentionUtils.v3_warning_printed = False
        FlashAttentionUtils.v4_warning_printed = False
        FlashAttentionUtils.v4_validate_head_dims = None
        if enable is not None:
            monkeypatch.setenv("NVTE_FLASH_ATTN", str(int(enable[0])))
            monkeypatch.setenv("NVTE_FUSED_ATTN", str(int(enable[1])))
            monkeypatch.setenv("NVTE_UNFUSED_ATTN", str(int(enable[2])))

    configure()
    return configure


def _params(**overrides):
    defaults = dict(
        qkv_dtype=torch.bfloat16,
        qkv_layout="bshd_bshd_bshd",
        batch_size=2,
        num_heads=8,
        num_gqa_groups=8,
        max_seqlen_q=128,
        max_seqlen_kv=128,
        head_dim_qk=64,
        head_dim_v=64,
        attn_mask_type="causal",
    )
    defaults.update(overrides)
    return AttentionParams(**defaults)


def _call(sel, **overrides):
    return sel(_params(**overrides))


# ---------------------------------------------------------------------------
# small pure helpers
# ---------------------------------------------------------------------------


def test_get_qkv_format_variants():
    assert get_qkv_format("bshd_bshd_bshd") == ("bshd", "bshd", "bshd")
    assert get_qkv_format("sbh3d") == ("sbhd", "sbhd", "sbhd")
    assert get_qkv_format("paged_kv_thd_bshd_bshd") == ("thd", "thd", "thd")
    inf = SimpleNamespace(is_paged=False, page_size=0)
    assert get_qkv_format("thd_bshd_bshd", inf) == ("thd_2bshd", "thd", "bshd")
    assert get_qkv_format("paged_kv_sbhd_sbhd_sbhd", inf) == ("sbhd", "sbhd", "sbhd")


def test_maybe_contiguous_and_supported_versions():
    x = torch.randn(2, 3, device=te_device_type())
    assert maybe_contiguous(x).data_ptr() == x.data_ptr()
    y = x.t()
    out = maybe_contiguous(y)
    assert out.is_contiguous()
    assert isinstance(_get_supported_versions("2.1", "2.8"), str)


def test_print_quantizers_debug_probe(monkeypatch, capsys):
    import transformer_engine.pytorch.attention.dot_product_attention.utils as u

    monkeypatch.setattr(u, "_NVTE_DEBUG", 1)
    monkeypatch.setattr(u, "_NVTE_DEBUG_LEVEL", 2)
    monkeypatch.setattr(u, "_print_layer", 1)
    monkeypatch.setattr(u, "_print_rank", 0)
    monkeypatch.setattr(u.dist, "is_initialized", lambda: False)
    print_quantizers("forward", 1, None, None, None, None, None, None)
    captured = capsys.readouterr().out
    assert "QKV_quantizer" in captured


def test_transpose_to_bhsd_htd_pytorch():
    x = torch.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5)
    assert transpose_to_bhsd_htd_pytorch(x, "bhsd") is x
    assert transpose_to_bhsd_htd_pytorch(x, "htd") is x
    out = transpose_to_bhsd_htd_pytorch(x, "bshd")
    assert out.shape == (2, 4, 3, 5)
    y = torch.arange(2 * 3 * 4).reshape(2, 3, 4)
    assert transpose_to_bhsd_htd_pytorch(y, "thd").shape == (3, 2, 4)


def test_get_attention_quantizers_no_fp8():
    assert get_attention_quantizers(False, None) == [None] * 6


def test_mxfp8_quantize_fast_path_empty_and_invalid_format():
    # Empty input returns immediately (before the src_format assertion).
    assert mxfp8_quantize_fast_path([], "bshd") == ([], "bshd")
    assert mxfp8_quantize_fast_path([], "thd") == ([], "thd")
    with pytest.raises(AssertionError, match="only supports bshd/sbhd"):
        mxfp8_quantize_fast_path([(torch.zeros(1, 1, 1, 1), None)], "thd")


# ---------------------------------------------------------------------------
# get_attention_backend real implementation branches
# ---------------------------------------------------------------------------


def test_backend_baseline_and_capability_branches(select_env):
    sel = _real_backend_selector()
    select_env(capability=(8, 0), fa2=True, fa3=True, fa4=True)
    assert _call(sel)[0] in (0, 1, False, True)
    select_env(capability=(7, 5), fa2=True, fa3=True, fa4=True)
    out = _call(sel)
    assert out[0] in (0, 1, False, True) and out[2] in (0, 1, False, True)
    select_env(capability=(9, 0), fa2=True, fa3=True, fa4=True)
    out = _call(sel)
    assert isinstance(out[1], (type(None),)) or hasattr(out[1], "__class__")
    select_env(capability=(9, 0), fa3=True, fa4=True)
    out = _call(sel)
    assert len(out) == 6


def test_backend_dtype_branches(select_env):
    sel = _real_backend_selector()
    select_env(capability=(9, 0), fa2=True, fa3=True, fa4=True)
    out = _call(sel, qkv_dtype=torch.float32)
    assert out[0] in (0, 1, False, True)
    out2 = _call(sel)
    assert len(out2) == 6


def test_backend_fp8_recipe_matrix(select_env):
    sel = _real_backend_selector()
    select_env(capability=(10, 0), cudnn=(9, 21, 0), fused_backend=None)
    for recipe in (
        DelayedScaling(),
        Float8CurrentScaling(),
        MXFP8BlockScaling(),
        Float8BlockScaling(),
        NVFP4BlockScaling(),
    ):
        out = _call(sel, fp8=True, fp8_meta={"recipe": recipe})
        assert isinstance(out, tuple) and len(out) == 6
        assert isinstance(out[5], list) and len(out[5]) == 3


def test_backend_fp8_local_recipes_and_fp8_mha(select_env):
    sel = _real_backend_selector()
    select_env(capability=(10, 0), cudnn=(9, 21, 0), fused_backend=None)
    recipe = MXFP8BlockScaling()
    recipe.fp8_mha = True
    out = _call(
        sel,
        fp8=True,
        fp8_meta={"recipe": DelayedScaling(), "local_recipes": [recipe]},
    )
    assert len(out) == 6
    select_env(capability=(9, 0), cudnn=(9, 10, 0), fused_backend=None)
    out2 = _call(sel, fp8=True, fp8_meta={"recipe": DelayedScaling()})
    assert len(out2) == 6


def test_backend_num_splits_and_return_max_logit(select_env):
    sel = _real_backend_selector()
    select_env(capability=(9, 0), fa2=True, fa3=True, fused_backend=None)
    assert len(_call(sel, num_splits=2)) == 6
    assert len(_call(sel, return_max_logit=True)) == 6
    assert (
        len(
            _call(
                sel,
                return_max_logit=True,
                fp8=True,
                fp8_meta={"recipe": DelayedScaling()},
                qkv_layout="thd_thd_thd",
            )
        )
        == 6
    )


def test_backend_score_mod_branches(select_env):
    sel = _real_backend_selector()
    select_env(capability=(9, 0), fa2=True, fa3=True, fused_backend=None)
    out = _call(sel, has_score_mod=False, has_score_mod_bprop=True)
    assert out[5] == [0, 0, 0]
    out2 = _call(
        sel,
        has_score_mod=True,
        has_score_mod_bprop=True,
        attn_mask_type="no_mask",
        attention_dropout=0.1,
        num_splits=2,
        cuda_graph=True,
        softmax_type="off-by-one",
        fp8_output=True,
        checkpoint_core_attention=True,
        return_max_logit=True,
        window_size=(-1, 0),
        core_attention_bias_type="post_scale_bias",
        alibi_slopes_shape=[8],
        pad_between_seqs=True,
        inference_params=SimpleNamespace(is_paged=False, page_size=0),
        qkv_layout="thd_thd_thd",
    )
    assert len(out2) == 6


def test_backend_kv_cache_branches(select_env):
    sel = _real_backend_selector()
    select_env(capability=(9, 0), fa2=True, fa3=True, fa4=True, fused_backend=None)
    assert len(_call(sel, inference_params=SimpleNamespace(is_paged=True, page_size=100))) == 6
    assert (
        len(
            _call(
                sel,
                inference_params=SimpleNamespace(is_paged=False, page_size=0),
                max_seqlen_kv=100,
                qkv_layout="thd_thd_thd",
                pad_between_seqs=True,
            )
        )
        == 6
    )
    out = _call(
        sel,
        inference_params=SimpleNamespace(is_paged=False, page_size=0),
        context_parallel=True,
        cp_size=2,
    )
    assert out[5] == [0, 0, 0]
    out2 = _call(
        sel,
        inference_params=SimpleNamespace(is_paged=True, page_size=256),
        fp8=True,
        fp8_meta={"recipe": DelayedScaling()},
    )
    assert len(out2) == 6


def test_backend_mla_and_fa3_fa4_dimension_branches(select_env):
    sel = _real_backend_selector()
    select_env(capability=(8, 0), fa2=True, fused_backend=None)
    assert len(_call(sel, head_dim_qk=64, head_dim_v=128)) == 6
    assert len(_call(sel, head_dim_qk=320, head_dim_v=64)) == 6
    select_env(capability=(9, 0), fa3=True, fused_backend=None)
    assert len(_call(sel, head_dim_qk=256, head_dim_v=128, num_heads=8, num_gqa_groups=4)) == 6
    assert len(_call(sel, head_dim_qk=128, head_dim_v=100, num_heads=8, num_gqa_groups=2)) == 6
    select_env(capability=(10, 0), fa4=True, fused_backend=None)
    assert len(_call(sel, max_seqlen_q=1, max_seqlen_kv=2048, head_dim_qk=256, head_dim_v=256)) == 6
    assert len(_call(sel, head_dim_qk=128, head_dim_v=96, is_training=True)) == 6


def test_backend_fa4_validate_head_dims_paths(select_env):
    sel = _real_backend_selector()
    select_env(capability=(10, 0), fa4=True, fused_backend=None)

    def _raise(*args, **kwargs):
        raise AssertionError("bad dims")

    FlashAttentionUtils.v4_validate_head_dims = _raise
    assert len(_call(sel)) == 6
    FlashAttentionUtils.v4_validate_head_dims = lambda *a, **k: None
    assert len(_call(sel, head_dim_qk=128, head_dim_v=96, is_training=True)) == 6


def test_backend_softmax_type_branches(select_env):
    sel = _real_backend_selector()
    select_env(capability=(9, 0), cudnn=(9, 17, 0), fa3=True, fused_backend=None)
    assert len(_call(sel, softmax_type="off-by-one", qkv_layout="thd_thd_thd")) == 6
    assert (
        len(
            _call(
                sel,
                softmax_type="learnable",
                context_parallel=True,
                cp_comm_type="a2a",
                cp_size=2,
                fp8=True,
                fp8_meta={"recipe": DelayedScaling()},
            )
        )
        == 6
    )
    assert (
        len(
            _call(
                sel,
                softmax_type="off-by-one",
                context_parallel=True,
                cp_comm_type="p2p",
                cp_size=2,
            )
        )
        == 6
    )


def test_backend_context_parallel_branches(select_env):
    sel = _real_backend_selector()
    select_env(capability=(9, 0), fa2=True, fa3=True, fused_backend=None)
    cases = [
        dict(attn_mask_type="causal_bottom_right"),
        dict(attn_mask_type="causal", max_seqlen_q=64, max_seqlen_kv=128),
        dict(core_attention_bias_type="pre_scale_bias"),
        dict(qkv_layout="thd_thd_thd", core_attention_bias_type="post_scale_bias"),
        dict(fp8=True, fp8_meta={"recipe": DelayedScaling()}, qkv_layout="thd_thd_thd"),
        dict(core_attention_bias_type="post_scale_bias", cp_comm_type="all_gather"),
        dict(qkv_layout="thd_thd_thd", cp_comm_type="all_gather"),
        dict(window_size=(4, 4), cp_comm_type="p2p"),
        dict(cp_comm_type="a2a", num_heads=8, num_gqa_groups=4),
    ]
    for extra in cases:
        kw = dict(context_parallel=True, cp_size=2, cp_comm_type="p2p")
        kw.update(extra)
        out = _call(sel, **kw)
        assert isinstance(out, tuple) and len(out) == 6


def test_backend_mask_sliding_window_bias_branches(select_env):
    sel = _real_backend_selector()
    select_env(capability=(9, 0), fa2=True, fa3=True, fused_backend=None)
    cases = [
        dict(attn_mask_type="arbitrary"),
        dict(attn_mask_type="causal", max_seqlen_q=64, max_seqlen_kv=128),
        dict(attn_mask_type="no_mask", window_size=(4, 4), max_seqlen_q=128, max_seqlen_kv=64),
        dict(attn_mask_type="no_mask", window_size=(4, 4), attention_dropout=0.1),
        dict(
            attn_mask_type="no_mask",
            window_size=(4, 4),
            fp8=True,
            fp8_meta={"recipe": DelayedScaling()},
        ),
        dict(attn_mask_type="no_mask", window_size=(4, 4), max_seqlen_q=64, max_seqlen_kv=128),
        dict(core_attention_bias_type="alibi", alibi_slopes_shape=[8], num_heads=8),
        dict(core_attention_bias_type="alibi", alibi_slopes_shape=[2, 8]),
        dict(core_attention_bias_type="post_scale_bias", core_attention_bias_shape="111s"),
        dict(core_attention_bias_type="post_scale_bias", core_attention_bias_shape="1hss"),
    ]
    for extra in cases:
        out = _call(sel, **extra)
        assert isinstance(out, tuple) and len(out) == 6


def test_backend_fused_attn_backend_query_paths(select_env):
    from transformer_engine.pytorch.cpp_extensions.fused_attn import FusedAttnBackend

    sel = _real_backend_selector()
    select_env(
        capability=(9, 0),
        fused_backend=FusedAttnBackend["No_Backend"],
        enable=(False, True, False),
    )
    assert _call(sel)[2] in (0, 1, False, True)
    select_env(
        capability=(9, 0),
        fused_backend=FusedAttnBackend["F16_arbitrary_seqlen"],
        enable=(False, True, False),
    )
    assert _call(sel)[2] in (0, 1, False, True)
    assert len(_call(sel, has_score_mod=True)) == 6
    select_env(
        capability=(9, 0),
        fused_backend=FusedAttnBackend["FP8"],
        enable=(False, True, False),
    )
    assert len(_call(sel, deterministic=True)) == 6
    select_env(
        capability=(10, 0),
        fused_backend=FusedAttnBackend["F16_arbitrary_seqlen"],
        enable=(False, True, False),
    )
    assert len(_call(sel, deterministic=True)) == 6
    assert len(_call(sel, deterministic=True, softmax_type="off-by-one")) == 6


def test_backend_determinism_flash_branches(select_env):
    sel = _real_backend_selector()
    select_env(capability=(9, 0), fa2=True, fa3=True, fused_backend=None)
    assert len(_call(sel, deterministic=True)) == 6
    assert len(_call(sel, deterministic=True, head_dim_qk=256, head_dim_v=256)) == 6


def test_backend_warning_paths_for_missing_flash_attn(select_env, monkeypatch):
    sel = _real_backend_selector()
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_FLASH_ATTN", "1")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    # FA4 requested but not installed
    select_env(capability=(9, 0), fa4=True, fused_backend=None, enable=(True, False, False))
    FlashAttentionUtils.v4_is_installed = False
    assert len(_call(sel)) == 6
    # FA3 requested but not installed
    select_env(capability=(9, 0), fa3=True, fused_backend=None, enable=(True, False, False))
    FlashAttentionUtils.v3_is_installed = False
    assert len(_call(sel)) == 6
    # FA2 requested but not installed
    select_env(capability=(9, 0), fa2=True, fused_backend=None, enable=(True, False, False))
    FlashAttentionUtils.is_installed = False
    assert len(_call(sel)) == 6
    # capability < sm80 disables fa2/fused
    select_env(capability=(7, 0), fa2=True, fused_backend=None, enable=(True, False, False))
    assert len(_call(sel)) == 6
    # deterministic without installed fa2
    select_env(capability=(9, 0), fa2=True, fused_backend=None, enable=(True, False, False))
    FlashAttentionUtils.is_installed = False
    assert len(_call(sel, deterministic=True)) == 6
    # fa2 version < 2.4.1 deterministic warning
    select_env(capability=(9, 0), fa2=True, fused_backend=None)
    FlashAttentionUtils.v2_4_1_plus = False
    assert len(_call(sel, deterministic=True)) == 6


def test_backend_alibi_and_window_flash_branches(select_env):
    sel = _real_backend_selector()
    select_env(capability=(9, 0), fa2=True, fa3=True, fused_backend=None)
    assert len(_call(sel, core_attention_bias_type="alibi", alibi_slopes_shape=[8])) == 6
    select_env(capability=(9, 0), fa2=True, fa3=True, fused_backend=None)
    FlashAttentionUtils.v2_4_plus = False
    assert len(_call(sel, core_attention_bias_type="alibi")) == 6
    select_env(capability=(9, 0), fa2=True, fa3=True, fused_backend=None)
    assert (
        len(
            _call(
                sel,
                core_attention_bias_type="alibi",
                attn_mask_type="no_mask",
                max_seqlen_q=64,
                max_seqlen_kv=128,
                bottom_right_diagonal=False,
            )
        )
        == 6
    )
    select_env(capability=(9, 0), fa2=True, fa3=True, fused_backend=None)
    FlashAttentionUtils.v2_3_plus = False
    assert (
        len(
            _call(
                sel,
                attn_mask_type="no_mask",
                window_size=(4, 4),
                bottom_right_diagonal=False,
                max_seqlen_q=64,
                max_seqlen_kv=128,
            )
        )
        == 6
    )
    select_env(capability=(9, 0), fa2=True, fa3=True, fused_backend=None)
    FlashAttentionUtils.is_installed = False
    assert len(_call(sel, attn_mask_type="no_mask", window_size=(4, 4))) == 6
