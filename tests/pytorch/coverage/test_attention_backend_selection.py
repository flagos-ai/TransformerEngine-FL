# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the attention backend selection logic in
``transformer_engine.pytorch.attention.dot_product_attention.utils``.

check_set_window_size normalizes the sliding-window size against the
attention mask type. FlashAttentionUtils tracks FlashAttention version
information. get_attention_backend is the ~1200-line dispatcher that
selects among FlashAttention / FusedAttention / UnfusedDotProductAttention
based on runtime environment and attention parameters. These tests cover
its main decision paths with controlled env vars and AttentionParams.
"""

from dataclasses import fields as dc_fields

import pytest
import torch

import transformer_engine.pytorch.attention.dot_product_attention.utils as dpa_utils
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    AttentionParams,
    FlashAttentionUtils,
    check_set_window_size,
    get_attention_backend,
)


# ---------------------------------------------------------------------------
# check_set_window_size
# ---------------------------------------------------------------------------


def test_check_set_window_size_causal_defaults_to_minus1_0():
    assert check_set_window_size("causal") == (-1, 0)
    assert check_set_window_size("padding_causal") == (-1, 0)
    assert check_set_window_size("causal_bottom_right") == (-1, 0)


def test_check_set_window_size_causal_accepts_valid():
    assert check_set_window_size("causal", (-1, 0)) == (-1, 0)
    assert check_set_window_size("causal", (3, 0)) == (3, 0)


def test_check_set_window_size_causal_warns_and_fixes():
    import warnings

    with pytest.warns(UserWarning, match="window_size should be"):
        result = check_set_window_size("causal", (-1, -1))
    assert result == (-1, 0)

    with pytest.warns(UserWarning, match="window_size should be"):
        result = check_set_window_size("causal", (3, 1))  # right != 0
    assert result == (3, 0)


def test_check_set_window_size_causal_rejects_invalid():
    with pytest.raises(AssertionError, match="window_size should be"):
        check_set_window_size("causal", (-2, 0))


def test_check_set_window_size_non_causal_defaults_to_minus1_minus1():
    assert check_set_window_size("no_mask") == (-1, -1)
    assert check_set_window_size("padding") == (-1, -1)
    assert check_set_window_size("arbitrary") == (-1, -1)


def test_check_set_window_size_non_causal_warns_and_fixes():
    with pytest.warns(UserWarning, match="window_size should be"):
        result = check_set_window_size("no_mask", (-1, 0))
    assert result == (-1, -1)


def test_check_set_window_size_non_causal_rejects_invalid():
    with pytest.raises(AssertionError, match="window_size should be"):
        check_set_window_size("no_mask", (-1, 1))


def test_check_set_window_size_invalid_mask_type():
    with pytest.raises(AssertionError, match="Invalid attn_mask_type"):
        check_set_window_size("bogus")


# ---------------------------------------------------------------------------
# FlashAttentionUtils version setters
# ---------------------------------------------------------------------------


def test_flash_attention_utils_version_flags(monkeypatch):
    monkeypatch.setattr(FlashAttentionUtils, "version", dpa_utils.PkgVersion("2.6.0"))
    FlashAttentionUtils.set_flash_attention_version()
    assert FlashAttentionUtils.is_installed is True
    assert FlashAttentionUtils.v2_plus is True
    assert FlashAttentionUtils.v2_1_plus is True
    assert FlashAttentionUtils.v2_3_plus is True
    assert FlashAttentionUtils.v2_4_plus is True
    assert FlashAttentionUtils.v2_4_1_plus is True
    assert FlashAttentionUtils.v2_5_plus is True
    assert FlashAttentionUtils.v2_5_7_plus is True  # 2.6.0 >= 2.5.7
    assert FlashAttentionUtils.v2_6_0_plus is True
    assert FlashAttentionUtils.v2_7_0_plus is False


def test_flash_attention_3_params(monkeypatch):
    monkeypatch.setattr(FlashAttentionUtils, "fa3_version", dpa_utils.PkgVersion("3.0.0b1"))
    FlashAttentionUtils.set_flash_attention_3_params()
    assert FlashAttentionUtils.v3_is_installed is True
    assert FlashAttentionUtils.v3_0_0_beta is True


def test_flash_attention_4_params():
    FlashAttentionUtils.set_flash_attention_4_params()
    assert FlashAttentionUtils.v4_is_installed is True


# ---------------------------------------------------------------------------
# AttentionParams defaults
# ---------------------------------------------------------------------------


def test_attention_params_defaults():
    p = AttentionParams()
    assert p.qkv_type == torch.Tensor
    assert p.qkv_dtype == torch.bfloat16
    assert p.qkv_layout == "sbh3d"
    assert p.batch_size == 1
    assert p.num_heads == 16
    assert p.num_gqa_groups == 16
    assert p.max_seqlen_q == 128
    assert p.max_seqlen_kv == 128
    assert p.head_dim_qk == 64
    assert p.head_dim_v == 64
    assert p.attn_mask_type == "no_mask"
    assert p.core_attention_bias_type == "no_bias"
    assert p.attention_dropout == 0.0


def test_attention_params_is_dataclass():
    names = {f.name for f in dc_fields(AttentionParams)}
    assert "qkv_dtype" in names
    assert "attn_mask_type" in names
    assert "inference_params" in names


# ---------------------------------------------------------------------------
# get_attention_backend
# ---------------------------------------------------------------------------


def _bf16_params(**overrides):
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


def test_get_attention_backend_returns_valid_tuple():
    # FL (flagos) returns 6 values: (use_fa, fa_version, use_fused,
    # fused_backend, use_unfused, available). The enable flags are ints
    # (0/1), not bools -- a behavioral difference from upstream.
    result = get_attention_backend(_bf16_params())
    use_fa, _fa_version, use_fused, fused_backend, use_unfused, available = result
    assert use_fa in (0, 1)
    assert use_fused in (0, 1)
    assert use_unfused in (0, 1)
    assert isinstance(available, list) and len(available) == 3
    # At least one backend must be available for supported params.
    assert any(available)


def test_get_attention_backend_all_env_disabled(monkeypatch):
    """FL (flagos) does not raise when all backends are disabled.

    Upstream TE raises an AssertionError; the FL dispatcher returns a
    well-formed all-zeros 6-tuple instead. Pinned here as the actual
    contract.
    """
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    result = get_attention_backend(_bf16_params())
    assert result[0] == 0  # flash disabled
    assert result[2] == 0  # fused disabled
    assert result[4] == 0  # unfused disabled
    assert result[5] == [0, 0, 0]  # no available backends


def test_get_attention_backend_disable_fused(monkeypatch):
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    result = get_attention_backend(_bf16_params())
    assert not result[2]  # use_fused == 0


def test_get_attention_backend_disable_flash(monkeypatch):
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    result = get_attention_backend(_bf16_params())
    assert not result[0]  # use_fa == 0


def test_get_attention_backend_fp8_env_vars(monkeypatch):
    """The fp8 branch reads NVTE_FP8_DPA_BWD and related env vars."""
    p = _bf16_params(fp8=True)
    monkeypatch.setenv("NVTE_FP8_DPA_BWD", "0")
    monkeypatch.setenv("NVTE_DPA_FP8CS_O_in_F16", "0")
    monkeypatch.setenv("NVTE_DPA_FP8_RECIPE", "float8_current_scaling")
    monkeypatch.setenv("NVTE_DPA_FP8_FORMAT", "E4M3")
    monkeypatch.setenv("NVTE_DPA_FP8DS_AMAX_ALGO", "max")
    monkeypatch.setenv("NVTE_DPA_FP8DS_AMAX_HISTLEN", "2")
    monkeypatch.setenv("NVTE_DPA_FP8DS_REDUCE_AMAX", "0")
    monkeypatch.setenv("NVTE_UnfusedDPA_Emulate_FP8", "1")
    result = get_attention_backend(p)
    assert any(result[5])


def test_get_attention_backend_padding_mask():
    result = get_attention_backend(_bf16_params(attn_mask_type="padding"))
    assert any(result[5])


def test_get_attention_backend_no_mask():
    result = get_attention_backend(_bf16_params(attn_mask_type="no_mask"))
    assert any(result[5])


def test_get_attention_backend_sliding_window():
    result = get_attention_backend(_bf16_params(attn_mask_type="no_mask", window_size=(1, 1)))
    assert any(result[5])


def test_get_attention_backend_gqa():
    result = get_attention_backend(_bf16_params(num_gqa_groups=4))
    assert any(result[5])


def test_get_attention_backend_fp32():
    result = get_attention_backend(_bf16_params(qkv_dtype=torch.float32))
    assert any(result[5])


def test_get_attention_backend_training(monkeypatch):
    p = _bf16_params(is_training=True, attention_dropout=0.1)
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")  # force non-FA path for coverage
    result = get_attention_backend(p)
    assert any(result[5])


def test_get_attention_backend_inference():
    from types import SimpleNamespace

    p = _bf16_params(is_training=False, inference_params=SimpleNamespace(is_paged=False))
    result = get_attention_backend(p)
    assert any(result[5])
