# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the mask / sequence-length family in
``transformer_engine.pytorch.attention.dot_product_attention.utils``.

All expectations are derived independently (torch primitives or hand-computed
references, including the worked example from get_full_mask's docstring); the
production functions under test are executed for real. The mask helpers run
on whatever device te_device_type() selects, so expected tensors are compared
after moving both sides to CPU.
"""

import pytest
import torch

from transformer_engine import te_device_type
import transformer_engine.pytorch.attention.dot_product_attention.utils as dpa_utils
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    get_alibi,
    get_cu_seqlens,
    get_cu_seqlens_and_indices,
    get_full_cu_seqlens,
    get_full_mask,
    get_indices,
    get_padding_mask,
)


def _to_device_rows(list_of_rows):
    """Build a [bs, 1, 1, seqlen] bool mask on the device the helpers use."""
    return (
        torch.tensor(list_of_rows, dtype=torch.bool)
        .view(len(list_of_rows), 1, 1, -1)
        .to(device=te_device_type())
    )


def _fresh_alibi_cache():
    return {
        "_alibi_slopes": None,
        "_alibi_bias": None,
        "_alibi_slopes_require_update": True,
        "_alibi_bias_require_update": True,
        "_num_heads": None,
        "_max_seqlen_q": None,
        "_max_seqlen_kv": None,
        "_bottom_right_alignment": None,
    }


@pytest.fixture(autouse=True)
def clean_cu_seqlens_cache():
    """Keep the module-level _cu_seqlens_cache hermetic between tests."""
    dpa_utils._cu_seqlens_cache.clear()
    yield
    dpa_utils._cu_seqlens_cache.clear()


# ---------------------------------------------------------------------------
# get_cu_seqlens / get_cu_seqlens_and_indices / get_indices
# ---------------------------------------------------------------------------


def test_get_cu_seqlens_basic():
    # False = valid token, True = padding.
    mask = _to_device_rows([[False, False, False, True, True], [False, False, True, True, True]])
    cu = get_cu_seqlens(mask).cpu()
    assert cu.dtype == torch.int32
    assert cu.tolist() == [0, 3, 5]


def test_get_cu_seqlens_edges():
    all_padding = _to_device_rows([[True, True, True]])
    assert get_cu_seqlens(all_padding).cpu().tolist() == [0, 0]

    all_valid = _to_device_rows([[False, False, False]])
    assert get_cu_seqlens(all_valid).cpu().tolist() == [0, 3]


def test_get_cu_seqlens_and_indices_values():
    mask = _to_device_rows([[False, False, False, True, True], [False, False, True, True, True]])
    cu, indices = get_cu_seqlens_and_indices(mask)
    assert cu.cpu().tolist() == [0, 3, 5]

    indices = indices.cpu()
    # NOTE: the docstring claims int32, but nonzero() yields int64 and the
    # code never converts -- the actual contract is int64 (doc/code mismatch,
    # recorded 2026-12-16).
    assert indices.dtype == torch.int64
    assert indices.shape == (2 * 5, 1, 1)
    # Flattened positions of the valid tokens, in row-major order,
    # padded with the sentinel bs * seqlen = 10.
    assert indices.flatten().tolist() == [0, 1, 2, 5, 6, 10, 10, 10, 10, 10]


def test_get_indices_values():
    cu = torch.tensor([0, 3, 5], dtype=torch.int32, device=te_device_type())
    indices = get_indices(5, cu).cpu()
    assert indices.dtype == torch.int64
    assert indices.shape == (2 * 5, 1, 1)
    # batch 0 owns flat positions 0..4 (3 valid), batch 1 owns 5..9 (2 valid).
    assert indices.flatten().tolist() == [0, 1, 2, 5, 6, 10, 10, 10, 10, 10]


def test_get_indices_roundtrip_with_get_cu_seqlens():
    """For contiguous-prefix masks the two independent index paths agree."""
    mask = _to_device_rows(
        [[False, False, True, True], [False, False, False, False], [False, True, True, True]]
    )
    _, from_mask = get_cu_seqlens_and_indices(mask)
    from_cu = get_indices(4, get_cu_seqlens(mask))
    assert torch.equal(from_mask.cpu(), from_cu.cpu())


def test_get_indices_packs_from_slot_start_for_holey_masks():
    """get_indices produces packed-from-start slots, not actual positions.

    For masks with holes (padding in the middle) get_indices still emits
    consecutive per-batch slot indices [i*max, i*max + seqlen), while
    get_cu_seqlens_and_indices reports the real positions of valid tokens.
    This pins the THD packing contract the two helpers implement.
    """
    mask = _to_device_rows([[False, True, False, True]])  # holes: valid at 0, 2
    cu = get_cu_seqlens(mask)
    assert cu.cpu().tolist() == [0, 2]

    packed = get_indices(4, cu).cpu().flatten().tolist()
    assert packed == [
        0,
        1,
        4,
        4,
    ]  # batch slot start + consecutive packing; sentinel 1*4 fills the rest

    _, actual_positions = get_cu_seqlens_and_indices(mask)
    assert actual_positions.cpu().flatten().tolist()[:2] == [0, 2]  # real positions


def test_get_indices_all_valid():
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=te_device_type())
    indices = get_indices(4, cu).cpu()
    assert indices.flatten().tolist() == [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    ]  # all slots valid: no sentinel padding


# ---------------------------------------------------------------------------
# get_full_cu_seqlens
# ---------------------------------------------------------------------------


def test_get_full_cu_seqlens_values():
    cu = get_full_cu_seqlens(2, 4, torch.device(te_device_type()))
    assert cu.dtype == torch.int32
    assert cu.cpu().tolist() == [0, 4, 8]


def test_get_full_cu_seqlens_caches_by_key():
    device = torch.device(te_device_type())
    first = get_full_cu_seqlens(2, 4, device)
    second = get_full_cu_seqlens(2, 4, device)
    other = get_full_cu_seqlens(2, 5, device)
    assert first is second  # cache hit returns the same tensor object
    assert first is not other


def test_get_full_cu_seqlens_inference_mode_is_a_separate_cache_entry():
    device = torch.device(te_device_type())
    first = get_full_cu_seqlens(3, 2, device)
    with torch.inference_mode():
        second = get_full_cu_seqlens(3, 2, device)
    assert first is not second
    assert torch.equal(first.cpu(), second.cpu())


# ---------------------------------------------------------------------------
# get_padding_mask
# ---------------------------------------------------------------------------


def test_get_padding_mask_self():
    cu_q = torch.tensor([0, 3, 5], dtype=torch.int32, device=te_device_type())
    mask = get_padding_mask(2, cu_seqlens_q=cu_q, max_seqlen_q=5).cpu()
    assert mask.dtype == torch.bool
    assert mask.shape == (2, 1, 1, 5)
    assert mask[0, 0, 0].tolist() == [False, False, False, True, True]
    assert mask[1, 0, 0].tolist() == [False, False, True, True, True]


def test_get_padding_mask_cross_returns_tuple():
    cu_q = torch.tensor([0, 3, 5], dtype=torch.int32, device=te_device_type())
    cu_kv = torch.tensor([0, 3, 4], dtype=torch.int32, device=te_device_type())
    q_mask, kv_mask = get_padding_mask(
        2,
        cu_seqlens_q=cu_q,
        max_seqlen_q=5,
        cu_seqlens_kv=cu_kv,
        max_seqlen_kv=4,
        attention_type="cross",
    )
    assert q_mask.shape == (2, 1, 1, 5)
    assert kv_mask.cpu().shape == (2, 1, 1, 4)
    assert kv_mask.cpu()[1, 0, 0].tolist() == [False, True, True, True]


def test_get_padding_mask_requires_q_arguments():
    with pytest.raises(AssertionError, match="cu_seqlens_q and max_seqlen_q are required"):
        get_padding_mask(2)


def test_get_padding_mask_cross_requires_kv_arguments():
    cu_q = torch.tensor([0, 3, 5], dtype=torch.int32, device=te_device_type())
    with pytest.raises(AssertionError, match="cu_seqlens_kv and max_seqlen_kv are required"):
        get_padding_mask(2, cu_seqlens_q=cu_q, max_seqlen_q=5, attention_type="cross")


# ---------------------------------------------------------------------------
# get_full_mask
# ---------------------------------------------------------------------------


def _docstring_padding_inputs():
    """The worked cross-attention example from get_full_mask's docstring."""
    q_mask = _to_device_rows([[False, False, True, True], [False, False, False, False]])
    kv_mask = _to_device_rows([[False, False, False, True], [False, True, True, True]])
    return q_mask, kv_mask


def test_get_full_mask_no_mask_is_all_false():
    _, mask, actual_q, actual_kv = get_full_mask(3, 4)
    assert mask.shape == (1, 1, 3, 4)
    assert not mask.cpu().any()  # nothing is masked out
    assert actual_q is None and actual_kv is None


def test_get_full_mask_causal_top_left():
    _, mask, _, _ = get_full_mask(4, 4, attn_mask_type="causal")
    expected = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert torch.equal(mask.cpu()[0, 0], expected)


def test_get_full_mask_causal_bottom_right_wide_kv():
    # Bottom-right alignment: row i attends to columns j <= i + (kv - q).
    _, mask, _, _ = get_full_mask(2, 4, attn_mask_type="causal_bottom_right")
    expected = torch.triu(torch.ones(2, 4, dtype=torch.bool), diagonal=4 - 2 + 1)
    assert torch.equal(mask.cpu()[0, 0], expected)


def test_get_full_mask_padding_docstring_example():
    q_mask, kv_mask = _docstring_padding_inputs()
    out_type, mask, actual_q, actual_kv = get_full_mask(
        4,
        4,
        attn_mask_type="padding",
        attention_mask=(q_mask, kv_mask),
        attention_type="cross",
    )
    assert out_type == "padding"
    assert actual_q.cpu().tolist() == [2, 4]
    assert actual_kv.cpu().tolist() == [3, 1]
    expected = torch.tensor(
        [
            [
                [False, False, False, True],
                [False, False, False, True],
                [True, True, True, True],
                [True, True, True, True],
            ],
            [
                [False, True, True, True],
                [False, True, True, True],
                [False, True, True, True],
                [False, True, True, True],
            ],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask.cpu().view(2, 4, 4), expected)


def test_get_full_mask_padding_causal_combines_both():
    q_mask, kv_mask = _docstring_padding_inputs()
    _, mask, actual_q, actual_kv = get_full_mask(
        4,
        4,
        attn_mask_type="padding_causal",
        attention_mask=(q_mask, kv_mask),
        attention_type="cross",
    )
    padding_only = torch.tensor(
        [
            [
                [False, False, False, True],
                [False, False, False, True],
                [True, True, True, True],
                [True, True, True, True],
            ],
            [
                [False, True, True, True],
                [False, True, True, True],
                [False, True, True, True],
                [False, True, True, True],
            ],
        ],
        dtype=torch.bool,
    )
    causal = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    expected = padding_only | causal.unsqueeze(0)
    assert torch.equal(mask.cpu().view(2, 4, 4), expected)


def test_get_full_mask_sliding_window_changes_type():
    # A real sliding window rewrites the mask type to "arbitrary" and keeps
    # only the band [i + kv - q - 1, i + kv - q + 1] attendable (bottom-right).
    out_type, mask, _, _ = get_full_mask(2, 4, window_size=(1, 1))
    assert out_type == "arbitrary"
    i = torch.arange(2).view(2, 1)
    j = torch.arange(4).view(1, 4)
    attendable = (j >= i + 4 - 2 - 1) & (j <= i + 4 - 2 + 1)
    assert torch.equal(mask.cpu()[0, 0], ~attendable)


def test_get_full_mask_window_minus1_0_keeps_type_and_matches_causal():
    out_type, mask, _, _ = get_full_mask(4, 4, window_size=(-1, 0))
    assert out_type == "no_mask"  # special window does not rewrite the type
    expected = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert torch.equal(mask.cpu()[0, 0], expected)


# ---------------------------------------------------------------------------
# get_alibi
# ---------------------------------------------------------------------------


def test_get_alibi_default_slopes_power_of_two_heads():
    slopes, _ = get_alibi(_fresh_alibi_cache(), num_heads=8, max_seqlen_q=2, max_seqlen_kv=2)
    slopes = slopes.cpu()
    assert slopes.dtype == torch.float32
    assert slopes.shape == (8,)
    expected = torch.pow(torch.tensor(0.5), torch.arange(1.0, 9.0))
    assert torch.allclose(slopes, expected, rtol=0, atol=0)


def test_get_alibi_default_slopes_non_power_of_two_heads():
    slopes, _ = get_alibi(_fresh_alibi_cache(), num_heads=12, max_seqlen_q=2, max_seqlen_kv=2)
    slopes = slopes.cpu()
    assert slopes.shape == (12,)
    base = torch.pow(torch.tensor(2.0), -8.0 / 8)
    extra = torch.pow(torch.tensor(2.0 ** (-4.0 / 8)), torch.arange(1.0, 9.0, 2.0))
    expected = torch.cat([torch.pow(base, torch.arange(1.0, 9.0)), extra])
    assert torch.allclose(slopes, expected, rtol=0, atol=1e-7)


def test_get_alibi_custom_slopes_passthrough():
    custom = torch.ones(4, dtype=torch.float32, device=te_device_type())
    slopes, _ = get_alibi(
        _fresh_alibi_cache(),
        num_heads=4,
        max_seqlen_q=2,
        max_seqlen_kv=2,
        alibi_slopes=custom,
    )
    assert torch.equal(slopes.cpu(), torch.ones(4))


def test_get_alibi_bias_top_left_values():
    # With unit slopes the bias is simply -|i - j| (top-left alignment).
    slopes = torch.ones(2, dtype=torch.float32, device=te_device_type())
    _, bias = get_alibi(
        _fresh_alibi_cache(),
        num_heads=2,
        max_seqlen_q=3,
        max_seqlen_kv=3,
        alibi_slopes=slopes,
        bottom_right_alignment=False,
    )
    bias = bias.cpu()
    assert bias.shape == (1, 2, 3, 3)
    i = torch.arange(3).view(3, 1)
    j = torch.arange(3).view(1, 3)
    assert torch.equal(bias[0, 0], -(i - j).abs().to(torch.float32))


def test_get_alibi_bias_bottom_right_shift():
    # Bottom-right alignment shifts the distance matrix by (kv - q).
    slopes = torch.ones(2, dtype=torch.float32, device=te_device_type())
    _, bias = get_alibi(
        _fresh_alibi_cache(),
        num_heads=2,
        max_seqlen_q=2,
        max_seqlen_kv=4,
        alibi_slopes=slopes,
        bottom_right_alignment=True,
    )
    bias = bias.cpu()
    assert bias.shape == (1, 2, 2, 4)
    i = torch.arange(2).view(2, 1)
    j = torch.arange(4).view(1, 4)
    assert torch.equal(bias[0, 0], -(i - j + (4 - 2)).abs().to(torch.float32))


def test_get_alibi_bias_with_actual_seqlens_per_batch():
    slopes = torch.ones(1, dtype=torch.float32, device=te_device_type())
    actual_q = torch.tensor([2, 4], dtype=torch.int32, device=te_device_type())
    actual_kv = torch.tensor([3, 1], dtype=torch.int32, device=te_device_type())
    _, bias = get_alibi(
        _fresh_alibi_cache(),
        num_heads=1,
        max_seqlen_q=4,
        max_seqlen_kv=4,
        actual_seqlens_q=actual_q,
        actual_seqlens_kv=actual_kv,
        alibi_slopes=slopes,
    )
    bias = bias.cpu()
    assert bias.shape == (2, 1, 4, 4)  # per-batch bias from actual sequence lengths
    i = torch.arange(4).view(4, 1)
    j = torch.arange(4).view(1, 4)
    batch0 = -(i - j + (3 - 2)).abs().to(torch.float32)
    batch1 = -(i - j + (1 - 4)).abs().to(torch.float32)
    assert torch.equal(bias[0, 0], batch0)
    assert torch.equal(bias[1, 0], batch1)


def test_get_alibi_bias_dtype():
    slopes = torch.ones(2, dtype=torch.float32, device=te_device_type())
    _, bias = get_alibi(
        _fresh_alibi_cache(),
        num_heads=2,
        max_seqlen_q=2,
        max_seqlen_kv=2,
        alibi_slopes=slopes,
        bias_dtype=torch.bfloat16,
    )
    assert bias.dtype == torch.bfloat16


def test_get_alibi_cache_reuse_returns_same_tensors():
    cache = _fresh_alibi_cache()
    slopes1, bias1 = get_alibi(cache, num_heads=4, max_seqlen_q=3, max_seqlen_kv=3)
    slopes2, bias2 = get_alibi(cache, num_heads=4, max_seqlen_q=3, max_seqlen_kv=3)
    assert slopes1 is slopes2 and bias1 is bias2


def test_get_alibi_mixed_actual_seqlens_rejected():
    cache = _fresh_alibi_cache()
    actual_q = torch.tensor([2, 4], dtype=torch.int32, device=te_device_type())
    with pytest.raises(AssertionError):
        get_alibi(
            cache,
            num_heads=2,
            max_seqlen_q=4,
            max_seqlen_kv=4,
            actual_seqlens_q=actual_q,
            actual_seqlens_kv=None,
        )
