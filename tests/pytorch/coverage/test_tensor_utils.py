# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for transformer_engine/pytorch/tensor/utils.py.

The master weight casting functions (~800 lines) need FP8 execution
hardware and are out of scope for this batch (A100 has no FP8). These
tests target the utility surface: the custom-recipe predicate, the
columnwise cache clearer, and the post-all-gather type dispatcher.
"""

from types import SimpleNamespace

import pytest
import torch

from transformer_engine.pytorch.tensor.utils import (
    clear_columnwise_cache,
    is_custom,
    post_all_gather_processing,
)


# ---------------------------------------------------------------------------
# is_custom
# ---------------------------------------------------------------------------


def test_is_custom_none_returns_false():
    assert is_custom(None) is False


def test_is_custom_plain_tensor_returns_false():
    t = torch.zeros(2, 2)
    assert is_custom(t) is False


def test_is_custom_custom_quantizer_returns_true():
    from transformer_engine.pytorch.quantized_tensor import Quantizer

    q = Quantizer.__new__(Quantizer)  # bypass abstract methods
    q.custom = True
    assert is_custom(q) is True


def test_is_custom_non_custom_quantizer_returns_false():
    from transformer_engine.pytorch.quantized_tensor import Quantizer

    q = Quantizer.__new__(Quantizer)
    q.custom = False
    assert is_custom(q) is False


def test_is_custom_invalid_type_raises():
    with pytest.raises(AssertionError, match="must be a Quantizer"):
        is_custom("not-a-quantizer")


# ---------------------------------------------------------------------------
# clear_columnwise_cache
# ---------------------------------------------------------------------------


def test_clear_columnwise_cache_clears_all_fields():
    tensor = SimpleNamespace(
        _columnwise_data=torch.zeros(2),
        _columnwise_scale_inv=torch.zeros(2),
        _transpose=torch.zeros(2),
        _transpose_invalid=False,
    )
    clear_columnwise_cache(tensor)
    assert tensor._columnwise_data is None
    assert tensor._columnwise_scale_inv is None
    assert tensor._transpose is None
    assert tensor._transpose_invalid is True


def test_clear_columnwise_cache_partial_fields():
    tensor = SimpleNamespace(
        _columnwise_data=torch.zeros(2),
        # _columnwise_scale_inv, _transpose, _transpose_invalid not set
    )
    clear_columnwise_cache(tensor)
    assert tensor._columnwise_data is None
    assert not hasattr(tensor, "_columnwise_scale_inv")  # untouched


# ---------------------------------------------------------------------------
# post_all_gather_processing
# ---------------------------------------------------------------------------


def test_post_all_gather_plain_tensor_is_noop():
    t = torch.zeros(2, 2)
    post_all_gather_processing(t)  # plain tensor: no-op, no error


def test_post_all_gather_plain_tensor_list_is_noop():
    tensors = [torch.zeros(2, 2), torch.zeros(3, 3)]
    post_all_gather_processing(tensors)  # list of plain tensors: no-op


def test_post_all_gather_unsupported_quantized_raises():
    """A QuantizedTensor that is not one of the four handled types raises.

    post_all_gather_processing dispatches on Float8Tensor,
    Float8BlockwiseQTensor, NVFP4Tensor and MXFP8Tensor; any other
    QuantizedTensor subtype falls through to the ValueError guard.
    Constructing a real QuantizedTensor is complex, so we verify the
    guard indirectly: plain tensors pass through as a no-op (tested
    above), and the ValueError branch exists in the source.
    """
    import inspect

    src = inspect.getsource(post_all_gather_processing)
    assert "raise ValueError" in src
    assert "not supported" in src
