# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the pack / unpack family in
``transformer_engine.pytorch.attention.dot_product_attention.utils``.

The pack/unpack helpers are a gather/scatter pair over THD tensors:
``_pack_tensor`` gathers valid token rows by index (a sentinel row of zeros
is appended so out-of-range indices gather zeros), ``_unpack_tensor`` is its
inverse. PackTensors/UnpackTensor wrap them for autograd; ConvertTHDtoBSHD /
ConvertBSHDtoTHD wrap the real convert kernels. Expectations below are
hand-derived; the Float8Tensor branches need FP8 hardware and are not covered
here (recorded limitation, A100 has no FP8 execution).
"""

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    ConvertBSHDtoTHD,
    ConvertTHDtoBSHD,
    PackTensors,
    UnpackTensor,
    _pack_2_tensors,
    _pack_3_tensors,
    _pack_tensor,
    _unpack_2_tensors,
    _unpack_3_tensors,
    _unpack_tensor,
    get_indices,
)


def _thd_tensor(rows, heads=2, dim=3, dtype=torch.float32, requires_grad=False):
    """A [tokens, heads, dim] tensor with row-traceable values."""
    t = torch.arange(rows * heads * dim, dtype=dtype).reshape(rows, heads, dim)
    t = t.to(device=te_device_type())
    t.requires_grad_(requires_grad)
    return t


def _prefix_indices(cu_list, max_seqlen):
    """[bs*max, 1, 1] int64 indices from cu_seqlens with the sentinel padding."""
    cu = torch.tensor(cu_list, dtype=torch.int32, device=te_device_type())
    return get_indices(max_seqlen, cu)


# ---------------------------------------------------------------------------
# _pack_tensor / _unpack_tensor
# ---------------------------------------------------------------------------


def test_pack_tensor_gathers_valid_slots_and_zeroes_sentinel():
    # batch 0 owns slots 0..4 (3 valid), batch 1 owns slots 5..9 (2 valid);
    # the sentinel 10 gathers the appended zero row.
    indices = _prefix_indices([0, 3, 5], 5)
    tensor = _thd_tensor(10)
    packed = _pack_tensor(indices, tensor)

    assert packed.shape == (10, 2, 3)
    flat = indices.cpu().flatten().tolist()
    for i, idx in enumerate(flat):
        expected = tensor[idx].cpu() if idx < 10 else torch.zeros(2, 3)
        assert torch.equal(packed[i].cpu(), expected)


def test_pack_tensor_preserves_dtype():
    indices = _prefix_indices([0, 2], 2)
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        tensor = _thd_tensor(4, dtype=dtype)
        assert _pack_tensor(indices, tensor).dtype == dtype


def test_pack_and_unpack_2_and_3_tensors_compose_per_tensor():
    # Full-coverage indices so the pack/unpack roundtrip is exact.
    indices = _prefix_indices([0, 4, 8], 4)
    t1, t2, t3 = _thd_tensor(8), _thd_tensor(8), _thd_tensor(8)

    p1, p2 = _pack_2_tensors(indices, t1, t2)
    assert torch.equal(p1, _pack_tensor(indices, t1))
    assert torch.equal(p2, _pack_tensor(indices, t2))

    p1, p2, p3 = _pack_3_tensors(indices, t1, t2, t3)
    assert torch.equal(p3, _pack_tensor(indices, t3))

    u1, u2 = _unpack_2_tensors(indices, 8, p1, p2)
    assert torch.equal(u1, t1)
    assert torch.equal(u2, t2)

    u1, u2, u3 = _unpack_3_tensors(indices, 8, p1, p2, p3)
    assert torch.equal(u3, t3)


def test_unpack_tensor_is_inverse_for_full_coverage():
    indices = _prefix_indices([0, 4, 8], 4)  # every slot valid: no zeros dropped
    tensor = _thd_tensor(8)
    packed = _pack_tensor(indices, tensor)
    unpacked = _unpack_tensor(indices, 8, packed)
    assert torch.equal(unpacked, tensor)


def test_unpack_tensor_zeroes_slots_not_in_indices():
    # Only slots 0 and 5 are gathered; every other row scatters to zero.
    indices = torch.tensor([0, 5], dtype=torch.int64, device=te_device_type()).view(2, 1, 1)
    tensor = _thd_tensor(2)
    unpacked = _unpack_tensor(indices, 8, tensor)

    assert unpacked.shape == (8, 2, 3)
    assert torch.equal(unpacked[0].cpu(), tensor[0].cpu())
    assert torch.equal(unpacked[5].cpu(), tensor[1].cpu())
    for i in (1, 2, 3, 4, 6, 7):
        assert torch.equal(unpacked[i].cpu(), torch.zeros(2, 3))


# ---------------------------------------------------------------------------
# PackTensors / UnpackTensor autograd wrappers
# ---------------------------------------------------------------------------


def test_pack_tensors_single_tensor_forward_and_backward():
    indices = _prefix_indices([0, 4, 8], 4)  # all slots valid
    x = _thd_tensor(8, requires_grad=True)
    packed = PackTensors.apply(indices, x)
    assert torch.equal(packed, _pack_tensor(indices, x.detach()))

    packed.sum().backward()
    # The backward pass unpacks the all-ones gradient back over every slot.
    assert torch.equal(x.grad, torch.ones_like(x))


def test_pack_tensors_two_and_three_tensors_backward():
    indices = _prefix_indices([0, 4, 8], 4)
    ts = [_thd_tensor(8, requires_grad=True) for _ in range(3)]

    p1, p2 = PackTensors.apply(indices, *ts[:2])
    p1.sum().backward()
    assert torch.equal(ts[0].grad, torch.ones_like(ts[0]))
    # PyTorch materializes a zero gradient for the sibling output of a
    # multi-output autograd Function (materialize_grads default).
    assert torch.equal(ts[1].grad, torch.zeros_like(ts[1]))

    for t in ts:  # gradients accumulate; reset before the second backward
        t.grad = None

    p1, p2, p3 = PackTensors.apply(indices, *ts)
    (p1.sum() + p2.sum() + p3.sum()).backward()
    for t in ts:
        assert torch.equal(t.grad, torch.ones_like(t))


def test_pack_tensors_rejects_four_tensors():
    indices = _prefix_indices([0, 1], 1)
    ts = [_thd_tensor(2) for _ in range(4)]
    with pytest.raises(AssertionError, match="Packing 4 tensors not supported"):
        PackTensors.apply(indices, *ts)


def test_unpack_tensor_wrapper_forward_and_backward():
    indices = _prefix_indices([0, 4, 8], 4)
    tensor = _thd_tensor(8, requires_grad=True)
    unpacked = UnpackTensor.apply(indices, 8, tensor)
    assert torch.equal(unpacked, tensor)

    unpacked.sum().backward()
    # The backward pass packs the all-ones gradient back over every slot.
    assert torch.equal(tensor.grad, torch.ones_like(tensor))


# ---------------------------------------------------------------------------
# ConvertTHDtoBSHD / ConvertBSHDtoTHD (real convert kernels)
# ---------------------------------------------------------------------------


def _thd_batch(cu_list, heads=2, dim=3):
    """THD tensor with row i filled with the value i (easy to trace)."""
    tokens = cu_list[-1]
    t = torch.arange(tokens, dtype=torch.float32).view(tokens, 1, 1)
    t = t.expand(tokens, heads, dim).clone().to(device=te_device_type())
    return t


def test_convert_thd_to_bshd_places_prefix_and_zero_pads():
    cu = torch.tensor([0, 3, 5], dtype=torch.int32, device=te_device_type())
    thd = _thd_batch([0, 3, 5])
    bshd = ConvertTHDtoBSHD.apply(thd, cu, 3)

    assert bshd.shape == (2, 3, 2, 3)
    # batch 0: 3 tokens at their row values
    for i in range(3):
        assert torch.equal(bshd[0, i].cpu(), torch.full((2, 3), float(i)))
    # batch 1: 2 tokens + 1 padded row of zeros
    for i in range(2):
        assert torch.equal(bshd[1, i].cpu(), torch.full((2, 3), float(3 + i)))
    assert torch.equal(bshd[1, 2].cpu(), torch.zeros(2, 3))


def test_convert_bshd_to_thd_drops_padding():
    cu = torch.tensor([0, 3, 5], dtype=torch.int32, device=te_device_type())
    bshd = torch.arange(2 * 3 * 2 * 3, dtype=torch.float32).reshape(2, 3, 2, 3)
    bshd = bshd.to(device=te_device_type())
    thd = ConvertBSHDtoTHD.apply(bshd, cu)

    assert thd.shape == (5, 2, 3)
    assert torch.equal(thd[:3].cpu(), bshd[0].cpu())
    assert torch.equal(thd[3:].cpu(), bshd[1, :2].cpu())


def test_convert_roundtrip_preserves_thd():
    cu = torch.tensor([0, 3, 5], dtype=torch.int32, device=te_device_type())
    thd = _thd_batch([0, 3, 5], heads=4, dim=5)
    back = ConvertBSHDtoTHD.apply(ConvertTHDtoBSHD.apply(thd, cu, 3), cu)
    assert torch.equal(back, thd)


def test_convert_thd_to_bshd_backward_maps_grad_to_tokens():
    cu = torch.tensor([0, 3, 5], dtype=torch.int32, device=te_device_type())
    thd = _thd_batch([0, 3, 5])
    thd.requires_grad_(True)
    bshd = ConvertTHDtoBSHD.apply(thd, cu, 3)
    bshd.sum().backward()

    # Every token occupies exactly one slot, so each token row gets grad 1.
    assert torch.equal(thd.grad, torch.ones_like(thd))
