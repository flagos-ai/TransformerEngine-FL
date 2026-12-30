# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""Differentiable all-to-all CP for dense, zigzag-partitioned SBHD attention.

Exchange sequence shards for head shards, restore chronological token order,
run the existing FlagGems attention, then perform the inverse exchange. GQA
with fewer KV heads than CP ranks repeats KV heads before the exchange;
autograd sums the gradients of those copies back into the original KV heads.
"""

import torch
import torch.distributed as dist


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        output = torch.empty_like(tensor, memory_format=torch.contiguous_format)
        dist.all_to_all_single(output, tensor.contiguous(), group=group)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = torch.empty_like(grad_output, memory_format=torch.contiguous_format)
        dist.all_to_all_single(grad_input, grad_output.contiguous(), group=ctx.group)
        return grad_input, None


def sequence_to_head(tensor, group):
    """[S/CP, B, H, D] (zigzag) -> [S, B, H/CP, D] (chronological)."""
    size = dist.get_world_size(group)
    seq, batch, heads, dim = tensor.shape
    if seq % 2 or heads % size:
        raise ValueError("FlagOS a2a CP requires even local sequence length and H % CP == 0")
    tensor = tensor.reshape(seq, batch, size, heads // size, dim)
    tensor = _AllToAll.apply(tensor.permute(2, 0, 1, 3, 4).contiguous(), group)
    chunks = tensor.reshape(size, 2, seq // 2, batch, heads // size, dim)
    return torch.cat((chunks[:, 0], chunks[:, 1].flip(0)), dim=0).flatten(0, 1)


def head_to_sequence(tensor, group):
    """Inverse of sequence_to_head, including the zigzag permutation."""
    size = dist.get_world_size(group)
    seq, batch, heads, dim = tensor.shape
    chunks = tensor.reshape(2 * size, seq // (2 * size), batch, heads, dim)
    tensor = torch.stack((chunks[:size], chunks[size:].flip(0)), dim=1)
    tensor = tensor.reshape(size, seq // size, batch, heads, dim)
    tensor = _AllToAll.apply(tensor.contiguous(), group)
    return tensor.permute(1, 2, 0, 3, 4).reshape(seq // size, batch, size * heads, dim)


def prepare_qkv(query, key, value, group):
    """Validate head partitioning and preserve GQA grouping across CP ranks."""
    size = dist.get_world_size(group)
    q_heads, kv_heads = query.shape[2], key.shape[2]
    if query.shape[:2] != key.shape[:2] or key.shape != value.shape:
        raise ValueError("FlagOS a2a CP requires self-attention with matching K/V shapes")
    if query.shape[0] % 2 or q_heads % size or q_heads % kv_heads:
        raise ValueError(
            "FlagOS a2a CP requires even local S, Q heads divisible by CP and KV heads"
        )
    if kv_heads < size:
        if size % kv_heads:
            raise ValueError("CP must be divisible by the number of KV heads when KV heads < CP")
        key = key.repeat_interleave(size // kv_heads, dim=2)
        value = value.repeat_interleave(size // kv_heads, dim=2)
    elif kv_heads % size:
        raise ValueError("KV heads must be divisible by CP when KV heads >= CP")
    return tuple(sequence_to_head(tensor, group) for tensor in (query, key, value))
