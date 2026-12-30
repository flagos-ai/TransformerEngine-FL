# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""Native Host capturable Adam tests for the optional NVIDIA extension."""

import os
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(os.getenv("TE_FL_NATIVE_ADAM") != "1", reason="optional NVIDIA binding")
@pytest.mark.parametrize("master", [False, True])
@pytest.mark.parametrize("overflow", [0, 1])
def test_native_adam(master, overflow):
    from transformer_engine.plugin.core.backends.flagos.impl import fused_adam

    device = torch.device("flagos")
    dtype = torch.bfloat16 if master else torch.float32
    grad = torch.ones(17, device=device, dtype=dtype)
    param = torch.nn.Parameter(torch.ones_like(grad))
    moment = torch.zeros(17, device=device)
    variance = torch.zeros_like(moment)
    lists = [[grad], [param], [moment], [variance]]
    op = fused_adam.multi_tensor_adam_capturable_fl
    if master:
        lists.append([param.detach().float()])
        op = fused_adam.multi_tensor_adam_capturable_master_fl

    def scalar(value):
        return torch.tensor(
            [value], device=device, dtype=torch.int32 if isinstance(value, int) else torch.float32
        )

    op(
        65536,
        scalar(overflow),
        lists,
        scalar(0.125),
        0.5,
        0.5,
        0.0,
        scalar(1),
        1,
        1,
        0.0,
        scalar(1.0),
    )
    for tensor, expected in [(moment, 0.5), (variance, 0.5), (param, 0.875)]:
        value = float(tensor is param) if overflow else expected
        torch.testing.assert_close(
            tensor.cpu(), torch.full_like(tensor.cpu(), value), rtol=0, atol=0
        )
    if master:
        torch.testing.assert_close(lists[4][0].cpu(), param.float().cpu(), rtol=0, atol=0)
    maps = Path("/proc/self/maps").read_text(encoding="utf-8")
    assert "_native_te_adam" in maps
    assert "libtorch_cuda.so" not in maps
