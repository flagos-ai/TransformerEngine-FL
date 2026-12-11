# Copyright (c) 2025, BAAI. All rights reserved.
#
# See LICENSE for license information.

from contextlib import nullcontext
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings
from packaging.version import Version as PkgVersion

import torch
from transformer_engine import te_device_type
from transformer_engine.pytorch.utils import (
    get_device_compute_capability,
)
from transformer_engine.pytorch.utils import nvtx_range_push, nvtx_range_pop

from transformer_engine.pytorch.quantized_tensor import (
    prepare_for_saving,
    restore_from_saved,
)
from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
from transformer_engine.pytorch.constants import (
    TE_DType,
    QKVLayouts,
    dist_group_type,
)

from transformer_engine.pytorch.distributed import get_distributed_world_size
from transformer_engine.pytorch.jit import no_torch_dynamo
from transformer_engine.pytorch.attention.inference import InferenceParams

import transformer_engine.pytorch.attention.dot_product_attention.utils as dpa_utils

from transformer_engine.plugin.core.ops import FlashAttentionBase

import flag_gems

from .context_parallel import head_to_sequence, prepare_qkv


class AttnFuncFL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        is_training,
        max_seqlen_q,
        max_seqlen_kv,
        cu_seqlens_q,
        cu_seqlens_kv,
        page_table_k,
        page_table_v,
        q,
        k,
        v,
        attn_scale,
        dropout_p,
        qkv_layout,
        attn_mask_type,
        window_size,
        rng_gen,
        deterministic,
        layer_number,
    ):
        nvtx_label = "transformer_engine.AttnFuncFL.forward"
        nvtx_range_push(f"{nvtx_label}")

        assert isinstance(k, q.__class__) and isinstance(
            v, q.__class__
        ), "q, k, v must be of the same class, e.g. torch.Tensor or Float8Tensor."

        out_nominal_dtype = q.dtype

        max_logit = None

        is_causal = attn_mask_type == "causal"

        q_permuted = q.permute(1, 2, 0, 3).contiguous()
        k_permuted = k.permute(1, 2, 0, 3).contiguous()
        v_permuted = v.permute(1, 2, 0, 3).contiguous()

        (out_permuted, m) = flag_gems.scaled_dot_product_attention_forward(
            q_permuted,
            k_permuted,
            v_permuted,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=attn_scale,
            enable_gqa=True,
        )
        # Must be contiguous for .view() in FlashAttentionFL.forward
        out = out_permuted.permute(2, 0, 1, 3).contiguous()

        aux_ctx_tensors = [out_permuted, m]
        out_ret = out
        qkvo_tensors = (q_permuted, k_permuted, v_permuted, out_permuted)

        nvtx_range_pop(f"{nvtx_label}")

        ctx.nominal_dtype = out_nominal_dtype

        from transformer_engine.pytorch.cpu_offload import (
            is_cpu_offload_enabled,
            mark_activation_offload,
        )

        if is_cpu_offload_enabled():
            tensor_list = [q, k, v, out]

            mark_activation_offload(*tensor_list)
            mark_activation_offload(*aux_ctx_tensors)

        tensors_to_save, tensor_objects = prepare_for_saving(
            *qkvo_tensors,
            cu_seqlens_q,
            cu_seqlens_kv,
            *aux_ctx_tensors,
        )
        ctx.save_for_backward(*tensors_to_save)
        ctx.tensor_objects = tensor_objects

        ctx.layer_number = layer_number

        ctx.max_seqlen_q = max_seqlen_q
        ctx.max_seqlen_kv = max_seqlen_kv
        ctx.attn_scale = attn_scale
        ctx.dropout_p = dropout_p
        ctx.is_causal = is_causal

        ctx.qkv_layout = qkv_layout
        ctx.attn_mask_type = attn_mask_type
        ctx.window_size = window_size
        ctx.deterministic = deterministic

        return out_ret

    @staticmethod
    def backward(ctx, d_out, *_args):
        d_out = d_out.contiguous()
        (
            q_permuted,
            k_permuted,
            v_permuted,
            out_permuted,
            cu_seqlens_q,
            cu_seqlens_kv,
            *other_tensors,
        ) = restore_from_saved(ctx.tensor_objects, ctx.saved_tensors)

        aux_ctx_tensors = other_tensors

        if not aux_ctx_tensors[0].is_contiguous():
            aux_ctx_tensors[0] = aux_ctx_tensors[0].contiguous()
        if not aux_ctx_tensors[1].is_contiguous():
            aux_ctx_tensors[1] = aux_ctx_tensors[1].contiguous()
        out_permuted, m = aux_ctx_tensors
        rest = [None]

        with torch.cuda.nvtx.range("AttnFuncFL.backward"):
            dqkv_nominal_dtype = ctx.nominal_dtype

            dqkv_te_dtype = TE_DType[d_out.dtype]

            q_permuted = q_permuted.contiguous() if not q_permuted.is_contiguous() else q_permuted
            k_permuted = k_permuted.contiguous() if not k_permuted.is_contiguous() else k_permuted
            v_permuted = v_permuted.contiguous() if not v_permuted.is_contiguous() else v_permuted
            out_permuted = (
                out_permuted.contiguous() if not out_permuted.is_contiguous() else out_permuted
            )
            m = m.contiguous() if not m.is_contiguous() else m

            # d_out is (seq, batch, heads, dim) from autograd, permute to (batch, heads, seq, dim)
            d_out_permuted = d_out.permute(1, 2, 0, 3).contiguous()

            dq_permuted, dk_permuted, dv_permuted = flag_gems.scaled_dot_product_attention_backward(
                d_out_permuted,
                q_permuted,
                k_permuted,
                v_permuted,
                out_permuted,
                m,
                attn_mask=None,
                dropout_p=ctx.dropout_p,
                is_causal=ctx.is_causal,
                scale=ctx.attn_scale,
                enable_gqa=True,
            )

            dq = dq_permuted.permute(2, 0, 1, 3)
            dk = dk_permuted.permute(2, 0, 1, 3)
            dv = dv_permuted.permute(2, 0, 1, 3)

            rest = None

        return (
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            dq,
            dk,
            dv,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class FlashAttentionFL(FlashAttentionBase):
    def __init__(
        self,
        softmax_scale: float,
        attention_dropout: float = 0.0,
        attention_dropout_ctx: Optional[Callable] = None,
        attention_type: str = "self",
        layer_number: Optional[int] = None,
        deterministic: bool = False,
    ) -> None:
        super().__init__(
            softmax_scale=softmax_scale,
            attention_dropout=attention_dropout,
            attention_dropout_ctx=attention_dropout_ctx,
            attention_type=attention_type,
            layer_number=layer_number,
            deterministic=deterministic,
        )
        self.use_FAv2_bwd = os.getenv(
            "NVTE_FUSED_ATTN_USE_FAv2_BWD", "0"
        ) == "1" and get_device_compute_capability() == (9, 0)

        def remove_extra_states_check(self, incompatible_keys):
            for key in incompatible_keys.missing_keys:
                if "fused_attention._extra_state" in key:
                    incompatible_keys.missing_keys.remove(key)
            for key in incompatible_keys.unexpected_keys:
                if "fused_attention._extra_state" in key:
                    incompatible_keys.unexpected_keys.remove(key)
                    warnings.warn(
                        "fused_attention._extra_state is not loaded from checkpoint. Please map "
                        "FusedAttention's _extra_state to DotProductAttention's _extra_state."
                    )

        self.register_load_state_dict_post_hook(remove_extra_states_check)

    @property
    def backend_name(self) -> str:
        return "flagos"

    @no_torch_dynamo()
    def _forward_impl(
        self,
        query_layer: torch.Tensor,
        key_layer: torch.Tensor,
        value_layer: torch.Tensor,
        attention_mask: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None,
        qkv_layout: str = "sbh3d",
        cu_seqlens_q: Optional[torch.Tensor] = None,
        cu_seqlens_kv: Optional[torch.Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_kv: Optional[int] = None,
        attn_mask_type: str = "causal",
        window_size: Optional[Tuple[int, int]] = None,
        alibi_slopes: Optional[torch.Tensor] = None,
        cp_group: Optional[Union[dist_group_type, List[dist_group_type]]] = None,
        cp_global_ranks: List[int] = None,
        cp_stream: torch.cuda.Stream = None,
        cp_comm_type: str = "p2p",
        fp8: bool = False,
        fp8_meta: Optional[Dict[str, Any]] = None,
        quantizers=None,
        pad_between_seqs: Optional[bool] = False,
        inference_params: Optional[InferenceParams] = None,
        flash_attention_backend: Optional[PkgVersion] = PkgVersion("0"),
        fp8_output: bool = False,
        num_splits: Optional[int] = 1,
        cu_seqlens_q_padded: Optional[torch.Tensor] = None,
        cu_seqlens_kv_padded: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert all(
            x.dtype in [torch.float16, torch.bfloat16] or isinstance(x, Float8Tensor)
            for x in [query_layer, key_layer, value_layer]
        ), "FlashAttentionFL only supports FP16 and BF16 data types, or Float8Tensors."
        assert (
            query_layer.device.type == te_device_type()
            and key_layer.device.type == te_device_type()
            and value_layer.device.type == te_device_type()
        ), f"FlashAttentionFL only supports {te_device_type()} tensors."
        assert (
            qkv_layout in QKVLayouts
        ), f"FlashAttentionFL does not support qkv_layout = {qkv_layout}!"

        cp_size = 1
        if isinstance(cp_group, dist_group_type):
            cp_size = get_distributed_world_size(cp_group)
        elif isinstance(cp_group, list):
            for group in cp_group:
                cp_size *= get_distributed_world_size(group)
        context_parallel = cp_size > 1

        qkv_format, q_format, kv_format = dpa_utils.get_qkv_format(qkv_layout, inference_params)

        if context_parallel:
            if isinstance(cp_group, list) or cp_comm_type != "a2a":
                raise NotImplementedError("FlagOS CP supports one CP group with cp_comm_type='a2a'")
            if qkv_format not in ("sbhd", "bshd") or inference_params is not None:
                raise NotImplementedError(
                    "FlagOS CP supports dense SBHD/BSHD training, not THD or KV cache"
                )
            if fp8 or any(
                isinstance(x, Float8Tensor) for x in (query_layer, key_layer, value_layer)
            ):
                raise NotImplementedError("FlagOS CP supports FP16/BF16 only")
            if attention_mask is not None or attn_mask_type not in ("causal", "no_mask"):
                raise NotImplementedError(
                    "FlagOS CP supports causal/no_mask without an explicit mask"
                )
            if alibi_slopes is not None or window_size not in (None, (-1, -1), (-1, 0)):
                raise NotImplementedError(
                    "FlagOS CP does not support ALiBi or sliding-window attention"
                )
            if self.training and self.attention_dropout != 0:
                raise NotImplementedError("FlagOS CP currently requires attention_dropout=0")

            # AttnFuncFL consumes SBHD. Communication restores global token order
            # before its causal kernel, so no offset or dense S x S mask is needed.
            if qkv_format == "bshd":
                query_layer, key_layer, value_layer = (
                    x.transpose(0, 1).contiguous() for x in (query_layer, key_layer, value_layer)
                )
            query_layer, key_layer, value_layer = prepare_qkv(
                query_layer, key_layer, value_layer, cp_group
            )
            with self.attention_dropout_ctx():
                output = AttnFuncFL.apply(
                    self.training,
                    query_layer.shape[0],
                    key_layer.shape[0],
                    None,
                    None,
                    None,
                    None,
                    query_layer,
                    key_layer,
                    value_layer,
                    self.softmax_scale,
                    0.0,
                    "sbhd_sbhd_sbhd",
                    attn_mask_type,
                    window_size,
                    None,
                    self.deterministic,
                    self.layer_number,
                )
            output = head_to_sequence(output, cp_group)
            if qkv_format == "bshd":
                output = output.transpose(0, 1).contiguous()
            return output.reshape(*output.shape[:-2], -1)

        if qkv_format == "thd":
            # Vision uses packed, unpartitioned sequences even when language CP is on.
            # Reuse the FlagGems forward/backward kernel without mixing image boundaries.
            if (
                inference_params is not None
                or fp8
                or fp8_output
                or pad_between_seqs
                or any(isinstance(x, Float8Tensor) for x in (query_layer, key_layer, value_layer))
            ):
                raise NotImplementedError("FlagOS THD supports unpadded FP16/BF16 training")
            if attention_mask is not None or attn_mask_type not in (
                "no_mask",
                "padding",
                "causal",
                "padding_causal",
            ):
                raise NotImplementedError(
                    "FlagOS THD requires per-sequence causal/no_mask attention"
                )
            if alibi_slopes is not None or window_size not in (None, (-1, -1), (-1, 0)):
                raise NotImplementedError("FlagOS THD does not support ALiBi or sliding windows")
            if self.training and self.attention_dropout != 0:
                raise NotImplementedError("FlagOS THD currently requires attention_dropout=0")
            if cu_seqlens_q is None or cu_seqlens_kv is None:
                raise ValueError("FlagOS THD requires query and key cumulative sequence lengths")
            bounds = cu_seqlens_q.tolist()
            if bounds != cu_seqlens_kv.tolist():
                raise NotImplementedError(
                    "FlagOS THD currently requires self-attention sequence lengths"
                )
            if (
                len(bounds) < 2
                or bounds[0] != 0
                or any(x.shape[0] != bounds[-1] for x in (query_layer, key_layer, value_layer))
                or any(end <= start for start, end in zip(bounds, bounds[1:]))
            ):
                raise ValueError("Invalid or padded FlagOS THD sequence boundaries")
            for padded in (cu_seqlens_q_padded, cu_seqlens_kv_padded):
                if padded is not None and padded.tolist() != bounds:
                    raise NotImplementedError("FlagOS THD does not support gaps between sequences")
            mask_type = "causal" if "causal" in attn_mask_type else "no_mask"
            outputs = []
            with self.attention_dropout_ctx():
                for start, end in zip(bounds, bounds[1:]):
                    q, k, v = (
                        x[start:end].unsqueeze(1) for x in (query_layer, key_layer, value_layer)
                    )
                    outputs.append(
                        AttnFuncFL.apply(
                            self.training,
                            end - start,
                            end - start,
                            None,
                            None,
                            None,
                            None,
                            q,
                            k,
                            v,
                            self.softmax_scale,
                            0.0,
                            "sbhd_sbhd_sbhd",
                            mask_type,
                            window_size,
                            None,
                            self.deterministic,
                            self.layer_number,
                        ).squeeze(1)
                    )
            output = torch.cat(outputs, dim=0)
            return output.reshape(output.shape[0], -1)

        if q_format in ["bshd", "sbhd"] or kv_format in ["bshd", "sbhd"]:
            batch_size = query_layer.shape[0] if q_format == "bshd" else query_layer.shape[1]
            if cu_seqlens_q is not None:
                cu_seqlens_q = cu_seqlens_q[: batch_size + 1]
            if cu_seqlens_kv is not None:
                cu_seqlens_kv = cu_seqlens_kv[: batch_size + 1]

        page_table = None
        if inference_params is None:
            if qkv_format in ["sbhd", "bshd"]:
                if qkv_format == "sbhd":
                    batch_size = query_layer.shape[1]
                    max_seqlen_q = query_layer.shape[0]
                    max_seqlen_kv = key_layer.shape[0]
                if qkv_format == "bshd":
                    batch_size = query_layer.shape[0]
                    max_seqlen_q = query_layer.shape[1]
                    max_seqlen_kv = key_layer.shape[1]
                max_seqlen_q *= cp_size
                max_seqlen_kv *= cp_size
                if "padding" in attn_mask_type:
                    assert (
                        not context_parallel
                    ), "Padding mask not supported with context parallelism!"
                    if cu_seqlens_q is None or cu_seqlens_kv is None:
                        if attention_mask is None:
                            raise RuntimeError(
                                "Please provide attention_mask or cu_seqlens for padding!"
                            )
                        if self.attention_type == "self":
                            cu_seqlens_q = dpa_utils.get_cu_seqlens(attention_mask)
                            cu_seqlens_kv = cu_seqlens_q
                        else:
                            cu_seqlens_q = dpa_utils.get_cu_seqlens(attention_mask[0])
                            cu_seqlens_kv = dpa_utils.get_cu_seqlens(attention_mask[1])
                else:
                    if cu_seqlens_q is None:
                        cu_seqlens_q = dpa_utils.get_full_cu_seqlens(
                            batch_size,
                            max_seqlen_q,
                            query_layer.device,
                        )
                    if cu_seqlens_kv is None:
                        cu_seqlens_kv = dpa_utils.get_full_cu_seqlens(
                            batch_size,
                            max_seqlen_kv,
                            key_layer.device,
                        )
            if qkv_format == "thd":
                assert (
                    max_seqlen_q is not None
                    and max_seqlen_kv is not None
                    and cu_seqlens_q is not None
                    and cu_seqlens_kv is not None
                ), "max_seqlen_q/kv and cu_seqlens_q/kv can not be None when qkv_format is thd!"
        elif inference_params.is_paged:
            page_table = inference_params.cache_manager.page_table

        with self.attention_dropout_ctx():
            _attn_impl = AttnFuncFL
            output = _attn_impl.apply(
                self.training,
                max_seqlen_q,
                max_seqlen_kv,
                cu_seqlens_q,
                cu_seqlens_kv,
                page_table,
                page_table,
                query_layer,
                key_layer,
                value_layer,
                self.softmax_scale,
                self.attention_dropout if self.training else 0.0,
                qkv_layout,
                attn_mask_type,
                window_size,
                None,
                self.deterministic,
                self.layer_number,
            )

        return output.view(*output.shape[:-2], -1)
