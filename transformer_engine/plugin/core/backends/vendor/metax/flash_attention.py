# Copyright (c) 2025, BAAI. All rights reserved.
#
# See LICENSE for license information.

from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.distributed as dist

from transformer_engine.plugin.core.logger_manager import get_logger
from transformer_engine.plugin.core.ops import FlashAttentionBase


class FlashAttentionMETAX(FlashAttentionBase):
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

        # Store initialization parameters for lazy loading
        self._init_params = {
            "softmax_scale": softmax_scale,
            "attention_dropout": attention_dropout,
            "attention_dropout_ctx": attention_dropout_ctx or nullcontext,
            "attention_type": attention_type,
            "layer_number": layer_number,
            "deterministic": deterministic,
        }
        self._metax_flash_attn = None

    def _ensure_metax_flash_attn(self):
        """Lazy initialization of MetaX FlashAttention across legacy and vanilla TE layouts."""
        if self._metax_flash_attn is not None:
            return

        # Layout 1 (legacy): MetaX TE <= 2.9 ships a renamed `transformer_engine_metax` package.
        try:
            from transformer_engine_metax.pytorch.attention.dot_product_attention.backends import (
                FlashAttention as FlashAttentionImpl,
            )

            get_logger().warning_once(
                "[Metax] Using legacy `transformer_engine_metax` FlashAttention "
                "is deprecated and will be removed in a future release; upgrade to MetaX TE "
                ">= 2.13 with native TE-FL FlashAttention dispatch."
            )
        except ImportError:
            # Layout 2 (vanilla): MetaX TE >= 2.13 — follow CUDA/Hygon backends and use
            # TE-FL's native FlashAttention backed by container `flash-attn` (mcFlashAttn).
            try:
                from transformer_engine.pytorch.attention.dot_product_attention.backends import (
                    FlashAttention as FlashAttentionImpl,
                )
            except ImportError as e:
                raise RuntimeError(
                    f"Failed to import metax FlashAttention: {e}. Please ensure flash-attn is"
                    " installed and transformer_engine_torch is available."
                ) from e

        try:
            if FlashAttentionImpl is None:
                raise RuntimeError(
                    "FlashAttention class is None - flash-attn may not be installed correctly"
                )

            self._metax_flash_attn = FlashAttentionImpl(**self._init_params)
        except Exception as e:
            raise RuntimeError(
                f"Failed to initialize metax FlashAttention: {e}. Init params: {self._init_params}"
            ) from e

    @property
    def backend_name(self) -> str:
        return "metax"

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
        cp_group: Optional[Any] = None,
        cp_global_ranks: Optional[List[int]] = None,
        cp_stream: Optional[torch.cuda.Stream] = None,
        cp_comm_type: str = "p2p",
        fp8: bool = False,
        fp8_meta: Optional[Dict[str, Any]] = None,
        quantizers: Optional[Any] = None,
        pad_between_seqs: Optional[bool] = False,
        inference_params: Optional[Any] = None,
        flash_attention_backend: Optional[Any] = None,
        fp8_output: bool = False,
        num_splits: Optional[int] = 1,
        cu_seqlens_q_padded: Optional[torch.Tensor] = None,
        cu_seqlens_kv_padded: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Ensure metax flash attention is initialized
        self._ensure_metax_flash_attn()

        # TE's native AttnFuncWithCPAndQKVOA2A requires num_kv_heads % cp_size == 0.
        # For GQA models with fewer KV heads than CP ranks (e.g. 16 Q / 2 KV with CP=4),
        # repeat K/V heads up to cp_size before the A2A exchange; autograd automatically
        # sums gradients of the repeated copies back to the original KV heads.
        if (
            cp_group is not None
            and not isinstance(cp_group, list)
            and cp_comm_type == "a2a"
            and isinstance(key_layer, torch.Tensor)
            and isinstance(value_layer, torch.Tensor)
            and "3" not in qkv_layout
            and "2" not in qkv_layout
            and key_layer.dim() >= 3
            and value_layer.dim() == key_layer.dim()
            and key_layer.shape[-2] == value_layer.shape[-2]
        ):
            cp_size = dist.get_world_size(cp_group)
            kv_heads = key_layer.shape[-2]
            if cp_size > 1 and kv_heads < cp_size:
                if cp_size % kv_heads != 0:
                    raise ValueError(
                        f"cp_comm_type='a2a' requires cp_size ({cp_size}) divisible by "
                        f"num_kv_heads ({kv_heads}) when num_kv_heads < cp_size."
                    )
                kv_repeat = cp_size // kv_heads
                key_layer = key_layer.repeat_interleave(kv_repeat, dim=-2)
                value_layer = value_layer.repeat_interleave(kv_repeat, dim=-2)

        return self._metax_flash_attn(
            query_layer=query_layer,
            key_layer=key_layer,
            value_layer=value_layer,
            attention_mask=attention_mask,
            qkv_layout=qkv_layout,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_kv=cu_seqlens_kv,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_kv=max_seqlen_kv,
            attn_mask_type=attn_mask_type,
            window_size=window_size,
            alibi_slopes=alibi_slopes,
            cp_group=cp_group,
            cp_global_ranks=cp_global_ranks,
            cp_stream=cp_stream,
            cp_comm_type=cp_comm_type,
            fp8=fp8,
            fp8_meta=fp8_meta,
            quantizers=quantizers,
            pad_between_seqs=pad_between_seqs,
            inference_params=inference_params,
            flash_attention_backend=flash_attention_backend,
            fp8_output=fp8_output,
            num_splits=num_splits,
            cu_seqlens_q_padded=cu_seqlens_q_padded,
            cu_seqlens_kv_padded=cu_seqlens_kv_padded,
        )
