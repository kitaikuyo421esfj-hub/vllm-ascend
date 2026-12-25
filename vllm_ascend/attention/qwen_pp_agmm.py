# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN input projection for Qwen3.5 stage-local sequence parallelism."""

import os

import torch
import torch_npu
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod


def try_gdn_agmm(layer, shard: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return QKVZ and the unprojected full sequence, or leave both to the caller."""
    if (
        rows < 4096
        or rows % 2
        or shard.shape != (rows // 2, 4096)
        or shard.dtype != torch.bfloat16
        or not getattr(layer, "use_packed_gdn", False)
        or layer.gqa_interleaved_layout
        or hasattr(layer, "in_proj_qkv")
        or getattr(layer.out_proj, "pcp_group", None) is not None
        or "sole{" in os.getenv("HCCL_ALGO", "")
        or not callable(getattr(torch_npu, "npu_all_gather_quant_mm", None))
    ):
        return None
    projection = layer.in_proj_qkvz
    weight = getattr(projection, "weight", None)
    if (
        not isinstance(projection.quant_method, UnquantizedLinearMethod)
        or projection.bias is not None
        or getattr(projection, "custom_op", None) is not None
        or weight is None
        or weight.dtype != torch.bfloat16
        or weight.shape != (10240, 4096)
        or not weight.is_contiguous()
        or any(m._forward_hooks or m._forward_pre_hooks for m in (layer, projection))
    ):
        return None

    metadata = (get_forward_context().attn_metadata or {}).get(layer.prefix)
    if not getattr(metadata, "num_prefills", 0) or getattr(metadata, "num_decodes", 0):
        return None
    group = get_tp_group()
    if group.world_size != 2:
        return None
    backend = group.device_group._get_backend(torch.device("npu"))
    hcom = backend.get_hccl_comm_name(group.rank_in_group)
    qkvz, gathered, _ = torch_npu.npu_all_gather_quant_mm(
        shard.contiguous(), weight.t(), hcom, 2, gather_output=True, comm_mode="ai_cpu"
    )
    return qkvz, gathered
