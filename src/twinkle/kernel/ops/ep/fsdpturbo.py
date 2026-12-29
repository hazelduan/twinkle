# Copyright (c) ModelScope Contributors. All rights reserved.
"""Optional FSDPTurbo grouped projections over Twinkle's local expert shard."""
from __future__ import annotations

import torch
from torch import nn

from . import EpExpertsGmm


class FSDPTurboExpertsGmm(EpExpertsGmm):
    """Two packed linear projections with the model's own gated activation."""

    name = 'fsdpturbo'

    def __init__(self, device_type: str):
        if device_type not in ('cpu', 'npu', 'cuda'):
            raise ValueError(f'Unsupported FSDPTurbo device: {device_type}')
        try:
            from fsdp_turbo.ops.grouped_matmul import grouped_matmul
        except ModuleNotFoundError as exc:
            if exc.name != 'fsdp_turbo.ops.grouped_matmul':
                raise
            # Legacy releases select the implementation by device instead of input tensor.
            from fsdp_turbo.ops import get_op
            from fsdp_turbo.ops.moe import grouped_matmul
            if device_type == 'cpu':
                from functools import partial
                grouped_matmul = partial(grouped_matmul, use_eager=True)
            elif get_op('grouped_matmul', device_type) is get_op('grouped_matmul', 'cpu'):
                raise RuntimeError(f'FSDPTurbo has no grouped_matmul implementation for {device_type}.')

        self.device_type = device_type
        self.grouped_matmul = grouped_matmul

    def ineligible_reason(self, experts_mod: nn.Module) -> str | None:
        gate = getattr(experts_mod, 'gate_up_proj', None)
        down = getattr(experts_mod, 'down_proj', None)
        if not all(isinstance(w, torch.Tensor) and w.ndim == 3 and w.is_floating_point() for w in (gate, down)):
            return 'expected floating packed gate_up_proj and down_proj tensors'
        if gate.shape != (down.size(0), 2 * down.size(2), down.size(1)) or gate.dtype != down.dtype:
            return 'expected matching [E, 2I, H] and [E, H, I] expert weights'
        if not callable(getattr(experts_mod, '_apply_gate', None)) and not callable(
                getattr(experts_mod, 'act_fn', None)):
            return 'missing expert activation'
        return None

    def forward(self, experts_mod: nn.Module, permuted_tokens: torch.Tensor,
                num_global_sum_tokens_per_local_expert: torch.Tensor, experts_per_rank: int) -> torch.Tensor:
        from torch.distributed.tensor import DTensor

        gate_up, down = experts_mod.gate_up_proj, experts_mod.down_proj
        if isinstance(gate_up, DTensor) or isinstance(down, DTensor):
            raise RuntimeError('FSDPTurbo expects unsharded expert weights inside the FSDP forward hook.')
        if permuted_tokens.device.type != self.device_type or gate_up.device != permuted_tokens.device:
            raise RuntimeError('FSDPTurbo expert inputs and weights must be on the selected device.')
        if num_global_sum_tokens_per_local_expert.numel() != experts_per_rank or gate_up.size(0) != experts_per_rank:
            raise ValueError('FSDPTurbo expert count does not match the local shard.')
        counts = num_global_sum_tokens_per_local_expert.to(device=permuted_tokens.device, dtype=torch.int64)

        def activate(projected):
            apply_gate = getattr(experts_mod, '_apply_gate', None)
            if apply_gate is not None:
                return apply_gate(projected)
            gate, up = projected.chunk(2, -1)
            return experts_mod.act_fn(gate) * up

        tokens = permuted_tokens.to(gate_up.dtype)
        if getattr(experts_mod, '_twinkle_qat_experts', False):
            output = experts_mod.experts_forward(tokens, counts, activation_fn=activate)
        else:
            projected = self.grouped_matmul(tokens, counts, gate_up)
            output = self.grouped_matmul(activate(projected), counts, down)
        return output.to(permuted_tokens.dtype)
