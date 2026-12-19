# Copyright (c) ModelScope Contributors. All rights reserved.
"""Paired FSDPTurbo transport using the calling model's expert process group."""
import torch
from fsdp_turbo.distributed.expert_parallel.dispatcher import alltoall_combine, alltoall_dispatch


def dispatch_and_combine(block, hidden, selected, weights, input_splits, output_splits, counts, local_counts, group):
    """Dispatch tokens, invoke the wrapped experts, and restore weighted token order."""
    local = block._ep_experts_per_rank
    ids = torch.arange(local).repeat(group.size()).repeat_interleave(counts.flatten())
    fused = hidden.device.type == 'npu' and hidden.numel() > 0 and ids.numel() > 0
    dtype = torch.int32 if fused else torch.int64
    indices = (local_counts, ids.to(device=hidden.device, dtype=dtype))
    splits = (torch.tensor(input_splits), torch.tensor(output_splits))
    tokens, inverse = alltoall_dispatch(group, hidden, selected.to(dtype), indices, splits, fused)
    output = block.experts(tokens, local_counts, local)
    combined = alltoall_combine(group, output, weights, inverse, splits, fused)
    block._ep_dispatch_calls += 1
    return combined
