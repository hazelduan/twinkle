# Expert parallel (EP)

Expert parallel distributes the experts of a mixture-of-experts (MoE) model across multiple GPUs, so each rank holds only some of the experts. This lowers the GPU memory used per card and makes training large-scale MoE models possible.

## Overview

| Concept | Description |
|------|------|
| **ExpertParallelConfig** | Config dataclass controlling EP behavior |
| **apply_expert_parallel()** | Entry function; shards the experts and replaces the forward pass |
| **shard_experts()** | Distributes the experts evenly across EP ranks |
| **patch_forward()** | Replaces the MoE block's forward with the EP version that includes all-to-all communication |

## Configuration

```python
from twinkle.model.transformers.moe.expert_parallel import ExpertParallelConfig

config = ExpertParallelConfig(
    enabled=True,              # enable expert parallel
    router_dtype='fp32',       # router compute precision: 'fp32', 'bf16', 'fp16'
    keep_router_logits=True,   # keep router logits in the output
    ignore_shared_experts=False,# skip shared expert computation (e.g. DeepSeek)
    ep_size=None,              # EP degree (used by TransformersModel)
    expert_compute='auto',     # auto or fsdpturbo
    token_dispatcher='native', # native or fsdpturbo
    rank_order='strided',      # strided or contiguous
)
```

With native FSDP, set `fsdp_config['expert_parallel']['rank_order']` to control EP groups. With eight ranks and
`ep_size=4`, rank 0 joins EP group `[0, 2, 4, 6]` by default. With `'contiguous'`, its EP group is `[0, 1, 2, 3]`
and its expert FSDP group is `[0, 4]`. This keeps token exchange local when each node owns four consecutive
ranks. Expert weight sharding then spans nodes. Keep the same layout when resuming a sharded checkpoint.
When building the mesh directly, pass `ep_rank_order='contiguous'` to `NativeFSDPStrategy`.
`apply_expert_parallel` uses the supplied mesh as built.

### Optional FSDPTurbo backend

With `strategy='native_fsdp'`, pass `fsdp_config={'expert_parallel': {'ep_size': 2, 'expert_compute': 'fsdpturbo'}}`
on a four-worker mesh. Install the optional `fsdp_turbo` package on every worker. The tested API is
`fsdp_turbo.ops.moe.grouped_matmul` at FSDPTurbo revision `57b8b080da4bfa02252d10204cb0880c58eacf71`.
Twinkle owns the mesh, expert partitions, optimizer and checkpoint. This option replaces the two local
projections for packed gated experts with weights shaped `[E, 2I, H]` and `[E, H, I]`. The activation comes
from the model. The optional `token_dispatcher='fsdpturbo'` selects both All-to-All operations independently
of compute. Routing, token counts and shared experts stay in Twinkle.

Both choices are per model. Missing backends or incompatible meshes fail explicitly. No Turbo dependency is
required for the defaults. The per-expert module's `_ep_compute_calls` counts completed nonempty Turbo calls,
including recomputation. The block's `_ep_dispatch_calls` counts completed transport pairs. Enable neither
option for native models with different routing semantics. Full expert checkpoints must contain every EP
partition. Restore on the same topology with a checkpoint path readable on all workers.

## Use with DeviceMesh

Setting `ep_size` in `DeviceMesh.from_sizes()` activates EP. The framework calls `apply_expert_parallel()` automatically at model initialization.

```python
from twinkle.utils import DeviceMesh

# 8 GPUs: 2-way EP × 4-way data parallel
device_mesh = DeviceMesh.from_sizes(
    world_size=8,
    dp_size=4,
    ep_size=2,
)
```

EP + FSDP combined sharding:

```python
# 8 GPUs: 2-way EP, 2-way FSDP within each EP group
device_mesh = DeviceMesh.from_sizes(
    world_size=8,
    dp_size=2,
    ep_size=2,
    ep_fsdp_size=2,
)
```

## Communication pattern

The EP forward pass follows a 4-stage pipeline:

1. **Preprocess** — compute the token count and split sizes for each expert
2. **Token Pre-All2All** — permute tokens by expert assignment, then perform the all-to-all exchange across EP ranks
3. **Expert computation** — each rank runs its local experts on the tokens it received
4. **Token Post-All2All** — all-to-all exchange of the results, un-permute, and apply routing weights

```
Input tokens → router → [preprocess] → [pre_all2all] → [local experts] → [post_all2all] → output
```

## Requirements

- `num_experts` must be divisible by `ep_size`
- `torch.distributed` must already be initialized
- The MoE block must define a `gate`/`router` module and `experts` (`nn.ModuleList` or the tensor forms `gate_up_proj`/`down_proj` are supported)
- Shared experts (e.g. DeepSeek MoE) are handled automatically unless `ignore_shared_experts=True` is set
