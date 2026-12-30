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

With `strategy='native_fsdp'`, use `fsdp_config={'expert_parallel': {'ep_size': 2, 'expert_compute': 'fsdpturbo'}}`
on four workers. Install FSDPTurbo on each worker. The adapter uses the public
`fsdp_turbo.ops.grouped_matmul` API (tested with `07e0326e`) and accepts the older
`fsdp_turbo.ops.moe` API (`57b8b080`). Device dispatch follows the installed backend.

- `expert_compute='fsdpturbo'` replaces the two local projections for packed gated experts with
  weights shaped `[E, 2I, H]` and `[E, H, I]`. The model retains its activation.
- `token_dispatcher='fsdpturbo'` independently selects both All-to-All operations.
  Twinkle owns routing, token counts, shared experts, the process groups and FSDP.

Both choices are per model. The defaults need no Turbo dependency. Avoid generic EP for models with
different routing semantics. Full checkpoints must include all experts. Resume with the same topology
from a path readable by every worker. For trainable experts, use parameter-shaped optimizer moments
such as AdamW. Factored Adafactor moments cannot be restored by slicing the expert axis.
Paired EMA receivers select their local experts before placing FSDP shards.

In SFT and RL, the training model can update the full network or PEFT LoRA adapters on attention
projections such as `q_proj` and `v_proj`. Apply the expert configuration to the policy or student.
Give the teacher, reference, critic and reward models their own layouts. When the sampler has the
frozen base and supports LoRA, send the updated adapters on each rollout. When publishing full
weights, include the complete expert axis before converting to the sampler's checkpoint format.

### FSDPTurbo quantization-aware training

Pass this Qwen3.5 MoE example to `TransformersModel(strategy='native_fsdp', fsdp_config=fsdp_config, ...)` on a two-rank mesh.
Install FSDPTurbo with the [external converter API](https://gitcode.com/Ascend/FSDPTurbo/blob/2b62bd8fa998eebeb959844d799ce6af13d32917/docs/zh/features/quantization.md), torchao and matching torchao-ascend on the workers. The tested integration uses torchao 0.18.0 and torchao-ascend `fa93488`.

```python
fsdp_config = {
    'expert_parallel': {'ep_size': 2, 'expert_compute': 'fsdpturbo'},
    'quantization_plan': {
        'converters': ['quantize.linear.w8a16', 'quantize.moe.w8a16'],
        'quant_apply_modules': ['model.language_model.layers.{*}'],
        'quant_ignored_modules': ['*.mlp.shared_expert_gate', '*.mlp.gate', '*.linear_attn.*'],
        'block_size': 32,
    },
}
```

Twinkle converts the floating-point base before attaching PEFT adapters, partitioning experts or wrapping FSDP2. With EP, use `expert_compute='fsdpturbo'` for MoE QAT. The converted module receives local tokens, per-expert counts and the model activation. Token transport remains independent. Without EP, omit `expert_parallel`.

Choose at most one converter per type. Use `quantize.linear.w8a16` or `quantize.linear.w4a16` for Linear and `quantize.moe.w8a16`, `quantize.moe.w4a16` or `quantize.moe.w4a8` for packed experts. Specify layer prefixes for W8A16 and W4A16. W4A8 matches full paths such as `*.mlp.experts`. Use `quant_ignored_modules` for Linear exclusions. Select the desired experts explicitly, since upstream W8A16 and W4A8 expert filters do not consume the exclusion list. Each converter must match at least one module.

The default block size is 32. W8A16 also accepts 64 and 128. The 4-bit kernels require Ascend. W4A16 and MoE W4A8 need gradients and non-reentrant checkpointing. The current W4A8 implementation skips weight rescaling under `no_grad` and passes packed UINT8 weights to grouped matmul. Use W8A16 for evaluation and RL scoring. W4A16 weights are rebuilt on each forward because FSDP2 may reuse all-gather storage across layers. Communication and checkpoints retain floating-point weights. Resume with the same plan. The sampler needs its own inference settings.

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
