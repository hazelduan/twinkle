# 专家并行 (EP)

专家并行将混合专家模型（MoE）的专家分布到多个 GPU 上，每个 rank 只持有部分专家。这降低了单卡显存占用，使大规模 MoE 模型的训练成为可能。

## 概览

| 概念 | 说明 |
|------|------|
| **ExpertParallelConfig** | 控制 EP 行为的配置数据类 |
| **apply_expert_parallel()** | 入口函数，负责分片专家并替换前向传播 |
| **shard_experts()** | 将专家均匀分配到各 EP rank |
| **patch_forward()** | 将 MoE block 的 forward 替换为带 all-to-all 通信的 EP 版本 |

## 配置

```python
from twinkle.model.transformers.moe.expert_parallel import ExpertParallelConfig

config = ExpertParallelConfig(
    enabled=True,              # 启用专家并行
    router_dtype='fp32',       # 路由计算精度：'fp32', 'bf16', 'fp16'
    keep_router_logits=True,   # 在输出中保留路由 logits
    ignore_shared_experts=False,# 跳过共享专家计算（如 DeepSeek）
    ep_size=None,              # EP 并行度（由 TransformersModel 使用）
    expert_compute='auto',     # auto 或 fsdpturbo
    token_dispatcher='native', # native 或 fsdpturbo
    rank_order='strided',      # strided 或 contiguous
)
```

使用原生 FSDP 时，可通过 `fsdp_config['expert_parallel']['rank_order']` 配置 EP 分组。
例如 8 个 rank、`ep_size=4` 时，rank 0 默认所在的 EP 组为 `[0, 2, 4, 6]`。
设为 `'contiguous'` 后，EP 组为 `[0, 1, 2, 3]`，专家 FSDP 组为 `[0, 4]`。
当每台机器持有连续的 4 个 rank 时，token 交换留在机内，专家权重跨机分片。恢复分片 checkpoint 时应沿用相同布局。
直接创建网格时，请向 `NativeFSDPStrategy` 传入 `ep_rank_order='contiguous'`。
`apply_expert_parallel` 沿用调用方传入的网格。

### 可选的 FSDPTurbo 后端

四进程使用 `strategy='native_fsdp'` 和 `fsdp_config={'expert_parallel': {'ep_size': 2, 'expert_compute': 'fsdpturbo'}}`。
每个 worker 都需要安装可选的 `fsdp_turbo`。验证所用的接口为 FSDPTurbo 提交
`57b8b080da4bfa02252d10204cb0880c58eacf71` 中的 `fsdp_turbo.ops.moe.grouped_matmul`。
Twinkle 负责网格、专家分片、优化器和 checkpoint。对权重形状为 `[E, 2I, H]` 和 `[E, H, I]` 的拼接专家，
该选项将本地两次投影交给 Turbo，沿用模型自身的门控激活。独立设置 `token_dispatcher='fsdpturbo'` 可以
切换成对的 All-to-All 操作。路由、token 计数和共享专家仍由 Twinkle 负责。

两个选项均按模型实例生效。缺包或网格不匹配时会明确报错。默认配置不依赖 Turbo。
专家模块的 `_ep_compute_calls` 统计包含重计算在内的非空 Turbo 调用，MoE 块的 `_ep_dispatch_calls`
统计已完成的分发与合并。使用不同路由语义的原生模型不适用这些选项。
完整专家 checkpoint 需要包含全部 EP 分区。恢复时沿用相同拓扑，确保每个 worker 都能读取 checkpoint。

## 配合 DeviceMesh 使用

在 `DeviceMesh.from_sizes()` 中设置 `ep_size` 即可激活 EP。框架会在模型初始化时自动调用 `apply_expert_parallel()`。

```python
from twinkle.utils import DeviceMesh

# 8 卡：2 路 EP × 4 路数据并行
device_mesh = DeviceMesh.from_sizes(
    world_size=8,
    dp_size=4,
    ep_size=2,
)
```

EP + FSDP 组合分片：

```python
# 8 卡：2 路 EP，每个 EP 组内 2 路 FSDP
device_mesh = DeviceMesh.from_sizes(
    world_size=8,
    dp_size=2,
    ep_size=2,
    ep_fsdp_size=2,
)
```

## 通信模式

EP 前向传播遵循 4 阶段流水线：

1. **预处理** — 计算每个专家的 token 数量和分割大小
2. **Token Pre-All2All** — 按专家分配排列 token，然后在 EP rank 间执行 all-to-all 交换
3. **专家计算** — 每个 rank 在接收到的 token 上运行本地专家
4. **Token Post-All2All** — all-to-all 交换结果，反排列并应用路由权重

```
输入 token → 路由器 → [预处理] → [pre_all2all] → [本地专家] → [post_all2all] → 输出
```

## 要求

- `num_experts` 必须能被 `ep_size` 整除
- `torch.distributed` 必须已初始化
- MoE block 必须定义 `gate`/`router` 模块和 `experts`（支持 `nn.ModuleList` 或张量形式的 `gate_up_proj`/`down_proj`）
- 共享专家（如 DeepSeek MoE）会自动处理，除非设置 `ignore_shared_experts=True`
