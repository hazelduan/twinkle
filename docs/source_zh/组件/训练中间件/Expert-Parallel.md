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
每个 worker 均需安装 FSDPTurbo。适配器使用公开的 `fsdp_turbo.ops.grouped_matmul` 接口（已测 `07e0326e`），
兼容旧版 `fsdp_turbo.ops.moe` 接口（`57b8b080`）。具体设备实现由所安装的后端分派。

- `expert_compute='fsdpturbo'` 替换拼接式门控专家的两次本地投影，权重形状为 `[E, 2I, H]` 和 `[E, H, I]`，沿用模型自身的激活函数。
- `token_dispatcher='fsdpturbo'` 独立切换成对的 All-to-All 操作。
  Twinkle 负责路由、token 计数、共享专家、进程组和 FSDP。

两个选项均按模型实例生效，默认配置不依赖 Turbo。路由语义不同的模型不适用通用 EP。
完整 checkpoint 必须包含全部专家，恢复时应使用相同拓扑和所有 worker 都可读的路径。
可训练专家应使用 AdamW 等矩状态与参数同形的优化器，Adafactor 的分解矩无法按专家轴直接恢复。
配对 EMA 的接收端先选取本地专家，再按 FSDP 布局分片。

SFT 和 RL 的训练模型可以更新全部参数，也可以只更新 `q_proj`、`v_proj` 等注意力投影上的 PEFT LoRA 适配器。
请将专家并行配置应用到策略模型或学生模型，分别为教师、参考、价值和奖励模型设置并行布局。
如果采样器已加载冻结的基座并支持 LoRA，每轮采样前只需同步更新后的适配器。
全参同步需要先还原完整的专家维度，再转换为采样器使用的权重格式。

### FSDPTurbo 量化感知训练

在双卡设备网格上，将下面的 Qwen3.5 MoE 配置传给 `TransformersModel(strategy='native_fsdp', fsdp_config=fsdp_config, ...)`。
各 worker 需要安装提供[上层框架转换接口](https://gitcode.com/Ascend/FSDPTurbo/blob/2b62bd8fa998eebeb959844d799ce6af13d32917/docs/zh/features/quantization.md)的 FSDPTurbo、torchao 和匹配的 torchao-ascend。接入验证使用 torchao 0.18.0 和 torchao-ascend `fa93488`。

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

Twinkle 先转换浮点基座，再挂载 PEFT 适配器、切分专家并包装 FSDP2。开启 EP 时，MoE QAT 需要 `expert_compute='fsdpturbo'`。转换后的专家接收本地 token、每个专家的 token 数以及模型激活函数。通信后端可独立选择。不开 EP 时去掉 `expert_parallel`。

每类模块最多选择一个转换器。线性层支持 `quantize.linear.w8a16`、`quantize.linear.w4a16`。拼接专家支持 `quantize.moe.w8a16`、`quantize.moe.w4a16`、`quantize.moe.w4a8`。W8A16 和 W4A16 匹配层前缀，W4A8 匹配 `*.mlp.experts` 等完整路径。`quant_ignored_modules` 用于排除线性层。上游 W8A16 和 W4A8 专家过滤器不读取排除列表，请明确选择需要转换的专家。每个转换器必须至少命中一个模块。

分块大小默认 32，W8A16 也可选 64 或 128。4 位计算依赖昇腾算子。W4A16 和 MoE W4A8 需要有梯度的前向和非重入式重计算。当前 W4A8 在关闭梯度时会跳过权重重缩放，导致分组矩阵乘法收到打包的 UINT8 权重。评估和 RL 打分请使用 W8A16。考虑到 FSDP2 可能跨层复用 All-Gather 缓冲区，W4A16 每次前向都会重新构造伪量化权重。通信和检查点保留浮点权重，断点恢复需传入相同方案。采样端需要独立配置推理方式。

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
