# Copyright (c) ModelScope Contributors. All rights reserved.
"""Training-only FSDPTurbo converters with native FSDP2 master weights."""
from __future__ import annotations

from torch import nn
from typing import Any

from twinkle.utils import get_logger

_CONVERTERS = {
    'quantize.linear.w4a16', 'quantize.linear.w8a16', 'quantize.moe.w4a16', 'quantize.moe.w8a16', 'quantize.moe.w4a8'
}


def validate_qat_plan(plan: dict[str, Any], *, expert_compute: str | None = None) -> None:
    """Check the subset that keeps master weights and communication in native FSDP."""
    if not isinstance(plan, dict):
        raise ValueError('fsdp_config.quantization_plan must be a JSON object.')
    unknown = plan.keys() - {'converters', 'block_size', 'quant_apply_modules', 'quant_ignored_modules'}
    if unknown:
        raise ValueError(f'Unsupported FSDPTurbo QAT options: {sorted(unknown)}.')
    for field in ('converters', 'quant_apply_modules', 'quant_ignored_modules'):
        values = plan.get(field, [])
        if (not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values)
                or (not values and field != 'quant_ignored_modules')):
            raise ValueError(f'FSDPTurbo QAT requires {field} to be a list of non-empty strings.')
    kinds = set()
    for name in plan['converters']:
        if name not in _CONVERTERS:
            raise ValueError(f'Unsupported FSDPTurbo QAT converter: {name}.')
        _, kind, fmt = name.split('.')
        if kind in kinds:
            raise ValueError(f'Only one FSDPTurbo QAT converter per module type is supported: {kind}.')
        kinds.add(kind)
        sizes = (32, 64, 128) if fmt == 'w8a16' else (32, )
        if type(plan.get('block_size', 32)) is not int or plan.get('block_size', 32) not in sizes:
            raise ValueError(f'{name} requires block_size in {sizes}.')
    if 'moe' in kinds and expert_compute not in (None, 'fsdpturbo'):
        raise ValueError('MoE QAT with expert parallelism requires expert_compute=fsdpturbo.')


def qat_checkpoint_kwargs(plan: dict[str, Any], kwargs: dict[str, Any] | None) -> dict[str, Any] | None:
    """Reentrant checkpointing runs the first pass under no_grad, which breaks 4-bit QAT kernels."""
    if not any(c.endswith(('.w4a16', '.w4a8')) for c in plan['converters']):
        return kwargs
    if (kwargs or {}).get('use_reentrant'):
        raise ValueError('W4A16 and MoE W4A8 QAT require non-reentrant gradient checkpointing.')
    return {**(kwargs or {}), 'use_reentrant': False}


def apply_fsdpturbo_qat(model: nn.Module, plan: dict[str, Any]) -> None:
    """Prepare the base model before PEFT, expert partitioning and optimizer construction."""
    from fsdp_turbo.fsdp_turbo_config import QuantizeConfig
    from fsdp_turbo.quantization import build_model_converter

    options = {k: v for k, v in plan.items() if k != 'converters'}
    for name in plan['converters']:
        # Run each requested converter independently so a missed target cannot hide behind another hit.
        config = QuantizeConfig(
            quant_recipe='qat', converters=[name], enable_fsdp_low_precision_all_gather=False, **options)
        before = {path: type(module) for path, module in model.named_modules()}
        build_model_converter(config).convert(model)
        converted = []
        for path, module in model.named_modules():
            if path not in before or type(module) is before[path]:
                continue
            if name.startswith('quantize.moe.'):
                if not callable(getattr(module, 'experts_forward', None)):
                    raise RuntimeError(f'{path}: {name} requires torchao-ascend with experts_forward.')
                module._twinkle_qat_experts = True
            if name.endswith('.w4a16'):
                # The upstream process-wide cache keys by storage address. FSDP2 can recycle an
                # all-gather buffer across layers within one step. Use the uncached rebuild path.
                module._quant_config.weight_fakequant_fn = None
            converted.append(path)
        if not converted:
            raise ValueError(f'{name} matched no modules. Check quant_apply_modules and the model layout.')
        get_logger().info(f'FSDPTurbo QAT {name} converted {len(converted)} modules, first={converted[0]}')
