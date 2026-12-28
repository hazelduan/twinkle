# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

import pytest
import torch

from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy
from twinkle.model.transformers.transformers import TransformersModel
from twinkle.utils.framework import Torch
from twinkle.utils.transformers_utils import convert_weight_keys


def _setup(monkeypatch):
    strategy = NativeFSDPStrategy(enable_ep=False)
    monkeypatch.setattr(strategy, '_ep_gather_context', lambda: ('ep', 2))
    monkeypatch.setattr(strategy, 'unwrap_model', lambda module: module)
    monkeypatch.setattr(Torch, 'get_device', staticmethod(lambda *args: torch.device('cpu')))
    return strategy


@pytest.mark.parametrize('merge', [True, False])
def test_publish_after_packed_expert_gather(monkeypatch, tmp_path, merge):
    transformers = pytest.importorskip('transformers', minversion='5.0')
    cfg = transformers.Qwen3MoeConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, num_hidden_layers=2, moe_intermediate_size=8,
        num_experts=4, num_experts_per_tok=2, tie_word_embeddings=False)
    transformers.Qwen3MoeForCausalLM(cfg).save_pretrained(tmp_path)
    model = transformers.Qwen3MoeForCausalLM.from_pretrained(tmp_path)
    full = {k: v.clone() for k, v in model.state_dict().items()}
    expected = convert_weight_keys(dict(full), model)
    for layer in model.model.layers:
        layer.mlp._ep_patched = True
        experts = layer.mlp.experts
        for name in ('gate_up_proj', 'down_proj'):
            setattr(experts, name, torch.nn.Parameter(getattr(experts, name).detach()[:2].clone()))
    strategy = _setup(monkeypatch)
    gathered = []

    def gather(name, tensor, group, size, *, cpu):
        assert group == 'ep' and size == 2 and not cpu
        assert name in full and '.experts.' in name
        torch.testing.assert_close(tensor, full[name][:2])
        gathered.append(name)
        return torch.cat([tensor, full[name][2:]])

    monkeypatch.setattr(strategy, '_gather_ep_state_tensor', gather)
    wrapper = SimpleNamespace(
        model=model, strategy=strategy, hf_config=cfg, _get_default_group=lambda: None,
        _prepare_model_for_training=lambda: None, _lazy_wrap_model=lambda: None)
    stream = TransformersModel._get_weight_generator(wrapper, merge_and_sync=merge, model_keys=list(expected))
    pairs = []
    for name, value in stream:
        if '.layers.0.mlp.experts.' in name:
            assert all('.layers.0.' in key for key in gathered)
        pairs.append((name, value))
    assert len(gathered) == len(set(gathered)) == 4
    assert len(pairs) == len(expected)
    assert any('.experts.3.up_proj.weight' in k for k in expected)
    torch.testing.assert_close(dict(pairs), expected, rtol=0, atol=0)


def test_expert_reader_keeps_runtime_and_adapter_names(monkeypatch):
    block = torch.nn.Module()
    block._ep_patched = True
    block.experts = torch.nn.Module()
    block.experts.lora_B = torch.nn.ModuleDict({'default': torch.nn.Linear(2, 4, bias=False)})
    strategy = _setup(monkeypatch)
    names = []

    def gather(name, tensor, *args, **kwargs):
        names.append(name)
        return tensor

    monkeypatch.setattr(strategy, '_gather_ep_state_tensor', gather)
    read = strategy.expert_weight_reader(block, 'default')
    x = torch.ones(4, 2)
    for key in ('experts.lora_B.default.weight', 'experts.lora_B.weight', 'dense.weight'):
        assert read(key, x) is x
    assert names == ['experts.lora_B.default.weight'] * 2
