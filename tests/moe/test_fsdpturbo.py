# Copyright (c) ModelScope Contributors. All rights reserved.
"""CPU contracts for optional expert compute. Real projection tests require the paired Turbo source."""
import builtins
import copy
import importlib.util
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from twinkle.kernel.ops.ep import ep_forward
from twinkle.model.transformers.moe.expert_parallel import ExpertParallelConfig, _merge_config, shard_experts


class PackedExperts(nn.Module):

    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(4, 16, 8) / 4)
        self.down_proj = nn.Parameter(torch.randn(4, 8, 8) / 4)
        self.act_fn = nn.SiLU()


@pytest.mark.parametrize('config', [
    {'expert_compute': 'typo'}, {'token_dispatcher': 'bogus'},
    {'enabled': False, 'expert_compute': 'fsdpturbo'}, {'compute_dtype': 'hifloat8'},
])
def test_bad_backend_is_not_ignored(config):
    with pytest.raises(ValueError):
        _merge_config(config)


def test_default_does_not_import_turbo(monkeypatch):
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.partition('.')[0] == 'fsdp_turbo':
            raise AssertionError('implicit FSDPTurbo import')
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', guarded)
    assert not _merge_config({}).uses_fsdpturbo
    empty = torch.empty(0, 8, requires_grad=True)
    assert ep_forward(PackedExperts(), empty, torch.zeros(4, dtype=torch.long), 4) is empty


def test_frozen_shards_and_explicit_request():
    block = nn.Module()
    block.experts = PackedExperts().requires_grad_(False)
    block.experts.down_proj.requires_grad_(True)
    shard_experts(block, 2, 1, ExpertParallelConfig())
    assert not block.experts.gate_up_proj.requires_grad
    assert block.experts.down_proj.requires_grad
    from twinkle.model.transformers.moe import apply_expert_parallel
    with pytest.raises(ValueError, match='mesh'):
        apply_expert_parallel(block, None, {'expert_compute': 'fsdpturbo'})


def test_missing_backend_is_explicit(monkeypatch):
    from twinkle.kernel.ops.ep.fsdpturbo import FSDPTurboExpertsGmm
    monkeypatch.setitem(sys.modules, 'fsdp_turbo.ops', None)
    with pytest.raises(ImportError, match='fsdp_turbo'):
        FSDPTurboExpertsGmm('cpu')


def test_setup_error_without_message_is_propagated():
    from twinkle.model.transformers.moe.expert_parallel import _validate_fsdpturbo

    model = nn.Module()
    model.experts = PackedExperts()
    mesh = MagicMock()
    mesh.__getitem__.return_value.get_group.return_value.size.return_value = 1
    with patch('twinkle.kernel.ops.ep.fsdpturbo.FSDPTurboExpertsGmm', side_effect=RuntimeError()):
        with pytest.raises(RuntimeError, match='setup failed: RuntimeError'):
            _validate_fsdpturbo(model, [('mlp', model)], ExpertParallelConfig(expert_compute='fsdpturbo'), mesh)


def test_empty_expert_rank_participates_in_backward():
    experts = PackedExperts()
    experts._ep_forward_installed = True
    tokens = torch.empty(0, 8, requires_grad=True)
    ep_forward(experts, tokens, torch.zeros(4, dtype=torch.long), 4).sum().backward()
    assert tokens.grad is not None
    for weight in experts.parameters():
        assert weight.grad is not None and not weight.grad.count_nonzero()


@pytest.mark.skipif(importlib.util.find_spec('fsdp_turbo') is None, reason='requires real FSDPTurbo')
@pytest.mark.parametrize('frozen,custom_gate', [(False, False), (True, True)])
def test_packed_gradients_and_instance_isolation(frozen, custom_gate):
    from twinkle.kernel.ops.ep.fsdpturbo import FSDPTurboExpertsGmm
    torch.manual_seed(73)
    m = PackedExperts().requires_grad_(not frozen)
    if custom_gate:
        m._apply_gate = lambda h: h[:, :8].tanh() * h[:, 8:]
    ref = copy.deepcopy(m)
    m._ep_compute = FSDPTurboExpertsGmm('cpu')
    counts = torch.tensor([3, 0, 2, 1])
    x = torch.randn(6, 8, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    with patch.object(m._ep_compute, 'grouped_matmul', wraps=m._ep_compute.grouped_matmul) as gmm:
        actual = ep_forward(m, x, counts, 4)
        assert gmm.call_count == 2
        empty = x[:0]
        assert ep_forward(m, empty, counts * 0, 4) is empty
        assert gmm.call_count == 2
    chunks = []
    for i, t in enumerate(y.split(counts.tolist())):
        gate, up = torch.nn.functional.linear(t, ref.gate_up_proj[i]).chunk(2, -1)
        a = gate.tanh() if custom_gate else torch.nn.functional.silu(gate)
        chunks.append(torch.nn.functional.linear(a * up, ref.down_proj[i]))
    expected = torch.cat(chunks)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, y.grad)
    for a, b in zip(m.parameters(), ref.parameters()):
        torch.testing.assert_close(a.grad, b.grad)
    assert not hasattr(ref, '_ep_compute')


def _check_dispatch(rank, rendezvous):
    import torch.distributed as dist
    from datetime import timedelta
    from torch.distributed.device_mesh import init_device_mesh

    from twinkle import DeviceMesh
    from twinkle.model.transformers.moe import apply_expert_parallel, fsdpturbo

    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        mesh = DeviceMesh.from_sizes(world_size=2, dp_size=2, device_type='cpu')
        ep_mesh = init_device_mesh('cpu', (2, 1), mesh_dim_names=('ep', 'ep_fsdp'))
        for compute in ('auto', 'fsdpturbo'):
            for dispatcher in ('native', 'fsdpturbo'):
                torch.manual_seed(42)
                block = nn.Module()
                block.experts = PackedExperts()
                block.gate = nn.Linear(8, 4, bias=False)
                block.gate.weight = nn.Parameter(torch.eye(4, 8))
                block.top_k = 2
                ref = copy.deepcopy(block)
                config = dict(ep_size=2, expert_compute=compute, token_dispatcher=dispatcher)
                apply_expert_parallel(block, mesh, config, ep_mesh)
                assert hasattr(block.experts, '_ep_compute') == (compute == 'fsdpturbo')
                for empty in (False, True):
                    block.zero_grad()
                    ref.zero_grad()
                    x = torch.randn(3 - rank, 8)
                    x[:, :4] = torch.tensor([2., 1., 0., -1.])
                    if not empty and rank:
                        x[0, :4] = torch.tensor([0., 1., 3., 2.])
                    x.requires_grad_()
                    y = x.detach().clone().requires_grad_()
                    with patch.object(fsdpturbo, 'alltoall_dispatch', wraps=fsdpturbo.alltoall_dispatch) as dispatch, \
                            patch.object(fsdpturbo, 'alltoall_combine', wraps=fsdpturbo.alltoall_combine) as combine:
                        actual = block(x)
                    assert dispatch.call_count == combine.call_count == int(dispatcher == 'fsdpturbo')
                    logits, ids = ref.gate(y).topk(2, dim=-1)
                    weights = logits.softmax(-1)
                    gate, up = torch.einsum('th,eih->tei', y, ref.experts.gate_up_proj).chunk(2, -1)
                    dense = torch.einsum('tei,ehi->teh', nn.functional.silu(gate) * up, ref.experts.down_proj)
                    chosen = dense[torch.arange(y.size(0))[:, None], ids]
                    expected = (weights.unsqueeze(-1) * chosen).sum(1)
                    actual.sum().backward()
                    expected.sum().backward()
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(x.grad, y.grad)
                    torch.testing.assert_close(block.gate.weight.grad, ref.gate.weight.grad)
                    for local, full in zip(block.experts.parameters(), ref.experts.parameters()):
                        dist.all_reduce(full.grad)
                        torch.testing.assert_close(local.grad, full.grad.chunk(2)[rank])
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec('fsdp_turbo') is None, reason='requires real FSDPTurbo')
def test_expert_dispatch_and_combine(tmp_path):
    torch.multiprocessing.spawn(_check_dispatch, args=((tmp_path / 'ep').as_uri(),), nprocs=2)
