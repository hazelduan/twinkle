# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest

from twinkle.model.transformers.strategy.native_fsdp import NativeFSDPStrategy, _build_rank_to_ep_rank
from twinkle.model.transformers.transformers import TransformersModel
from twinkle.utils import DeviceMesh


def make_model(config, strategy='native_fsdp'):
    model = TransformersModel.__new__(TransformersModel)
    model.device_mesh = DeviceMesh.from_sizes(world_size=8, dp_size=8, device_type='cpu')
    model._fsdp_config = {'expert_parallel': config}
    model._memory_efficient_init = False
    model.mixed_precision = 'bf16'
    model._decide_strategy(strategy)
    return model


@pytest.mark.parametrize('options, expected', [
    ({}, [[0, 1], [2, 3], [4, 5], [6, 7]]),
    ({'rank_order': 'strided'}, [[0, 1], [2, 3], [4, 5], [6, 7]]),
    ({'rank_order': 'contiguous'}, [[0, 4], [1, 5], [2, 6], [3, 7]]),
])
def test_ep_groups_and_weight_ownership(monkeypatch, options, expected):
    monkeypatch.setattr(DeviceMesh, 'to_torch_device_mesh', lambda self: self)
    model = make_model({'ep_size': 4, **options})
    mesh = model.strategy.ep_fsdp_device_mesh
    assert mesh.mesh_dim_names == ('ep', 'ep_fsdp')
    assert mesh.mesh.flags.c_contiguous
    assert mesh.mesh.tolist() == expected
    assert _build_rank_to_ep_rank(mesh) == {rank: i for i, row in enumerate(expected) for rank in row}
    assert model.device_mesh.mesh.flatten().tolist() == list(range(8))


@pytest.mark.parametrize('options, strategy', [
    ({'ep_size': 4, 'rank_order': 'bad'}, 'native_fsdp'),
    ({'ep_size': 4, 'rank_order': 'contiguous', 'enabled': False}, 'native_fsdp'),
    ({'ep_size': 1, 'rank_order': 'contiguous'}, 'native_fsdp'),
    ({'ep_size': 4, 'rank_order': 'contiguous'}, 'deepspeed'),
])
def test_reject_invalid_ep_layout(options, strategy):
    with pytest.raises(ValueError, match='rank_order|Contiguous'):
        make_model(options, strategy)


def test_direct_strategy_rejects_invalid_order():
    mesh = DeviceMesh.from_sizes(world_size=8, dp_size=8, device_type='cpu')
    with pytest.raises(ValueError, match='rank_order'):
        NativeFSDPStrategy(mesh, ep_size=4, ep_rank_order='bad')


def _check_shards(rank, world, directory):
    import os
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from torch import nn

    from twinkle.model.transformers.moe import apply_expert_parallel

    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE=str(world))
    dist.init_process_group('gloo', init_method=(directory / 'pg').as_uri(), world_size=world, rank=rank,
                            timeout=timedelta(seconds=60))

    class Block(nn.Module):
        top_k = 1

        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(4, 4, bias=False)
            self.gate.weight = nn.Parameter(torch.eye(4))
            self.experts = nn.Module()
            self.experts.gate_up_proj = nn.Parameter(torch.ones(4, 8, 4))
            self.experts.down_proj = nn.Parameter(torch.ones(4, 4, 4))
            self.experts.act_fn = nn.Identity()

    def build(strategy):
        model = nn.Sequential(Block())
        model._no_split_modules = ['Block']
        apply_expert_parallel(model, mesh, {'ep_size': 2}, strategy.ep_fsdp_device_mesh)
        opt = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
        return strategy.wrap_model(model, opt)

    def step(model, optimizer, x):
        optimizer.zero_grad(set_to_none=True)
        model(x).sum().backward()
        optimizer.step()

    try:
        mesh = DeviceMesh.from_sizes(world_size=world, dp_size=world, device_type='cpu')
        for order in (('strided', 'contiguous') if world == 4 else ('strided',)):
            strategy = NativeFSDPStrategy(mesh, 'no', ep_size=2, ep_rank_order=order)
            ep = strategy.ep_fsdp_device_mesh['ep']
            owner = rank % 2 if order == 'contiguous' else rank // (world // 2)
            assert ep.get_local_rank() == owner
            model, opt = build(strategy)
            # Each EP group routes all inputs to one owner. The other rank receives no tokens.
            replica = rank // 2 if order == 'contiguous' else rank % (world // 2)
            x = torch.eye(4)[2 * replica].view(1, 4).requires_grad_()
            step(model, opt, x)
            weights = strategy.get_full_state_dict(model)
            path = str(directory / f'{order}.pt')
            strategy.save_optimizer_checkpoint(model, opt, path)
            dist.barrier()
            saved = torch.load(path, map_location='cpu', weights_only=True)
            # dW is all ones for the chosen expert, averaged over the full data-parallel world.
            moment = saved['state']['0.experts.down_proj']['exp_avg']
            expected = torch.zeros(4, 4, 4)
            expected[0:world:2] = 0.1 * 2 / world
            torch.testing.assert_close(moment, expected)
            restored, cold = build(strategy)
            strategy.load_full_state_dict(restored, weights)
            strategy.load_optimizer_checkpoint(restored, cold, path)
            for current, optimizer in ((model, opt), (restored, cold)):
                step(current, optimizer, x.detach().clone().requires_grad_())
            torch.testing.assert_close(strategy.get_full_state_dict(model), strategy.get_full_state_dict(restored),
                                       atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.parametrize('world', [2, 4])
def test_empty_ep_rank_adamw_resume(tmp_path, world):
    import torch.multiprocessing as mp
    mp.spawn(_check_shards, args=(world, tmp_path), nprocs=world)
