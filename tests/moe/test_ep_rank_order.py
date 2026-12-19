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
