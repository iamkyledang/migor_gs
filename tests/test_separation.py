"""The joint-stage gate and the settings saved with a model."""

import json
from argparse import Namespace

import pytest
import torch


def test_joint_gate_keeps_the_value_and_scales_the_gradient():
    from train_joint import gate, joint_iterations

    direct = torch.ones(1, 1, 2, requires_grad=True)
    weight = torch.tensor([[[1.0, 0.0]]])
    out = gate(direct, weight, 0.1)
    assert torch.equal(out.detach(), direct.detach())
    out.sum().backward()
    assert torch.allclose(direct.grad, torch.tensor([[[0.1, 1.0]]]))  # on the glass 0.1, off the glass 1
    assert joint_iterations(10000, 0.3) == 3000


def test_saved_models_keep_their_architecture(tmp_path):
    from arguments import load_model_args, saved_architecture

    (tmp_path / 'config.json').write_text(json.dumps({'sh_degree': 3, 'deform_depth': 4, 'separation': 'residual', 'deform_skip': True}))
    assert saved_architecture(str(tmp_path)) == {'sh_degree': 3, 'deform_depth': 4}  # settings that no longer exist are ignored
    assert load_model_args(Namespace(model_path=str(tmp_path))).deform_depth == 4
    assert saved_architecture(str(tmp_path / 'missing')) is None
    (tmp_path / 'config.json').write_text(json.dumps({'separation': 'clean'}))  # reflection-removed images: no longer supported
    with pytest.raises(ValueError, match='separation clean'):
        load_model_args(Namespace(model_path=str(tmp_path)))
