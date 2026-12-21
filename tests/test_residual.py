"""Residual separation (2026-11-29): the per-plane alpha gate, its start value and its learning rate."""

from types import SimpleNamespace

import pytest
import torch

from gaussian_renderer.composition import PlaneReflectance, blend_parameter_groups, build_blend, pane_f0, reflection_weight

GEOMETRY = {'visible': torch.tensor([[True, True, False]]), 'weight': torch.tensor([[1.0, 1.0, 0.0]]),
            'cosine': torch.tensor([[1.0, 1.0, 0.0]]), 'patch': torch.tensor([[0, 1, -1]], dtype=torch.int32), 'hits': torch.zeros(1, 3, 3)}
PARAMS = SimpleNamespace(eta_air=1.0, eta_glass=1.5)


def blend_params(**values):
    base = dict(pure_fresnel=True, ablate_fresnel=False, optical_bound=0.0, eta_air=1.0, eta_glass=1.5, learn_f0=True, alpha_gate_init=0.5)
    return SimpleNamespace(**{**base, **values})


def test_gate_scales_alpha_per_plane():
    plain = PlaneReflectance(2, pane_f0(1.0, 1.5))
    gated = PlaneReflectance(2, pane_f0(1.0, 1.5), gate=0.5)
    with torch.no_grad():
        gated.gate_logit[1] = torch.logit(torch.tensor(0.1))
    without, _ = reflection_weight(GEOMETRY, SimpleNamespace(time=0.0), PARAMS, reflectance=plain)
    with_gate, _ = reflection_weight(GEOMETRY, SimpleNamespace(time=0.0), PARAMS, reflectance=gated)
    assert torch.allclose(with_gate[0, 0, 0], 0.5 * without[0, 0, 0])  # plane 0 at its start value
    assert torch.allclose(with_gate[0, 0, 1], 0.1 * without[0, 0, 1], atol=1e-6)  # plane 1 closed further
    assert with_gate[0, 0, 2] == 0  # off the glass


def test_build_blend_and_parameter_groups():
    _, _, residual = build_blend(blend_params(), (0, 0, 0), 1.0, planes=3)
    assert residual.gate() is not None and torch.allclose(residual.gate(), torch.full((3,), 0.5))
    groups = blend_parameter_groups({'reflectance': residual}, optical_lr=1e-3, gate_lr=1e-2)
    assert [g['lr'] for g in groups] == [1e-3, 1e-2] and groups[1]['params'][0] is residual.gate_logit
    _, _, ungated = build_blend(blend_params(alpha_gate_init=0), (0, 0, 0), 1.0, planes=3)
    assert ungated.gate() is None and len(blend_parameter_groups({'reflectance': ungated}, 1e-3, 1e-2)) == 1
    with pytest.raises(ValueError):
        build_blend(blend_params(alpha_gate_init=1.0), (0, 0, 0), 1.0)
    with pytest.raises(ValueError):  # the gate lives in the learnable-F0 module
        build_blend(blend_params(learn_f0=False), (0, 0, 0), 1.0)
