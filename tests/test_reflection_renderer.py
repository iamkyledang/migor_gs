"""The Fresnel weight of the reflection on the glass (Eq. 10-11)."""

from types import SimpleNamespace

import pytest
import torch

from gaussian_renderer.composition import ConstantReflectance, OpticalCorrection, reflection_weight, schlick
from tests.test_glass_geometry import square, view
from utils.glass_geometry import first_hit, validate_patches


def scene_geometry():
    cam = view(center=(0.4, 0.1, 3.0), width=17, height=13, focal=20.0)
    patches = validate_patches([square(0.0, half=1.0, cx=-0.9), {'normal': [0.2, 0.0, 1.0], 'offset': -0.3,
                                'vertices': [[0.2, -1, 0.26], [1.6, -1, -0.02], [1.6, 1, -0.02], [0.2, 1, 0.26]]}], device='cpu')
    return cam, patches, first_hit(cam, patches)


def test_fresnel_weight_is_zero_off_glass_and_starts_as_pure_schlick():
    cam, patches, geometry = scene_geometry()
    params = SimpleNamespace(eta_air=1.0, eta_glass=1.5)
    optical = OpticalCorrection(torch.zeros(3), 2.0)
    alpha, h = reflection_weight(geometry, SimpleNamespace(time=0.5), params, optical)
    expected = torch.where(geometry['visible'], schlick(geometry['cosine'], 1.0, 1.5), torch.zeros_like(geometry['cosine']))
    torch.testing.assert_close(alpha[0], expected)
    assert torch.all(h == 0)
    assert schlick(torch.tensor(1.0), 1.0, 1.5).item() == pytest.approx(0.04)
    assert schlick(torch.tensor(0.0), 1.0, 1.5).item() == pytest.approx(1.0)
    # The correction is learnable and only acts on the glass.
    alpha.sum().backward()
    assert optical.net[-1].weight.grad.abs().sum() > 0
    constant = ConstantReflectance(0.2)
    alpha, _ = reflection_weight(geometry, SimpleNamespace(time=0.5), params, None, constant)
    assert torch.allclose(alpha[0][geometry['visible']], torch.full_like(alpha[0][geometry['visible']], 0.2))
    assert torch.all(alpha[0][~geometry['visible']] == 0)
