"""The gsplat render of the reflection field, seen straight through the glass."""

from types import SimpleNamespace

import pytest
import torch

from gaussian_renderer.reflection_raster import plane_groups
from tests.test_glass_geometry import square, view
from utils.glass_geometry import first_hit, validate_patches


def test_coplanar_patches_share_one_render():
    left, right = square(0.0, half=0.5, cx=-1.0), square(0.0, half=0.5, cx=1.0)
    flipped = {**square(0.0, half=0.5, cx=3.0), 'normal': [0, 0, -1], 'offset': 0.0}  # same plane, other orientation
    other = square(0.4, half=0.5)
    groups = plane_groups(validate_patches([left, right, other, flipped], device='cpu'))
    assert [members for _, _, members in groups] == [[0, 1, 3], [2]]


def _scene(points, colors, log_scale, opacity_logit=4.0):
    from scene.deformation import Deformation
    from scene.gaussian_model import ReflectionField

    field = ReflectionField(0)
    field.create_from_points(points, colors, 1.0)
    with torch.no_grad():
        field._scaling[:] = log_scale
        field._opacity[:] = opacity_logit
    deformation = Deformation(3, SimpleNamespace(deform_xyz_freqs=1, deform_time_freqs=1, deform_depth=1, deform_width=4), static=True).cuda()
    return field, deformation


def _camera(center=(0.3, 0.0, 2.0), width=65, height=49, focal=60.0):
    cam = view(center=center, width=width, height=height, focal=focal)
    cam.znear, cam.time = 0.01, 0.0
    cam.world_view_transform, cam.camera_center = cam.world_view_transform.cuda(), cam.camera_center.cuda()
    return cam


@pytest.mark.gpu
def test_a_gaussian_behind_the_glass_is_seen_where_the_camera_projects_it_and_one_in_front_is_not():
    from gaussian_renderer.reflection_raster import render_reflection_raster

    cam = _camera()
    patches = validate_patches([square(0.0, half=3.0)])
    geometry = first_hit(cam, patches)
    behind = torch.tensor([[-0.2, 0.15, -0.4]], device='cuda')  # far side of the glass
    field, deformation = _scene(behind, torch.ones(1, 3), -4.0)
    image = render_reflection_raster(cam, field, deformation, geometry, patches)['reflection']
    brightest = torch.nonzero(image[0] == image[0].max())[0].float()
    camera = behind[0] @ cam.world_view_transform[:3, :3] + cam.world_view_transform[3, :3]
    expected = torch.stack([camera[1] / camera[2] * cam.fy + cam.cy - 0.5, camera[0] / camera[2] * cam.fx + cam.cx - 0.5])
    assert image.max() > 0.5 and (brightest - expected).norm().item() <= 1.0

    front = torch.tensor([[-0.2, 0.15, 0.4]], device='cuda')  # camera side: no part of the reflection layer
    field, deformation = _scene(front, torch.ones(1, 3), -4.0)
    assert render_reflection_raster(cam, field, deformation, geometry, patches)['reflection'].max() < 1e-3


@pytest.mark.gpu
def test_the_reflection_is_zero_off_the_glass():
    from gaussian_renderer.reflection_raster import render_reflection_raster

    cam = _camera()
    patches = validate_patches([square(0.0, half=0.3)])
    geometry = first_hit(cam, patches)
    field, deformation = _scene(torch.tensor([[0.0, 0.0, -0.5]], device='cuda'), torch.ones(1, 3), 0.0)  # wider than the pane
    image = render_reflection_raster(cam, field, deformation, geometry, patches)['reflection']
    assert image[:, geometry['visible']].min() > 0 and image[:, ~geometry['visible']].abs().max() == 0


@pytest.mark.gpu
def test_raster_gradients_reach_every_parameter():
    from gaussian_renderer.reflection_raster import render_reflection_raster

    cam = _camera()
    patches = validate_patches([square(0.0, half=3.0)])
    geometry = first_hit(cam, patches)
    points = torch.tensor([[-0.2, 0.15, -0.4], [0.3, -0.1, -0.8]], device='cuda')
    field, deformation = _scene(points, torch.ones(2, 3), -3.0)
    with torch.no_grad():  # anisotropic and rotated, so the rotation matters
        field._scaling[:] = torch.tensor([-2.5, -3.5, -3.0], device='cuda')
        field._rotation[:] = torch.tensor([0.9, 0.3, 0.2, 0.1], device='cuda')
    for name in ('_xyz', '_scaling', '_rotation', '_opacity', '_f_dc'):
        getattr(field, name).requires_grad_(True)
    out = render_reflection_raster(cam, field, deformation, geometry, patches)
    out['reflection'].sum().backward()
    for name in ('_xyz', '_scaling', '_rotation', '_opacity', '_f_dc'):
        grad = getattr(field, name).grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
    assert out['visibility_filter'].all()
