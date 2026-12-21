"""
The reflection image R_t with a standard 3DGS rasterizer (gsplat).

G_R is seen by the real camera straight through the glass; there is no virtual camera. On the pixels of one glass
plane n^T x + d = 0, each Gaussian keeps the part of it that lies on the far side of the glass:

    o' = o * Phi(-s (n^T mu + d) / sqrt(n^T Sigma n))      soft near plane at the glass

s = +-1 is the side of the plane the camera is on, in this view (Phi: standard normal CDF, the share of the Gaussian
on the far side). A Gaussian in front of the glass never appears in the reflection. Colors are the SH of each Gaussian
toward the camera centre.

Patches on one plane share one render (they have the same near plane); each render is cropped to the bounding box of
that plane's pixels and only those pixels are kept. Rendering is classic 3DGS (eps2d 0.3, no antialiasing).
"""

import math

import torch
import torch.nn.functional as F

from utils.general_utils import build_rotation
from utils.sh_utils import eval_sh


def plane_groups(patches, tolerance=1e-5):
    """[(normal, offset, [patch indices])]: patches with the same plane (either orientation) share a render."""
    groups = []
    for k, patch in enumerate(patches):
        n, d = patch['normal'], patch['offset']
        for group in groups:
            for sign in (1.0, -1.0):
                if float((group[0] - sign * n).abs().max()) < tolerance and abs(float(group[1] - sign * d)) < tolerance * max(1.0, abs(float(d))):
                    group[2].append(k)
                    break
            else:
                continue
            break
        else:
            groups.append((n, d, [k]))
    return groups


def normal_cdf(x):
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


def _bounding_box(region):
    rows, cols = region.any(1).nonzero().flatten(), region.any(0).nonzero().flatten()
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def render_reflection_raster(view, field, deformation, geometry, patches, deforming=True, time_offset=0.0):
    """
    R_t (3, H, W) in linear RGB (nonnegative), zero off the glass, plus what densification needs: deformed_means,
    visibility_filter (N,) and tile_entries (the number of Gaussian-tile intersections, for the log).
    """
    from gsplat import rasterization

    means, rotations, scales = deformation(field, view.time, enabled=deforming, time_offset=time_offset)
    if means.requires_grad:
        means.retain_grad()  # densification uses the 3D position gradient
    H, W = int(view.image_height), int(view.image_width)
    camera = geometry['camera_center']
    viewmat = view.world_view_transform.T[None]  # world-to-camera, column-vector convention
    axes = build_rotation(rotations)  # (N, 3, 3), columns are the Gaussian's axes
    covariance = axes @ torch.diag_embed(scales.square()) @ axes.transpose(1, 2)
    opacity = field.get_opacity[:, 0]
    sh = field.get_features.transpose(1, 2)
    image = means.new_zeros(3, H, W)
    visible = torch.zeros(len(means), device=means.device, dtype=torch.bool)
    entries = 0
    for normal, offset, members in plane_groups(patches):
        region = torch.isin(geometry['patch'], torch.tensor(members, device=geometry['patch'].device, dtype=geometry['patch'].dtype))
        if not region.any() or len(means) == 0:
            continue
        y0, y1, x0, x1 = _bounding_box(region)
        side = 1.0 if float(camera @ normal + offset) >= 0 else -1.0
        signed = side * (means @ normal + offset)
        spread = ((axes.transpose(1, 2) @ normal) * scales).norm(dim=-1).clamp_min(1e-8)  # sqrt(n^T Sigma n)
        kept = normal_cdf(-signed / spread)
        colors = (eval_sh(field.active_sh_degree, sh, F.normalize(means - camera, dim=-1)) + 0.5).clamp_min(0)
        K = torch.tensor([[view.fx, 0.0, view.cx - x0], [0.0, view.fy, view.cy - y0], [0.0, 0.0, 1.0]], device=means.device)
        render, _, info = rasterization(means, rotations, scales, opacity * kept, colors, viewmat, K[None], x1 - x0, y1 - y0,
                                        near_plane=view.znear, packed=False, covars=covariance, rasterize_mode='classic')
        visible |= (info['radii'][0] > 0).all(-1)
        entries += int(info['flatten_ids'].numel())
        crop = render[0].permute(2, 0, 1) * region[y0:y1, x0:x1]
        image = image + F.pad(crop, (x0, W - x1, y0, H - y1))
    return {'reflection': image, 'deformed_means': means, 'visibility_filter': visible, 'tile_entries': entries}
