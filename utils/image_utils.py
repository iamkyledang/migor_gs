#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch


def masked_psnr(prediction, target, mask):
    """PSNR over the pixels where `mask` (1, H, W) is True, all channels; None when the mask is empty."""
    count = mask.sum() * prediction.shape[0]
    if count == 0:
        return None
    mse = ((prediction - target).square() * mask).sum() / count
    return float(-10 * torch.log10(mse.clamp_min(1e-12)))
