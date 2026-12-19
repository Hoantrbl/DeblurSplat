"""Differentiable motion and progressive alignment (equations 6–10)."""

import pypose as pp
import torch
from pytorch_msssim import ssim

from .paper import BLUR_WEIGHT, EVENT_WEIGHT, VIEWS


def trajectory(base, delta, views=VIEWS):
    """Return [views, 4, 4] camera-to-world poses for one exposure (Eq. 6).

    The two rows of delta are local start and end twists. Sample at k / views
    for k = 1, ..., views so each pose corresponds to a supervised EDI state.
    """
    start, end = pp.se3(delta[0]).Exp(), pp.se3(delta[1]).Exp()
    tangent = (start.Inv() @ end).Log().tensor()
    t = torch.arange(1, views + 1, device=base.device, dtype=base.dtype) / views
    return base @ (start @ pp.se3(t[:, None] * tangent).Exp()).matrix()


def midpoint_pose(base, delta):
    """The first of two equally spaced samples is at half exposure."""
    halfway, _ = trajectory(base, delta, views=2)
    return halfway


def grayscale_event_loss(rendered, targets):
    """Compare sharp views in luminance, preserving the time axis (Eqs. 7–8)."""
    if targets.shape != rendered.shape:
        raise ValueError("EDI and render shapes differ")
    rgb_weights = rendered.new_tensor([0.299, 0.587, 0.114])
    luminance_error = (rendered - targets) @ rgb_weights
    return luminance_error.abs().mean()


def blur_reconstruction_loss(rendered, observed, structural_weight):
    """Simulate the exposure before measuring RGB and structural error (Eq. 9)."""
    predicted = rendered.mean(dim=0)
    rgb_error = (predicted - observed).abs().mean()

    # SSIM expects a batch of channel-first images.
    predicted_batch = predicted.permute(2, 0, 1).unsqueeze(0)
    observed_batch = observed.permute(2, 0, 1).unsqueeze(0)
    structural_error = 1 - ssim(predicted_batch, observed_batch, data_range=1.0)
    return (1 - structural_weight) * rgb_error + structural_weight * structural_error


def objective(render, blur, latent=None, lambda_b=BLUR_WEIGHT, lambda_e=EVENT_WEIGHT):
    """Combine blur and event supervision for one exposure (Eq. 10).

    render and latent have shape [time, height, width, RGB]. The observed
    blur has shape [height, width, RGB]. Omit latent during warm-up.
    """
    blur_loss = blur_reconstruction_loss(render, blur, lambda_b)
    if latent is None:
        return blur_loss
    return blur_loss + lambda_e * grayscale_event_loss(render, latent)
