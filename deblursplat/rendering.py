"""Shared Gaussian rendering for training and independent evaluation."""

import torch


def render(params, c2w, K, height, width, degree):
    from gsplat import rasterization

    images, _, info = rasterization(
        means=params["means"],
        quats=params["quats"],
        scales=params["scales"].exp(),
        opacities=params["opacities"].sigmoid(),
        colors=torch.cat([params["sh0"], params["shN"]], 1),
        viewmats=torch.linalg.inv(c2w).contiguous(),
        Ks=K.expand(len(c2w), 3, 3).contiguous(),
        width=width,
        height=height,
        sh_degree=degree,
        packed=False,
    )
    return images, info
