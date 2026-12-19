"""Single-GPU optimization of Gaussian attributes and exposure motion."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from .data import fingerprint, frames, rgb, validate_cache
from .method import objective, trajectory
from .paper import (
    BINS,
    BLUR_WEIGHT,
    EVENT_WEIGHT,
    QUOTA,
    REAL_POINTS,
    STEPS,
    VIEWS,
    WARMUP,
    event_active,
    position_lr,
)
from .rendering import render


def gaussians(points, colors, scale, device):
    """Initialize log radii from the three nearest neighbors."""
    distance = cKDTree(points).query(points, k=4)[0][:, 1:]
    radius = np.sqrt(np.mean(distance**2, axis=1)).clip(min=1e-6)
    n = len(points)
    values = {
        "means": (points, position_lr(0, scale)),
        "scales": (np.log(radius[:, None]).repeat(3, axis=1), 5e-3),
        "quats": (np.tile([1.0, 0, 0, 0], (n, 1)), 1e-3),
        "opacities": (np.full(n, np.log(0.1 / 0.9)), 5e-2),
        "sh0": ((colors[:, None, :] - 0.5) / 0.28209479177387814, 2.5e-3),
        "shN": (np.zeros((n, 15, 3)), 1.25e-4),
    }
    params = torch.nn.ParameterDict()
    opts = {}
    for name, (value, lr) in values.items():
        params[name] = torch.nn.Parameter(
            torch.as_tensor(value, dtype=torch.float32, device=device)
        )
        opts[name] = torch.optim.Adam([params[name]], lr=lr, eps=1e-15)
    return params, opts


def load_scene(geometry_file, paths, source, device):
    """Check that DUSt3R used this training split before creating any optimizers."""
    with np.load(geometry_file, allow_pickle=False) as cache:
        if cache["names"].tolist() != [p.name for p in paths] or str(cache["source"]) != source:
            raise ValueError("Geometry does not match the scene split")
        real = paths[0].parent.name == "blur"
        if (
            int(cache.get("schema", 0)) != 2
            or str(cache["backend"]) != "DUSt3R"
            or str(cache["sampling"]) != ("uniform" if real else "balanced")
            or len(cache["points"]) != (REAL_POINTS if real else BINS * QUOTA)
        ):
            raise ValueError("Incompatible geometry. Run init again.")
        geometry = dict(
            model=str(cache["model"]),
            sampling=str(cache["sampling"]),
            seed=int(cache["seed"]),
            unique_points=int(cache["unique_points"]),
        )
        poses = torch.tensor(cache["c2w"], device=device, dtype=torch.float32)
        intrinsics = torch.tensor(cache["K"], device=device, dtype=torch.float32)
        centers = poses[:, :3, 3]
        scale = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Degenerate camera trajectory")
        params, opts = gaussians(cache["points"], cache["colors"], scale, device)
    return poses, intrinsics, scale, params, opts, geometry


def exposure_order(frame_count, rng):
    """Visit every training exposure once before reshuffling."""
    while True:
        yield from reversed(rng.permutation(frame_count).tolist())


def save_checkpoint(output, step, params, motion, poses, intrinsics, degree, config):
    """Save everything needed to render a trained scene."""
    checkpoint = dict(
        params=params.state_dict(),
        motion=motion.detach(),
        poses=poses,
        K=intrinsics,
        degree=degree,
        config=config,
        step=step,
    )
    torch.save(checkpoint, output / f"step-{step}.pt")


def train(scene: Path, output: Path, steps=STEPS, warmup=WARMUP, seed=42):
    """Jointly optimize Gaussian attributes and two local pose corrections per exposure."""
    from gsplat.strategy import DefaultStrategy

    if steps < 1 or warmup < 0:
        raise ValueError("Invalid iteration count")
    device = "cuda"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    paths = frames(scene)
    source = fingerprint(paths)
    poses, intrinsics, scale, params, opts, geometry = load_scene(
        output / "geometry.npz", paths, source, device
    )
    targets = [output / "edi" / f"{p.stem}.npy" for p in paths]
    edi_settings = {}
    if steps > warmup:
        if not all(p.is_file() for p in targets):
            raise FileNotFoundError("Run prepare before event-guided optimization")
        edi_settings = validate_cache(paths, output / "edi")

    # Each exposure has start and end corrections, each a six-dimensional twist.
    motion = torch.nn.Parameter(torch.zeros(len(paths), 2, 6, device=device))
    pose_opt = torch.optim.Adam([motion], lr=1e-3, weight_decay=1e-6)
    # gsplat already normalizes projected gradients by the camera count.
    strategy = DefaultStrategy()
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=scale)
    pose_schedule = torch.optim.lr_scheduler.ExponentialLR(pose_opt, gamma=0.001 ** (1 / steps))
    config = dict(
        steps=steps,
        warmup=warmup,
        seed=seed,
        views=VIEWS,
        source=source,
        edi=edi_settings,
        geometry=geometry,
        lambda_b=BLUR_WEIGHT,
        lambda_e=EVENT_WEIGHT,
        frames=[p.name for p in paths],
    )
    (output / "run.json").write_text(json.dumps(config, indent=2) + "\n")

    exposures = exposure_order(len(paths), rng)
    for step in range(1, steps + 1):
        frame = next(exposures)
        blur = torch.from_numpy(rgb(paths[frame])).to(device)
        event_targets = None
        opts["means"].param_groups[0]["lr"] = position_lr(step, scale)
        if event_active(step, warmup):
            event_targets = torch.from_numpy(np.load(targets[frame], allow_pickle=False)).to(
                device, dtype=torch.float32
            )

        # Eq. 6 samples the moving camera at the same times as the EDI targets.
        camera_poses = trajectory(poses[frame], motion[frame])
        degree = min((step - 1) // 1000, 3)
        sharp_views, info = render(params, camera_poses, intrinsics[frame], *blur.shape[:2], degree)
        strategy.step_pre_backward(params, opts, state, step, info)

        loss = objective(sharp_views, blur, event_targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Invalid loss at step {step}")
        loss.backward()
        if not torch.isfinite(motion.grad).all():
            raise FloatingPointError("Invalid pose gradient")
        for opt in [*opts.values(), pose_opt]:
            opt.step()
            opt.zero_grad(set_to_none=True)
        pose_schedule.step()
        strategy.step_post_backward(params, opts, state, step, info, packed=False)

        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"Step {step}/{steps} loss={loss.item():.6f} points={len(params['means'])}",
                flush=True,
            )
        if step in (3000, 10000, steps):
            save_checkpoint(output, step, params, motion, poses, intrinsics, degree, config)
