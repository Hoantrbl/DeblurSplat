"""Dense stereo and confidence-balanced point sampling (equation 2)."""

from pathlib import Path

import numpy as np
from PIL import Image

from .data import fingerprint, frames
from .paper import BINS, QUOTA, REAL_POINTS


def sample(confidence, count=BINS * QUOTA, bins=BINS, seed=42, random=False):
    """Apply Eq. 2 without moving quota across confidence bins."""
    rng = np.random.default_rng(seed)
    c = np.asarray(confidence, dtype=np.float64).reshape(-1)
    valid = np.flatnonzero(np.isfinite(c) & (c > 0))
    if not 0 < count <= len(valid) or bins < 1:
        raise ValueError("Insufficient valid points or invalid sampling budget")
    if random:
        return rng.choice(valid, count, replace=False)
    if count % bins:
        raise ValueError("The point budget must be divisible by the bin count")
    edges = np.linspace(c[valid].min(), c[valid].max(), bins + 1)
    labels = np.searchsorted(edges[1:-1], c[valid], side="right")

    quota = count // bins
    selected = []
    for i in range(bins):
        pool = valid[labels == i]
        if not len(pool):
            raise ValueError(f"Empty confidence bin {i}: fixed quota is infeasible")
        weights = c[pool]
        # Only undersized nonempty bins require replacement to meet Eq. 2.
        selected.append(
            rng.choice(pool, quota, replace=len(pool) < quota, p=weights / weights.sum())
        )
    return np.concatenate(selected)


def initialize(scene: Path, output: Path, checkpoint: str, seed: int = 42):
    """Estimate camera-to-world transforms using only the training observations."""
    import torch
    from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    from dust3r.model import AsymmetricCroCo3DStereo
    from dust3r.utils.image import load_images

    paths = frames(scene)
    if len(paths) < 3:
        raise ValueError("Expected at least three training frames")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AsymmetricCroCo3DStereo.from_pretrained(checkpoint).to("cuda").eval()
    images = load_images([str(p) for p in paths], size=512)
    pairs = make_pairs(images, scene_graph="complete", prefilter=None, symmetrize=True)
    result = inference(pairs, model, "cuda", batch_size=1)
    aligned = global_aligner(result, device="cuda", mode=GlobalAlignerMode.PointCloudOptimizer)
    aligned.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01)

    def array(tensor):
        return tensor.detach().cpu().numpy()

    points = np.stack([array(x) for x in aligned.get_pts3d()]).reshape(-1, 3)
    colors = np.stack(aligned.imgs).reshape(-1, 3)
    conf = np.stack([array(x) for x in aligned.im_conf]).reshape(-1)
    conf[~np.isfinite(points).all(1)] = 0
    poses = array(aligned.get_im_poses())
    K = array(aligned.get_intrinsics()).copy()
    if (
        not np.isfinite(poses).all()
        or not np.isfinite(K).all()
        or (K[:, [0, 1], [0, 1]] <= 0).any()
    ):
        raise ValueError("Invalid DUSt3R alignment. Check the model weights and training views.")
    real = paths[0].parent.name == "blur"
    ids = sample(conf, REAL_POINTS if real else BINS * QUOTA, seed=seed, random=real)
    # Undo the centered multiple-of-16 crop before mapping to full resolution.
    for k, p, image in zip(K, paths, images, strict=True):
        with Image.open(p) as im:
            w, h = im.size
        rw, rh = [round(512 * x / max(w, h)) for x in (w, h)]
        ch, cw = image["true_shape"][0]
        k[:2, 2] += [rw // 2 - cw // 2, rh // 2 - ch // 2]
        k[0] *= w / rw
        k[1] *= h / rh
    output.mkdir(parents=True, exist_ok=True)
    np.savez(
        output / "geometry.npz",
        names=[p.name for p in paths],
        source=fingerprint(paths),
        seed=seed,
        backend="DUSt3R",
        model=Path(checkpoint).name,
        sampling="uniform" if real else "balanced",
        unique_points=len(np.unique(ids)),
        schema=2,
        points=points[ids],
        colors=colors[ids],
        confidence=conf[ids],
        K=K,
        c2w=poses,
    )
