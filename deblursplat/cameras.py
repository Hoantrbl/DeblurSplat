"""Register independent OpenCV cameras using only training camera centers."""

import json
from pathlib import Path

import numpy as np


def pose(value) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6)
    ):
        raise ValueError("Expected a finite homogeneous camera-to-world matrix")
    rotation = matrix[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or np.linalg.det(rotation) < 0:
        raise ValueError("Camera orientation must be a proper rotation")
    return matrix


def similarity(source: np.ndarray, target: np.ndarray):
    """Fit target = scale * R @ source + t, returning normalized center RMSE."""
    a = source - source.mean(0)
    b = target - target.mean(0)
    if min(np.linalg.matrix_rank(a), np.linalg.matrix_rank(b)) < 2:
        raise ValueError("Camera centers must be non-collinear")
    u, s, vt = np.linalg.svd(b.T @ a)
    sign = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = (u * sign) @ vt
    scale = (s @ sign) / np.square(a).sum()
    offset = target.mean(0) - scale * rotation @ source.mean(0)
    relative_error = np.linalg.norm(scale * a @ rotation.T - b) / np.linalg.norm(b)
    return scale, rotation, offset, float(relative_error)


def register(manifest: Path, train: list[Path], held: list[Path], estimated: np.ndarray):
    """Read calibration only. Never load reference pixels to estimate a camera."""
    doc = json.loads(manifest.read_text())
    if (
        doc.get("convention") != "opencv_c2w"
        or doc.get("independent") is not True
        or not isinstance(doc.get("source"), str)
        or not doc["source"].strip()
    ):
        raise ValueError("Independent camera provenance and opencv_c2w are required")
    if len(train) != len(estimated) or {p.name for p in train} & {p.name for p in held}:
        raise ValueError("Invalid training and evaluation split")
    cameras = doc["frames"]
    overlap = [(i, p.name) for i, p in enumerate(train) if p.name in cameras]
    if len(overlap) < 3:
        raise ValueError("Need at least three training camera anchors")
    source = np.stack([pose(cameras[name]["c2w"])[:3, 3] for _, name in overlap])
    target = np.stack([pose(estimated[i])[:3, 3] for i, _ in overlap])
    scale, rotation, offset, error = similarity(source, target)
    info = dict(source=doc["source"], anchors=[name for _, name in overlap], relative_rmse=error)
    if error > 0.05:
        return {}, dict(info, reason="Training alignment exceeds 5% relative RMSE")
    result = {}
    for p in held:
        if p.name not in cameras:
            continue
        camera = cameras[p.name]
        aligned = pose(camera["c2w"]).copy()
        aligned[:3, :3] = rotation @ aligned[:3, :3]
        aligned[:3, 3] = scale * rotation @ aligned[:3, 3] + offset
        K = np.asarray(camera["K"], dtype=np.float64)
        if (
            K.shape != (3, 3)
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1])
            or K[0, 1] != 0
            or K[1, 0] != 0
        ):
            raise ValueError(f"Invalid pinhole intrinsics for {p.name}")
        size = (camera["height"], camera["width"])
        if not all(type(x) is int and x > 0 for x in size):
            raise ValueError(f"Invalid image size for {p.name}")
        result[p.name] = (aligned, K, size)
    return result, info
