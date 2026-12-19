"""Scene selection and event double integration (paper equations 3–5)."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .paper import THRESHOLD, VIEWS


def split_frames(scene: Path) -> tuple[list[Path], list[Path]]:
    """Reserve every eighth exposure before selecting the stereo inputs."""
    real = (scene / "blur").is_dir()
    paths = sorted((scene / ("blur" if real else "images")).glob("[0-9][0-9][0-9].png"))
    held = [p for p in paths if int(p.stem) % 8 == 0]
    train = [p for p in paths if int(p.stem) % 8]
    if real:
        train = [train[i] for i in np.linspace(0, len(train) - 1, min(26, len(train)), dtype=int)]
        if not all(p.with_suffix(".npy").is_file() for p in train):
            raise FileNotFoundError("Every real training frame requires an event array")
    return train, held


def frames(scene: Path) -> list[Path]:
    return split_frames(scene)[0]


def event_sources(path: Path) -> list[Path]:
    """List all packets that define the exposure, in temporal order."""
    if path.parent.name == "blur":
        return [path.with_suffix(".npy")]
    return [path.parent.parent / "raw" / f"{path.stem}_{i:03}.npz" for i in range(1, 51)]


def supervision_key(paths: list[Path], threshold: float) -> str:
    """Bind the cache to input bytes, timing, split, threshold and EDI convention."""
    inputs = []
    for path in paths:
        inputs.extend([path, *event_sources(path)])
    offsets = paths[0].parent.parent / "exposure_starts.json"
    if offsets.exists():
        inputs.append(offsets)
    key = ["edi-v2", paths[0].parent.parent.name, threshold, VIEWS, fingerprint(inputs)]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def accumulate(counts, index, x, y, p):
    """Count every event, including repeated hits on the same pixel."""
    _, h, w = counts.shape
    if np.any((x < 0) | (x >= w) | (y < 0) | (y >= h)) or not np.isin(p, [-1, 1]).all():
        raise ValueError("Invalid event coordinates or polarity")
    np.add.at(counts, (index, y.astype(int), x.astype(int)), p)


def event_bins(path: Path, shape: tuple[int, int], views: int = VIEWS) -> np.ndarray:
    counts = np.zeros((views, *shape), dtype=np.float32)
    if path.parent.name == "blur":
        events = np.load(path.with_suffix(".npy"), allow_pickle=False)
        if not len(events):
            return counts
        t, x, y, p = events.T
        duration = int(path.parent.parent.name.removeprefix("level-"))
        if not np.isin(p, [0, 1]).all() or duration <= 0:
            raise ValueError(f"Invalid DAVIS stream at {path}")
        # Exclude readout events. Packaged DAVIS timestamps are in microseconds.
        start = int(t.min())
        offsets = path.parent.parent / "exposure_starts.json"
        if offsets.is_file():
            start = int(json.loads(offsets.read_text())[path.stem])
        keep = (t >= start) & (t < start + duration)
        index = ((t[keep] - start) * views // duration).astype(int)
        accumulate(counts, index, x[keep], y[keep], p[keep].astype(int) * 2 - 1)
    else:
        # Packet 000 spans the gap before exposure. Packets 001–050 are intra-frame.
        for i, file in enumerate(event_sources(path)):
            with np.load(file, allow_pickle=False) as e:
                accumulate(counts, i * views // 50, e["x"], e["y"], e["p"])
    return counts


def edi(blur: np.ndarray, counts: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
    """Return I_0 through I_u, retaining the reference term in the denominator."""
    if counts.shape[1:] != blur.shape[:2] or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Check the event resolution and response threshold")
    log = np.concatenate((np.zeros_like(counts[:1]), threshold * counts.cumsum(0)))
    weights = np.exp(log - log.max(0))
    return blur[None] * (weights / weights.mean(0))[..., None]


def prepare(scene: Path, output: Path, threshold: float = THRESHOLD):
    output.mkdir(parents=True, exist_ok=True)
    paths = frames(scene)
    if len(paths) < 3:
        raise ValueError("Expected at least three training frames")
    settings = output / "settings.json"
    settings.unlink(missing_ok=True)
    key = supervision_key(paths, threshold)
    for path in paths:
        image = rgb(path)
        signed_counts = event_bins(path, image.shape[:2])
        states = edi(image, signed_counts, threshold)
        # I_0 normalizes Eq. 5. The renderer samples I_1 through I_u.
        latent = states[1:]
        np.save(output / f"{path.stem}.npy", latent.astype(np.float16))
    temporary = output / "settings.tmp"
    temporary.write_text(
        json.dumps(
            dict(
                threshold=threshold,
                supervision=key,
                views=VIEWS,
                frames=[p.name for p in paths],
                source=fingerprint(paths),
            ),
            indent=2,
        )
        + "\n"
    )
    temporary.replace(settings)
    print(f"Prepared {len(paths)} exposures in {output}")


def fingerprint(paths: list[Path]) -> str:
    """Detect stale geometry and supervision when scenes use identical file names."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def validate_cache(paths: list[Path], cache: Path) -> dict:
    settings = json.loads((cache / "settings.json").read_text())
    if (
        settings.get("views") != VIEWS
        or settings.get("source") != fingerprint(paths)
        or settings.get("frames") != [p.name for p in paths]
        or not settings.get("supervision")
        or settings["supervision"] != supervision_key(paths, settings["threshold"])
    ):
        raise ValueError("Stale EDI cache. Run prepare again.")
    return settings
