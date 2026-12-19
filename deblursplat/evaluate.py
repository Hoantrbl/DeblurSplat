"""Score a single final render per view. Test RGB is never used for fitting."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_msssim import ssim

from .cameras import register
from .data import fingerprint, rgb, split_frames
from .method import midpoint_pose
from .paper import LPIPS_NET
from .rendering import render


def reference(path: Path) -> Path:
    if path.parent.name == "blur":
        refs = sorted((path.parent.parent / "clear").glob(f"{path.stem}-*.png"))
        if not refs:
            raise FileNotFoundError(f"No reference for {path}")
        return refs[len(refs) // 2]
    return path.parent.parent / "images_test" / path.name


def coverage(held: list[Path], cameras: dict, info: dict) -> dict:
    missing = [p.name for p in held if p.name not in cameras]
    return dict(
        total=len(held),
        evaluated=len(held) - len(missing),
        missing=missing,
        reason=info.get("reason", "Missing independent camera") if missing else None,
        alignment=info,
    )


@torch.no_grad()
def evaluate(scene: Path, output: Path, steps: int, cameras: Path | None = None):
    import lpips

    state = torch.load(output / f"step-{steps}.pt", map_location="cuda", weights_only=True)
    train, held = split_frames(scene)
    if [p.name for p in train] != state["config"]["frames"] or state["config"][
        "source"
    ] != fingerprint(train):
        raise ValueError("Scene split mismatch")
    midpoints = torch.stack(
        [
            midpoint_pose(base, delta)
            for base, delta in zip(state["poses"], state["motion"], strict=True)
        ]
    )
    registered, info = {}, dict(reason="No independent camera manifest")
    if cameras is not None:
        registered, info = register(cameras, train, held, midpoints.cpu().numpy())
    distance = lpips.LPIPS(net=LPIPS_NET).eval().requires_grad_(False).cuda()
    tag = fingerprint([cameras])[:16] if cameras else "deblur"
    root = output / f"eval-{steps}-independent-{tag}"
    rows = []

    def score(split, path, view, K, size):
        images, _ = render(state["params"], view[None], K, *size, state["degree"])
        pred = images.squeeze(0).clamp(0, 1)
        ref = reference(path)
        image = torch.from_numpy(rgb(ref)).to(pred)
        if image.shape != pred.shape:
            raise ValueError(f"Reference size mismatch for {ref}")
        a, b = [v.permute(2, 0, 1)[None] for v in (pred, image)]
        rows.append(
            dict(
                split=split,
                frame=path.name,
                reference=ref.name,
                psnr=float(-10 * ((a - b) ** 2).mean().clamp_min(1e-12).log10()),
                ssim=float(ssim(a, b, data_range=1.0)),
                lpips=float(distance(a, b, normalize=True)),
            )
        )
        (root / split).mkdir(parents=True, exist_ok=True)
        Image.fromarray((pred.cpu().numpy() * 255).round().astype("uint8")).save(
            root / split / path.name
        )

    for i, path in enumerate(train):
        with Image.open(path) as im:
            size = (im.height, im.width)
        score("deblur", path, midpoints[i], state["K"][i], size)
    for path in held:
        if path.name in registered:
            view, K, size = registered[path.name]
            score("nvs", path, midpoints.new_tensor(view), midpoints.new_tensor(K), size)
    summary = {}
    for split in sorted({row["split"] for row in rows}):
        summary[split] = {
            k: float(np.mean([r[k] for r in rows if r["split"] == split]))
            for k in ("psnr", "ssim", "lpips")
        }
    report = dict(
        lpips_net=LPIPS_NET, nvs=coverage(held, registered, info), summary=summary, frames=rows
    )
    (root / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"summary": summary, "nvs": report["nvs"]}, indent=2))
