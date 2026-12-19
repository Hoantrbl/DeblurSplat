"""Check the published scene layout, event packet coverage and EDI consistency."""

import argparse
import csv
from pathlib import Path

import numpy as np

from deblursplat.catalog import scenes
from deblursplat.data import edi, event_bins, frames, rgb


def audit(root, group, scene, full):
    paths = frames(scene)
    if len(paths) < 3:
        raise ValueError(f"Missing frames in {scene}")
    if group == "real":
        available = list((scene / "blur").glob("???.png"))
        for p in available:
            if not p.with_suffix(".npy").is_file() or not list(
                (scene / "clear").glob(f"{p.stem}-*.png")
            ):
                raise FileNotFoundError(p)
    else:
        available = sorted((scene / "images").glob("*.png"))
        if len(paths) != 29 or len(available) != 34:
            raise ValueError(f"Bad split in {scene}")
        for p in available:
            if not (scene / "images_test" / p.name).is_file():
                raise FileNotFoundError(p)
        for p in paths:
            for i in range(1, 51):
                event = scene / "raw" / f"{p.stem}_{i:03}.npz"
                if not event.is_file():
                    raise FileNotFoundError(event)
    error = 0.0
    for p in paths if full else paths[:1]:
        image = rgb(p)
        latent = edi(image, event_bins(p, image.shape[:2]))
        np.testing.assert_allclose(latent.mean(0), image, atol=2e-6)
        error = max(error, float(np.abs(latent.mean(0) - image).max()))
    return [
        group,
        str(scene.relative_to(root)),
        len(available),
        len(paths),
        image.shape[1],
        image.shape[0],
        error,
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("scenes.csv"))
    parser.add_argument(
        "--full", action="store_true", help="Decode all selected training exposures"
    )
    args = parser.parse_args()
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["group", "path", "frames", "train_frames", "width", "height", "max_edi_mean_error"]
        )
        for group, scene in scenes(args.root):
            row = audit(args.root, group, scene, args.full)
            writer.writerow(row)
            print(row, flush=True)


if __name__ == "__main__":
    main()
