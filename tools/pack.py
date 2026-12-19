"""Build disjoint release and private archives. Verify bytes read back from storage."""

import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import time
from pathlib import Path

from deblursplat.catalog import HARD, LEVELS, NORMAL


def collect(source):
    """Only traverse the synthetic and real DeblurSplat data roots."""
    source = Path(source)
    groups = {}
    for directory, dirs, files in os.walk(source):
        for name in [*dirs, *files]:
            path = Path(directory) / name
            if path.is_symlink() or "\n" in name or "\r" in name:
                raise ValueError(path)
        if Path(directory) == source:
            dirs[:] = [name for name in dirs if name in {"ours", "real"}]
            continue
        for name in files:
            p = (Path(directory) / name).relative_to(source)
            parts = p.parts
            tag = "private/auxiliary"
            if (
                len(parts) == 4
                and parts[0] == "ours"
                and parts[1] in NORMAL + HARD
                and parts[2] in ("images", "images_test", "latent_image", "raw", "edi")
                and p.suffix in (".png", ".npz")
            ):
                tag = "datasets/normal" if parts[1] in NORMAL else "datasets/hard"
            elif (
                len(parts) in (4, 5)
                and parts[0] == "real"
                and parts[1] in {f"task{i}" for i in range(1, 6)}
                and parts[2] in {f"level-{i}" for i in LEVELS}
                and (
                    (len(parts) == 4 and parts[3] == "exposure_starts.json")
                    or (
                        len(parts) == 5
                        and parts[3]
                        in (
                            "images",
                            "images_test",
                            "blur",
                            "clear",
                            "images_all",
                            "images_real_all",
                        )
                        and p.suffix in (".png", ".npy")
                    )
                )
            ):
                tag = "datasets/real-aligned"
            if tag.startswith("datasets/") and (source / p).stat().st_size == 0:
                raise ValueError(f"Empty release file: {p}")
            groups.setdefault(tag, []).append(str(p))
    return groups


def pack(source, root, tag, items):
    f = root / (tag + ".tar.zst")
    f.parent.mkdir(exist_ok=True, parents=True)
    paths = sorted(items)
    print(time.ctime(), tag, len(paths), flush=True)
    if f.exists():
        raise FileExistsError(f)
    listing = Path(str(f) + ".files")
    listing.write_text("".join(x + "\n" for x in paths))
    tmp = Path(str(f) + ".tmp")
    digest = hashlib.sha256()
    with subprocess.Popen(
        [
            "tar",
            "--owner=0",
            "--group=0",
            "--numeric-owner",
            "--mtime=@0",
            "--mode=0644",
            "-cf",
            "-",
            "--verbatim-files-from",
            "-T",
            str(listing),
        ],
        cwd=source,
        stdout=subprocess.PIPE,
    ) as tar:
        with subprocess.Popen(
            ["zstd", "-q", "-T2", "-2", "-c"], stdin=tar.stdout, stdout=subprocess.PIPE
        ) as z:
            tar.stdout.close()
            with tmp.open("wb") as w:
                while chunk := z.stdout.read(8 << 20):
                    w.write(chunk)
                    digest.update(chunk)
                w.flush()
                os.fsync(w.fileno())
            if z.wait() or tar.wait():
                raise RuntimeError(tag)
    check = hashlib.sha256()
    with tmp.open("rb") as r:
        while chunk := r.read(8 << 20):
            check.update(chunk)
    if digest.digest() != check.digest():
        raise OSError(tag)
    tmp.rename(f)
    print(time.ctime(), "verified", tag, f.stat().st_size, flush=True)
    return digest.hexdigest() + "  " + f.name + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    source = args.source.resolve()
    root = args.output.resolve()
    if not source.is_dir() or root.is_relative_to(source):
        parser.error("Choose a source directory and a new output directory outside it")
    groups = collect(source)
    real = groups.get("datasets/real-aligned", [])
    for folder in {Path(p).parents[1] for p in real if p.endswith(".npy")}:
        if str(folder / "exposure_starts.json") not in real:
            parser.error(f"Missing exposure metadata in {folder}")
    if not groups:
        parser.error("No input files under ours/ or real/")
    root.mkdir(parents=True, exist_ok=False)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        jobs = {k: pool.submit(pack, source, root, k, groups[k]) for k in sorted(groups)}
        for category in ("datasets", "private"):
            lines = [v.result() for k, v in jobs.items() if k.startswith(category + "/")]
            if lines:
                (root / category / "SHA256SUMS").write_text("".join(lines))


if __name__ == "__main__":
    main()
