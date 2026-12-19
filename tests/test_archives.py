import hashlib
import shutil
import subprocess

import pytest

from tools.pack import collect, pack


def test_archive_boundaries(tmp_path):
    source = tmp_path / "data"
    names = [
        "ours/blurpool/images/001.png",
        "ours/community/raw/001_001.npz",
        "real/task1/level-50000/blur/000.npy",
        "ours/community/database.db",
        "ours/unrelated/images/a.png",
        "ours/blurpool/images/.DS_Store",
    ]
    for name in names:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"sample")
    groups = collect(source)
    assert groups["datasets/normal"] == [names[0]]
    assert groups["datasets/hard"] == [names[1]]
    assert groups["datasets/real-aligned"] == [names[2]]
    assert sorted(groups["private/auxiliary"]) == sorted(names[3:])
    (source / "link").symlink_to(source)
    with pytest.raises(ValueError):
        collect(source)


@pytest.mark.skipif(not shutil.which("zstd"), reason="Requires zstd")
def test_archive_round_trip(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "frame.png").write_bytes(b"round trip")
    row = pack(source, tmp_path, "datasets/test", ["frame.png"])
    archive = tmp_path / "datasets/test.tar.zst"
    assert row.split()[0] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert subprocess.check_output(["tar", "--zstd", "-xOf", archive, "frame.png"]) == b"round trip"


def test_empty_arrays_rejected(tmp_path):
    file = tmp_path / "real/task5/level-125000/blur/025.npy"
    file.parent.mkdir(parents=True)
    file.touch()
    with pytest.raises(ValueError, match="Empty release file"):
        collect(tmp_path)


def test_unrelated_data_roots_are_never_archived(tmp_path):
    for name in ("other/images/000.png", "external/raw/000.npz", "notes.txt"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"unrelated")
    assert collect(tmp_path) == {}

    frame = tmp_path / "ours/blurpool/images/001.png"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"frame")
    assert collect(tmp_path) == {"datasets/normal": ["ours/blurpool/images/001.png"]}
