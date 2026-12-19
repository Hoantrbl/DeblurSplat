import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from deblursplat.__main__ import parse_args
from deblursplat.cameras import register
from deblursplat.data import edi, prepare, split_frames, validate_cache
from deblursplat.evaluate import coverage
from deblursplat.geometry import sample
from deblursplat.paper import event_active, position_lr


def test_fixed_quota_and_weighting():
    ids = sample([1, 5, 6, 7, 8, 9], 6, 2)
    assert list(ids[:3]) == [0] * 3 and len(set(ids[3:])) == 3 and min(ids[3:]) >= 1
    with pytest.raises(ValueError, match="Empty"):
        sample([1, 1, 9], 3, 3)
    assert 0.84 < np.mean([sample([1, 9], 1, 1, seed=i)[0] for i in range(500)]) < 0.96


def test_signed_edi():
    latent = edi(np.full((1, 1, 3), 0.4), np.array([1, -1])[:, None, None], np.log(2))
    np.testing.assert_allclose(latent[:, 0, 0, 0], [0.3, 0.6, 0.3])


def test_defaults():
    args = parse_args(["run", "scene", "out"])
    assert (args.steps, args.warmup, args.threshold) == (20000, 3000, 0.27)
    assert not event_active(3000) and event_active(3001)
    assert position_lr(20000, 2) == pytest.approx(0.00032 * 0.01 ** (2 / 3))
    for stage, flag in [("train", "--threshold"), ("evaluate", "--pose-steps")]:
        with pytest.raises(SystemExit):
            parse_args([stage, "scene", "out", flag, "1"])


@pytest.mark.parametrize("change", ["events", "timing", "threshold"])
def test_cache(tmp_path, change):
    scene = tmp_path / "level-50000"
    d = scene / "blur"
    d.mkdir(parents=True)
    (d / "000.png").touch()
    for i in range(1, 4):
        Image.new("RGB", (2, 2)).save(d / f"{i:03}.png")
        np.save(d / f"{i:03}.npy", [[10, 0, 0, 1]])
    train, held = split_frames(scene)
    assert held == [d / "000.png"]
    cache = tmp_path / "edi"
    prepare(scene, cache)
    assert not (cache / "000.npy").exists()
    settings = validate_cache(train, cache)
    if change == "events":
        np.save(d / "001.npy", [[10, 0, 0, 0]])
    elif change == "timing":
        (scene / "exposure_starts.json").write_text('{"001":1,"002":1,"003":1}')
    else:
        (cache / "settings.json").write_text(json.dumps(dict(settings, threshold=0.5)))
    with pytest.raises(ValueError, match="Stale"):
        validate_cache(train, cache)


def test_independent_cameras(tmp_path):
    def matrix(x, y):
        m = np.eye(4)
        m[:2, 3] = [x, y]
        return m.tolist()

    train = [Path(f"{i:03}.png") for i in range(1, 4)]
    held = [Path("000.png"), Path("008.png")]
    poses = [matrix(0, 0), matrix(1, 0), matrix(0, 1)]
    frames = {p.name: dict(c2w=m) for p, m in zip(train, poses, strict=True)}
    frames["000.png"] = dict(c2w=matrix(1, 1), K=np.eye(3).tolist(), height=32, width=32)
    doc = dict(independent=True, source="fixture", convention="opencv_c2w", frames=frames)
    file = tmp_path / "test.json"
    file.write_text(json.dumps(doc))
    estimated = np.array([matrix(1, 2), matrix(1, 4), matrix(-1, 2)])
    cameras, info = register(file, train, held, estimated)
    np.testing.assert_allclose(cameras["000.png"][0][:2], [[0, -1, 0, -1], [1, 0, 0, 4]], atol=1e-8)
    assert coverage(held, cameras, info)["missing"] == ["008.png"]
    assert coverage(held, {}, {})["evaluated"] == 0
    estimated[1, 1, 3] += 5
    assert not register(file, train, held, estimated)[0]
    file.write_text(json.dumps(dict(doc, independent=False)))
    with pytest.raises(ValueError, match="provenance"):
        register(file, train, held, estimated)
