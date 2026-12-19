import numpy as np
import pytest
import torch

from deblursplat.data import accumulate, edi, event_bins, frames
from deblursplat.geometry import sample
from deblursplat.method import objective, trajectory


def test_bin_boundaries_and_quotas():
    c = np.linspace(1.0, 41.0, 8001)
    ids = sample(c)
    assert len(np.unique(ids)) == 5000
    assert np.all(np.histogram(c[ids], bins=np.linspace(1, 41, 41))[0] == 125)
    assert np.array_equal(ids, sample(c))


def test_sparse_and_constant_confidence():
    ids = sample(np.r_[np.nan, -1.0, np.ones(1001)], 1000, random=True)
    assert min(ids) >= 2 and len(set(ids)) == 1000
    with pytest.raises(ValueError):
        sample([0.0, 1.0], 2)


def test_event_conservation():
    a = np.zeros((10, 2, 2))
    accumulate(a, 0, np.array([0, 0, 0]), np.array([1, 1, 1]), np.array([1, 1, -1]))
    assert a[0, 1, 0] == 1
    image = np.full((2, 2, 3), 0.4)
    latent = edi(image, a)
    assert latent.shape == (11, 2, 2, 3)
    np.testing.assert_allclose(latent.mean(0), image)
    np.testing.assert_allclose(latent[1, 1, 0] / latent[0, 1, 0], np.exp(0.27))


def test_holdout(tmp_path):
    (tmp_path / "images").mkdir()
    for i in range(34):
        (tmp_path / "images" / f"{i:03}.png").touch()
    assert len(frames(tmp_path)) == 29
    assert all(int(p.stem) % 8 for p in frames(tmp_path))


def test_real_polarity(tmp_path):
    d = tmp_path / "level-50000" / "blur"
    d.mkdir(parents=True)
    np.save(d / "000.npy", [[1, 0, 0, 0], [49999, 1, 1, 1]])
    bins = event_bins(d / "000.png", (2, 2))
    assert bins[0, 0, 0] == -1 and bins[9, 1, 1] == 1


def test_pose_translation_and_gradient():
    delta = torch.zeros(2, 6)
    delta[1, 0] = 1.0
    delta.requires_grad_()
    views = trajectory(torch.eye(4), delta)
    torch.testing.assert_close(views[:, 0, 3], torch.arange(1, 11) / 10)
    views.sum().backward()
    assert torch.isfinite(delta.grad).all() and delta.grad.abs().sum() > 0


def test_progressive_loss():
    x = torch.ones(10, 16, 16, 3) * 0.5
    target = x[0]
    assert objective(x, target).abs() < 1e-6
    latent = x.clone()
    latent[..., 0] = 0
    torch.testing.assert_close(
        objective(x, target, latent), torch.tensor(0.005 * 0.299 * 0.5), atol=1e-6, rtol=0
    )


def test_real_readout_excluded(tmp_path):
    d = tmp_path / "level-50000" / "blur"
    d.mkdir(parents=True)
    (d.parent / "exposure_starts.json").write_text('{"000": 1000}')
    np.save(d / "000.npy", [[990, 0, 0, 1], [1000, 0, 0, 1], [50999, 1, 1, 1], [51000, 1, 1, 1]])
    counts = event_bins(d / "000.png", (2, 2))
    assert counts.sum() == 2
    assert counts[0, 0, 0] == counts[-1, 1, 1] == 1


def test_local_rotation_and_endpoint():
    base = torch.eye(4)
    base[:3, 3] = torch.tensor([2.0, 3.0, 4.0])
    delta = torch.zeros(2, 6)
    delta[1, 5] = torch.pi / 2
    poses = trajectory(base, delta)
    torch.testing.assert_close(poses[:, :3, 3], base[:3, 3].expand(10, 3))
    torch.testing.assert_close(poses[4, :2, 0], torch.full((2,), 2**-0.5))
    torch.testing.assert_close(poses[-1, :2, 0], torch.tensor([0.0, 1.0]))


def test_blur_after_temporal_average():
    render = torch.zeros(10, 16, 16, 3)
    render[5:] = 1
    target = torch.full_like(render[0], 0.25)
    ssim = (2 * 0.5 * 0.25 + 0.01**2) / (0.5**2 + 0.25**2 + 0.01**2)
    assert objective(render, target).item() == pytest.approx(
        0.8 * 0.25 + 0.2 * (1 - ssim), abs=1e-5
    )
