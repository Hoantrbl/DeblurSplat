# Validation record

## Automated checks

- CPU tests cover sampling probabilities and quotas, signed event integration, readout exclusion, cache invalidation, SE(3) interpolation and gradients, loss weights, the 3,000 to 3,001 boundary, camera registration, CLI options and archive checks.
- The full EDI audit covered 348 synthetic and 495 real training exposures from 32 groups. The maximum absolute reconstruction error was below 0.0000006 on unit RGB before float16 caching. See [per-group results](scenes.csv). This checks the normalization identity, which alone cannot establish correct event timing.
- The GPU integration check used PyTorch 2.2.0+cu121, CUDA 12.1 and gsplat 1.4.0. Four training frames from blurwine entered a small randomly initialized DUSt3R model with a bounded confidence head. After 300 alignment iterations the fixed quotas selected 5,000 points from 4,933 distinct indices. Three Adam updates with one warm-up step exercised both objectives and changed the motion parameters.
- The checkpoint reloaded for deblurring with PSNR, SSIM and VGG LPIPS. With no independent cameras the one held-out view was excluded. A separate test-only camera fixture exercised registration and NVS rendering. Its poses were constructed from the training checkpoint for interface testing and cannot establish independent accuracy.

## Limits

The full pretrained DUSt3R weights were unavailable. Other random models produced nonfinite geometry on real frames or empty confidence bins on synthetic frames. Those runs stopped. The release does not change the pretrained model's confidence head or reassign quotas to avoid these failures. A full pretrained run is needed to check feasibility for each scene. The 20,000-step benchmark, independent NVS accuracy and hosted CI were not verified.

## Run the checks

Install GNU tar and zstd for the archive round trip. Run from the repository root.

```bash
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
python -m pytest -q
```

## Inspect a real scene stage by stage

Use a fresh output directory for each run. Geometry and EDI caches from versions before 0.2 are incompatible.

```bash
SCENE=data/real/task1/level-125000
OUT=runs/task1-125000
python -m deblursplat prepare "$SCENE" "$OUT"
python -m deblursplat init "$SCENE" "$OUT"
python -m deblursplat train "$SCENE" "$OUT"
python -m deblursplat evaluate "$SCENE" "$OUT"
```
