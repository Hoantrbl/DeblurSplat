# Method and evaluation

The implementation follows the equations in [DeblurSplat, arXiv v2](https://arxiv.org/abs/2509.18898v2). The table distinguishes paper settings from choices needed to run the available files.

| Paper section | Code | Behavior |
| --- | --- | --- |
| Dense geometry | `geometry.initialize` | Use DUSt3R on the training images, with a complete symmetric pair graph and 300 global alignment iterations. Restore the intrinsics after the network's centered crop. |
| Eq. 2 | `geometry.sample` | Use 40 equal-width bins of positive, finite raw confidence. Draw 125 points per bin, weighted by confidence. |
| Eqs. 3–5 | `data.edi` | Sum signed events per pixel, integrate in time and normalize the exponentials using all 11 states including the reference. Use threshold 0.27. |
| Eq. 6 | `method.trajectory` | Optimize two per-frame SE(3) corrections. Interpolate their relative motion at k/10 for k from 1 to 10. |
| Eqs. 7–8 | `method.objective` | Compare each latent render to its EDI target with grayscale L1 using RGB weights 0.299, 0.587 and 0.114. |
| Eqs. 9–10 | `method.objective` | Compare the average render to RGB with 0.8 L1 and 0.2 times one minus SSIM. Add 0.005 times the event loss starting at step 3,001. |
| Optimization | `train.train` | Run 20,000 Adam steps by default. Each step uses one training exposure. Optimize both pose corrections and Gaussian attributes. |

## Implementation choices

- Eq. 2 defines 40 intervals over confidence. Eqs. 5–7 use ten temporal intervals. The implementation follows these definitions where the experimental prose mixes the two counts. The EDI denominator includes time zero. Only states 1 through 10 supervise rendering.
- The final confidence interval includes the maximum. Draw without replacement where possible. A nonempty interval with fewer than 125 points uses weighted sampling with replacement. An empty interval raises an error because it cannot meet its quota. Check `geometry.unique_points` in `run.json` for the distinct sample count. The paper does not specify these boundary cases. Real captures use the separate uniform 1,000-point sparse experiment.
- Training uses gsplat's default densification strategy. Gaussian Adam rates follow the original 3D-GS implementation (472689c). Position LR decays exponentially from 0.00016 to 0.0000016 times scene scale over 30,000 steps. Stop at step 20,000. Log scales, rotation, opacity, DC and higher SH rates are 0.005, 0.001, 0.05, 0.0025 and 0.000125. Pose Adam starts at 0.001 and decays by a factor of 1,000 over the run. SH degree grows to three. The pose schedule and seed 42 are implementation choices.
- A geometry cache records training image hashes, model name and sampling metadata. EDI additionally checks event contents, exposure timing, threshold and view count. Run `prepare` again when changing the threshold. Checkpoints support evaluation and omit Adam moments.
- The split is an evaluation choice. Reserve frame numbers divisible by eight before preprocessing or initialization. On real sequences use up to 26 evenly spaced remaining frames for training. See [data details](data.md) for sensor timing and the task 2 exception.

## Independent evaluation

Deblurring renders each training camera at the exposure midpoint. Real references use the middle file in the matched group sorted by name. For NVS, supply a JSON file to `evaluate --cameras` with the fields below. This example uses arbitrary coordinates to illustrate the schema. Replace all values with independent calibration for the scene.

```json
{
  "independent": true,
  "source": "Example camera export from the scene generator",
  "convention": "opencv_c2w",
  "frames": {
    "001.png": {"c2w": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
    "002.png": {"c2w": [[1,0,0,1],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
    "003.png": {"c2w": [[1,0,0,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]]},
    "000.png": {
      "c2w": [[1,0,0,1],[0,1,0,1],[0,0,1,0],[0,0,0,1]],
      "K": [[500,0,300],[0,500,200],[0,0,1]],
      "height": 400, "width": 600
    }
  }
}
```

Use OpenCV camera-to-world transforms with x right, y down and z forward. Supply at least three non-collinear training centers and a pose, pinhole intrinsics in pixels and resolution for each test view. Camera provenance is declared by the provider and cannot be inferred from the matrices.

Fit a similarity using only training anchors and learned midpoints. Skip NVS if the center RMSE exceeds 5% of the target RMS radius. This threshold is a validation safeguard. Missing cameras are listed in the report. Scores average only evaluated frames, so report coverage alongside them. No held-out image is used to fit a pose. Render once before loading the sharp reference. Compute PSNR, SSIM and VGG LPIPS on the clamped floating-point prediction and save a rounded PNG for inspection.
