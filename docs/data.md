# DeblurSplat data

The release keeps the scene identifiers used on disk. [scenes.csv](scenes.csv) lists the 32 scene and exposure combinations, available frame counts, training counts, image sizes and maximum EDI consistency error.

## Extract and check

Place the three training archives and their checksum file under `archives/`. Run these commands from the repository root on a machine with GNU tar and zstd.

```bash
(cd archives && sha256sum -c SHA256SUMS)
mkdir -p data
for group in normal hard real-aligned; do
    tar --zstd -xf "archives/${group}.tar.zst" -C data
done
python tools/audit.py data --full --output scenes.csv
```

A single archive is sufficient for its own scenes. The full audit expects all three. Each archive has a companion `.files` list, with one path per line relative to the extraction root.

| Archive | Contents |
| --- | --- |
| `normal.tar.zst` | Five BAD-NeRF-derived scenes under `ours/` |
| `hard.tar.zst` | Seven Blender scenes under `ours/` |
| `real-aligned.tar.zst` | Five DAVIS346 tasks at four blur levels under `real/`, including exposure start times |

## Synthetic scenes

The normal scenes are `blurcozyroom`, `blurfactory`, `blurpool`, `blurtanabata` and `blurwine`. The hard scenes are `EuproStreet`, `community`, `libary`, `restaurant`, `saipunk`, `shoppinghall` and `streetlight`. Legacy spellings are intentional. File names alone do not establish a one-to-one mapping to the descriptive hard-scene titles in the paper.

Each scene contains 34 indexed frames. Indices 000, 008, 016, 024 and 032 are reserved for novel-view evaluation. The other 29 frames enter stereo initialization and optimization.

| Path in a scene | Interpretation |
| --- | --- |
| `images/001.png` | Training observation |
| `images_test/001.png` | Sharp reference for evaluation |
| `raw/001_001.npz` … `001_050.npz` | Ordered event packets with x, y, t and signed polarity p. Five consecutive packets form one latent interval. |
| `raw/001_000.npz` | Transition packet omitted from exposure integration |
| `latent_image/`, `edi/` | Historical preprocessing outputs where available. Training regenerates supervision from raw events. |

The RGB data are 600 × 400 except for `community` at 1140 × 760. The code reads actual image dimensions.

## Real captures

Each path is `real/task{1…5}/level-{microseconds}/`. Blur exposures are 50, 125, 250 and 500 ms. The 20 groups contain 2,110 paired blur exposures. Reserve indices divisible by eight for independent evaluation first. The training subset uses at most 26 evenly spaced remaining observations per group, with 495 training exposures in total. This selection keeps the stereo graph tractable. The historical subset cannot be inferred reliably from the renumbered images.

- `blur/NNN.png` pairs with `blur/NNN.npy`. The numeric array stores rows of timestamp in microseconds, x, y and binary polarity. The loader maps polarity to −1 or +1. The visualization files ending in `-vis.png` are excluded.
- `exposure_starts.json` maps frame stems to the camera exposure starts recovered from the original recording metadata. The loader retains the half-open interval from that timestamp to the nominal exposure end. Without metadata it approximates the start with the first event.
- `clear/NNN-MMM.png` contains the matched short exposures. The middle entry by sorted filename is used for deblurring evaluation. Legacy `images*` folders are retained for provenance. The training loader uses the paired `blur/` files directly.
- The manuscript describes 5 ms reference captures. Camera timestamps show **10 ms for task 2** and 5 ms for tasks 1, 3, 4 and 5. Two separate 250 ms recordings exist for task 4. Event timestamps identify the applicable recording.

### Recovery record

Three empty files in `real/task5/level-125000/` were restored from the source streams. The adjacent arrays matched the same reconstruction procedure exactly. The original experiment directory was left intact.

| File | Source interval start (µs) | Rows |
| --- | ---: | ---: |
| `blur/025.npy` | 1740645938516131 | 196475 |
| `blur/026.npy` | 1740645938659472 | 188818 |
| `clear/026-005.npy` | 1740645785982870 | 7231 |

Blur packets retain the camera's frame-to-frame stream. The clear packet uses the recorded exposure bounds and signed polarity, following the original export procedure.

## Separate material and release scope

The optional capture archive includes the 26 original AEDAT4 recordings and five registration JSON files. These sensor recordings can contain additional streams and timestamps. Keep them separate from training downloads pending review.

Only `ours/` and `real/` are scanned. Other top-level directories and files are excluded from both release and private archives. Check redistribution rights for third-party scenes, models and reference images, and review real-world data before publishing. No dataset license is assigned by the code license.

## Repack a prepared tree

Use `python tools/pack.py data new-archives --jobs 4` with GNU tar and zstd. The output must be a new directory outside the input tree. The tool sorts member names, normalizes permissions and ownership, reads each compressed archive back, and compares its SHA-256 digest with the original output stream. It rejects empty release files and symlinks. Within the two scanned directories, files outside the training allowlist are placed under `private/`. Review the file lists before distribution.
