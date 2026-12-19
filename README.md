<div align="center">

# DeblurSplat

**Traditional SfM-free 3D Gaussian Splatting with Event Camera for Robust Deblurring**

Accepted at **IEEE Transactions on Multimedia (TMM), 2026**

[IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11609895/) · [arXiv](https://arxiv.org/abs/2509.18898v2) · [Quick start](#quick-start) · [Datasets](docs/data.md) · [Citation](#citation)

Pengteng Li¹ · Pinhao Song² · Weiyu Guo¹ · Huizai Yao¹ · Yunfan Lu¹\* · F. Richard Yu³ · Hui Xiong¹\*

<sub>¹ Artificial Intelligence Thrust, The Hong Kong University of Science and Technology (Guangzhou), China</sub><br>
<sub>² KU Leuven, Belgium &nbsp; · &nbsp; ³ Carleton University, Canada</sub><br>
<sub>* Corresponding authors</sub>

</div>

DeblurSplat reconstructs a 3D scene from **blurry RGB images and camera events**. You can render a sharp image from a training view or explore the scene from a new camera position. Training requires no COLMAP poses or sharp reference images.

## How it works

A blurry photo records light while the camera moves. DeblurSplat models that motion by rendering **ten sharp views during one exposure**.

1. **Initialize the scene.** DUSt3R estimates cameras and 3D points from blurry images. On synthetic scenes, we sample across confidence levels to retain detail in less certain regions.
2. **Reconstruct the blur.** Average the ten renders and compare the result with the observed photo. Update the Gaussians and camera motion together.
3. **Use events to recover detail.** After 3,000 steps, compare each render in grayscale with its event-derived target. This constrains what happened within the exposure.

## Quick start

You need Linux, an NVIDIA GPU, Python 3.10, CUDA 12.1 with `nvcc`, and a C++ compiler. The example uses the **blurwine** scene from `normal.tar.zst`. Obtain the archive separately and place it in `archives/` under the repository root. [Dataset layouts and other scenes](docs/data.md)

### 1. Install

```bash
git clone https://github.com/Hoantrbl/DeblurSplat.git
cd DeblurSplat
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e '.[train,stereo,metrics]'
git clone --recursive https://github.com/naver/dust3r.git third_party/dust3r
export PYTHONPATH="$PWD/third_party/dust3r:${PYTHONPATH:-}"
```

In a new shell, reactivate the environment and repeat the export. The first run loads [DUSt3R weights](https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt) and compiles the CUDA renderer. Use `--checkpoint /path/to/model.pth` with `run` for local weights.

### 2. Try three training steps

```bash
mkdir -p data
tar --zstd -xf archives/normal.tar.zst -C data
SCENE=data/ours/blurwine
python -m deblursplat run "$SCENE" runs/quick --steps 3 --warmup 1
```

Look for `runs/quick/step-3.pt`. This checks both loss stages. Geometry initialization still runs in full, and three steps are too few to assess image quality.

### 3. Train and evaluate

```bash
OUT=runs/blurwine
python -m deblursplat run "$SCENE" "$OUT"
python -m deblursplat evaluate "$SCENE" "$OUT"
```

The default run trains for 20,000 steps. Open `runs/blurwine/eval-20000-independent-deblur/deblur/` for rendered PNGs and the adjacent `metrics.json` for PSNR, SSIM and VGG LPIPS. Evaluation needs sharp references and may download VGG weights.

**Novel views** require [independent camera calibration](docs/method.md#independent-evaluation). Add `--cameras cameras.json` to the evaluation command. Without calibration, the report lists missing views and skips novel-view scores.

## Read the code

Start with [the training loop](deblursplat/train.py) and [the motion and loss equations](deblursplat/method.py). The `run` command calls the first three stages in order.

| Stage | What to look for | Output |
| --- | --- | --- |
| [prepare](deblursplat/data.py) | How do events become ten targets? | `edi/` |
| [init](deblursplat/geometry.py) | Which points initialize the Gaussians? | `geometry.npz` |
| [train](deblursplat/train.py) | How do camera motion and scene parameters learn together? | `step-*.pt` |
| [evaluate](deblursplat/evaluate.py) | Which views can be scored independently? | PNGs and `metrics.json` |

[Equation guide](docs/method.md) · [Training defaults](deblursplat/paper.py) · [Validation and tests](docs/validation.md)

The full paper benchmarks have not yet been reproduced with this release.

## Citation

```bibtex
@article{li2026deblursplat,
  author = {Li, Pengteng and Song, Pinhao and Guo, Weiyu and Yao, Huizai and
            Lu, Yunfan and Yu, F. Richard and Xiong, Hui},
  title = {{DeblurSplat}: Traditional {SfM}-free {3D} Gaussian Splatting with Event Camera for Robust Deblurring},
  journal = {IEEE Transactions on Multimedia},
  year = {2026},
  doi = {10.1109/TMM.2026.3712639}
}
```

See [CITATION.cff](CITATION.cff) for citation metadata and [NOTICE](NOTICE) for provenance. The original project's Apache 2.0 license is retained for the code. Third-party software, pretrained weights and datasets have separate terms.
