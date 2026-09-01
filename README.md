# bigjpg

<p align="center">
  <b>Local GPU-accelerated image restoration and super-resolution for anime and illustration images.</b>
</p>

<p align="center">
  <a href="README.zh-CN.md">简体中文</a> · <b>English</b>
</p>

<p align="center">
  <img src="show/show.png" alt="bigjpg interface and A/B comparison" width="100%">
</p>

> **Demo image notice:** the illustration used in the screenshot and comparison below was AI-generated and is included only to demonstrate bigjpg's restoration workflow. The source image is `show/test.png` at **864×1184**; the processed result is `show/test_bigjpg.png` at **3456×4736**.

bigjpg is a desktop image restoration tool aimed primarily at anime, illustrations, and compressed images collected from the web. The current release is a major rewrite of the original project: it introduces a new UI, a unified inference backend, additional super-resolution architectures, controllable AI restoration strength, tiled GPU inference, working TTA, and safer post-processing.

## Demo

The header screenshot is stored at [`show/show.png`](show/show.png). It shows the exact settings used for the included demo:

| Setting | Value |
| --- | --- |
| Model | `RealESRGAN_x4plus_anime_6B.pth` |
| Look | Balanced |
| AI Restoration Strength | 78 |
| Scale | 4× |
| Tile Size | 512 |
| Tile Pad | 16 |
| TTA | x8 enabled |
| Input | `show/test.png` — 864×1184 |
| Output | `show/test_bigjpg.png` — 3456×4736 |

<table>
  <tr>
    <th width="50%">Source</th>
    <th width="50%">bigjpg output</th>
  </tr>
  <tr>
    <td align="center"><img src="show/test.png" alt="AI-generated demo source" width="100%"></td>
    <td align="center"><img src="show/test_bigjpg.png" alt="bigjpg processed result" width="100%"></td>
  </tr>
</table>

The demo is intended to make model behavior easy to inspect rather than to serve as a universal quality benchmark. Different images may benefit from different models, restoration strengths, tile sizes, or post-processing settings.

## What's new

This update is more than a UI refresh. The application architecture and restoration pipeline have both been reworked.

### New interface

- Completely redesigned CustomTkinter desktop UI.
- Chinese / English language switching.
- Built-in model discovery from the `models/` directory.
- A/B comparison viewer for inspecting the original and enhanced result in the same viewport.
- Fit, 100%, 200%, pan, and zoom inspection modes.
- Explicit CUDA / PyTorch status instead of silently falling back to CPU inference.
- Clear model-loading and inference errors instead of swallowed exceptions.

### Unified model backend

bigjpg now uses [Spandrel](https://github.com/chaiNNer-org/spandrel) as the unified model loader. This keeps the original Real-ESRGAN workflow while allowing other supported image-to-image architectures to be tested from the same interface.

Current built-in profiles include:

| Role | Checkpoint | Architecture / intent |
| --- | --- | --- |
| Anime | `RealESRGAN_x4plus_anime_6B.pth` | Real-ESRGAN, anime-focused |
| General | `RealESRGAN_x4plus.pth` | Real-ESRGAN, general-purpose |
| Natural | `Real_HAT_GAN_SRx4.pth` | HAT, fidelity-oriented real-world SR |
| Sharp | `Real_HAT_GAN_SRx4_sharper.pth` | HAT, more perceptual/sharper output |
| Restore | `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth` | SwinIR, real-world restoration |

HAT and SwinIR support is intentionally exposed as part of the current experimentation path. They make it possible to compare Transformer-based / attention-heavy restoration with the original Real-ESRGAN route instead of hard-coding one model family into the application.

Other Spandrel-supported `.pth`, `.pt`, `.ckpt`, and `.safetensors` image-to-image checkpoints placed in `models/` are also discovered by filename.

### AI Restoration Strength

The model output no longer has to replace the conventional resize at 100% strength. bigjpg can blend the learned residual over a bicubic baseline:

```text
output = bicubic + strength × (AI - bicubic)
```

This is especially useful when a GAN or restoration model looks too aggressive: lower strength can preserve more of the source while keeping the useful recovered detail.

### Tiled inference and TTA

- Tiled inference reduces peak VRAM use and makes large images practical on laptop GPUs.
- Tile padding provides additional context around each tile to reduce seams.
- TTA x8 now performs eight geometric variants and averages the restored outputs. It can improve consistency, but is intentionally much slower.

### Reworked post-processing

Several older image-processing operations were changed because stacking aggressive post-processing on top of a restoration model can produce an over-processed look.

- Sharpening now uses an unsharp-mask style operation rather than a non-normalized kernel that could shift global brightness.
- Bloom operates on extracted highlights instead of adding a blurred copy of the entire frame.
- Color temperature uses channel gains instead of painting a warm/cool color overlay over the image.
- Unicode-safe OpenCV I/O is used for Windows paths through `imdecode` / `imencode`.

## Models

Model weights are **not intended to be committed to the Git repository**. The project `.gitignore` excludes:

```text
models/*.pth
models/*.pt
models/*.ckpt
models/*.safetensors
```

Keep downloaded checkpoints locally under `models/`:

```text
models/
├── README.md
├── RealESRGAN_x4plus_anime_6B.pth
├── Real_HAT_GAN_SRx4.pth
└── 003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth
```

Official model projects / releases:

- Real-ESRGAN: <https://github.com/xinntao/Real-ESRGAN/releases>
- HAT: <https://github.com/XPixelGroup/HAT>
- SwinIR: <https://github.com/JingyunLiang/SwinIR/releases>

Please follow the license and redistribution terms of each model and upstream project.

## Installation

### Reference environment

The current working Windows environment is recorded in [`environment.txt`](environment.txt), and the reproducible project environment is defined in [`environment.yml`](environment.yml).

Key versions from the verified environment are:

```text
Python        3.10.21
PyTorch       2.4.0+cu124
torchvision   0.19.0+cu124
NumPy         1.26.4
OpenCV        4.10.0.84
CustomTkinter 6.0.0
Spandrel      0.4.2
```

CUDA-enabled PyTorch is important. A CPU-only PyTorch build is intentionally treated as an error for normal bigjpg inference.

### Create the Conda environment

```bash
conda env create -f environment.yml
conda activate bigjpg
python main.py
```

For an existing environment:

```bash
conda env update -n bigjpg -f environment.yml --prune
conda activate bigjpg
python main.py
```

On Windows, the project also includes `setup_conda.bat`, `run.bat`, and `run_conda.bat` for environment setup and launching.

> When installing the CUDA build of PyTorch manually, use the official PyTorch CUDA index for PyTorch itself. Do not override it with a second `-i/--index-url`, or pip may install a CPU-only build instead.

## Recommended starting points

For compressed anime / illustration images, a conservative starting point is:

```text
Look: Balanced or Natural
AI Restoration Strength: 60–80
Scale: 4×
Tile Size: 256–512
Tile Pad: 16
TTA: Off while tuning; enable for final comparison if desired
Sharpen: low or disabled initially
Bloom: disabled unless the source actually needs glow
```

For already-clean images, lower AI Restoration Strength before adding more sharpening. For very degraded or very small images, stronger restoration may be useful, but it can also introduce invented detail.

## Project structure

```text
bigjpg/
├── main.py
├── README.md
├── README.zh-CN.md
├── CHANGELOG.md
├── requirements.txt
├── environment.yml
├── environment.txt
├── run.bat
├── run_conda.bat
├── setup_conda.bat
├── bigjpg/
│   ├── core/
│   │   ├── image_io.py
│   │   ├── inference.py
│   │   ├── model_profiles.py
│   │   └── processing.py
│   └── ui/
│       ├── app.py
│       └── viewer.py
├── models/
│   ├── README.md
│   └── <local model weights; ignored by Git>
├── show/
│   ├── show.png
│   ├── test.png
│   └── test_bigjpg.png
└── tests/
    ├── test_inference_tiling.py
    ├── test_processing.py
    └── test_tta.py
```

## Tests

Core processing, tiling, and TTA regression tests can be run with:

```bash
python -m unittest discover -s tests -v
```

## Demo media and AI disclosure

The illustration in `show/test.png` is AI-generated. `show/test_bigjpg.png` is the result produced by bigjpg from that source image, and `show/show.png` is a screenshot of the application displaying the comparison and settings used for the demo.

These files are included to demonstrate the software and its restoration behavior. They are not presented as original hand-drawn artwork.

## License

The project is distributed under the repository's MIT license. Third-party libraries and model weights remain subject to their own licenses.

---

Made by [zerocheducat](https://github.com/zerocheducat)
