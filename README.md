# bigjpg

<p align="center">
  <b>GPU-accelerated image restoration and super-resolution for anime, illustrations, and web images.</b>
</p>

<p align="center">
  <a href="README.zh-CN.md">简体中文</a> · <b>English</b>
</p>

<p align="center">
  <img src="show/show.png" alt="bigjpg interface and A/B comparison" width="100%">
</p>

> **Demo image notice:** the illustration shown above was AI-generated and is used only to demonstrate bigjpg.  
> The source image is **864×1184** and the processed result is **3456×4736**.

## A rebuilt bigjpg

bigjpg started as a small tool for one very practical problem: anime and illustration images found online are often too small, too compressed, or simply too blurry.

The original version could make them sharper, but it also had an obvious weakness — sometimes it tried too hard. Fine lines became overly aggressive, highlights were pushed too far, and the interface did not make it easy to compare what had actually changed.

This update rebuilds bigjpg around that problem.

The application now has a completely new interface, a modular restoration pipeline, controllable AI restoration strength, tiled GPU inference, real TTA support, and a unified model backend that makes it possible to experiment with Real-ESRGAN, HAT, SwinIR, and other compatible restoration models from the same UI.

The goal is no longer simply **"make it sharper."**

The goal is to make restoration **clearer, more controllable, and less destructive to the original image.**

## What changed

### A new interface for actually inspecting the result

The UI has been redesigned around image comparison rather than just running a model and saving the output.

- Chinese / English interface switching
- Original / enhanced A/B comparison in the same viewport
- Fit, 100%, 200%, zoom and pan inspection
- Automatic model discovery
- Clear CUDA / PyTorch status
- Visible model-loading and inference errors instead of silent failures

The comparison view is especially useful for anime artwork, where a result can look impressive at first glance while quietly damaging line art, facial details, gradients, or small textures.

### Restoration strength instead of all-or-nothing AI output

One of the biggest changes is **AI Restoration Strength**.

bigjpg no longer has to use 100% of the model output. Instead, the restored detail can be blended over a conventional bicubic baseline:

```text
output = bicubic + strength × (AI output - bicubic)
```

This makes it possible to keep useful recovered detail while reducing the "over-processed" look that can appear with aggressive GAN-based restoration.

For many already-decent web images, a moderate restoration strength can look more natural than simply maximizing sharpness.

### Real-ESRGAN is no longer the only path

The original project was centered around Real-ESRGAN. It is still supported, especially the anime-oriented model, but bigjpg now uses [Spandrel](https://github.com/chaiNNer-org/spandrel) as a unified model backend.

That opens the door to several restoration approaches:

| Model family | Typical use |
| --- | --- |
| **Real-ESRGAN** | Fast and effective restoration, especially for anime-oriented workflows |
| **HAT** | Attention-heavy restoration with a stronger emphasis on structure and fidelity |
| **SwinIR** | Transformer-based restoration for real-world degradation and compressed images |

Current tested / recognized checkpoints include:

- `RealESRGAN_x4plus_anime_6B.pth`
- `RealESRGAN_x4plus.pth`
- `Real_HAT_GAN_SRx4.pth`
- `Real_HAT_GAN_SRx4_sharper.pth`
- `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth`

Model projects and downloads:

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases)
- [HAT](https://github.com/XPixelGroup/HAT)
- [SwinIR](https://github.com/JingyunLiang/SwinIR/releases)

The intention is not to declare one architecture universally better. Different images fail in different ways, and bigjpg is becoming a place where those restoration strategies can be compared under the same workflow.

### Better behavior on limited VRAM

Large upscaled images can consume a lot of GPU memory, especially with Transformer-style models.

bigjpg supports tiled inference with configurable tile size and padding, making large images practical on laptop GPUs as well.

TTA x8 is also implemented as a real inference option: eight geometric variants are restored and averaged. It is much slower, but can be useful when preparing a final result rather than rapidly testing settings.

### Gentler post-processing

Several post-processing operations were rewritten because the older versions could amplify the same "too much" feeling that the restoration model was already introducing.

- Sharpening now uses an unsharp-mask style operation
- Bloom is applied to extracted highlights instead of a blurred copy of the full image
- Color temperature uses channel gains rather than a flat warm/cool overlay
- Windows image I/O is Unicode-safe for Chinese and other non-ASCII paths

## Demo

The included demo uses the settings visible in `show/show.png`:

| Setting | Value |
| --- | --- |
| Model | `RealESRGAN_x4plus_anime_6B.pth` |
| Look | Balanced |
| AI Restoration Strength | 78 |
| Scale | 4× |
| Tile Size | 512 |
| Tile Pad | 16 |
| TTA | x8 enabled |
| Input | 864×1184 |
| Output | 3456×4736 |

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

The demo image is AI-generated and is included only for software demonstration. It is not presented as original hand-drawn artwork.

## Installation

bigjpg is currently developed and tested primarily on Windows with an NVIDIA GPU.

Verified environment:

```text
Python        3.10.21
PyTorch       2.4.0+cu124
torchvision   0.19.0+cu124
NumPy         1.26.4
OpenCV        4.10.0.84
CustomTkinter 6.0.0
Spandrel      0.4.2
```

The exact working environment is recorded in [`environment.txt`](environment.txt), while [`environment.yml`](environment.yml) provides a reproducible Conda setup.

### Conda

```bash
conda env create -f environment.yml
conda activate bigjpg
python main.py
```

On Windows, you can also use:

```text
setup_conda.bat   # create / repair the environment
run.bat           # launch bigjpg
run_conda.bat     # compatibility launcher
```

CUDA-enabled PyTorch is required for normal inference. bigjpg intentionally reports an error instead of silently falling back to CPU when CUDA is unavailable.

## A reasonable place to start

For a typical compressed anime or illustration image:

```text
Look: Balanced or Natural
AI Restoration Strength: 60–80
Scale: 4×
Tile Size: 256–512
Tile Pad: 16
TTA: Off while tuning
Sharpen: Low or Off
Bloom: Off unless needed
```

There is no single best setting for every image. A cleaner source usually benefits from lower restoration strength, while a very small or badly degraded source may need a stronger model response.

## Tests

Core restoration, tiling, and TTA regression tests can be run with:

```bash
python -m unittest discover -s tests -v
```

## License

bigjpg is released under the repository's MIT License.

Third-party libraries and model weights remain subject to their own licenses.

---

Made by [zerocheducat](https://github.com/zerocheducat)
