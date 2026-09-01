# Changelog

## 2.0.0

- Rebuilt inference around a unified Spandrel model loader.
- Added HAT and SwinIR checkpoint support alongside Real-ESRGAN.
- Added AI Restoration Strength residual blending.
- Implemented functional x8 test-time augmentation.
- Added tiled inference for unified backends.
- Replaced brightness-shifting sharpen kernel with normalized unsharp masking.
- Reworked bloom to operate on extracted highlights.
- Replaced temperature color overlay with per-channel gain adjustment.
- Moved all Tk widget access to the main thread through a worker event queue.
- Added A/B wipe preview with Fit/100%/200% inspection modes.
- Added Unicode-safe image reading/writing.
- Added explicit model-load/inference errors instead of silent failures.
- Added processing and TTA regression tests.

## 2.0 environment isolation update

- Added `setup_conda.bat` to create an isolated `bigjpg2` Conda environment.
- Added `environment.yml` documenting Python 3.11 / PyTorch 2.4.0 / torchvision 0.19.0 / CUDA 12.4.
- `run.bat` now locates Conda dynamically and activates `bigjpg2` before launch.
- Removed PyTorch and torchvision from `requirements.txt` so pip cannot silently replace the selected CUDA build.
- Pinned the non-PyTorch application dependencies used by the current Windows build.
