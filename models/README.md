# Model directory

Place local super-resolution / restoration model weights in this directory. bigjpg scans `models/` at runtime and uses Spandrel to detect supported architectures.

Known filenames with built-in friendly names:

- `RealESRGAN_x4plus_anime_6B.pth`
- `RealESRGAN_x4plus.pth`
- `Real_HAT_GAN_SRx4.pth`
- `Real_HAT_GAN_SRx4_sharper.pth`
- `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth`

Other Spandrel-supported image-to-image checkpoints with `.pth`, `.pt`, `.ckpt`, or `.safetensors` extensions are also listed by filename.

Model weights are intentionally ignored by Git through the repository `.gitignore` and are not redistributed with the project. Download checkpoints from their official project/release pages and follow the corresponding licenses.

Official sources:

- Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN/releases
- HAT: https://github.com/XPixelGroup/HAT
- SwinIR: https://github.com/JingyunLiang/SwinIR/releases
