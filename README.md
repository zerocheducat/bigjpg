# Real-ESRGAN Advanced GUI 
<div align="center">
  <img src="assets/before_to_after.png" alt="Before vs After Comparison" width="100%">
  
  <p align="center">
    <b>A Modern, GPU-Accelerated Image Upscaling & Post-Processing Tool</b>
    <br>
    基于 Real-ESRGAN 的现代化图片无损放大与后期处理工具
  </p>

  [![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
  [![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
  [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
</div>

## 📖 Introduction / 简介

**Real-ESRGAN Advanced GUI** is a powerful desktop application capable of upscaling images with AI while providing professional-grade post-processing controls. Built with `CustomTkinter` for a sleek dark-mode interface and `OpenCV`/`PyTorch` for high-performance processing.

**Real-ESRGAN Advanced GUI** 是一款强大的桌面应用程序，利用 AI 技术对图片进行无损放大，并提供专业级的后期处理控制。项目基于 `CustomTkinter` 构建了极具现代感的暗色界面，并利用 `OpenCV` 和 `PyTorch` 实现了高性能处理。

## ✨ Features / 功能特性

* **AI Upscaling**: Supports `RealESRGAN_x4plus` and `anime_6B` models for high-fidelity 4x upscaling.
    * **AI 超分**：支持 `x4plus` 和 `anime_6B` 模型，实现高保真 4 倍放大。
* **Real-time Post-Processing**: Adjust Gamma, Brightness, Contrast, Saturation, and Color Temperature.
    * **实时后期**：支持调节伽马值、亮度、对比度、饱和度以及色温（冷/暖色调）。
* **Advanced Effects**: Built-in Bloom (glow), Denoise, and Sharpening filters.
    * **高级特效**：内置 Bloom 辉光、降噪和锐化滤镜。
* **Interactive Viewer**: Pan and Zoom (Mouse Wheel) to inspect details side-by-side.
    * **交互式预览**：支持拖拽和平滑缩放（滚轮），方便对比细节。
* **Drag & Drop**: Simply drag images into the window to load them.
    * **拖拽支持**：直接将图片拖入窗口即可加载。
* **Hardware Acceleration**: Auto-detects CUDA (NVIDIA GPU) for fast inference.
    * **硬件加速**：自动检测 CUDA (NVIDIA GPU) 进行加速推理。

## 🛠️ Installation / 安装指南

### Prerequisites / 前置要求
* Python 3.10+
* NVIDIA GPU (Recommended for speed / 推荐使用 N 卡加速)

### Setup / 配置步骤

1.  **Clone the repository / 克隆仓库**
    ```bash
    git clone [https://github.com/YourUsername/Real-ESRGAN-GUI.git](https://github.com/YourUsername/Real-ESRGAN-GUI.git)
    cd Real-ESRGAN-GUI
    ```

2.  **Install Dependencies / 安装依赖**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Download Models / 下载模型**
    Create a folder named `models` in the root directory and download the weights:
    在根目录下创建 `models` 文件夹，并下载以下权重文件放入其中：
    * `RealESRGAN_x4plus.pth`
    * `RealESRGAN_x4plus_anime_6B.pth`
    
    *(You can find these in the official Real-ESRGAN repository releases)*

4.  **Run / 运行**
    ```bash
    python main.py
    ```

## 🎮 Usage / 使用说明

1.  **Load Image**: Click "Load Image" or drag a file into the window.
2.  **Config AI**: Select the model (Anime/General) and Tile size (reduce tile size if VRAM is low).
3.  **Process**: Click "Start Processing". The AI will upscale the image.
4.  **Post-Process**: Adjust sliders (Gamma, Temp, Bloom, etc.) to refine the look. Changes are applied in real-time.
5.  **Export**: Click "Export Image" to save the result.

1.  **加载图片**：点击按钮或直接拖入图片。
2.  **AI 设置**：选择模型（动漫/通用）和 Tile 大小（显存较小请调低 Tile）。
3.  **开始处理**：点击 "Start Processing"，AI 将执行放大任务。
4.  **后期调整**：调节滑块（色温、辉光等）润色图片，效果实时预览。
5.  **导出**：点击 "Export Image" 保存最终结果。

## 📝 License
This project is licensed under the MIT License.
Based on the work of [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN).

---
<div align="center">
  Made by zerocheducat
</div>