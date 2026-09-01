# bigjpg

<p align="center">
  <b>面向动漫、插画与网络图片的本地 GPU 图像修复与超分辨率工具。</b>
</p>

<p align="center">
  <b>简体中文</b> · <a href="README.md">English</a>
</p>

<p align="center">
  <img src="show/show.png" alt="bigjpg 界面与 A/B 对比" width="100%">
</p>

> **演示图片声明：** 上方截图及下方对比所使用的插画由 AI 生成，仅用于展示 bigjpg 的图像修复流程。原图为 `show/test.png`，分辨率 **864×1184**；处理结果为 `show/test_bigjpg.png`，分辨率 **3456×4736**。

bigjpg 是一款本地图像修复与超分辨率桌面工具，主要面向动漫、插画以及从网络收集到的压缩、模糊或低分辨率图片。当前版本并不是简单的界面换皮，而是对原项目的一次较大重构：重新设计了 UI，引入统一模型后端，开始尝试 HAT、SwinIR 等新的超分辨率模型，加入可调 AI 修复强度、分块 GPU 推理、可工作的 TTA，并重新整理了原先偏激进的后处理流程。

## 演示

README 顶部使用的程序截图位于 [`show/show.png`](show/show.png)。截图同时记录了本次演示使用的实际参数：

| 参数 | 设置 |
| --- | --- |
| 模型 | `RealESRGAN_x4plus_anime_6B.pth` |
| 效果预设 | 均衡 / Balanced |
| AI 修复强度 | 78 |
| 放大倍率 | 4× |
| 分块尺寸 | 512 |
| 分块边缘 | 16 |
| TTA | x8 开启 |
| 输入 | `show/test.png` — 864×1184 |
| 输出 | `show/test_bigjpg.png` — 3456×4736 |

<table>
  <tr>
    <th width="50%">原始图片</th>
    <th width="50%">bigjpg 处理结果</th>
  </tr>
  <tr>
    <td align="center"><img src="show/test.png" alt="AI 生成的演示原图" width="100%"></td>
    <td align="center"><img src="show/test_bigjpg.png" alt="bigjpg 处理结果" width="100%"></td>
  </tr>
</table>

这组图片主要用于直观展示程序的工作方式，并不作为对所有图片都成立的统一质量基准。不同来源的图片可能需要不同模型、AI 修复强度、Tile 大小以及后处理参数。

## 这次更新了什么

这次更新不只是重新画了一套 UI，模型加载、推理流程与图像后处理也进行了重新设计。

### 全新的界面

- 使用 CustomTkinter 重新设计桌面 UI。
- 支持中文 / English 实时切换。
- 自动扫描 `models/` 目录中的模型。
- 新增原图 / 增强结果 A/B 对比视图，可以在同一画面中检查差异。
- 支持适应窗口、100%、200%、平移和缩放检查。
- 明确显示 CUDA / PyTorch 状态，不再在 CUDA 不可用时悄悄退回 CPU 推理。
- 模型加载或推理失败时直接显示错误，不再静默吞掉异常。

### 统一模型后端

bigjpg 现在使用 [Spandrel](https://github.com/chaiNNer-org/spandrel) 作为统一模型加载层。原来的 Real-ESRGAN 路线仍然保留，同时可以在同一个界面里尝试其它受支持的图像到图像模型。

目前内置识别的模型包括：

| 用途 | 模型文件 | 架构 / 取向 |
| --- | --- | --- |
| 动漫 | `RealESRGAN_x4plus_anime_6B.pth` | Real-ESRGAN，动漫图片 |
| 通用 | `RealESRGAN_x4plus.pth` | Real-ESRGAN，通用图片 |
| 自然 | `Real_HAT_GAN_SRx4.pth` | HAT，更偏高保真 real-world SR |
| 锐利 | `Real_HAT_GAN_SRx4_sharper.pth` | HAT，更偏感知质量与锐度 |
| 修复 | `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth` | SwinIR，real-world restoration |

HAT 和 SwinIR 是当前版本重点尝试的新路线。这样可以在同一套程序里比较 Transformer / Attention 类超分辨率模型与原来的 Real-ESRGAN，而不是把整个项目永久写死在一种网络结构上。

放入 `models/` 的其它 Spandrel 支持的 `.pth`、`.pt`、`.ckpt` 和 `.safetensors` 图像模型也会按文件名被自动发现。

### AI 修复强度

程序不再强制 100% 使用模型生成的结果，而是可以把模型恢复出的残差叠加到普通 Bicubic 放大基线上：

```text
输出 = Bicubic + 强度 × (AI 输出 - Bicubic)
```

如果某个 GAN 或超分模型出现“用力过猛”、线条过硬或产生额外细节，可以直接降低 AI 修复强度，而不是在后面继续叠加更多滤镜去补救。

### Tile 与 TTA

- 分块推理可以降低峰值显存占用，让笔记本 GPU 也能处理较大的图片。
- Tile Pad 为每个分块额外提供上下文，尽量减少接缝。
- TTA x8 现在会真正执行 8 种几何变换并对恢复结果进行平均；它会明显增加处理时间，因此更适合最终对比而不是频繁调参。

### 重新设计后处理

旧版本中，一些后处理与 GAN/超分模型叠加后容易显得过度处理，因此本次做了调整：

- 锐化改为更合理的 unsharp mask，不再使用可能整体抬高亮度的非归一化卷积核。
- Bloom 只处理提取出的高亮区域，不再把整张模糊图片重新叠加回去。
- 色温通过通道增益调整，而不是给整张图片覆盖一层橙色或蓝色色块。
- Windows 图片读写使用 `imdecode` / `imencode`，对中文和 Unicode 路径更友好。

## 模型

模型权重**不建议直接提交到 Git 仓库**。当前 `.gitignore` 已经忽略：

```text
models/*.pth
models/*.pt
models/*.ckpt
models/*.safetensors
```

本地使用时可以保持如下结构：

```text
models/
├── README.md
├── RealESRGAN_x4plus_anime_6B.pth
├── Real_HAT_GAN_SRx4.pth
└── 003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth
```

官方模型项目 / 下载页面：

- Real-ESRGAN：<https://github.com/xinntao/Real-ESRGAN/releases>
- HAT：<https://github.com/XPixelGroup/HAT>
- SwinIR：<https://github.com/JingyunLiang/SwinIR/releases>

请分别遵守模型权重及其上游项目的许可证与再分发要求。

## 安装

### 已验证环境

当前实际可工作的 Windows 环境完整记录在 [`environment.txt`](environment.txt)，用于重建项目的配置位于 [`environment.yml`](environment.yml)。

关键版本如下：

```text
Python        3.10.21
PyTorch       2.4.0+cu124
torchvision   0.19.0+cu124
NumPy         1.26.4
OpenCV        4.10.0.84
CustomTkinter 6.0.0
Spandrel      0.4.2
```

bigjpg 正常推理需要 CUDA 版 PyTorch。当前程序会把 CPU-only PyTorch 视为环境问题，而不是悄悄切换到 CPU 慢慢运行。

### 使用 Conda 创建环境

```bash
conda env create -f environment.yml
conda activate bigjpg
python main.py
```

如果 `bigjpg` 环境已经存在：

```bash
conda env update -n bigjpg -f environment.yml --prune
conda activate bigjpg
python main.py
```

Windows 下项目同时保留了 `setup_conda.bat`、`run.bat` 和 `run_conda.bat`，用于环境初始化和快速启动。

> 如果手动安装 CUDA 版 PyTorch，PyTorch 本身应使用官方 CUDA wheel 源。不要在同一条命令后面再追加第二个 `-i/--index-url` 覆盖它，否则 pip 可能再次安装 CPU-only PyTorch。

## 推荐起始参数

处理常见的网络动漫 / 插画图片时，可以先从比较保守的设置开始：

```text
效果预设：Balanced 或 Natural
AI 修复强度：60–80
放大倍率：4×
Tile Size：256–512
Tile Pad：16
TTA：调参阶段关闭，需要最终对比时再开启
Sharpen：先关闭或保持很低
Bloom：原图确实需要高光泛光时再打开
```

对于本身已经比较干净的图片，优先降低 AI 修复强度，而不是继续增加锐化。对于尺寸非常小、压缩或模糊严重的图片，可以提高修复强度，但也需要留意模型是否开始生成不存在的细节。

## 项目结构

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
│   └── <本地模型权重；Git 默认忽略>
├── show/
│   ├── show.png
│   ├── test.png
│   └── test_bigjpg.png
└── tests/
    ├── test_inference_tiling.py
    ├── test_processing.py
    └── test_tta.py
```

## 测试

核心图像处理、Tile 与 TTA 回归测试可以直接运行：

```bash
python -m unittest discover -s tests -v
```

## 演示素材与 AI 声明

`show/test.png` 中的插画为 AI 生成图片。`show/test_bigjpg.png` 是 bigjpg 对该图片处理后的结果，`show/show.png` 则是程序显示本次对比与参数设置时的界面截图。

这些图片仅用于展示软件功能和图像修复行为，不作为原创手绘作品进行展示或声明。

## License

项目使用仓库中的 MIT License。第三方库和模型权重仍分别遵循各自的许可证。

---

Made by [zerocheducat](https://github.com/zerocheducat)
