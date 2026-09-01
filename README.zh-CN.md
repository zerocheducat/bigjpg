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

> **演示图片声明：** 上图使用的插画由 AI 生成，仅用于展示 bigjpg 的实际处理流程。  
> 原图分辨率为 **864×1184**，处理后为 **3456×4736**。

## 重新认识 bigjpg

bigjpg 最开始解决的是一个很简单、也很常见的问题：从网络上收集到的动漫和插画图片，往往尺寸不够大，经历过多次压缩，或者看起来就是有些糊。

旧版已经可以把这些图片变得更清晰，但它也有一个很明显的问题——有时候会“用力过猛”。线条被强化得太硬，高光被继续放大，细节看起来更锐利，却不一定更自然；与此同时，旧界面也不太方便认真观察处理前后到底发生了什么。

这次更新基本重新做了一遍 bigjpg。

新的界面、重新整理的图像处理流程、可以控制的 AI 修复强度、分块 GPU 推理、真正工作的 TTA，以及统一的模型加载后端，都围绕同一个目标展开：

**不再只是想办法把图片弄得更锐，而是尽量在清晰度、细节和原图观感之间找到一个更可控的平衡。**

## 这次真正改变了什么

### 一个更适合“看图”的新界面

这次 UI 并不是简单换了一套颜色，而是围绕图片修复本身重新设计。

现在可以直接在同一个视图里拖动比较原图与增强结果，并提供：

- 中文 / English 实时切换
- 原图 / 增强结果 A/B 对比
- 适应窗口、100%、200%、缩放和平移
- 自动发现本地模型
- 明确显示 CUDA / PyTorch 状态
- 模型加载和推理错误直接显示，不再静默失败

对于动漫图片来说，这种对比其实很重要。

有些结果整体看起来“哇，好清楚”，但放到 100% 后才会发现头发边缘、眼睛、渐变区域或者小纹理已经被模型改得过头。新的 Viewer 就是为了更容易发现这些变化。

### AI 修复不再只有 0% 和 100%

这次加入了一个我认为非常重要的参数：**AI 修复强度**。

模型输出不再必须完整覆盖普通放大结果，而是可以把 AI 恢复出来的残差按比例叠加到 Bicubic 基线上：

```text
输出 = Bicubic + 强度 × (AI 输出 - Bicubic)
```

它最大的意义不是“多一个滑块”，而是给模型加了一层真正可控的刹车。

当 GAN 或超分模型把线条画得太硬、凭空补出一些纹理，或者让图片产生明显的 AI 感时，可以直接降低修复强度，而不是继续在后面叠滤镜补救。

对于本身质量已经不算差的网络图片，中等强度往往比 100% 模型输出更自然。

### 从 Real-ESRGAN 走向更多模型

原来的 bigjpg 主要围绕 Real-ESRGAN 工作。这条路线仍然保留，尤其是针对动漫图片的模型依旧很好用。

但现在 bigjpg 使用 [Spandrel](https://github.com/chaiNNer-org/spandrel) 作为统一模型后端，因此可以在同一个界面里继续尝试不同的图像修复路线。

目前重点包括：

| 模型路线 | 更适合尝试的方向 |
| --- | --- |
| **Real-ESRGAN** | 速度快、成熟，动漫图片上依然很实用 |
| **HAT** | 更强调结构与保真度的 Attention / Transformer 路线 |
| **SwinIR** | 面向真实退化、压缩图片的 Transformer 修复路线 |

当前已经识别 / 测试的模型包括：

- `RealESRGAN_x4plus_anime_6B.pth`
- `RealESRGAN_x4plus.pth`
- `Real_HAT_GAN_SRx4.pth`
- `Real_HAT_GAN_SRx4_sharper.pth`
- `003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth`

模型项目及下载地址：

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/releases)
- [HAT](https://github.com/XPixelGroup/HAT)
- [SwinIR](https://github.com/JingyunLiang/SwinIR/releases)

这里并不是想证明 Transformer 一定比卷积网络好。

不同图片的问题并不相同。某些图片适合 Real-ESRGAN，某些图片可能更适合 HAT 或 SwinIR。bigjpg 现在更希望成为一个统一的修复入口，让这些模型可以在同一套工作流里真正比较。

### 8GB 显存的笔记本也能处理大图

高倍率超分本身就非常吃显存，HAT、SwinIR 这类模型在大图上尤其明显。

因此 bigjpg 支持可调 Tile Size 和 Tile Pad，把图片分块送入 GPU，在控制显存占用的同时尽量减少分块接缝。

TTA x8 也已经真正接入推理流程：程序会对 8 种几何变换分别处理，再把结果还原并平均。

它会明显变慢，但在确定最终输出之前，可以作为一个额外的质量选项。

### 后处理也收敛了一点

旧版部分后处理会和超分模型的“锐化倾向”互相叠加，最后就容易出现那种很典型的——确实清楚了，但清楚得有点过头。

所以这次也重新做了几项处理：

- 锐化改成更合理的 Unsharp Mask
- Bloom 只作用于提取出的高亮区域
- 色温改成通道增益，不再给整张图片盖颜色
- Windows 图片读写支持中文和其它 Unicode 路径

## 实际效果

README 顶部的截图就是当前 bigjpg 的真实界面，演示参数如下：

| 参数 | 设置 |
| --- | --- |
| 模型 | `RealESRGAN_x4plus_anime_6B.pth` |
| 效果预设 | Balanced |
| AI 修复强度 | 78 |
| 放大倍率 | 4× |
| Tile Size | 512 |
| Tile Pad | 16 |
| TTA | x8 开启 |
| 原图 | 864×1184 |
| 输出 | 3456×4736 |

<table>
  <tr>
    <th width="50%">原图</th>
    <th width="50%">bigjpg 处理结果</th>
  </tr>
  <tr>
    <td align="center"><img src="show/test.png" alt="AI 生成的演示原图" width="100%"></td>
    <td align="center"><img src="show/test_bigjpg.png" alt="bigjpg 处理结果" width="100%"></td>
  </tr>
</table>

演示图片由 AI 生成，只用于展示软件处理效果，不作为原创手绘作品进行展示或声明。

## 安装

bigjpg 目前主要在 Windows + NVIDIA GPU 环境下开发和测试。

已经验证的环境：

```text
Python        3.10.21
PyTorch       2.4.0+cu124
torchvision   0.19.0+cu124
NumPy         1.26.4
OpenCV        4.10.0.84
CustomTkinter 6.0.0
Spandrel      0.4.2
```

完整工作环境记录在 [`environment.txt`](environment.txt)，用于重新创建环境的配置在 [`environment.yml`](environment.yml)。

### Conda

```bash
conda env create -f environment.yml
conda activate bigjpg
python main.py
```

Windows 下也可以直接使用：

```text
setup_conda.bat   # 创建 / 修复环境
run.bat           # 启动 bigjpg
run_conda.bat     # 兼容启动入口
```

正常推理需要 CUDA 版 PyTorch。

如果当前环境只有 CPU 版 PyTorch，bigjpg 会直接提示环境错误，而不是悄悄切换到 CPU 然后慢慢跑。

## 可以从这里开始

对于常见的网络动漫 / 插画图片，可以先试：

```text
效果预设：Balanced 或 Natural
AI 修复强度：60–80
放大倍率：4×
Tile Size：256–512
Tile Pad：16
TTA：调试时关闭
Sharpen：低或关闭
Bloom：默认关闭
```

没有一套参数适合所有图片。

原图本身比较干净时，可以先降低 AI 修复强度；图片尺寸很小、压缩严重或者已经明显模糊时，再尝试更强的恢复。

## 测试

核心图像处理、Tile 和 TTA 回归测试：

```bash
python -m unittest discover -s tests -v
```

## License

bigjpg 使用仓库中的 MIT License。

第三方库和模型权重仍分别遵循各自的许可证。

---

Made by [zerocheducat](https://github.com/zerocheducat)
