# 第三方组件与许可说明

本仓库**只分发本工程自写的胶水代码**（约 1400 行 Python + 脚本 + 文档）。
`vendor/`、模型权重、源人像、预烘焙资产均被 `.gitignore` 排除，不会进入 git 或 CI。
运行前由用户自行在本机下载/转换这些资产，全部推理在本地完成。

## 本仓库代码许可

**尚未指定 LICENSE。** 按惯例，未声明许可的公开仓库默认"保留所有权利"，
他人不得自由复制、修改或再分发。若打算开源分发，请自行添加 `LICENSE`
（MIT / Apache-2.0 等），并确认与下方第三方许可兼容。

## 外部工程（用户自行获取，不由本仓分发）

| 组件 | 用途 | 许可 |
|---|---|---|
| [warmshao/FasterLivePortrait](https://github.com/warmshao/FasterLivePortrait) | 提供 TensorRT/ONNX 推理管线、`crop_image` / `paste_back` / `stitching` 实现、`configs/*.yaml`、`assets/mask_template.png` | 以该仓库 LICENSE 为准 |
| [KwaiVGI/LivePortrait](https://github.com/KwaiVGI/LivePortrait) | FasterLivePortrait 的算法与预训练权重来源 | 以该仓库 LICENSE 与权重许可为准，注意是否有非商业限制 |
| InsightFace 系列检测器/关键点模型 | `face_analysis`、106 点 `landmark` | 以模型发布方许可为准，通常限研究用途 |

> 上面三项是**运行必需**的外部资产。商业直播使用前请逐一核对 upstream 的
> 许可条款，尤其是模型权重是否允许商业用途。本工程不对其合规性作任何保证。

## Python 运行依赖

| 依赖 | 引入方 | 许可 |
|---|---|---|
| PyTorch / torchvision | vendor requirements（CUDA 版由用户自行安装） | 以 PyTorch 项目为准 |
| TensorRT 8.x / CUDA / cuDNN | NVIDIA 官方安装包，不通过 pip 分发 | NVIDIA 软件许可协议 |
| onnxruntime-gpu / onnx | vendor requirements | 以 ONNX Runtime 项目为准 |
| omegaconf、insightface、scikit-image、tqdm、munch、colorama | vendor requirements | 各自 upstream |
| numpy、opencv-python、pyyaml、pyvirtualcam、pynvml | `requirements-studio.txt` | 各自 upstream |
| gfpgan（**可选**） | `tools/prepare_source.py --enhance gfpgan` | 以 GFPGAN 项目为准 |

## 其他

- 源人像与预烘焙资产 `out/source_template.pt` 属于使用者自有素材，本工程不做任何外传。
- 运行时不发起网络请求；安装脚本中的下载是一次性、可跳过（支持 U 盘离线拷贝）。
- 使用 AI 生成/虚拟形象进行直播时，请按所在平台要求标注 AI 生成内容。
