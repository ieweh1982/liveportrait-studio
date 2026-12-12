# LivePortrait Studio

单张人像 + 普通摄像头 → 实时替换脸部、保留真人身体/手/背景的全本地直播引擎。

**全本地**：运行时不联网、不调用任何云 API、不上传任何画面。安装期只是把开源代码与模型权重一次性下载/拷贝到本机（也可用 U 盘离线拷贝，不需要网络）。

---

## 0. 目录说明

本工程在当前 Mac 工作区的路径是

```
/Users/hewei/WorkBuddy/2026-12-12-19-31-41/E/LivePortraitStudio
```

`E/` 就是 **Windows E 盘的映射目录**。到 Windows 上把 `LivePortraitStudio` 整个文件夹复制到 `E:\LivePortraitStudio` 即可，路径不要有中文和空格。

```
LivePortraitStudio/
├── 00_install.bat / .sh       安装（依赖 + vendor + 本地权重）
├── 01_build_engines.bat        Windows 转换 TensorRT 引擎
├── 02_start_live.bat / .sh     启动
├── 03_build_assets.bat / .sh   离线烘焙源图资产（减少运行时运算）
├── 04_prepare_source.bat / .sh 源图整理成 1024 标准人像
├── 99_verify.bat / .sh         环境自检
├── config/studio.yaml         全部可调参数（支持热重载）
├── live_studio.py              主程序
├── tests/                      回归测试（无需 GPU/网络，装 numpy/cv2 后跑更多项）
├── .github/workflows/tests.yml CI：push / PR 自动跑 unittest
├── THIRD_PARTY_NOTICES.md      第三方组件与许可说明
├── lps/                        本工程自身的包（不能叫 src，会与 vendor 的 src 包冲突）
│   ├── portrait_adapter.py    FasterLivePortrait 官方 API 适配 + 预烘焙模板加载
│   ├── compositor.py           把生成脸贴回【摄像头真实画面】
│   ├── occlusion.py           遮挡感知融合 / 软边 matting / 局部重光照（纯 CPU）
│   ├── temporal.py             One-Euro 滤波 / 光流稳定 / 降级回退
│   ├── virtual_camera.py       虚拟摄像头输出（失败回退窗口捕获）
│   └── telemetry.py            帧率/延迟/显存本地统计
├── tools/
│   ├── prepare_source.py      源图裁剪/亮度归一
│   ├── build_assets.py        源图资产烘焙 + 质量报告
│   ├── check_env.py           自检
│   └── benchmark.py           固定帧数压测
├── assets/source/portrait.png 你的源人像（放这里）
├── out/                        烘焙模板与质量报告
├── logs/                       本地指标日志
└── docs/TUNING.md, docs/TROUBLESHOOTING.md
```

---

## 1. 三个关键工程决策

### (1) 不用官方 paste_back
FasterLivePortrait 的 `paste_back` 是把生成脸贴回**源照片**（`I_p_pstbk = torch.from_numpy(img_src)`），那样你会得到"AI 照片在动"，而不是"直播间里的人换了一张脸"。

本工程把 `flag_pasteback` 关掉，只取 `out_crop`（512×512 生成脸），然后**复用官方 `landmark.predict` 每帧输出的 106 点、重新计算 `M_c2o`、重新生成融合 mask**，用 vendor 自带的 `crop_image / prepare_paste_back / paste_back` 贴回真人画面。这样头发、手、肩膀、沙发背景全部是真实直播画面，且驱动几何与贴回几何严格一致（每帧只检测一次人脸）。

### (2) 源图资源全部离线预烘焙
`prepare_source()` 里的人脸检测、外观特征提取 `f_s`、源关键点 `x_s`、唇形模板只和源图有关，每帧重算纯属浪费。`03_build_assets` 把它们存成 `out/source_template.pt`，运行时直接加载，每帧省掉一次人脸检测 + 一次外观编码器推理。

### (3) 稳定性不靠堆模型，靠时序层 + 融合层
- 106 点做 One-Euro 滤波（低延迟、静止不漂移）
- 光流把上一帧 warp 到当前帧，只在脸部 mask 内做 20% 混合，压掉逐帧闪烁
- 检测丢失 / 关键点跳变 / 偏转角超限 → **冻结上一帧合成脸**（不露真人），持续丢失才缓慢回退并告警
- 姿态降级读官方 `dri_motion_info` 的 pitch/yaw/roll，低头抬头也纳入判定
- 只做一次人脸检测：复用官方 `landmark.predict` 的 106 点，驱动几何与贴回几何完全一致
- LAB 色彩 + gamma 匹配 + 可选局部低频重光照，消除"脸和脖子色差"
- 可选软边 matting 与遮挡感知融合（纯 CPU/OpenCV，**零显存增量**）：识别跨过脸部边界的手/眼镜/头发并压低该处融合权重，眼睛眉毛嘴巴的中心区被显式保护，不会被误判挖空
- `flag_eye_retargeting` / `flag_lip_retargeting` 默认开，眨眼与唇形同步

---

## 2. Windows 上落地（3060 Ti 8GB）

前置：Python 3.10、git、CUDA 12.2 + cuDNN 8.9.7、TensorRT **8.x**（不要 10+）、OBS 26+。

```bat
cd /d E:\LivePortraitStudio
00_install.bat
set TENSORRT_HOME=C:\path\to\TensorRT-8.6.1.6
01_build_engines.bat
04_prepare_source.bat "D:\img\my_avatar.png"   :: 生成 assets\source\portrait.png
03_build_assets.bat
99_verify.bat
02_start_live.bat
```

首次运行前，在 OBS 里点一次「启动虚拟摄像头」再关闭，让系统注册虚拟摄像头设备。之后 OBS 添加「视频采集设备 → OBS Virtual Camera」即可推流。

常用参数：

```bat
02_start_live.bat --mode window          :: 不用虚拟摄像头，用 OBS 窗口捕获
02_start_live.bat --source E:\img\a.png :: 换源图（需重新烘焙）
02_start_live.bat --camera 1             :: 换摄像头
.venv\Scripts\python.exe tools\benchmark.py --frames 300
```

### 3060 Ti 8GB 预期
| 项 | 预期 |
|---|---|
| 显存峰值 | 3–4 GB（FP16 权重约 261MB + 激活 + ONNX 池） |
| 帧率 | TensorRT 20–30 FPS；ONNX 12–18 FPS |
| 端到端延迟 | 40–80 ms |
| 源图分辨率 | 1024×1024 输入，内部裁成 512×512 |
| 生成脸 | 512×512，高于参考截图里约 300px 的脸部区域 |

---

## 3. macOS 上做功能验证

Mac（Apple Silicon）没有 NVIDIA 显卡，无法跑 TensorRT，这里只用来**验证链路与参数**，不是直播生产环境。

```bash
cd E/LivePortraitStudio
bash 00_install.sh
# 把源图放到 assets/source/portrait.png
bash 03_build_assets.sh
bash 99_verify.sh
bash 02_start_live.sh
```

`config/studio.yaml` 里 `backend: auto` 会自动选：Windows 且引擎齐全 → `trt`；否则 → `onnx`。

如果本机网络不通导致 `git clone` / 权重下载失败，脚本会给出提示，**手动把 `FasterLivePortrait` 与 `checkpoints` 拷到对应目录**即可，全部功能仍然是本地的。

---

## 4. 源图要求（决定还原度上限）

- AI 生成或自有，**正面、中性表情、光线均匀**
- 1024×1024 左右，人脸占画面高度 30%–70%
- 无刘海/眼镜/手遮挡，眼神光自然
- 先跑 `03_build_assets`，看 `out/source_qc.txt` 的清晰度与构图评分，再看 `out/source_aligned_512.png` 人工确认

参考截图是 720p 级直播画面、脸部约 300px；我们生成 512×512 的脸，纹理余量是够的。**真正决定"像不像贴图"的是几何一致性、时序稳定和光照匹配，不是单纯堆分辨率** —— 这三件事分别由 `compositor.py`、`temporal.py` 和 `_color_transfer()` 负责。

---

## 5. 回归测试

`99_verify.bat / .sh` 已内置，也可单独跑（不需要 GPU、不需要 vendor、不需要网络）：

```bash
.venv/bin/python -m unittest discover -s tests -v      # Windows 用 .venv\Scripts\python.exe
```

结构测试覆盖：包命名冲突、`from src.` 引用白名单、全部 Python 编译、`.bat` CRLF / `.sh` LF、关键文件与配置项存在性。装了 numpy + opencv + pyyaml 后还会跑时序滤波、姿态解析、降级冻结、遮挡/软边/重光照、热重载等数学测试。CI 在每次 push / PR 上自动执行同一套。

---

## 6. 调参入口

全部在 `config/studio.yaml`。**`composite.*` 与 `temporal.*` 支持热重载**：直播中直接编辑保存，最多 `hot_reload.check_every` 帧后生效，无需重启；`backend` / `paths` / `portrait.*` 仍需重启。

| 想解决什么 | 改哪里 |
|---|---|
| 脸大小不对 | `composite.scale_adjust` |
| 脸位置偏移 | `composite.offset_x / offset_y` |
| 边缘接缝明显 | `composite.feather_strength`、`dilate_mask`、`soft_edge_width`(6–14) |
| 脸色和脖子不一致 | `composite.color_match`（0.1–0.35）、`relight`（0.2） |
| 手/眼镜挡脸时糊在遮挡物上 | `composite.occlusion.strength` ↑、`band_ratio` ↑；误判则 ↓ |
| 眨眼/唇形不同步 | `portrait.flag_eye_retargeting` / `flag_lip_retargeting`（需重启） |
| 低头时抖 | `temporal.one_euro_beta` ↑、`flow_blend` ↑ |
| 动作跟不上、发糊 | `one_euro_beta` ↓、`flow_blend` ↓ |
| 帧率不够 | `capture` 降 720p；`backend` 保持 `trt`；不要开 INT8 |
| 侧脸穿帮 | `temporal.max_pose_deg` 调小，走降级 |

详见 `docs/TUNING.md` 与 `docs/TROUBLESHOOTING.md`。

---

## 7. 音频链路与 OBS 同步

**本引擎只处理视频，不碰音频。** OBS 里把麦克风作为独立的「音频输入采集」添加即可，
声音不经过任何 AI 环节，因此不存在变声、音画重采样或额外延迟。

- 口型由摄像头帧实时驱动，与麦克风采集的是同一个人、同一时刻的动作，天然同步；
  若出现音画不同步，在 OBS 的「音频高级设置 → 音频同步偏移」里调，而不是改本引擎。
- OBS 中添加「视频采集设备 → OBS Virtual Camera」后，把它的分辨率设为
  `output.width/height`、帧率设为 `output.fps`，避免采集端再缩放引入延迟。
- 使用 `--mode window` 时改为「窗口捕获」，音频配置不变。
- 若用了 OBS 的降噪/压缩滤镜，滤镜延迟通常 < 20ms，可忽略；端到端视频延迟以
  `logs/metrics_*.jsonl` 的 `latency_ms` 为准（不含虚拟摄像头输出节流）。
