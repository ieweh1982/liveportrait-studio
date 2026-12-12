# 故障排查

先跑 `99_verify.bat` / `bash 99_verify.sh`，它会列出缺失的依赖、权重、引擎与摄像头。

## 安装期

| 现象 | 原因 / 处理 |
|---|---|
| `git clone` 失败、HuggingFace 下载失败 | 网络限制。手动把 `FasterLivePortrait` 源码与 `checkpoints` 拷到 `vendor/FasterLivePortrait/` 下，不需要联网也能跑全部功能 |
| `pip install` 报 numpy 冲突 | vendor 依赖钉死 numpy 1.26.4；不要升级到 numpy 2.x，安装脚本已用 `numpy<2` 约束 |
| `01_build_engines.bat` 转换失败 | 只支持 TensorRT **8.x**；确认 `TENSORRT_HOME`、CUDA 12.2、cuDNN 8.9.7，以及 grid_sample3d 插件 .so/.dll 路径 |
| `.trt` 数量 < 6 | 转换未完成。检查 `scripts/all_onnx2trt.bat` 输出，逐个转换 |
| 路径含中文/空格 | 整合包会在加载模型时失败，工程放在 `E:\LivePortraitStudio` 这类纯 ASCII 路径 |

## 启动期

| 现象 | 处理 |
|---|---|
| `源图未检测到人脸` | 换正面、无遮挡、光线均匀的图；看 `out/source_qc.txt` |
| `找不到推理配置` | 先跑 `00_install` |
| `ModuleNotFoundError: No module named 'src.pipelines'` | 本工程包与 vendor 的 `src` 包撞名。本工程用 `lps/`，不要把它改回 `src/`；跑一次 `python -m unittest discover -s tests -v` 可验证 |
| 画面完全没换脸，但程序不报错、一直打印 degraded | 关键点链路异常或模型推理连续失败。看控制台的 `[studio][WARN] pipeline 连续失败 N 帧`；确认 `checkpoints` 完整、`landmark` 模型已加载 |
| `虚拟摄像头不可用` | 在 OBS 里点一次「启动虚拟摄像头」再关闭；或改用 `--mode window` + OBS 窗口捕获 |
| `打不开摄像头` | 试 `--camera 1`；Windows 上检查摄像头隐私权限、是否被其它软件独占 |
| macOS 上很慢 | 正常，Mac 无 NVIDIA GPU，ONNX CPU 只用于验证链路；实时直播在 Windows 跑 |

## 画质 / 稳定性

| 现象 | 处理 |
|---|---|
| 边缘有一圈"面具感" | `composite.color_match` 提到 0.25；`feather_strength` 降到 0.8；`soft_edge_width` 设 8；检查 `dilate_mask` 与官方 `mask_template.png` 是否存在 |
| 脸和脖子色差 | 开 `gamma_match`，提高 `color_match`；侧光环境加 `relight=0.2`；改善真人侧补光 |
| 生成脸糊在手上/眼镜上 | `composite.occlusion.strength` 提到 1.0、`band_ratio` 提到 0.28 |
| 脸边缘出现闪烁缺口 | 遮挡检测误判：`occlusion.strength` 调低、`min_area_ratio` 调大，或临时 `enable: false` 排除干扰 |
| 改了 yaml 没生效 | `composite.*` / `temporal.*` 才会热重载，且最多等 `check_every` 帧；`portrait.*`、`backend`、`paths` 需重启 |
| 眨眼/嘴型不自然 | 关 `portrait.flag_eye_retargeting` / `flag_lip_retargeting` 后重启对比；源图闭眼或夸张嘴型时会放大问题 |
| 低头抬头时闪 | 提高 `temporal.flow_blend`（0.25）、降低 `one_euro_beta`（0.008）；确认源图第一帧是中性表情 |
| 动作延迟/发糊 | 反向调上面的参数；`temporal.flow_blend=0` 可省 3–5ms |
| 侧脸/手挡脸穿帮 | 降低 `max_pose_deg`，让降级策略接管；不要强行提高阈值 |
| 生成脸偏大/偏小 | `composite.scale_adjust`，见 TUNING.md |
| 帧率低于 15 | 确认 `backend=trt`；摄像头降 720p；关掉其它 GPU 程序；检查 `logs/metrics_*.jsonl` 看瓶颈在 latency 还是 vram |
| 显存接近 8GB | 关掉 OBS 预览、浏览器硬件加速；`output` 分辨率与 `capture` 保持一致避免额外 resize |

## 日志

`logs/metrics_*.jsonl` 每 30 帧记录一条：`latency_ms`（推理+合成链路耗时）、`chain_fps`（链路理论上限）、`wall_fps`（真实出帧率，含虚拟摄像头节流）、`vram_mb`、`degraded`。`latency_ms` 不该随 `output.fps` 改变；若 `wall_fps` 明显低于 `chain_fps`，瓶颈在虚拟摄像头节流或 OBS 编码，而不是模型。
