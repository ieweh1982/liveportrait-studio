# -*- coding: utf-8 -*-
"""本地环境自检：不联网、不调用任何服务，只检查本机依赖与资产完整性。"""
from __future__ import annotations

import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lps.settings import abs_path, load_settings

OK, BAD, WARN = "[ OK ]", "[缺失]", "[提示]"


def check(label: str, cond: bool, hint: str = "", warn: bool = False):
    tag = OK if cond else (WARN if warn else BAD)
    print(f"{tag} {label}" + (f" -> {hint}" if hint and not cond else ""))


def main() -> int:
    cfg = load_settings()
    vendor = abs_path(cfg, "paths", "vendor_root")
    ckpt = vendor / "checkpoints"
    src = abs_path(cfg, "paths", "source_image")
    out = abs_path(cfg, "paths", "out_dir")
    is_win = platform.system().lower() == "windows"

    print("=== LivePortrait Studio 环境自检（全部本地） ===")
    print(f"系统: {platform.system()} {platform.release()} / Python {sys.version.split()[0]}")
    print(f"工程根: {ROOT}\n")

    check("Python 3.10（vendor 依赖钉死版本）", sys.version_info[:2] == (3, 10),
          "其它版本可能踩 numpy / gradio 兼容坑", warn=True)
    for mod in ["cv2", "numpy", "yaml", "omegaconf", "torch", "onnx", "pyvirtualcam"]:
        try:
            __import__(mod)
            check(f"Python 包 {mod}", True)
        except Exception:
            need = mod == "pyvirtualcam"
            check(f"Python 包 {mod}", False,
                  "可选，缺失时回退窗口输出" if need else "pip install -r requirements-studio.txt",
                  warn=need)
    try:
        import torch
        check("CUDA 可用", torch.cuda.is_available(), "仅 Windows + NVIDIA 显卡需要；macOS 走 ONNX 验证", warn=not is_win)
        if torch.cuda.is_available():
            print(f"       GPU: {torch.cuda.get_device_name(0)}, 显存 {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
    except Exception:
        pass

    check(f"vendor 工程 {vendor}", vendor.exists(), "运行 00_install.bat / .sh")
    check(f"checkpoints 目录", ckpt.exists() and any(ckpt.rglob("*.onnx")), "需下载本地模型权重")
    n_onnx = len(list(ckpt.rglob("*.onnx")))
    n_trt = len(list(ckpt.rglob("*.trt")))
    print(f"       onnx={n_onnx}, trt={n_trt}")
    check("TensorRT 引擎已转换（Windows 实时必需）", n_trt >= 6,
          "运行 01_build_engines.bat" if is_win else "macOS 无需此项", warn=not is_win)
    check(f"源图 {src}", src.exists(), "放入一张正面人像")
    check(f"预烘焙模板 {out / 'source_template.pt'}", (out / "source_template.pt").exists(),
          "运行 python tools/build_assets.py", warn=True)

    # 官方 mask_template.png 决定边缘融合精度；缺失会回退到硬编码椭圆 mask，
    # 这是"面具感"最常见的原因，必须在自检里暴露出来
    mask_cfg = abs_path(cfg, "paths", "mask_template")
    mask_vendor = vendor / "assets" / "mask_template.png"
    check("官方融合 mask 模板", mask_cfg.exists() or mask_vendor.exists(),
          f"缺失将回退椭圆 mask，边缘精度下降；请放到 {mask_cfg} 或 {mask_vendor}")

    # 配置自洽性：这些值不合法不会在启动时报错，只会静默影响画质
    comp = cfg.get("composite", {}) or {}
    occ = comp.get("occlusion", {}) or {}
    hot = cfg.get("hot_reload", {}) or {}
    print("\n-- 配置自洽性 --")
    check("soft_edge_width 在 0~40", 0 <= float(comp.get("soft_edge_width", 0)) <= 40,
          "过大将把整张脸变成半透明")
    check("relight 在 0~0.6", 0 <= float(comp.get("relight", 0)) <= 0.6,
          "过大将改变人物肤色")
    check("color_match 在 0~1", 0 <= float(comp.get("color_match", 0.18)) <= 1)
    check("occlusion.strength 在 0~1", 0 <= float(occ.get("strength", 0.85)) <= 1)
    check("occlusion.band_ratio 在 0.05~0.6",
          0.05 <= float(occ.get("band_ratio", 0.22)) <= 0.6,
          "过小检测不到遮挡，过大会把眼嘴误判")
    check("hot_reload.check_every >= 1", int(hot.get("check_every", 30)) >= 1)
    p = cfg.get("portrait", {}) or {}
    check("retargeting 开关与建议一致", bool(p.get("flag_eye_retargeting")) and
          bool(p.get("flag_lip_retargeting")),
          "关闭会弱化眨眼/唇形同步；源图异常时可关", warn=True)
    check("flag_pasteback 必须为 false", not bool(p.get("flag_pasteback", False)),
          "true 会把生成脸贴回源照片而不是摄像头画面")
    print(f"       flag_crop_driving_video={p.get('flag_crop_driving_video')} "
          f"(需按 docs/TUNING.md 做 A/B 实测校准)")

    try:
        import cv2
        for i in range(2):
            c = cv2.VideoCapture(i, cv2.CAP_DSHOW if is_win else 0)
            opened = c.isOpened()
            if opened:
                print(f"{OK} 摄像头 index={i}: {int(c.get(3))}x{int(c.get(4))}")
            c.release()
            if opened:
                break
        else:
            print(f"{BAD} 未找到可用摄像头")
    except Exception as e:
        print(f"{BAD} 摄像头检测失败: {e}")

    print("\n提示：OBS 需先启动一次「虚拟摄像头」，pyvirtualcam 才能找到设备；")
    print("      若不可用会自动回退到窗口输出，用 OBS「窗口捕获」同样可推流。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
