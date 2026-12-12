# -*- coding: utf-8 -*-
r"""源图预处理：把任意人像整理成 1024 左右、正面、亮度合适的 portrait.png。

离线一次执行，不参与实时链路，绝不联网下载模型。
用法：
    python tools/prepare_source.py --input D:\img\my_avatar.png
    python tools/prepare_source.py --input ... --enhance gfpgan --enhance-model E:\weights\GFPGANv1.4.pth

--enhance 选项：
    auto       （默认）本地装了 GFPGAN 且给了权重就用，否则退回无模型 USM 细节增强
    gfpgan     强制用本地 GFPGAN 权重做人脸细节修复（缺失依赖/权重会明确报错）
    cv         只用 OpenCV 非锐化掩模，无任何额外依赖
    none       关闭增强

注意：GFPGAN/CodeFormer 权重必须手动放到本地并通过 --enhance-model 指定，
本工具不会触发任何自动下载，符合"全本地"约束。CodeFormer 若要用，先把它的
推理封装成 codeformer 包可导入的模块，或改用 gfpgan 路径。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lps.settings import abs_path, load_settings


def usm_detail(img: np.ndarray, sigma: float = 1.2, amount: float = 0.35) -> np.ndarray:
    """无模型细节增强：非锐化掩模，只提亮高频，不改身份与五官几何。"""
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def gfpgan_enhance(img: np.ndarray, model: str | None) -> tuple[np.ndarray, str]:
    """用本地 GFPGAN 权重做人脸修复；任何缺失都明确报错，绝不联网下载。"""
    try:
        from gfpgan import GFPGANer
    except ImportError:
        raise RuntimeError("未安装 gfpgan；可执行 pip install gfpgan，或改用 --enhance cv")
    if not model or not Path(model).is_file():
        raise RuntimeError("GFPGAN 需要本地权重：--enhance-model E:\\weights\\GFPGANv1.4.pth（禁止自动下载）")
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        dev = "cpu"
    restorer = GFPGANer(
        model_path=model, version="1.4", arch="clean", channel_multiplier=2,
        bg_upsampler=None, device=dev,
    )
    _crop, _restored, out = restorer.enhance(
        img, has_aligned=False, only_center_face=False, paste_back=True, weight=0.5,
    )
    if out is None:
        raise RuntimeError("GFPGAN 未返回结果（可能未检测到人脸）")
    return cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA), "gfpgan"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="原始人像图")
    ap.add_argument("--output", default=None)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--enhance", choices=["auto", "gfpgan", "cv", "none"], default="auto")
    ap.add_argument("--enhance-model", default=None, help="GFPGAN 本地权重绝对路径")
    args = ap.parse_args()

    src = Path(args.input).expanduser().resolve()
    if not src.exists():
        print(f"[prep] 找不到输入图: {src}")
        return 2
    cfg = load_settings()
    dst = Path(args.output).resolve() if args.output else abs_path(cfg, "paths", "source_image")
    dst.parent.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if img is None:
        print("[prep] 图片读取失败")
        return 3
    h, w = img.shape[:2]

    # 用简单的人脸检测做居中裁剪；检测不到就只做等比缩放与中心方裁
    face = None
    try:
        cas = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        det = cas.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        if len(det):
            face = max(det, key=lambda r: r[2] * r[3])
    except Exception:
        pass

    if face is not None:
        x, y, fw, fh = face
        cx, cy = x + fw / 2, y + fh / 2
        side = int(max(fw, fh) * 3.4)          # 人脸占画面高度约 30%
        side = min(side, min(h, w))
        x0 = int(np.clip(cx - side / 2, 0, w - side))
        y0 = int(np.clip(cy - side / 2, 0, h - side))
        img = img[y0:y0 + side, x0:x0 + side]
        print(f"[prep] 检测到人脸 ({x},{y},{fw},{fh})，已按人脸居中裁剪")
    else:
        side = min(h, w)
        img = img[(h - side) // 2:(h + side) // 2, (w - side) // 2:(w + side) // 2]
        print("[prep] 未检测到人脸，使用中心方裁；建议人工确认构图")

    img = cv2.resize(img, (args.size, args.size), interpolation=cv2.INTER_LANCZOS4 if img.shape[0] < args.size else cv2.INTER_AREA)

    # 轻度自动亮度/对比度归一，避免源图与直播现场光差过大
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(l)
    img = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    # 细节增强（离线一次，不占实时链路显存）
    used = "none"
    try:
        if args.enhance == "gfpgan":
            img, used = gfpgan_enhance(img, args.enhance_model)
        elif args.enhance == "cv":
            img, used = usm_detail(img), "cv-usm"
        elif args.enhance == "auto":
            if args.enhance_model and Path(args.enhance_model).is_file():
                img, used = gfpgan_enhance(img, args.enhance_model)
            else:
                img, used = usm_detail(img), "cv-usm"
                print("[prep] 未提供本地 GFPGAN 权重，使用无模型 USM 细节增强")
    except Exception as e:
        if args.enhance == "gfpgan":
            print(f"[prep] 增强失败: {e}")
            return 4
        print(f"[prep] GFPGAN 不可用({e})，退回 USM")
        img, used = usm_detail(img), "cv-usm"

    cv2.imwrite(str(dst), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"[prep] 已输出 {dst} ({args.size}x{args.size})  增强={used}")
    print(f"[prep] 清晰度={cv2.Laplacian(gray, cv2.CV_64F).var():.1f} 平均亮度={gray.mean():.1f}")
    print("[prep] 下一步: 03_build_assets.bat / .sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
