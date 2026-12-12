# -*- coding: utf-8 -*-
r"""源图预处理：把任意人像整理成 1024 左右、正面、亮度合适的 portrait.png。

离线一次执行，不参与实时链路。仅用 OpenCV，无云调用。
用法：
    python tools/prepare_source.py --input D:\img\my_avatar.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.settings import abs_path, load_settings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="原始人像图")
    ap.add_argument("--output", default=None)
    ap.add_argument("--size", type=int, default=1024)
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
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"[prep] 已输出 {dst} ({args.size}x{args.size})")
    print(f"[prep] 清晰度={cv2.Laplacian(gray, cv2.CV_64F).var():.1f} 平均亮度={gray.mean():.1f}")
    print("[prep] 下一步: 03_build_assets.bat / .sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
