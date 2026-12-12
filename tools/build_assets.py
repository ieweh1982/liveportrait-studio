# -*- coding: utf-8 -*-
"""离线烘焙源图资产：把一次性的检测结果/身份特征/几何模板存盘，运行时直接加载。

用法：
    python tools/build_assets.py --source assets/source/portrait.png
产出：
    out/source_template.pt   源图特征模板（src_imgs / src_infos / 裁剪几何）
    out/source_aligned_512.png  对齐后的人脸裁剪，用于人工检查质量
    out/source_qc.txt         源图质量报告（清晰度/亮度/人脸占比）
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.settings import abs_path, load_settings, resolve_backend


def qc_report(img_bgr: np.ndarray, pts: np.ndarray, out_dir: Path) -> str:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean())
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    face_h = float(y1 - y0)
    h, w = img_bgr.shape[:2]
    ratio = face_h / h
    msgs = [
        f"源图尺寸: {w}x{h}",
        f"人脸框: ({x0:.0f},{y0:.0f})-({x1:.0f},{y1:.0f}), 高度 {face_h:.0f}px",
        f"人脸占画面高度: {ratio * 100:.1f}%",
        f"清晰度(Laplacian方差): {sharp:.1f} " + ("OK" if sharp > 100 else "偏低，建议换更清晰的源图"),
        f"平均亮度: {mean:.1f} " + ("OK" if 60 < mean < 210 else "过暗/过曝，建议调整"),
        f"关键点数: {len(pts)}",
    ]
    if 0.25 < ratio < 0.85:
        msgs.append("构图: OK（正面人像占比合适）")
    else:
        msgs.append("构图: 建议裁成半身正面照，让人脸占画面 30%~70%")
    txt = "\n".join(msgs)
    (out_dir / "source_qc.txt").write_text(txt + "\n", encoding="utf-8")
    return txt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", default=None)
    ap.add_argument("--backend", default=None, choices=["trt", "onnx"])
    args = ap.parse_args()

    cfg = load_settings(args.config)
    vendor = abs_path(cfg, "paths", "vendor_root")
    out_dir = abs_path(cfg, "paths", "out_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(args.source).resolve() if args.source else abs_path(cfg, "paths", "source_image")
    if not vendor.exists() or not src.exists():
        print(f"[assets] 缺少 vendor={vendor.exists()} 或源图={src.exists()}")
        return 2
    backend = args.backend or resolve_backend(cfg, vendor)

    cwd = os.getcwd()
    sys.path.insert(0, str(vendor))
    os.chdir(vendor)
    from omegaconf import OmegaConf
    from src.pipelines.faster_live_portrait_pipeline import FasterLivePortraitPipeline

    cfg_name = cfg["paths"]["trt_cfg"] if backend == "trt" else cfg["paths"]["onnx_cfg"]
    infer = OmegaConf.load(cfg_name)
    pipe = FasterLivePortraitPipeline(cfg=infer, is_animal=False)
    p = dict(cfg.get("portrait", {}))
    crop = p.pop("crop", {})
    pipe.update_cfg(p)
    pipe.update_cfg(crop)

    if not pipe.prepare_source(str(src), realtime=True):
        print(f"[assets] 源图未检测到人脸: {src}")
        os.chdir(cwd)
        return 3

    import torch
    payload = {
        "source_path": str(src),
        "backend": backend,
        "src_imgs": pipe.src_imgs,
        "src_infos": pipe.src_infos,
        "src_lmk": pipe.src_infos[0][1],
        "crop_dsize": int(infer.crop_params.src_dsize),
        "src_scale": float(infer.crop_params.src_scale),
    }
    dest = out_dir / "source_template.pt"
    torch.save(payload, dest)
    aligned = cv2.cvtColor(pipe.src_imgs[0], cv2.COLOR_RGB2BGR)
    face_rgb = cv2.resize(aligned, (512, 512), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_dir / "source_aligned_512.png"), face_rgb)

    img_bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    try:
        faces = pipe.model_dict["face_analysis"].predict(img_bgr)
        pts = np.asarray(faces[0], np.float32)
        print(qc_report(img_bgr, pts, out_dir))
    except Exception as e:
        print(f"[assets] QC 跳过: {e}")

    os.chdir(cwd)
    print(f"[assets] 已烘焙 -> {dest}")
    print("[assets] 运行时会自动加载该模板，跳过 prepare_source，每帧省去一次人脸检测+外观编码。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
