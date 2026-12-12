# -*- coding: utf-8 -*-
"""LivePortrait Studio - 全本地实时直播换脸主程序。

链路：摄像头 -> 106/478 关键点 -> 时序滤波 -> LivePortrait 生成 512 脸
     -> 重新计算摄像头帧几何 -> 贴回真人画面 -> 色彩/光流稳定 -> 虚拟摄像头 -> OBS
运行时不访问网络、不调用任何云 API。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.compositor import LiveCompositor
from src.portrait_adapter import PortraitAdapter
from src.settings import ROOT, IS_WINDOWS, abs_path, load_settings, resolve_backend
from src.telemetry import Telemetry
from src.temporal import TemporalStabilizer
from src.virtual_camera import OutputSink


def main() -> int:
    ap = argparse.ArgumentParser(description="LivePortrait Studio (fully local)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", default=None, help="源人像图路径")
    ap.add_argument("--backend", default=None, choices=["trt", "onnx"])
    ap.add_argument("--mode", default=None, choices=["virtualcam", "window"])
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=10, help="起始校准帧数，请保持中性表情")
    ap.add_argument("--max-frames", type=int, default=0, help=">0 时用于压测，跑满自动退出")
    ap.add_argument("--rebuild-assets", action="store_true", help="忽略已烘焙模板，强制在线 prepare_source")
    args = ap.parse_args()

    cfg = load_settings(args.config)
    vendor = abs_path(cfg, "paths", "vendor_root")
    source = Path(args.source).resolve() if args.source else abs_path(cfg, "paths", "source_image")
    mask = abs_path(cfg, "paths", "mask_template")
    log_dir = abs_path(cfg, "paths", "log_dir")
    if not vendor.exists():
        print(f"[studio] 缺少 vendor 工程: {vendor}\n请先运行 00_install.bat (Windows) 或 00_install.sh (macOS)。")
        return 2
    if not mask.exists():
        mask = vendor / "assets" / "mask_template.png"
    backend = args.backend or resolve_backend(cfg, vendor)
    if args.mode:
        cfg["output"]["mode"] = args.mode

    print(f"[studio] root={ROOT}\n[studio] vendor={vendor}\n[studio] source={source}", flush=True)
    try:
        adapter = PortraitAdapter(
            cfg, ROOT, vendor, backend, source,
            template_path=abs_path(cfg, "paths", "out_dir") / "source_template.pt",
            rebuild_assets=args.rebuild_assets,
        )
    except Exception as e:
        print(f"[studio] 初始化失败: {e}")
        return 3

    compositor = LiveCompositor(cfg, vendor, mask)
    stabilizer = TemporalStabilizer(cfg)
    telemetry = Telemetry(cfg, log_dir)
    sink = OutputSink(cfg)

    cap_c = cfg["capture"]
    idx = args.camera if args.camera is not None else int(cap_c.get("camera_index", 0))
    cap = cv2.CAP_DSHOW if IS_WINDOWS else 0
    vcap = cv2.VideoCapture(idx, cap)
    if not vcap.isOpened():
        vcap = cv2.VideoCapture(idx)
    if not vcap.isOpened():
        print(f"[studio] 打不开摄像头 index={idx}")
        adapter.restore_cwd()
        return 4
    vcap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cap_c.get("width", 1280)))
    vcap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cap_c.get("height", 720)))
    vcap.set(cv2.CAP_PROP_FPS, int(cap_c.get("target_fps", 30)))
    print(f"[studio] 摄像头 {int(vcap.get(3))}x{int(vcap.get(4))} | backend={backend}", flush=True)
    print(f"[studio] 前 {args.warmup} 帧为校准，请保持中性表情、正视镜头；按 q 退出。", flush=True)

    frames, degraded_count = 0, 0
    try:
        while True:
            ok, frame = vcap.read()
            if not ok:
                break
            t0 = time.time()
            if frames < args.warmup:
                adapter.run(frame)
                frames += 1
                stabilizer.mark_ok()
                continue

            pts = compositor.detect(frame, adapter)
            degraded = pts is None
            mask_out = None
            out = frame
            if pts is not None:
                pts_s, bad = stabilizer.smooth_landmarks(pts, t0)
                pose = stabilizer.pose_estimate(pts_s)
                degraded = bad or pose > stabilizer.max_pose
                if not degraded:
                    try:
                        geo = compositor.geometry(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), pts_s)
                        gen = adapter.run(frame)
                        if gen is not None:
                            out, mask_out = compositor.paste(gen, frame, geo)
                            stabilizer.mark_ok()
                        else:
                            degraded = True
                    except Exception as e:
                        print(f"[studio] 合成异常，本帧降级: {e}", flush=True)
                        degraded = True
            out = stabilizer.stabilize(out, mask_out, degraded)
            if degraded:
                degraded_count += 1
            sink.send(out)
            telemetry.tick(time.time() - t0, degraded)
            frames += 1
            if sink.quit_requested():
                break
            if args.max_frames and frames >= args.max_frames + args.warmup:
                break
    except KeyboardInterrupt:
        pass
    finally:
        vcap.release()
        sink.close()
        adapter.restore_cwd()
        print(f"[studio] 结束 | {telemetry.summary()} | degraded={degraded_count}/{frames}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
