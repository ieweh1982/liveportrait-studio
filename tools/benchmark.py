# -*- coding: utf-8 -*-
"""本地压测：跑固定帧数，输出延迟/帧率/显存，用于调参。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import live_studio

ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=int, default=300)
ap.add_argument("--config", default=None)
ap.add_argument("--source", default=None)
ap.add_argument("--backend", default=None, choices=["trt", "onnx"])
args, _ = ap.parse_known_args()

sys.argv = [
    "live_studio.py",
    "--mode", "window",
    "--warmup", "10",
    "--max-frames", str(args.frames),
]
if args.config:
    sys.argv += ["--config", args.config]
if args.source:
    sys.argv += ["--source", args.source]
if args.backend:
    sys.argv += ["--backend", args.backend]
print(f"[benchmark] 本地压测 {args.frames} 帧，窗口输出，在预览窗按 q 可提前结束。", flush=True)
raise SystemExit(live_studio.main())
