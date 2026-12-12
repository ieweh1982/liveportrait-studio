# -*- coding: utf-8 -*-
"""输出层：虚拟摄像头（Windows/macOS 均由 OBS 虚拟摄像头驱动），失败则回退窗口捕获。"""
from __future__ import annotations

import cv2
import numpy as np


class OutputSink:
    def __init__(self, cfg: dict):
        o = cfg.get("output", {})
        self.mode = str(o.get("mode", "virtualcam"))
        self.w = int(o.get("width", 1280))
        self.h = int(o.get("height", 720))
        self.fps = int(o.get("fps", 30))
        self.window_name = str(o.get("window_name", "LivePortraitStudio-Output"))
        self.preview = bool(o.get("show_preview", False))
        self.cam = None
        if self.mode == "virtualcam":
            try:
                import pyvirtualcam
                self.cam = pyvirtualcam.Camera(width=self.w, height=self.h, fps=self.fps, fmt=pyvirtualcam.PixelFormat.BGR)
                print(f"[studio] 虚拟摄像头已启用: {self.cam.device} {self.w}x{self.h}@{self.fps}", flush=True)
            except Exception as e:
                print(f"[studio] 虚拟摄像头不可用({e})，回退为窗口输出。", flush=True)
                print("[studio] 请在 OBS 中启动一次虚拟摄像头，或用「窗口捕获」捕获下面这个窗口。", flush=True)
                self.mode = "window"
        self.has_window = self.mode == "window" or self.preview
        if self.has_window:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            print("[studio] 预览窗可用：按 q 或 ESC 退出；也可 Ctrl+C。", flush=True)
        else:
            print("[studio] 虚拟摄像头模式无预览窗，按 Ctrl+C 退出。", flush=True)

    def send(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1] != self.w or frame_bgr.shape[0] != self.h:
            frame_bgr = cv2.resize(frame_bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        if self.cam is not None:
            self.cam.send(np.ascontiguousarray(frame_bgr))
            self.cam.sleep_until_next_frame()
        if self.has_window:
            cv2.imshow(self.window_name, frame_bgr)

    def quit_requested(self) -> bool:
        # 没有 highgui 窗口时 waitKey 无意义，避免"按 q 退出"变成空承诺
        if not self.has_window:
            return False
        try:
            k = cv2.waitKey(1) & 0xFF
            return k == ord("q") or k == 27
        except Exception:
            return False

    def close(self) -> None:
        if self.cam is not None:
            del self.cam
            self.cam = None
        cv2.destroyAllWindows()
