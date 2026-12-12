# -*- coding: utf-8 -*-
"""运行时指标：帧率、延迟、显存。全部本地统计，不上传任何数据。"""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path


class Telemetry:
    def __init__(self, cfg: dict, log_dir: Path):
        t = cfg.get("telemetry", {})
        self.every = int(t.get("print_every", 60))
        self.save = bool(t.get("save_metrics", True))
        self.win = deque(maxlen=240)
        self.wall_win = deque(maxlen=240)
        self._last_tick = None
        self.frames = 0
        self.t0 = time.time()
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"metrics_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
        self._vf = None
        try:
            import pynvml  # 可选，仅 NVIDIA / Windows
            pynvml.nvmlInit()
            self._vf = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._vf = None

    def vram_mb(self) -> float | None:
        if self._vf is None:
            return None
        try:
            import pynvml
            return pynvml.nvmlDeviceGetMemoryInfo(self._vf).used / 1024 ** 2
        except Exception:
            return None

    def wall_fps(self) -> float:
        """真实出帧帧率（含虚拟摄像头节流），与链路理论上限分开看。"""
        if not self.wall_win:
            return 0.0
        return 1.0 / max(sum(self.wall_win) / len(self.wall_win), 1e-6)

    def tick(self, elapsed: float, degraded: bool = False) -> None:
        now = time.time()
        if self._last_tick is not None:
            self.wall_win.append(now - self._last_tick)
        self._last_tick = now
        self.win.append(elapsed)
        self.frames += 1
        if self.save and self.frames % 30 == 0:
            rec = {
                "ts": round(time.time() - self.t0, 3),
                "frame": self.frames,
                "latency_ms": round(elapsed * 1000, 2),
                "chain_fps": round(1.0 / max(sum(self.win) / len(self.win), 1e-6), 1),
                "wall_fps": round(self.wall_fps(), 1),
                "vram_mb": round(self.vram_mb() or 0, 1),
                "degraded": degraded,
            }
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if self.frames % self.every == 0:
            avg = sum(self.win) / len(self.win)
            vram = self.vram_mb()
            print(
                f"[studio] frame={self.frames} wall_fps={self.wall_fps():.1f} "
                f"chain_fps={1.0 / max(avg, 1e-6):.1f} "
                f"latency={avg * 1000:.1f}ms"
                + (f" vram={vram:.0f}MB" if vram else "")
                + (" (degraded)" if degraded else ""),
                flush=True,
            )

    def summary(self) -> str:
        avg = sum(self.win) / max(len(self.win), 1)
        return (
            f"frames={self.frames}, avg_latency={avg * 1000:.1f}ms, "
            f"avg_fps={1.0 / max(avg, 1e-6):.1f}, log={self.log_path}"
        )
