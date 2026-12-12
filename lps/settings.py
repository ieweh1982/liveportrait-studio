# -*- coding: utf-8 -*-
"""配置加载：所有路径在启动时解析为绝对路径，避免 vendor 内部 chdir 后失效。"""
from __future__ import annotations

import platform
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
IS_WINDOWS = platform.system().lower() == "windows"


def load_settings(path: str | None = None) -> dict:
    p = Path(path) if path else ROOT / "config" / "studio.yaml"
    if not p.is_absolute():
        p = ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise RuntimeError(f"配置文件解析失败: {p}")
    return cfg


def abs_path(cfg: dict, *keys: str) -> Path:
    """按 paths.<key> 取路径并解析为绝对路径。"""
    node = cfg
    for k in keys:
        node = node[k]
    p = Path(str(node))
    return p if p.is_absolute() else (ROOT / p).resolve()


class ConfigWatcher:
    """按 mtime 热重载 yaml，只把可调参数交给各模块更新。

    不重新初始化 pipeline / 摄像头 / 虚拟摄像头，避免直播中断。
    """

    def __init__(self, path: str | None, cfg: dict):
        p = Path(path) if path else ROOT / "config" / "studio.yaml"
        self.path = p if p.is_absolute() else (ROOT / p)
        h = cfg.get("hot_reload", {}) or {}
        self.enable = bool(h.get("enable", True))
        self.check_every = max(int(h.get("check_every", 30)), 1)
        self._n = 0
        self._stamp = self._mtime()

    def _mtime(self):
        try:
            st = self.path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def poll(self) -> dict | None:
        """到检查周期时若文件变化，返回新配置；否则返回 None。"""
        if not self.enable:
            return None
        self._n += 1
        if self._n % self.check_every:
            return None
        cur = self._mtime()
        if cur is None or cur == self._stamp:
            return None
        self._stamp = cur
        try:
            return load_settings(str(self.path))
        except Exception as e:
            print(f"[studio][WARN] 配置热重载失败，沿用旧参数: {e}", flush=True)
            return None


def resolve_backend(cfg: dict, vendor: Path) -> str:
    """auto -> Windows 优先 trt，macOS/Linux 优先 onnx。"""
    b = str(cfg.get("backend", "auto")).lower()
    if b != "auto":
        return b
    if IS_WINDOWS and (vendor / "configs" / "trt_infer.yaml").exists():
        engines = list((vendor / "checkpoints").rglob("*.trt"))
        if len(engines) >= 6:
            return "trt"
    return "onnx"
