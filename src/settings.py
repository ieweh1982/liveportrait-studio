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
