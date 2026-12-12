# -*- coding: utf-8 -*-
"""遮挡感知融合 / 软边 matting / 局部重光照 —— 纯 OpenCV，零额外显存、零模型。

设计约束（对应 3060 Ti 8GB）：不引入任何分割网络或 ONNX 引擎，只用
numpy + cv2 在 CPU 上做轻量像素级处理，显存占用恒为 0。

原理：
1. 官方 mask_template 只描述"脸大概在哪"，不知道手/眼镜/头发挡在脸前。
   本模块用 106 关键点凸包的外环做检测带，配合自适应肤色模型找出遮挡物，
   把融合权重在这些像素上压低，让真人像素透出来 —— 而不是把生成脸糊在手上。
2. 中心区（眼、眉、嘴）天生不是肤色，所以被显式保护，绝不会被误判为遮挡
   而挖空脸中间。
3. 软边 matting 用距离变换在 mask 内外重建 S 型过渡带，比固定高斯羽化更贴合
   实际脸型边界。
4. 局部重光照用 ref_crop 的低频亮度场引导生成脸，缓解"脸亮脖子暗"的拼接感。
   这是重光照的轻量近似，不追求物理正确的球谐光照重建。

所有功能都可通过 config/studio.yaml 的 composite.* 单独开关，默认保守。
"""
from __future__ import annotations

import cv2
import numpy as np


class OcclusionGuard:
    """检测跨越脸部边界的外来遮挡物，返回融合权重的修正系数。"""

    def __init__(self, cfg: dict):
        c = cfg.get("composite", {}).get("occlusion", {})
        self.enable = bool(c.get("enable", True))
        self.strength = float(c.get("strength", 0.85))
        self.band_ratio = float(c.get("band_ratio", 0.22))     # 外环检测带宽度（相对脸宽）
        self.skin_percentile = float(c.get("skin_percentile", 0.12))
        self.min_area_ratio = float(c.get("min_area_ratio", 0.004))
        self.refresh_every = int(c.get("refresh_every", 90))   # 肤色模板更新间隔
        self._skin_lo: np.ndarray | None = None
        self._skin_hi: np.ndarray | None = None
        self._age = 0

    def _face_hull(self, pts: np.ndarray, shape) -> np.ndarray:
        hull = cv2.convexHull(pts.astype(np.float32))
        m = np.zeros(shape[:2], np.uint8)
        cv2.fillConvexPoly(m, hull, 255)
        return m

    def _update_skin_model(self, frame_bgr: np.ndarray, pts: np.ndarray, hull: np.ndarray) -> None:
        """从脸部内缩核心区采样 YCrCb，自适应得到该人的肤色范围。"""
        w = max(int(np.sqrt(hull.sum() / 255.0) * self.band_ratio), 3)
        core = cv2.erode(hull, np.ones((w, w), np.uint8), iterations=1)
        ycc = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        px = ycc[core > 0]
        if px.shape[0] < 200:
            return
        cb, cr = px[:, 1].astype(np.float32), px[:, 2].astype(np.float32)
        q = self.skin_percentile * 100.0
        self._skin_lo = np.array([np.percentile(cb, q), np.percentile(cr, q)], np.float32)
        self._skin_hi = np.array([np.percentile(cb, 100 - q), np.percentile(cr, 100 - q)], np.float32)
        self._age = 0

    def adjust(self, frame_bgr: np.ndarray, pts: np.ndarray | None,
               mask: np.ndarray) -> np.ndarray:
        """返回按遮挡修正后的融合 mask（与输入同 shape，值域 [0,1]）。"""
        if not self.enable or pts is None or mask is None:
            return mask
        try:
            if pts.ndim != 2 or pts.shape[0] < 3:
                return mask
            hull = self._face_hull(pts, frame_bgr.shape)
            if hull.sum() == 0:
                return mask
            if self._skin_lo is None or self._age >= self.refresh_every:
                self._update_skin_model(frame_bgr, pts, hull)
            self._age += 1
            if self._skin_lo is None:
                return mask

            # 检测带 = 脸凸包膨胀 - 脸凸包内缩核心；只在外环找遮挡物，
            # 眼/眉/嘴位于核心区，被显式排除，避免把脸中间挖空。
            w = max(int(np.sqrt(hull.sum() / 255.0) * self.band_ratio), 3)
            outer = cv2.dilate(hull, np.ones((w, w), np.uint8), iterations=1)
            core = cv2.erode(hull, np.ones((w, w), np.uint8), iterations=1)
            band = cv2.subtract(outer, core)

            ycc = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
            cb, cr = ycc[..., 1].astype(np.float32), ycc[..., 2].astype(np.float32)
            non_skin = ((cb < self._skin_lo[0]) | (cb > self._skin_hi[0]) |
                        (cr < self._skin_lo[1]) | (cr > self._skin_hi[1]))
            cand = (non_skin & (band > 0)).astype(np.uint8) * 255
            cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

            # 面积过滤：只保留成块的遮挡物，忽略睫毛、痘印、噪点
            min_area = max(hull.sum() / 255.0 * self.min_area_ratio, 24.0)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
            occ = np.zeros(cand.shape, np.uint8)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    occ[lab == i] = 255
            if occ.sum() == 0:
                return mask
            occ = cv2.GaussianBlur(occ.astype(np.float32) / 255.0, (0, 0), max(w * 0.5, 1.5))
            keep = np.clip(1.0 - self.strength * occ, 0.0, 1.0)[..., None]
            return np.clip(mask * (keep if mask.ndim == 3 else keep[..., 0]), 0.0, 1.0)
        except Exception:
            # 遮挡检测是增强项，任何异常都不得影响主链路
            return mask

    def update_from_cfg(self, cfg: dict) -> None:
        c = cfg.get("composite", {}).get("occlusion", {})
        self.enable = bool(c.get("enable", self.enable))
        self.strength = float(c.get("strength", self.strength))
        self.band_ratio = float(c.get("band_ratio", self.band_ratio))
        self.skin_percentile = float(c.get("skin_percentile", self.skin_percentile))
        self.min_area_ratio = float(c.get("min_area_ratio", self.min_area_ratio))
        self.refresh_every = int(c.get("refresh_every", self.refresh_every))


def soft_matte(mask: np.ndarray, width: float) -> np.ndarray:
    """距离变换重建软边：mask 内外各 width 像素内做 smoothstep 过渡。"""
    if width <= 0 or mask is None:
        return mask
    a = mask[..., 0] if mask.ndim == 3 else mask
    b = (a > 0.5).astype(np.uint8)
    din = cv2.distanceTransform(b, cv2.DIST_L2, 3)
    dout = cv2.distanceTransform(1 - b, cv2.DIST_L2, 3)
    signed = np.clip((din - dout) / max(width, 1e-3) * 0.5 + 0.5, 0.0, 1.0)
    soft = signed * signed * (3.0 - 2.0 * signed)
    return soft[..., None].repeat(3, axis=2) if mask.ndim == 3 else soft


def local_relight(gen_rgb: np.ndarray, ref_rgb: np.ndarray, amount: float) -> np.ndarray:
    """用参考人脸的低频亮度场引导生成脸，近似局部重光照。

    amount=0 时原样返回；典型值 0.15~0.35。仅改 LAB 的 L 通道，不动色度，
    避免把摄像头画面的肤色染到源人像上。
    """
    if amount <= 0 or gen_rgb.shape[:2] != ref_rgb.shape[:2]:
        return gen_rgb
    try:
        gl = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        rl = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        s = max(gen_rgb.shape[0] * 0.06, 5.0)
        g_low = cv2.GaussianBlur(gl, (0, 0), s)
        r_low = cv2.GaussianBlur(rl, (0, 0), s)
        ratio = np.clip(r_low / (g_low + 1e-3), 0.78, 1.28)
        ratio = cv2.GaussianBlur(ratio, (0, 0), s * 0.5)
        lab = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] = np.clip(lab[..., 0] * (1.0 + amount * (ratio - 1.0)), 0, 255)
        return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    except Exception:
        return gen_rgb
