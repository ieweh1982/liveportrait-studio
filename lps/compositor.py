# -*- coding: utf-8 -*-
"""核心：把 LivePortrait 生成的 512 人脸贴回【摄像头真实画面】。

官方 paste_back 是贴回源照片；这里重新计算摄像头帧的人脸裁剪几何 M_c2o，
把生成脸贴到真人画面上，因此真人的头发、手、肩膀、背景全部保留。
复用 vendor 自带的 crop_image / prepare_paste_back / paste_back，保证几何一致。

融合阶段依次做：软边 matting -> 遮挡感知权重修正 -> LAB/gamma 色彩匹配
-> 局部低频重光照 -> paste_back。全部是 CPU 侧 OpenCV 运算，零显存增量。
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from lps.occlusion import OcclusionGuard, local_relight, soft_matte


class LiveCompositor:
    def __init__(self, cfg: dict, vendor: Path, mask_path: Path):
        c = cfg["composite"]
        self.dsize = int(c.get("crop_dsize", 512))
        self.scale_adjust = float(c.get("scale_adjust", 1.0))
        self.offset_x = float(c.get("offset_x", 0.0))
        self.offset_y = float(c.get("offset_y", 0.0))
        self.feather = float(c.get("feather_strength", 1.0))
        self.color_match = float(c.get("color_match", 0.18))
        self.gamma_match = bool(c.get("gamma_match", True))
        self.dilate = int(c.get("dilate_mask", 0))
        self.soft_edge = float(c.get("soft_edge_width", 0.0))
        self.relight = float(c.get("relight", 0.0))
        self.occlusion = OcclusionGuard(cfg)
        self.src_scale = float(cfg["portrait"]["crop"]["src_scale"])
        self.vx = float(cfg["portrait"]["crop"]["src_vx_ratio"])
        self.vy = float(cfg["portrait"]["crop"]["src_vy_ratio"])

        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        try:
            from src.utils.crop import crop_image, paste_back, prepare_paste_back
        except ImportError:
            from src.utils.crop import crop_image, paste_back
            from src.utils.utils import prepare_paste_back
        self.crop_image, self.paste_back, self.prepare_paste_back = crop_image, paste_back, prepare_paste_back

        self.mask_crop = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
        if self.mask_crop is None:
            self.mask_crop = self._make_mask(self.dsize)
        elif self.mask_crop.shape[:2] != (self.dsize, self.dsize):
            self.mask_crop = cv2.resize(self.mask_crop, (self.dsize, self.dsize))

    def update_from_cfg(self, cfg: dict) -> None:
        """运行时热重载可调参数；几何/后端相关参数仍需重启。"""
        c = cfg.get("composite", {})
        self.scale_adjust = float(c.get("scale_adjust", self.scale_adjust))
        self.offset_x = float(c.get("offset_x", self.offset_x))
        self.offset_y = float(c.get("offset_y", self.offset_y))
        self.feather = float(c.get("feather_strength", self.feather))
        self.color_match = float(c.get("color_match", self.color_match))
        self.gamma_match = bool(c.get("gamma_match", self.gamma_match))
        self.dilate = int(c.get("dilate_mask", self.dilate))
        self.soft_edge = float(c.get("soft_edge_width", self.soft_edge))
        self.relight = float(c.get("relight", self.relight))
        self.occlusion.update_from_cfg(cfg)

    @staticmethod
    def _make_mask(dsize: int) -> np.ndarray:
        """没有官方 mask_template.png 时的椭圆羽化兜底。"""
        m = np.zeros((dsize, dsize, 3), np.uint8)
        cv2.ellipse(m, (dsize // 2, int(dsize * 0.52)),
                    (int(dsize * 0.40), int(dsize * 0.46)), 0, 0, 360, (255, 255, 255), -1)
        return cv2.GaussianBlur(m, (0, 0), dsize * 0.035)

    @staticmethod
    def landmarks(adapter) -> np.ndarray | None:
        """复用官方 pipeline 的 src_lmk_pre（landmark.predict 输出的 106x2）。

        绝不能在这里用 face_analysis.predict 的结果或 MediaPipe 478 点代替：
        crop_image 内部的 parse_bbox_from_landmark 按 106 点索引计算 bbox，
        点集不对会得到错误裁剪几何，贴回位置整个错位。
        """
        pts = adapter.last_lmk
        if pts is None:
            return None
        pts = np.asarray(pts, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] != 106:
            return None
        return pts

    def geometry(self, img_rgb: np.ndarray, pts: np.ndarray):
        """返回 (M_c2o_eff, 对齐后的真实人脸 512 裁剪, 融合 mask, 106 点)。"""
        ret = self.crop_image(
            img_rgb, pts, dsize=self.dsize, scale=self.src_scale,
            vx_ratio=self.vx, vy_ratio=self.vy,
        )
        M = np.asarray(ret["M_c2o"], dtype=np.float32).copy()
        s = self.scale_adjust
        c = self.dsize / 2.0
        A = np.array([[s, 0, c * (1 - s)], [0, s, c * (1 - s)], [0, 0, 1]], dtype=np.float32)
        M_eff = M @ A
        M_eff[0, 2] += self.offset_x
        M_eff[1, 2] += self.offset_y
        h, w = img_rgb.shape[:2]
        mask = self.prepare_paste_back(self.mask_crop, M_eff, dsize=(w, h))
        mask = np.clip(mask, 0, 1)
        if self.feather != 1.0:
            mask = mask ** self.feather
        if self.dilate > 0:
            a = mask[..., 0]
            a = cv2.dilate(a, np.ones((3, 3), np.uint8), iterations=self.dilate)
            mask = cv2.GaussianBlur(a, (0, 0), 1.2)[..., None].repeat(3, axis=2)
        return M_eff, np.asarray(ret["img_crop"], dtype=np.uint8), mask, pts

    def _color_transfer(self, gen_rgb: np.ndarray, ref_rgb: np.ndarray) -> np.ndarray:
        """Reinhard LAB 色彩迁移 + gamma，只作用于生成脸，不碰背景。"""
        if self.color_match <= 0:
            return gen_rgb
        core = (self.mask_crop[..., 0] > 200).astype(np.float32)
        if core.sum() < 100:
            core = np.ones(gen_rgb.shape[:2], np.float32)
        g = cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        r = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        out = g.copy()
        for ch in range(3):
            sel = core > 0
            gm, gs = g[..., ch][sel].mean(), g[..., ch][sel].std() + 1e-6
            rm, rs = r[..., ch][sel].mean(), r[..., ch][sel].std() + 1e-6
            mapped = (g[..., ch] - gm) * (rs / gs) + rm
            out[..., ch] = g[..., ch] * (1 - self.color_match) + mapped * self.color_match
        out = np.clip(out, 0, 255).astype(np.uint8)
        res = cv2.cvtColor(out, cv2.COLOR_LAB2RGB)
        if self.gamma_match:
            gm = float(np.mean(cv2.cvtColor(gen_rgb, cv2.COLOR_RGB2GRAY)) + 1e-6)
            rm = float(np.mean(cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)) + 1e-6)
            gamma = float(np.clip(np.log(rm / 255.0) / np.log(gm / 255.0), 0.75, 1.35))
            lut = np.array([np.clip((i / 255.0) ** gamma * 255, 0, 255) for i in range(256)], np.uint8)
            res = cv2.LUT(res, lut)
        return res

    def paste(self, out_crop_rgb: np.ndarray, frame_bgr: np.ndarray, geo):
        """返回 (合成后的 BGR 帧, 脸部 mask)。"""
        M_eff, ref_crop, mask, pts = geo
        gen = self._color_transfer(out_crop_rgb, ref_crop)
        gen = local_relight(gen, ref_crop, self.relight)
        mask = soft_matte(mask, self.soft_edge)
        mask = self.occlusion.adjust(frame_bgr, pts, mask)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        merged = self.paste_back(gen, M_eff, rgb, mask)
        return cv2.cvtColor(np.asarray(merged, np.uint8), cv2.COLOR_RGB2BGR), mask
