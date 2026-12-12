# -*- coding: utf-8 -*-
"""时序稳定层：One-Euro 关键点滤波 + 光流 warp + 置信度降级。

作用：低头抬头时不出纹理拉伸/闪烁；检测丢失时冻结上一帧合成脸，不露真人。
"""
from __future__ import annotations

import math

import cv2
import numpy as np


class OneEuroFilter:
    """对 Nx2 关键点逐维滤波，低延迟且静止时不漂移。"""

    def __init__(self, shape, min_cutoff: float = 1.2, beta: float = 0.012, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev = np.zeros(shape, dtype=np.float64)
        self.dx_prev = np.zeros(shape, dtype=np.float64)
        self.t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = x.astype(np.float64)
        if self.t_prev is None:
            self.t_prev, self.x_prev = t, x.copy()
            return x
        dt = max(t - self.t_prev, 1e-3)
        self.t_prev = t
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(np.clip(cutoff, 1e-4, 1e4), dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev = x_hat, dx_hat
        return x_hat

    def reset(self):
        self.t_prev = None


class TemporalStabilizer:
    def __init__(self, cfg: dict):
        t = cfg.get("temporal", {})
        self.enable = bool(t.get("enable", True))
        self.filter: OneEuroFilter | None = None
        self.min_cutoff = float(t.get("one_euro_min_cutoff", 1.2))
        self.beta = float(t.get("one_euro_beta", 0.012))
        self.flow_blend = float(t.get("flow_blend", 0.2))
        self.hold = int(t.get("hold_on_lost", 12))
        self.max_jump = float(t.get("max_jump_px", 45))
        self.max_pose = float(t.get("max_pose_deg", 65))
        self.prev_pts: np.ndarray | None = None
        self.prev_out: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None
        self.lost_frames = 0

    def update_from_cfg(self, cfg: dict) -> None:
        """热重载时序参数；滤波器形状固定为 106x2，不重建内部状态。"""
        t = cfg.get("temporal", {}) or {}
        self.enable = bool(t.get("enable", self.enable))
        self.flow_blend = float(t.get("flow_blend", self.flow_blend))
        self.hold = int(t.get("hold_on_lost", self.hold))
        self.max_jump = float(t.get("max_jump_px", self.max_jump))
        self.max_pose = float(t.get("max_pose_deg", self.max_pose))
        self.min_cutoff = float(t.get("one_euro_min_cutoff", self.min_cutoff))
        self.beta = float(t.get("one_euro_beta", self.beta))
        if self.filter is not None:
            self.filter.min_cutoff = self.min_cutoff
            self.filter.beta = self.beta

    def smooth_landmarks(self, pts: np.ndarray, now: float) -> tuple[np.ndarray, bool]:
        """返回 (平滑后关键点, 是否判定为异常帧)。"""
        if not self.enable:
            return pts, False
        if self.filter is None:
            self.filter = OneEuroFilter(pts.shape, self.min_cutoff, self.beta)
        jump = 0.0
        if self.prev_pts is not None and self.prev_pts.shape == pts.shape:
            jump = float(np.linalg.norm(pts - self.prev_pts, axis=1).mean())
        out = self.filter(pts, now)
        self.prev_pts = pts.copy()
        bad = jump > self.max_jump
        return out.astype(np.float32), bad

    def pose_estimate(self, pts: np.ndarray) -> float:
        """用双眼中心与嘴中心粗估|yaw|，超阈值走降级。"""
        try:
            if pts.shape[0] >= 106:
                le = pts[[33, 35, 40, 39]].mean(0)
                re = pts[[87, 89, 94, 93]].mean(0)
                lip = (pts[52] + pts[61]) / 2
            else:
                # 点集不是 106 点时不做无意义的三点粗估；姿态以 pose_from_motion 为准
                return 0.0
            eye_d = max(np.linalg.norm(re - le), 1e-3)
            return float(abs(np.degrees(np.arctan2(abs(re[0] - lip[0]), eye_d))))
        except Exception:
            return 0.0

    def pose_from_motion(self, motion) -> float:
        """用官方 dri_motion_info[0] 的 pitch/yaw/roll（度）取最大偏转角。

        这是比关键点粗估精确得多的数据，且覆盖低头抬头（pitch）——
        之前只用 5 个点估 yaw，pitch 完全没进降级判定。
        """
        if not motion:
            return 0.0
        try:
            d = motion[0] if isinstance(motion, (list, tuple)) else motion
            if not hasattr(d, "get"):
                return 0.0
            vals = []
            for k in ("pitch", "yaw", "roll"):
                v = d.get(k)
                if v is not None:
                    vals.append(float(np.abs(np.asarray(v, dtype=np.float64)).max()))
            return max(vals) if vals else 0.0
        except Exception:
            return 0.0

    def stabilize(self, frame_bgr: np.ndarray, mask: np.ndarray | None, degraded: bool):
        """光流 warp 上一帧输出，仅在脸部 mask 内做小比例混合，压制逐帧跳变。"""
        if not self.enable:
            return frame_bgr
        # 降级必须优先于所有早返回分支：即使 flow_blend=0 或还没有 prev_out，
        # 也要冻结上一帧合成脸，且同样更新 prev_gray —— 否则恢复后的第一帧
        # 光流会拿很旧的 prev_gray 与当前帧计算，产生巨大错误流场导致拖影。
        if degraded:
            out = self._fallback(frame_bgr)
            self.prev_gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            return out
        if self.flow_blend <= 0 or self.prev_out is None:
            self.prev_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            self.prev_out = frame_bgr.copy()
            return frame_bgr
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is not None and self.prev_out.shape == frame_bgr.shape:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray, gray, None, 0.5, 2, 15, 2, 5, 1.1, 0
            )
            h, w = gray.shape
            mx, my = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            remap = np.stack([mx + flow[..., 0], my + flow[..., 1]], axis=-1)
            warped = cv2.remap(self.prev_out, remap, None, cv2.INTER_LINEAR)
            a = self.flow_blend
            if mask is not None:
                a3 = (mask * a)[..., None] if mask.ndim == 2 else mask * a
                blended = frame_bgr * (1 - a3) + warped * a3
            else:
                blended = cv2.addWeighted(frame_bgr, 1 - a, warped, a, 0)
            frame_bgr = blended.astype(np.uint8)
        self.prev_gray = gray
        self.prev_out = frame_bgr.copy()
        return frame_bgr

    def _fallback(self, raw_bgr: np.ndarray) -> np.ndarray:
        """跟踪丢失时先【冻结上一帧合成脸】，不要立刻露真人。

        换脸直播里短暂切回真人脸才是最大的穿帮。只有持续超过 hold 帧才
        缓慢渐变回真人画面（避免画面永久静止），并给出明确告警。
        """
        self.lost_frames += 1
        if self.prev_out is not None and self.lost_frames <= self.hold:
            out = self.prev_out.copy()
        elif self.prev_out is not None and self.lost_frames <= self.hold * 3:
            if self.lost_frames == self.hold + 1:
                print(f"[studio][WARN] 跟踪丢失已超过 {self.hold} 帧，开始缓慢回退真人画面", flush=True)
            k = 1.0 - (self.lost_frames - self.hold) / (self.hold * 2 + 1)
            out = cv2.addWeighted(raw_bgr, 1 - k, self.prev_out, k, 0)
        else:
            out = raw_bgr
        self.prev_out = out.copy()
        return out

    def mark_ok(self):
        self.lost_frames = 0

    def reset(self):
        self.prev_pts = self.prev_out = self.prev_gray = None
        self.lost_frames = 0
        if self.filter:
            self.filter.reset()
