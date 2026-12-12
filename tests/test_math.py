# -*- coding: utf-8 -*-
"""纯逻辑单测。numpy/cv2 不可用时自动跳过，结构测试不依赖它们也能跑。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import cv2
    import numpy as np
    HAS_CV = True
except Exception:
    HAS_CV = False

from lps.telemetry import Telemetry


class TestTelemetry(unittest.TestCase):
    def test_wall_fps_separate_from_chain_fps(self):
        with tempfile.TemporaryDirectory() as d:
            t = Telemetry({"telemetry": {"print_every": 10000, "save_metrics": False}}, Path(d))
            self.assertEqual(t.wall_fps(), 0.0)
            t.tick(0.02)
            t.tick(0.02)
            self.assertGreater(t.wall_fps(), 0.0)
            t.tick(0.02)
            self.assertEqual(t.frames, 3)
            self.assertEqual(len(t.wall_win), 2)


@unittest.skipUnless(HAS_CV, "需要 numpy + opencv")
class TestTemporal(unittest.TestCase):
    def setUp(self):
        from lps.temporal import TemporalStabilizer
        self.cfg = {"temporal": {"enable": True, "flow_blend": 0.0, "hold_on_lost": 3,
                                 "max_jump_px": 45, "max_pose_deg": 65}}
        self.s = TemporalStabilizer(self.cfg)

    def test_one_euro_shape_and_no_drift(self):
        pts = np.zeros((106, 2), np.float32)
        for i in range(10):
            out, bad = self.s.smooth_landmarks(pts, i * 0.033)
            self.assertEqual(out.shape, (106, 2))
            self.assertFalse(bad)
        np.testing.assert_allclose(out, 0.0, atol=1e-6)

    def test_pose_from_motion_uses_pitch(self):
        motion = [{"pitch": np.array([40.0]), "yaw": np.array([2.0]), "roll": np.array([1.0])}]
        self.assertEqual(self.s.pose_from_motion(motion), 40.0)
        self.assertEqual(self.s.pose_from_motion(None), 0.0)
        self.assertEqual(self.s.pose_from_motion([{}]), 0.0)

    def test_fallback_freezes_generated_face(self):
        real = np.zeros((8, 8, 3), np.uint8)
        fake = np.full((8, 8, 3), 200, np.uint8)
        self.s.prev_out = fake.copy()
        out = self.s._fallback(real)
        np.testing.assert_array_equal(out, fake)  # 第一次丢失不得露真人

    def test_degraded_updates_prev_gray(self):
        real = np.zeros((8, 8, 3), np.uint8)
        self.s.prev_out = np.full((8, 8, 3), 200, np.uint8)
        self.s.stabilize(real, None, True)
        self.assertIsNotNone(self.s.prev_gray)


@unittest.skipUnless(HAS_CV, "需要 numpy + opencv")
class TestLandmarks(unittest.TestCase):
    def test_rejects_wrong_point_sets(self):
        from lps.compositor import LiveCompositor

        class A:
            last_lmk = np.zeros((478, 2), np.float32)

        class B:
            last_lmk = np.zeros((106, 2), np.float32)

        self.assertIsNone(LiveCompositor.landmarks(A()))
        self.assertEqual(LiveCompositor.landmarks(B()).shape, (106, 2))


if __name__ == "__main__":
    unittest.main()
