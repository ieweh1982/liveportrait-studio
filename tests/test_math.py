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
        fake = np.full((8, 8, 3), 200, np.uint8)
        self.s.prev_out = fake.copy()
        # setUp 里 flow_blend=0：降级必须优先于该早返回分支，且仍要冻结 + 更新 gray
        out = self.s.stabilize(real, None, True)
        self.assertIsNotNone(self.s.prev_gray)
        np.testing.assert_array_equal(out, fake)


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


@unittest.skipUnless(HAS_CV, "需要 numpy + opencv")
class TestOcclusion(unittest.TestCase):
    def setUp(self):
        from lps.occlusion import OcclusionGuard, local_relight, soft_matte
        self.Guard, self.relight, self.soft = OcclusionGuard, local_relight, soft_matte

    def test_soft_matte_keeps_shape_and_range(self):
        m = np.zeros((32, 40, 3), np.float32)
        m[8:24, 10:30] = 1.0
        out = self.soft(m, 4.0)
        self.assertEqual(out.shape, m.shape)
        self.assertTrue(((out >= 0) & (out <= 1)).all())
        self.assertGreater(out[16, 20, 0], 0.9)      # 内部保持
        self.assertLess(out[0, 0, 0], 0.1)           # 外部保持
        self.assertEqual(self.soft(m, 0).shape, m.shape)

    def test_relight_is_bounded_and_optional(self):
        g = np.full((32, 32, 3), 120, np.uint8)
        r = np.full((32, 32, 3), 200, np.uint8)
        np.testing.assert_array_equal(self.relight(g, r, 0.0), g)
        out = self.relight(g, r, 0.3)
        self.assertEqual(out.shape, g.shape)
        self.assertGreaterEqual(int(out.mean()), int(g.mean()))

    def test_guard_disabled_is_noop(self):
        g = self.Guard({"composite": {"occlusion": {"enable": False}}})
        m = np.ones((16, 16, 3), np.float32)
        np.testing.assert_array_equal(g.adjust(np.zeros((16, 16, 3), np.uint8), None, m), m)

    def test_guard_never_raises_on_bad_input(self):
        g = self.Guard({"composite": {}})
        m = np.ones((16, 16, 3), np.float32)
        out = g.adjust(np.zeros((16, 16, 3), np.uint8), np.zeros((106, 2), np.float32), m)
        self.assertEqual(out.shape, m.shape)

    def test_compositor_update_from_cfg(self):
        from lps.compositor import LiveCompositor
        obj = LiveCompositor.__new__(LiveCompositor)
        obj.occlusion = self.Guard({"composite": {}})
        for k, v in dict(scale_adjust=1.0, offset_x=0.0, offset_y=0.0, feather=1.0,
                         color_match=0.18, gamma_match=True, dilate=0,
                         soft_edge=0.0, relight=0.0).items():
            setattr(obj, k, v)
        obj.update_from_cfg({"composite": {"color_match": 0.4, "soft_edge_width": 8.0,
                                          "relight": 0.2, "occlusion": {"enable": False}}})
        self.assertEqual(obj.color_match, 0.4)
        self.assertEqual(obj.soft_edge, 8.0)
        self.assertFalse(obj.occlusion.enable)

    def test_temporal_update_from_cfg(self):
        from lps.temporal import TemporalStabilizer
        s = TemporalStabilizer({"temporal": {"max_pose_deg": 65, "flow_blend": 0.2}})
        s.update_from_cfg({"temporal": {"max_pose_deg": 40, "flow_blend": 0.0}})
        self.assertEqual(s.max_pose, 40)
        self.assertEqual(s.flow_blend, 0.0)

    def test_config_watcher_detects_change(self):
        import time
        from lps.settings import ConfigWatcher
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cfg.yaml"
            p.write_text("hot_reload:\n  enable: true\n  check_every: 1\n", encoding="utf-8")
            w = ConfigWatcher(str(p), {"hot_reload": {"enable": True, "check_every": 1}})
            self.assertIsNone(w.poll())
            time.sleep(0.01)
            p.write_text("hot_reload:\n  enable: true\n  check_every: 1\nfoo: 1\n", encoding="utf-8")
            cfg = w.poll()
            self.assertIsNotNone(cfg)
            self.assertEqual(cfg["foo"], 1)


if __name__ == "__main__":
    unittest.main()
