# -*- coding: utf-8 -*-
"""不依赖任何第三方库的结构回归测试。

重点是挡住一次真实踩过的坑：本工程包曾叫 `src`，与 vendor 的 `src` 包撞进
同一个 sys.modules['src']，导致 `from src.pipelines...` 直接 ModuleNotFoundError。
"""
from __future__ import annotations

import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 允许引用 vendor `src` 包的文件白名单
VENDOR_IMPORT_FILES = {
    "lps/compositor.py",
    "lps/portrait_adapter.py",
    "tools/build_assets.py",
}
VENDOR_MODULES = ("src.pipelines", "src.utils")


class TestNamespaceIsolation(unittest.TestCase):
    def test_no_local_src_directory(self):
        self.assertFalse((ROOT / "src").exists(),
                         "工程根出现 src/ 会与 vendor 的 src 包冲突，请用 lps/")

    def test_from_src_only_refers_to_vendor(self):
        bad = []
        for p in ROOT.rglob("*.py"):
            # 测试文件里本身含有这些字串作为断言材料，不参与扫描
            if ".git" in p.parts or ".venv" in p.parts or "tests" in p.parts:
                continue
            rel = p.relative_to(ROOT).as_posix()
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if "from src." in line or "import src." in line:
                    if rel not in VENDOR_IMPORT_FILES or not any(m in line for m in VENDOR_MODULES):
                        bad.append(f"{rel}:{i}: {line.strip()}")
        self.assertEqual(bad, [], "发现指向 vendor 之外的 src 包引用：\n" + "\n".join(bad))

    def test_vendor_src_importable_after_lps(self):
        """模拟 live_studio 顶部 import 之后再加载 vendor 的 src.pipelines。"""
        import lps  # noqa: F401
        self.assertNotIn("src", sys.modules,
                         "导入本工程包时不应注册 sys.modules['src']")
        v = Path(tempfile.mkdtemp()) / "vendor"
        (v / "src" / "pipelines").mkdir(parents=True)
        (v / "src" / "__init__.py").write_text("", encoding="utf-8")
        (v / "src" / "pipelines" / "__init__.py").write_text("", encoding="utf-8")
        (v / "src" / "pipelines" / "faster_live_portrait_pipeline.py").write_text(
            "MARKER = 'vendor'\n", encoding="utf-8")
        sys.path.insert(0, str(v))
        try:
            from src.pipelines.faster_live_portrait_pipeline import MARKER
            self.assertEqual(MARKER, "vendor")
        finally:
            sys.path.remove(str(v))
            for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
                del sys.modules[k]


class TestFiles(unittest.TestCase):
    def test_all_python_compiles(self):
        bad = []
        for p in list(ROOT.rglob("*.py")):
            if ".git" in p.parts or ".venv" in p.parts:
                continue
            try:
                py_compile.compile(str(p), doraise=True, cfile=str(Path(tempfile.gettempdir()) / "lps_check.pyc"))
            except Exception as e:
                bad.append(f"{p.relative_to(ROOT)}: {e}")
        self.assertEqual(bad, [], "Python 语法错误：\n" + "\n".join(bad))

    def test_bat_crlf_sh_lf(self):
        for p in list(ROOT.glob("*.bat")):
            b = p.read_bytes()
            body = b.replace(b"\r\n", b"")
            self.assertNotIn(b"\n", body, f"{p.name} 含 LF 裸换行，cmd 解析会出错")
            self.assertIn(b"\r\n", b, f"{p.name} 必须是 CRLF")
        for p in list(ROOT.glob("*.sh")):
            self.assertNotIn(b"\r\n", p.read_bytes(), f"{p.name} 必须是 LF")

    def test_referenced_scripts_exist(self):
        required = [
            "live_studio.py", "config/studio.yaml", "requirements-studio.txt",
            "lps/compositor.py", "lps/portrait_adapter.py", "lps/temporal.py",
            "lps/telemetry.py", "lps/virtual_camera.py", "lps/settings.py",
            "lps/occlusion.py",
            "tools/build_assets.py", "tools/prepare_source.py",
            "tools/check_env.py", "tools/benchmark.py",
            "docs/TUNING.md", "docs/TROUBLESHOOTING.md",
            "THIRD_PARTY_NOTICES.md", ".github/workflows/tests.yml",
        ]
        missing = [r for r in required if not (ROOT / r).exists()]
        self.assertEqual(missing, [], f"缺少文件: {missing}")

    def test_config_keys_present(self):
        text = (ROOT / "config" / "studio.yaml").read_text(encoding="utf-8")
        for key in ["backend:", "paths:", "source_image:", "mask_template:",
                    "portrait:", "composite:", "temporal:", "telemetry:",
                    "hot_reload:", "occlusion:", "soft_edge_width:", "relight:",
                    "flag_eye_retargeting:", "flag_lip_retargeting:",
                    "flag_pasteback:", "src_scale:"]:
            self.assertIn(key, text, f"studio.yaml 缺少 {key}")


if __name__ == "__main__":
    unittest.main()
