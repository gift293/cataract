"""基础冒烟测试：不依赖模型权重、不联网、不打开 GUI。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import load_config, ensure_layout  # noqa: E402
from src.core.registry import get_detector, get_version_config, list_versions  # noqa: E402
from src.experiment.index import FIELDS  # noqa: E402
from src.utils.naming import (  # noqa: E402
    build_name, infer_content_type, normalize_image_id,
)


class TestConfigAndRegistry(unittest.TestCase):
    def test_default_config(self):
        cfg = load_config("default")
        self.assertEqual(cfg["project"]["stable_version"], "v3")
        self.assertTrue(cfg["safety"]["no_network"])
        ensure_layout(cfg)
        self.assertTrue(cfg["paths_abs"]["raw"].is_dir())

    def test_versions(self):
        versions = list_versions()
        self.assertTrue(versions["v3"]["available"])
        self.assertFalse(versions["v4"]["available"])
        for version in ("v1", "v2", "v3"):
            self.assertTrue(get_version_config(version)["available"])
            self.assertTrue(callable(get_detector(version)))


class TestNaming(unittest.TestCase):
    def test_image_id(self):
        self.assertEqual(normalize_image_id("IMG0001_P006_OD_G1_roi.png"), "P006_OD_G1")
        self.assertEqual(normalize_image_id("P13_OD_G1.jpg"), "P013_OD_G1")

    def test_content_type(self):
        self.assertEqual(infer_content_type("P006_OD_G1_roi.png", "heatmap"), "heatmap")
        self.assertEqual(infer_content_type("P006_OD_G1_box.jpg", "lens_box"), "localization")

    def test_build_name(self):
        name = build_name("P006_OD_G1", "v3", "roi", "pupil", ext=".png")
        self.assertEqual(name, "P006_OD_G1__v3__roi__pupil__original.png")


class TestIndexFields(unittest.TestCase):
    def test_no_medical_metrics(self):
        forbidden = {"accuracy", "precision", "recall", "f1", "dice", "kappa"}
        self.assertFalse(forbidden & set(FIELDS))


if __name__ == "__main__":
    unittest.main(verbosity=2)
