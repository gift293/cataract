import unittest
import cv2  # noqa: F401  Load OpenCV before torch on Windows
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from PIL import Image, ImageDraw
from src.annotation.annotation_validator import eligible, validate
from src.annotation.annotation_manager import confirm
from src.evaluation.evaluate_lens_detector import measure


class LensTests(unittest.TestCase):
    def test_saved_review(self):
        import src.annotation.annotation_manager as manager

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            base = Path(tmp)
            rows = [
                dict(
                    id=i,
                    annotation_id=i,
                    width=40,
                    height=40,
                    split="train",
                    reviewed=False,
                    bbox=None,
                )
                for i in [1, 2]
            ]
            with patch.multiple(
                manager, BASE=base, MASTER=base / "master.json", SPLITS=base / "splits"
            ):
                confirm(rows, [], 1, [1, 2, 3, 4], "MANUAL", "tester")
                self.assertEqual(
                    manager.read(manager.MASTER)["annotations"][0]["area"], 12
                )
                self.assertEqual(len(manager.table(base / "annotation_review.csv")), 2)

    def test_feedback(self):
        rows = [dict(width=40, height=40, split="train")]
        pred = dict(model="v1", bbox=[1, 2, 10, 20])
        with patch("src.annotation.annotation_manager.save"):
            for box, status in [
                (pred["bbox"], "ACCEPTED"),
                ([1, 2, 11, 20], "CORRECTED"),
            ]:
                confirm(rows, [], 0, box, "MANUAL", "tester", pred)
                self.assertEqual(rows[0]["annotation_status"], status)
                self.assertTrue(eligible(rows[0]))
                self.assertFalse(eligible(dict(rows[0], split="val")))
            confirm(rows, [], 0, None, "NEEDS_REVIEW", "tester")
            self.assertFalse(eligible(rows[0]))
            self.assertRaises(ValueError, validate, [5, 5, 39, 10], rows[0])

    def test_metrics(self):
        row = dict(id=1, file_name="a", patient_id="p", bbox=[1, 2, 3, 4])
        for box, score in [(row["bbox"], 1), (None, 0)]:
            m, _ = measure([row], {"a": dict(bbox=box, score=score)})
            self.assertEqual(m["mAP50_95"], score)
            self.assertEqual(m["miss_rate"], 1 - score)


def fixture_run():
    import torch
    from src.training.train_lens_detector import fit, pretrained
    from src.networks.lens_detector import load
    from src.localization.ai_lens_detector import predict
    from src.evaluation.compare_manual_prediction import report

    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        root = Path(tmp)
        rows = []
        for i in range(2):
            name = f"{i}.png"
            im = Image.new("RGB", (160, 120))
            x = 20 + i * 20
            ImageDraw.Draw(im).rectangle((x, 30, x + 59, 79), fill="white")
            im.save(root / name)
            rows.append(
                dict(
                    id=i,
                    image_sha256=str(i),
                    patient_id=str(i),
                    file_name=name,
                    width=160,
                    height=120,
                    bbox=[x, 30, 60, 50],
                    area=3000,
                    annotation_id=i,
                    annotation_status="MANUAL",
                    reviewed=True,
                    split=("train", "val")[i],
                )
            )
        args = SimpleNamespace(epochs=1, folds=2, resume=False)
        with (
            patch("src.training.lens_dataset.RAW", root),
            patch("src.evaluation.compare_manual_prediction.RAW", root),
            patch("src.evaluation.compare_manual_prediction.OUT", root),
        ):
            fit(rows[:1], rows[1:], root, args, pretrained())
            args.resume = True
            args.epochs = 2
            fit(rows[:1], rows[1:], root, args, pretrained())
            _, cases = measure(rows, predict(load(root), rows, "fixture"))
            report(rows, cases, "fixture", "val")
            assert (root / "fixture/statistics/val/iou.png").exists()


if __name__ == "__main__":
    fixture_run()
