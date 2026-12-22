import argparse
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from runs import lock, Run, SETTINGS, DATASETS, MODELS, FORMATS
from train import rates, stop_reason
from train_all import plan, queue


class PolicyTest(unittest.TestCase):
    def test_grid(self):
        args = argparse.Namespace(datasets=DATASETS, models=MODELS, formats=FORMATS,
                                  seeds=[0, 1, 2], size=384, smoke=False)
        jobs = plan(args)
        self.assertEqual(len(jobs), 48)
        self.assertEqual(len({j.name for j in jobs}), 48)
        self.assertEqual(len({j.initial for j in jobs}), 12)
        self.assertEqual([j.format for j in jobs[:4]], list(FORMATS))
        self.assertNotEqual(jobs[0].initial, Run("animaltrack", "yolo26n", "rgb", 0, 512).initial)
        self.assertNotEqual(jobs[0].results, Run("animaltrack", "yolo26n", "rgb", 0, 384, True).results)

    def test_launch_and_dry_run(self):
        job = Run("animaltrack", "yolo26n", "rgb", 0)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
             patch("train_all.preflight") as preflight, patch("train_all.launch") as launch, \
             patch("train_all.state", side_effect=["start", "resume", "skip"]):
            args = argparse.Namespace(device="cuda:0", size=384, data_root=Path(tmp), workers=1)
            queue(args, [job])
            launch.assert_not_called()
            with lock(Path(tmp) / "queue.lock") as guard:
                queue(args, [job], guard)
                preflight.assert_called_once()
                launch.assert_called_once()
                self.assertIn("--resume", launch.call_args.args[0])
                self.assertIs(launch.call_args.args[1], guard)

    def test_stop(self):
        self.assertIsNone(stop_reason(SETTINGS, 29, 1))
        self.assertEqual(stop_reason(SETTINGS, 30, 1), "box_patience")
        self.assertIsNone(stop_reason(SETTINGS, 35, 21))
        self.assertEqual(stop_reason(SETTINGS, 36, 21), "box_patience")
        self.assertEqual(stop_reason(SETTINGS, 300, 299), "max_epochs")

    def test_schedule(self):
        opt = argparse.Namespace(param_groups=[dict(role="decay"), dict(role="bias")])
        rates(opt, SETTINGS, 1, 0, 10)
        self.assertEqual([g["lr"] for g in opt.param_groups], [0., .1])
        rates(opt, SETTINGS, 4, 0, 10)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], .001, places=6)
        rates(opt, SETTINGS, 300, 0, 10)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], .00001)


class MetricsTest(unittest.TestCase):
    def test_crowd_miss_and_perfect(self):
        from faster_coco_eval import COCO
        from metrics import metrics, precision_recall
        boxes = [[5, 5, 10, 10], [30, 30, 10, 10]]
        gt = COCO(dict(images=[dict(id=1, width=64, height=64)],
                       categories=[dict(id=1, name="person")],
                       annotations=[dict(id=i+1, image_id=1, category_id=1, iscrowd=i,
                                         area=100, bbox=b) for i, b in enumerate(boxes)]))
        detections = [dict(image_id=1, category_id=1, score=.9, bbox=b) for b in boxes]
        self.assertAlmostEqual(metrics(gt, detections)["map"], 1.)
        self.assertEqual(precision_recall(gt, detections)["fp"], 0)
        self.assertAlmostEqual(metrics(gt, [])["map"], 0.)
        self.assertEqual(precision_recall(gt, [detections[0]]*2)["fp"], 1)

    def test_wrong_species(self):
        from faster_coco_eval import COCO
        from metrics import metrics
        gt = COCO(dict(images=[dict(id=1, width=64, height=64)],
                       categories=[dict(id=1, name="deer"), dict(id=2, name="rabbit")],
                       annotations=[dict(id=1, image_id=1, category_id=1, iscrowd=0,
                                         area=100, bbox=[5, 5, 10, 10])]))
        scores = metrics(gt, [dict(image_id=1, category_id=2, score=.99, bbox=[5, 5, 10, 10])])
        self.assertEqual(scores["ap_deer"], 0.)
        self.assertIsNone(scores["ap_rabbit"])
