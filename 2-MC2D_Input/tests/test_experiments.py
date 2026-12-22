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
            args = argparse.Namespace(device="cuda:0", size=384, data_root=Path(tmp), workers=1, no_fill=False, fresh=False)
            queue(args, [job])
            launch.assert_not_called()
            with lock(Path(tmp) / "queue.lock") as guard:
                queue(args, [job], guard)
                preflight.assert_called_once()
                launch.assert_called_once()
                self.assertIn("--resume", launch.call_args.args[0])
                self.assertIs(launch.call_args.args[1], guard)

    def test_fresh_preserves_other_runs_and_initial(self):
        from train_all import archive_selected
        with TemporaryDirectory() as tmp, patch("runs.ROOT", Path(tmp)), redirect_stdout(StringIO()):
            job = Run("motsynth", "yolo26n", "rgb", 0)
            other = Run("motsynth", "yolo26n", "bayer1", 0)
            for path in (job.info, job.weights / "last.pt", other.info, job.initial):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("saved")
            with lock(job.root / ".runtime" / (job.name + ".lock")):
                with self.assertRaises(RuntimeError):
                    archive_selected([job])
            self.assertTrue(job.info.exists())
            archive_selected([job])
            self.assertFalse(job.results.exists())
            self.assertFalse(job.weights.exists())
            self.assertTrue(other.info.exists())
            self.assertTrue(job.initial.exists())
            backup, = (job.root / ".runtime").glob("previous-*")
            self.assertEqual((backup / "weights" / job.name / "last.pt").read_text(), "saved")
            self.assertEqual((backup / "results" / job.name / "run_info.json").read_text(), "saved")

    def test_opt_in(self):
        from train_all import command
        args = argparse.Namespace(device="cuda:0", data_root=Path("/tmp"), workers=1, no_fill=True)
        job = Run("animaltrack", "yolo26n", "rgb", 0)
        self.assertIn("--no-fill", command(args, job, "resume"))

    def test_no_fill_policy(self):
        from runs import cli
        from train_all import command
        for model in MODELS:
            expected = model == "yolo26n"
            argv = ["train.py", "--dataset", "motsynth", "--format", "rgb",
                    "--model", model, "--no-fill"]
            with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                self.assertEqual(cli().no_fill, expected)
            for step in ("start", "resume"):
                args = argparse.Namespace(device="cuda:0", data_root=Path("/tmp"), workers=1, no_fill=True)
                job = Run("motsynth", model, "rgb", 0)
                self.assertEqual("--no-fill" in command(args, job, step), expected)
                args.no_fill = False
                self.assertNotIn("--no-fill", command(args, job, step))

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


class DiagnosticTest(unittest.TestCase):
    def test_old_history_has_blanks(self):
        from train import save_csv
        import csv
        with TemporaryDirectory() as tmp:
            job = argparse.Namespace(results=Path(tmp))
            save_csv(job, [dict(epoch=18, map=0.1), dict(epoch=19, map=0.2, precision=0.3)])
            with (job.results / "results.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["precision"], "")
            self.assertEqual(rows[1]["precision"], "0.3")

    def test_capture_and_norms(self):
        from diagnostics import samples, summarize
        import numpy as np
        import torch
        import json
        with TemporaryDirectory() as tmp:
            job = argparse.Namespace(results=Path(tmp), weights=Path(tmp), format="bayer1",
                                     settings=SETTINGS, size=8)
            tensor = torch.full((1, 3, 8, 8), .5)
            samples(job, 19, tensor, [20], [torch.empty(0, 5)], [(20, "test.png")])
            folder = job.results / "input_samples/sample_000"
            np.testing.assert_array_equal(np.load(folder / "input.npy"), tensor[0].numpy())
            stats = json.loads((folder / "stats.json").read_text())
            self.assertEqual(stats["epoch"], 19)
            self.assertTrue(stats["same"])
            self.assertIsNone(stats["correlation"][0][1])
            layer = torch.ones(2, 3, 1, 1)
            row = summarize(job, 19, layer, layer, [torch.ones(3), torch.zeros(3)],
                            [torch.tensor(11.), torch.tensor(8.)])
            self.assertEqual(row["clip_fraction"], .5)
            self.assertEqual(row["input/ch2_delta"], 0.)
            self.assertEqual(row["input/ch1_grad"], .5)
            self.assertAlmostEqual(row["input/cos12"], 1., places=5)
            np.testing.assert_array_equal(np.load(job.weights / "input_layer/epoch_019.npy"),
                                          layer.numpy())


class BatchStorageTest(unittest.TestCase):
    def test_worker_targets_use_batch_storage_not_cached_storage(self):
        import torch
        from detection_data import collate
        pixels = torch.zeros(4, 4, 3, dtype=torch.uint8)
        labels = [torch.arange(10).view(2, 5).float(), torch.empty(0, 5), torch.ones(1, 5)]
        batch = [(pixels, index, boxes) for index, boxes in enumerate(labels)]
        _, ids, targets = collate(batch)
        self.assertEqual(ids, (0, 1, 2))
        self.assertEqual(len(targets), len(labels))
        for actual, expected in zip(targets, labels):
            self.assertTrue(torch.equal(actual, expected))
        cached = {t.untyped_storage().data_ptr() for t in labels}
        shared = {t.untyped_storage().data_ptr() for t in targets}
        self.assertEqual(len(shared), 1)
        self.assertTrue(cached.isdisjoint(shared))

    def test_all_empty_batch(self):
        import torch
        from detection_data import collate
        pixels = torch.zeros(4, 4, 3, dtype=torch.uint8)
        _, _, targets = collate([(pixels, i, torch.empty(0, 5)) for i in range(3)])
        self.assertEqual([tuple(t.shape) for t in targets], [(0, 5)] * 3)
