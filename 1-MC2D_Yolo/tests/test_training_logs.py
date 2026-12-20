"""Exercise the training CLI offline with a tiny, randomly initialized CPU model."""

import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import yaml

from test_prepare_dataset import TinyExperiment


class TrainingLogsTest(TinyExperiment):
    def test_training_artifacts(self):
        cfg = self.exp / "config/dataset.yaml"
        options = yaml.safe_load(cfg.read_text(encoding="utf-8"))
        options["stages"]["smoke"]["epochs"] = 2
        cfg.write_text(yaml.safe_dump(options), encoding="utf-8")
        self.run_cli("-j", "1")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", YOLO_OFFLINE="true",
                   YOLO_CONFIG_DIR=str(self.exp / "settings"), YOLO_AUTOINSTALL="false",
                   PYTHONUTF8="1", OMP_NUM_THREADS="2")
        (self.exp / "weights").mkdir()

        def execute(*args):
            result = subprocess.run([sys.executable, "-B", *args], cwd=self.exp, env=env,
                                    capture_output=True, encoding="utf-8")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        execute("-c", "from ultralytics import YOLO\nimport torch\n"
                "torch.save({'model':YOLO('yolo26n-pose.yaml').model},'weights/yolo26n-pose.pt')")
        execute("scripts/train.py", "--format", "gray1")
        out = self.exp / "results/smoke_gray1_seed0_wsl_b64"
        weights = self.exp / "weights/smoke_gray1_seed0_wsl_b64"
        args = yaml.safe_load((out / "args.yaml").read_text(encoding="utf-8"))
        self.assertEqual(args["batch"], 64)
        self.assertIs(args["compile"], False)
        self.assertEqual(args["data"], str(self.data / "gray1/smoke.yaml"))
        for file in ("initial.pt", "last.pt", "best.pt", "best_pose.pt",
                     "checkpoints/epoch_001.pt", "checkpoints/epoch_002.pt"):
            self.assertGreater((weights / file).stat().st_size, 0)
        for file in ("environment.json", "args.yaml", "training/gpu_usage.csv"):
            self.assertTrue((out / file).is_file())
        self.assertIn("Starting training", (out / "console.log").read_text(encoding="utf-8"))
        info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
        self.assertEqual(info["attempts"][0]["status"], "completed")
        for file in ("results.csv", "training/timing.csv", "training/gradients.csv"):
            with (out / file).open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["epoch"]) for r in rows], [1, 2])
            if file == "results.csv":
                scores = [float(r["metrics/mAP50-95(P)"]) for r in rows]
                self.assertAlmostEqual(info["best_pose"]["map50_95"], max(scores), places=5)
            elif file.endswith("timing.csv"):
                self.assertTrue(all(float(r["train_s"]) > 0 and float(r["val_s"]) > 0 for r in rows))
            else:
                first = rows[0]
                self.assertEqual(int(first["optimizer_steps"]), 1)
                self.assertGreater(float(first["global_mean"]), 0)
                self.assertAlmostEqual(float(first["ch1_mean"]), float(first["ch3_mean"]), places=5)
        for i in range(3):
            sample = out / f"input_samples/sample_{i:03d}"
            stats = json.loads((sample / "stats.json").read_text(encoding="utf-8"))
            self.assertTrue(stats["channels_equal"])
            pixels = cv2.imread(stats["source"], cv2.IMREAD_COLOR)
            np.testing.assert_allclose(np.load(sample / "input.npy"), pixels.transpose(2, 0, 1) / 255)
            for name in ("combined", "annotation", "ch1", "ch2", "ch3"):
                self.assertTrue((sample / f"{name}.png").is_file())
