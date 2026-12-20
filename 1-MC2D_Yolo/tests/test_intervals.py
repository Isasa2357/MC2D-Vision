"""CPU-only end-to-end tests. No project data, weights or network required."""

import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import yaml

from test_prepare_dataset import TinyExperiment


class IntervalsTest(TinyExperiment):
    frames = 11

    def setUp(self):
        super().setUp()
        config = self.exp / "config/dataset.yaml"
        cfg = yaml.safe_load(config.read_text())
        cfg["stages"]["main"] = dict(train=2, val=1, epochs=3)
        cfg["stages"]["test"] = dict(test=1)
        config.write_text(yaml.safe_dump(cfg))
        source = self.data_root / "source"
        shutil.copytree(source / "train/v1", source / "test/v3")
        split = self.exp / "metadata/split.json"
        data = json.loads(split.read_text())
        data["videos"]["test"] = ["v3"]
        split.write_text(json.dumps(data))

    def test_windows_and_common_test(self):
        self.run_cli("--stage", "main")
        legacy = [self.checks, self.exp / "metadata/manifest.json", self.data / "gray3/main.yaml"]
        before = [p.read_bytes() for p in legacy]
        for dt in (2, 4):
            args = ("--stage", "main", "--dt", str(dt))
            self.run_cli(*args, "-j", "2")
            self.run_cli(*args, script="verify_dataset")
            self.assertEqual(self.run_cli(*args, "-j", "1").count("generated=0 reused=2"), 3)
            self.assertEqual(before, [p.read_bytes() for p in legacy])
            self.assertFalse((self.data / f"rgb_dt{dt}").exists())
            for kind in ("gray", "bayer"):
                folder = self.data / f"{kind}3_dt{dt}"
                images = folder / "images/train/v0"
                self.assertEqual(sorted(p.stem for p in images.glob("*.png")),
                                 [f"{i:05}" for i in range(2 * dt, self.frames)])
                for t in range(2 * dt, self.frames):
                    actual = cv2.imread(str(images / f"{t:05}.png"))[:, :, ::-1]
                    for ch, i in enumerate((t - 2 * dt, t - dt, t)):
                        # Use original frame pixels, including frames 0 and 1 which
                        # are not present as single-frame dataset samples.
                        src = self.data_root / "source/train/v0" / f"{i:05}" / "color_new.png"
                        b, g, r = cv2.split(cv2.imread(str(src)).astype(np.int32))
                        if kind == "gray":
                            expected = (299*r + 587*g + 114*b + 500) // 1000
                        else:
                            expected = g.copy()
                            expected[::2, ::2] = r[::2, ::2]
                            expected[1::2, 1::2] = b[1::2, 1::2]
                        np.testing.assert_array_equal(actual[14:50, :, ch], expected)
                    label = f"labels/train/v0/{t:05}.txt"
                    self.assertEqual((folder / label).read_bytes(), (self.data / "rgb" / label).read_bytes())
            damaged = self.data / f"bayer3_dt{dt}/images/train/v0/00009.png"
            damaged.write_bytes(b"bad")
            self.run_cli(*args, script="verify_dataset", success=False)
            self.run_cli(*args)
            self.run_cli(*args, script="verify_dataset")
        for dt in ("1", "2", "4"):
            self.run_cli("--stage", "test", "--dt", dt)
            self.run_cli("--stage", "test", "--dt", dt, script="verify_dataset")
        folders = list(self.data.glob("*/images/test/v3"))
        self.assertEqual(len(folders), 9)
        for folder in folders:
            self.assertEqual(sorted(p.stem for p in folder.glob("*.png")), ["00008", "00009", "00010"])

    def test_invalid(self):
        for script in ("prepare_dataset", "verify_dataset", "train", "evaluate"):
            for dt, mode in (("2", "rgb"), ("4", "gray1"), ("3", "bayer3"), ("0", "gray3")):
                self.run_cli("--format", mode, "--dt", dt, "--dry-run", script=script, success=False)
        self.assertFalse(self.data.exists())

    def test_scratch_resume_and_seed(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                   YOLO_CONFIG_DIR=str(self.exp / "settings"), OMP_NUM_THREADS="1")
        interrupt = """
import sys
sys.path.insert(0, 'scripts')
import train
from training_logs import LoggedPoseTrainer as Trainer
original = Trainer.log_epoch
def pause(self):
    original(self)
    raise KeyboardInterrupt
Trainer.log_epoch = pause
try:
    train.main()
except KeyboardInterrupt:
    pass
"""
        def execute(*args):
            r = subprocess.run([sys.executable, "-B", *args], cwd=self.exp, env=env,
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout[-650:] + r.stderr[-1250:])

        digests = []
        for mode, dt, seed in (("gray3", 4, 0), ("bayer3", 2, 0), ("gray3", 4, 1)):
            common = ("--format", mode, "--dt", str(dt))
            args = (*common, "--init", "scratch", "--seed", str(seed))
            self.run_cli("--stage", "main", *common)
            name = f"main_{mode}_dt{dt}_scratch_seed{seed}_wsl_b64"
            result = self.exp / "results" / name
            log = result / "run_info.json"
            first = not digests
            if first:
                execute("-c", interrupt, "--stage", "main", *args)
                saved = json.loads(log.read_text())
                self.assertEqual(saved["attempts"][0]["status"], "interrupted")
                execute("scripts/train.py", "--stage", "main", *args, "--resume")
            else:
                execute("scripts/train.py", "--stage", "main", *args)
            info = json.loads(log.read_text())
            self.assertIsNone(info["attempts"][0]["source"])
            self.assertFalse(info["attempts"][0]["arguments"]["pretrained"])
            self.assertEqual(info["attempts"][-1]["last_epoch"], 3)
            if first:
                self.assertEqual(info["attempts"][-1]["start_epoch"], 2)
                self.assertEqual(info["initial_parameters_sha256"], saved["initial_parameters_sha256"])
                self.run_cli("--stage", "test", *common)
                execute("scripts/evaluate.py", "--stage", "test", *args)
                self.assertTrue((self.exp / "results" / (name + "_test") / "metrics.json").exists())
            self.assertEqual((info["init"], info["dt"]), ("scratch", dt))
            sample = json.loads((result / "input_samples/sample_000/stats.json").read_text())
            symbol = "Y" if mode == "gray3" else "M"
            self.assertEqual([x["name"] for x in sample["channels"]],
                             [f"{symbol}(t-{2*dt})", f"{symbol}(t-{dt})", f"{symbol}(t)"])
            digests.append(info["initial_parameters_sha256"])
        self.assertEqual(digests[0], digests[1])
        self.assertNotEqual(digests[0], digests[2])
        self.assertFalse((self.exp / "weights/yolo26n-pose.pt").exists())
