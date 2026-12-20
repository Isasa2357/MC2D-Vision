"""Exercise the real conversion CLI against tiny isolated video sequences."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np
import yaml


class TinyExperiment(unittest.TestCase):
    frames = 5

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        original = Path(__file__).resolve().parents[1]
        self.exp = base / "experiment"
        shutil.copytree(original.parent / "common", base / "common")
        shutil.copytree(original / "scripts", self.exp / "scripts")
        (base / "uv.lock").touch()
        (self.exp / "config").mkdir()
        cfg = yaml.safe_load((original / "config/dataset.yaml").read_text(encoding="utf-8"))
        self.data_root = base / "datasets"
        self.data = self.data_root / self.exp.name / "dataset"
        cfg.update(data_root=str(self.data_root), source="source", frames_per_video=self.frames, size=64)
        (self.exp / "config/dataset.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        meta = self.exp / "metadata"
        meta.mkdir()
        self.checks = meta / "checksums.json"
        self.checks.write_text('{"algorithm":"sha256","videos":{}}')
        (meta / "manifest.json").write_text("{}")
        parts = {"train": ["v0", "v1"], "val": ["v2"]}
        (meta / "split.json").write_text(json.dumps({"seed": cfg["split_seed"], "videos": parts}))
        rng = np.random.default_rng(42)
        for seq in ("v0", "v1", "v2"):
            for i in range(self.frames):
                frame = self.data_root / "source/train" / seq / f"{i:05d}"
                frame.mkdir(parents=True)
                img = rng.integers(0, 256, (36, 64, 3), dtype=np.uint8)
                cv2.imwrite(str(frame / "color_new.png"), img)
                cv2.imwrite(str(frame / "gt_seg.png"), np.full_like(img, 2))
                np.save(frame / "location_2d.npy", rng.uniform(.1, .9, (2, 22, 2)))

    def run_cli(self, *args, script="prepare_dataset", success=True):
        if "--format" not in args:
            args = ("--format", "all", *args)
        result = subprocess.run(
            [sys.executable, "-B", self.exp / "scripts" / f"{script}.py", *args],
            cwd=self.exp, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return result.stdout


class ParallelConversionTest(TinyExperiment):
    def test_windows_descriptor_translation_keeps_split_and_source(self):
        self.run_cli("-j", "1")
        result = subprocess.run(
            [sys.executable, "-B", "-c", """
import sys
from unittest.mock import patch
sys.path.insert(0, 'scripts')
import yaml
from experiment import descriptor, dataset_yaml
from verify_dataset import verify

source = dataset_yaml('smoke', 'rgb')
native = descriptor('smoke', 'rgb')
linux = dict(native, path='/mnt/c/tmp/experiment/dataset/rgb')
windows = dict(native, path='C:/tmp/experiment/dataset/rgb')
source.write_text(yaml.safe_dump(windows))
original = source.read_bytes()
with (patch('verify_dataset.descriptor', return_value=linux),
      patch('verify_dataset.shutil.which', return_value='/bin/wslpath'),
      patch('verify_dataset.subprocess.check_output', return_value=linux['path'])):
    local = verify('smoke', 'rgb')
    assert local != source and source.read_bytes() == original
    assert yaml.safe_load(local.read_text()) == linux
    source.write_text(yaml.safe_dump(dict(windows, train=windows['val'])))
    try:
        verify('smoke', 'rgb')
    except ValueError:
        pass
    else:
        raise AssertionError("Changed training split was accepted")
"""], cwd=self.exp, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_parallel_matches_serial_and_repairs_only_damaged_outputs(self):
        self.run_cli("--workers", "0", success=False)
        self.assertIn("Workers: 3", self.run_cli("-j", "8", "--dry-run"))
        data = self.data
        self.assertFalse(data.exists())
        self.run_cli("-j", "1")
        reference = self.checks.read_bytes()
        self.assertEqual(len(json.loads(reference)["videos"]), 15)
        data.rename(self.exp / "serial")
        self.run_cli("--workers", "3")
        self.assertEqual(self.checks.read_bytes(), reference)
        self.assertEqual(self.run_cli("-j", "2").count("generated=0 reused=5"), 3)
        (data / "gray3/images/train/v0/00002.png").write_bytes(b"damaged")
        (data / "rgb/labels/val/v2/00004.txt").unlink()
        self.run_cli(script="verify_dataset", success=False)
        self.assertEqual(self.run_cli("-j", "3").count("generated=1 reused=4"), 2)
        self.run_cli(script="verify_dataset")
        self.assertEqual(self.checks.read_bytes(), reference)

    def test_failure_does_not_publish_bad_video(self):
        path = self.data_root / "source/train/v1/00004/location_2d.npy"
        original = path.read_bytes()
        path.write_bytes(b"broken")
        self.run_cli("-j", "3", success=False)
        self.assertFalse(any(k.endswith("/v1") for k in json.loads(self.checks.read_bytes())["videos"]))
        self.assertFalse((self.data / "rgb/smoke.yaml").exists())
        path.write_bytes(original)
        self.run_cli("-j", "2")
        self.run_cli(script="verify_dataset")


if __name__ == "__main__":
    unittest.main()
