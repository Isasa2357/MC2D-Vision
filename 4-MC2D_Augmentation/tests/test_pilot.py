import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plan import FORMATS, METHODS, MOT, MOT_DATA, trial, DATA
from augment import W, H, project, shift, apply
from report import compare


class Tests(unittest.TestCase):
    def test_plan(self):
        jobs = [trial(f, m, 12) for f in FORMATS for m in METHODS]
        self.assertEqual(33, len({r.results for r in jobs}))
        self.assertEqual({"rgb", "bayer1", "bayer3"}, {r.format for r in jobs})
        self.assertEqual(1, len({r.initial for r in jobs}))
        for r in jobs:
            self.assertEqual(
                (1, 32, 300, 30, 15),
                (r.seed, *[r.settings[k] for k in ("batch", "epochs", "minimum", "patience")]),
            )

    def test_motsynth_cache(self):
        from types import SimpleNamespace
        from tempfile import TemporaryDirectory
        from augment import Augmented
        r = trial("bayer3", "none", 8, dataset=MOT)
        self.assertEqual(r.folder(DATA), MOT_DATA)
        self.assertNotEqual(r.results, trial("bayer3", "none", 8).results)
        self.assertEqual(r.settings["stride"], 20)
        ids = (3, 23, 43, 1783)
        src = SimpleNamespace(root=MOT_DATA, labels={}, entries=[
            (n, f"train/000/{n:06d}.png") for n in ids
        ])
        with TemporaryDirectory() as folder:
            aug = Augmented(src, r, {})
            aug.cache = Path(folder)
            with (aug.cache / "000.rgb").open("wb") as f:
                for index, n in enumerate(ids):
                    f.seek(((n - 3) // 20) * 3 * H * W * 3)
                    for lag in range(3):
                        f.write(bytes([index * 3 + lag]) * (H * W * 3))
            for index in range(len(ids)):
                values = [index * 3 + lag for lag in range(3)]
                np.testing.assert_array_equal(aug.clip(index, 3)[:, 0, 0, 0], values)
                self.assertEqual(aug.clip(index, 1)[0, 0, 0, 0], values[-1])
                np.testing.assert_array_equal(aug[index][0][0, 0].numpy(), values)
            del aug

    def test_clip(self):
        src = np.array([[0, 0.5, 0.5, 0.2, 0.2], [-1, 0.5, 0.5, 0.2, 0.2]], np.float32)
        self.assertEqual(0, len(project(src, shift(W, H))))
        np.testing.assert_allclose(project(src, shift(W / 2, 0))[:, 1], 0.95)
        np.testing.assert_allclose(project(src, shift(W / 2, 0))[:, 3], 0.1, atol=1e-6)
        self.assertEqual([-1], project(src, shift(0.59 * W, 0))[:, 0].tolist())

    def test_timing(self):
        clips = [np.full((3, H, W, 3), i * 50, np.uint8) for i in range(4)]
        labels = [np.array([[i, 0.5, 0.5, 0.1, 0.1]], np.float32) for i in range(4)]
        for m in METHODS:
            n = {"mosaic": 4, "mixup": 2}.get(m, 1)
            frames, boxes = apply(m, clips[:n], labels[:n], np.random.default_rng(0), 0.25)
            self.assertEqual(3, len(frames))
            for image in frames[1:]:
                np.testing.assert_array_equal(image, frames[0])
            self.assertEqual(n, len(boxes))
            if m == "mixup":
                self.assertTrue(np.all(frames[0] == 38))
            if m == "mosaic":
                self.assertEqual(4, len(np.unique(frames[0])))

    def test_gains(self):
        def score(v):
            return dict(best=v, avg6_15=v - 2, epoch=12)

        base = {f: score(20) for f in FORMATS}
        current = dict(rgb=score(23), bayer1=score(19), bayer3=score(21))
        result = compare("flip", base, current)
        self.assertEqual(-2, result["best_bayer3_gain_minus_rgb"])
        self.assertEqual(-4, result["avg6_15_bayer1_gain_minus_rgb"])
        self.assertEqual(2, result["best_temporal_gain"])


if __name__ == "__main__":
    unittest.main()
