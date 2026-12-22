"""Sampling, split isolation and geometry for the 100-video RGB experiment."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_ua_detrac_full import BASE, frames, partition, resize, ua
from runs import DATA, Run, read


class UADetracFullTest(unittest.TestCase):
    def test_sampling(self):
        self.assertEqual(list(frames(8)), [3, 5, 7])
        self.assertEqual(list(frames(9)), [3, 5, 7, 9])
        videos, lengths = partition()
        for split, n in (("train", 34366), ("val", 7482), ("test", 28136)):
            ids = {v for v, part in videos.items() if part == split}
            self.assertEqual(sum(len(frames(lengths[v])) for v in ids), n)
            self.assertTrue(set(read(ua.META / "split.json")[split]) <= ids)

    def test_independent_schedules(self):
        for name, stride in [("ua_detrac_full", 2), ("motsynth_full", 20)]:
            run = Run(name, "yolo26n", "rgb", 0, "672x384")
            self.assertEqual(run.settings["stride"], stride)
            self.assertEqual(run.settings["dt"], 1)
            self.assertEqual(run.folder(DATA).name, f"stride{stride}")
            self.assertIn(f"_stride{stride}_dt1_", run.group)
            if name == "ua_detrac_full":
                self.assertEqual(run.folder(DATA), BASE)

    def test_padding(self):
        frame = resize(np.full((540, 960, 3), 128, np.uint8))
        self.assertEqual(frame.shape, (384, 672, 3))
        self.assertTrue(np.all(frame[3:-3] == 128))
        self.assertTrue(np.all(frame[:3] == 114) and np.all(frame[-3:] == 114))
