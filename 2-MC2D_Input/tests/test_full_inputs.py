"""Check MC2D time order, Bayer phase, and restart safety without a real dataset."""
from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_full_inputs as prep
from detection_data import Images
from runs import Run, save_json


class FullInputsTest(unittest.TestCase):
    def test_stride_two_preserves_consecutive_frames(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            record = base / ".records/test.json"
            save_json(record, {})
            item = dict(video="test", split="train", samples=2, record=prep.digest(record))
            folder = base / "rgb/images/train/test"
            folder.mkdir(parents=True)
            def read_frame(seq, n):
                return np.full((540, 960, 3), [n+20, n+10, n], np.uint8)
            for t in (3, 5):
                cv2.imwrite(str(folder / f"{t:06d}.png"), prep.detrac.resize(read_frame(None, t)))
            job = ("ua_detrac_full", base, base, item)
            with patch.object(prep.detrac.ua, "read_frame", side_effect=read_frame):
                sha = prep.convert((*job, False))
                self.assertEqual(prep.convert((*job, True)), sha)
            self.assertEqual(prep.convert((*job, False)), sha)
            entry = dict(id=5, file_name="train/test/000005.png")
            for fmt in prep.MODES:
                run = Run(job[0], "yolo26m", fmt, 0, "672x384")
                x = Images(base, run, "train", [entry], {})[0][0].numpy()
                self.assertTrue((x[:3] == 114).all())
                if fmt == "bayer3":
                    np.testing.assert_array_equal(x[4, 0], [3, 4, 5])
                    np.testing.assert_array_equal(x[5, 1], [23, 24, 25])
                else:
                    self.assertTrue((x == x[:, :, :1]).all())
            (base / "bayer3/images" / entry["file_name"]).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                prep.convert((*job, False))

    def test_stride_twenty_uses_original_triplets(self):
        class Capture:
            n = 0

            def grab(self):
                self.n += 1
                return True

            def read(self):
                return self.grab(), self.n

            def isOpened(self):
                return True

            def release(self):
                pass

        with TemporaryDirectory() as tmp, patch.object(prep.mot, "movie_file", return_value=nullcontext(("video.mp4", "ok"))), \
             patch.object(cv2, "VideoCapture", return_value=Capture()), \
             patch.object(prep.mot, "resize", side_effect=lambda x: x):
            data = prep.frames("motsynth_full", Path(tmp), Path(tmp), "001", range(3, 44, 20),
                               {"meta": {"video_sha256": "ok"}})
            self.assertEqual(list(data), [(3, [1,2,3]), (23, [21,22,23]), (43, [41,42,43])])
