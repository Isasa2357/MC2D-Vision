"""Regression tests for full MOTSynth geometry, stride and model inputs."""
import json
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from detection_data import dataset
from models.detectors import predict
from prepare_motsynth_full import CATEGORIES, FRAMES, SPLIT, labels, partition, resize
from runs import Run, digest, read


class MotsynthFullTest(unittest.TestCase):
    def test_split(self):
        videos = partition()
        self.assertEqual(len(videos), 764)
        for part, names in read(SPLIT).items():
            self.assertEqual(names, sorted(v for v in videos if videos[v] == part))
        self.assertEqual(len(FRAMES), 90)
        self.assertEqual(list(FRAMES), list(range(3, 1784, 20)))

    def test_resize(self):
        out = resize(np.full((1080, 1920, 3), 72, np.uint8))
        self.assertEqual(out.shape, (384, 672, 3))
        self.assertTrue((out[:3] == 114).all() and (out[-3:] == 114).all())
        self.assertTrue((out[3:-3] == 72).all())

    def test_box_and_target(self):
        frame = dict(category_id=1, ped_id=7, iscrowd=0, bbox=[-20, 0, 1940, 1080])
        blob = json.dumps(dict(
            info=dict(seq_name="001"),
            images=[dict(id=n+10, frame_n=n) for n in range(1, 1801)],
            annotations=[dict(frame, image_id=k+10) for k in (2, 3, 4)]))
        boxes = labels(blob, "001")
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0]["image_id"], 1000003)
        self.assertEqual(boxes[0]["bbox"], [0, 3, 672, 378])
        with TemporaryDirectory() as temp:
            base = Path(temp)
            path = base / "annotations/instances_train.json"
            path.parent.mkdir()
            image = dict(id=1000003, width=672, height=384, file_name="train/001/000003.png")
            path.write_text(json.dumps(dict(categories=CATEGORIES, images=[image], annotations=boxes)))
            manifest = dict(coco_sha256={"train": digest(path)}, videos=[dict(samples=1, split="train")])
            job = Run("motsynth_full", "yolo26n", "rgb", 0, "672x384")
            ds, _ = dataset(job, base, manifest, CATEGORIES, "train")
            np.testing.assert_allclose(ds.labels[1000003], [[0, .5, .5, 1, 378/384]])

    def test_yolos_pixels(self):
        run = Run("motsynth_full", "yolos-tiny", "rgb", 0, "672x384")
        def model(**kwargs):
            return SimpleNamespace(pred_boxes=torch.tensor([[[.5, .5, .5, .5]]]),
                                   logits=torch.tensor([[[1., 0.]]]))
        np.testing.assert_allclose(predict(model, run, None)[0, 0, :4], [168, 96, 504, 288])

    def test_retry_short_and_failed_source_reads(self):
        import errno
        import hashlib
        import io
        from unittest.mock import patch
        from prepare_motsynth_full import copy_exact
        source = bytes(range(256)) * 500
        out = io.BytesIO()
        attempts = []

        def read_part(fd, length, offset):
            attempts.append((offset, length))
            if len(attempts) in (2, 3):
                raise OSError(errno.ENOMEM, "Cannot allocate memory")
            return source[offset:offset + min(16384, length)]

        with patch("prepare_motsynth_full.os.pread", side_effect=read_part), \
             patch("prepare_motsynth_full.time.sleep"):
            sha = copy_exact(1, len(source), out, "test")
        self.assertEqual([o for o, _ in attempts[1:4]], [16384] * 3)
        self.assertLess(attempts[2][1], attempts[1][1])
        self.assertEqual(out.getvalue(), source)
        self.assertEqual(sha, hashlib.sha256(source).hexdigest())

    def test_read_failure_never_emits_truncated_success(self):
        import errno
        import io
        from unittest.mock import patch
        from prepare_motsynth_full import copy_exact
        with patch("prepare_motsynth_full.os.pread", return_value=b""):
            with self.assertRaises(EOFError):
                copy_exact(1, 10, io.BytesIO(), "test")
        with patch("prepare_motsynth_full.os.pread", side_effect=OSError(errno.EIO, "I/O")) as fn:
            with self.assertRaises(OSError):
                copy_exact(1, 10, io.BytesIO(), "test")
            fn.assert_called_once()

    def test_four_formats_one_decode_and_rgb_upgrade(self):
        from unittest.mock import patch
        import cv2
        import prepare_motsynth_full as mot

        class Capture:
            n = 0

            def isOpened(self):
                return True

            def get(self, key):
                return 1800

            def grab(self):
                self.n += 1
                return True

            def retrieve(self):
                n = self.n
                return True, np.full((2, 2, 3), [n+20, n+10, n], dtype=np.uint8)

            def release(self):
                pass

        with TemporaryDirectory() as tmp, patch.object(mot, "FRAMES", range(3, 24, 20)), \
             patch.object(mot, "resize", side_effect=lambda x: x), \
             patch.object(cv2, "VideoCapture", side_effect=lambda *args: Capture()) as factory:
            source = Path(tmp) / "source"
            video, part = "001", "train"
            movie, ann = mot.source_paths(source, video)
            movie.parent.mkdir(parents=True)
            movie.write_bytes(b"mock")
            ann.parent.mkdir(parents=True)
            ann.write_text(json.dumps(dict(info=dict(seq_name=video), annotations=[],
                                           images=[dict(id=n, frame_n=n) for n in range(1, 1801)])))
            for upgrade in (False, True):
                out = Path(tmp) / str(upgrade)
                out.mkdir()
                args = source, out, video, part
                if upgrade:
                    mot.convert(*args, False, rgb_only=True)
                    self.assertFalse((out / "bayer3").exists())
                    with self.assertRaisesRegex(ValueError, "Missing"):
                        mot.convert(*args, True)
                factory.reset_mock()
                meta = mot.convert(*args, False)
                self.assertEqual(mot.convert(*args, False), meta)
                self.assertEqual(mot.convert(*args, True), meta)
                factory.assert_called_once()
                for verify in (False, True):
                    mot.finish(out, {video: part}, {video: meta}, verify)
                for fmt in mot.FORMATS:
                    path = out / fmt / "manifest.json"
                    self.assertEqual(read(path)["format"], fmt)
                    self.assertEqual(digest(path), digest(Path(tmp) / "False" / fmt / "manifest.json"))
                path = out / "bayer3/images/train/001/000023.png"
                bayer = cv2.imread(str(path))[:, :, ::-1]
                np.testing.assert_array_equal(bayer[0, 0], [21, 22, 23])
                np.testing.assert_array_equal(bayer[1, 1], [41, 42, 43])
                path.write_bytes(b"corrupt")
                for verify in (True, False):
                    with self.assertRaisesRegex(ValueError, "PNG checksum"):
                        mot.convert(*args, verify)
