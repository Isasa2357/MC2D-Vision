"""Run from 2-MC2D_Input with python -m unittest discover -s tests."""

from argparse import Namespace
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from datasets.sources import Video, sha256
from input_data import MODES, detection_labels
from prepare_dataset import run


class DatasetTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "data"
        self.out.mkdir()
        self.args = Namespace(out=self.out, output_root=self.root, dataset="animaltrack",
                              modes=MODES, size=384, sample=None, workers=2, verify=False)

    def movie(self, name):
        path = self.root / f"{name}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 32))
        self.assertTrue(writer.isOpened())
        for n in range(4):
            writer.write(np.full((32, 64, 3), (10 + 35*n, 40 + 35*n, 70 + 35*n), np.uint8))
        writer.release()
        return path

    def sources(self, mot=False):
        videos = []
        for i, split in enumerate(("train", "val", "test"), 1):
            name = f"{i:03}" if mot else f"zebra_{i}"
            path = self.movie(name)
            if mot:
                label = path.with_suffix(".json")
                data = dict(info=dict(seq_name=name), images=[
                    dict(id=90-n, frame_n=n, width=64, height=32) for n in (2, 4, 1, 3)
                ], annotations=[dict(image_id=87, bbox=[0, 0, 32, 32], category_id=1,
                                     iscrowd=c, ped_id=c+8) for c in (0, 1)])
                label.write_text(json.dumps(data))
            else:
                label = path.with_suffix(".txt")
                label.write_text("".join(f"{n},7,{n},0,16,32,1,10,-1\n" for n in range(1, 5)))
            videos.append(Video(name, split, path, label, sha256(path), sha256(label),
                                {"frames": "4"} if mot else None))
        return videos

    def test_channels_coco_and_resume(self):
        videos = self.sources()
        self.args.modes = ("rgb",)
        run(self.args, videos)
        original = self.out / "rgb/images/train/zebra_1/000003.png"
        stamp = original.stat().st_mtime_ns
        self.args.modes = MODES
        run(self.args, videos)
        self.assertEqual(stamp, original.stat().st_mtime_ns)
        cap = cv2.VideoCapture(str(videos[0].movie))
        colors = [cap.read()[1][10, 10, ::-1].astype(int) for _ in range(4)]
        cap.release()
        for mode in MODES:
            base = self.out / mode
            for n in (3, 4):
                sample = f"train/zebra_1/{n:06}"
                pixels = cv2.imread(str(base / "images" / (sample + ".png")))[:, :, ::-1]
                self.assertTrue(np.all(pixels[:96] == 114))
                r, g, b = colors[n-1]
                luma = (299*r + 587*g + 114*b + 500)//1000
                for y, x, ch in ((96, 0, 0), (96, 1, 1), (97, 0, 1), (97, 1, 2)):
                    expect = {"rgb": [r, g, b], "gray1": [luma]*3,
                              "bayer1": [colors[n-1][ch]]*3,
                              "bayer3": [c[ch] for c in colors[n-3:n]]}
                    np.testing.assert_array_equal(pixels[y, x], expect[mode])
                row = (base / "labels" / (sample + ".txt")).read_text()
                np.testing.assert_allclose(np.fromstring(row, sep=" "), [9, (n+8)/64, .5, .25, .5])
            self.assertEqual(yaml.safe_load((base / "data.yaml").read_text())["names"][9], "zebra")
        data = json.loads((self.out / "annotations/instances_train.json").read_text())
        self.assertEqual([i["frame_n"] for i in data["images"]], [3, 4])
        self.assertEqual(data["annotations"][0]["category_id"], 10)
        self.assertEqual(data["annotations"][0]["bbox"], [18, 96, 96, 192])
        self.args.verify = self.args.deep = True
        run(self.args, videos)
        original.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Damaged output"):
            run(self.args, videos)

    def test_motsynth_empty_and_crowd(self):
        videos = self.sources(mot=True)
        self.args.dataset = "motsynth"
        self.args.size = 512
        run(self.args, videos)
        base = self.out / "rgb/labels/train/001"
        self.assertEqual((base / "000003.txt").read_text().split(), ["0", "0.25", "0.5", "0.5", "0.5"])
        self.assertEqual((base / "000004.txt").read_bytes(), b"")
        data = json.loads((self.out / "annotations/instances_train.json").read_text())
        self.assertEqual(len(data["images"]), 2)
        self.assertEqual([a["iscrowd"] for a in data["annotations"]], [0, 1])
        self.assertEqual(len({a["id"] for a in data["annotations"]}), 2)
        self.assertTrue(all(a["image_id"] == data["images"][0]["id"] for a in data["annotations"]))

    def test_clipping_before_padding(self):
        boxes = [(1, 1, 0, [-10, -5, 30, 10]), (1, 2, 0, [-10, 0, 4, 5])]
        line, ann = detection_labels(boxes, 100, 50, (2, 2), (0, 50), 200, 1)
        self.assertEqual(len(line.splitlines()), 1)
        self.assertEqual(ann[0]["bbox"], [0, 50, 40, 10])
        self.assertEqual(ann[0]["area"], 400)
