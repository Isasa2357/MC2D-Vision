"""Check UA-DETRAC's frame numbering, MAT geometry, XML join and ignored regions."""
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from datasets.ua_detrac import categories, match_targets
from input_data import detection_labels
from prepare_dataset import dataset_name


class UADetracTest(unittest.TestCase):
    def setUp(self):
        self.seq = SimpleNamespace(name="MVI_trial", frames=4, positives=1)
        self.xml = ET.fromstring("""
            <sequence name="MVI_trial">
              <ignored_region><box left="30" top="10" width="12" height="8"/></ignored_region>
              <frame num="3"><target_list>
                <target id="3"><box left="30" top="11" width="3" height="5"/>
                  <attribute vehicle_type="car"/></target>
                <target id="88"><box left="1" top="1.5" width="15" height="7.1"/>
                  <attribute vehicle_type="van"/></target>
              </target_list></frame>
            </sequence>""")
        self.gt = dict(frameNums=np.arange(1, 5))
        for key, val in zip("XYWH", [8.5, 9, 15, 7]):
            self.gt[key] = np.array([[0.], [0.], [val], [0.]])

    def test_join(self):
        boxes = match_targets(self.seq, self.xml, self.gt)
        self.assertEqual(boxes[3][0], (3, 88, 0, (0., 1., 15., 7.)))
        self.assertEqual([r[0] for r in boxes[3] if r[2]], [1, 2, 3, 4])
        for n in range(1, 5):
            label, ann = detection_labels(boxes[n], 960, 540, (.4, .4), (0, 84), 384, n)
            self.assertEqual(len(ann), 4 + int(n == 3))
            if n == 3:
                self.assertEqual(label.split()[0], b"2")
                self.assertEqual(ann[0]["track_id"], 88)
                np.testing.assert_allclose(ann[0]["bbox"], [0, 84.4, 6, 2.8])
            else:
                self.assertEqual(label, b"")

    def test_wrong_match(self):
        self.gt["X"][2] = 34
        with self.assertRaisesRegex(ValueError, "MAT/XML match"):
            match_targets(self.seq, self.xml, self.gt)

    def test_bad_frame_number(self):
        self.gt["frameNums"][2] = 4
        with self.assertRaisesRegex(ValueError, "frame numbers"):
            match_targets(self.seq, self.xml, self.gt)

    def test_aliases(self):
        for alias in ("UA-DETRAC", "ua_detrac", "uadetrac"):
            self.assertEqual(dataset_name(alias), "ua_detrac")
        self.assertEqual([c["name"] for c in categories()], ["car", "bus", "van", "others"])
