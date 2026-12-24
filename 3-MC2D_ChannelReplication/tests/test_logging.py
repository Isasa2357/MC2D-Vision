"""CPU tests for EXP-006. No external weights required."""
import csv
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from plan import trials
from probe import set_rates
from update_log import UpdateLog
from pair_metrics import (assignment_metrics, capture_assignments, tensor_metrics,
                          vector_metrics, parameter_at)


class Logging(unittest.TestCase):
    def test_position_and_gt(self):
        # Common foreground includes one changed GT. Background never counts as agreement.
        def sample(flags, ids):
            return torch.tensor([flags]).bool(), torch.tensor([ids]), torch.tensor([flags]).float()
        a = sample([1,1,0,1,0], [0,1,0,0,0])
        b = sample([1,0,1,1,0], [0,0,0,2,0])
        d = assignment_metrics(a, b)
        self.assertEqual((d["union"], d["same_gt"], d["reassigned"]), (4,1,1))
        self.assertEqual((d["mask_iou"], d["gt_agreement"]), (.5,.25))
        empty = sample([0], [0])
        self.assertIsNone(assignment_metrics(empty,empty)["gt_agreement"])

    def test_hooks_are_passive(self):
        class Head:
            def __init__(self):
                self.assigner = torch.nn.Identity()
        criterion = SimpleNamespace(one2many=Head(), one2one=Head())
        x = torch.zeros(1, 2)
        vals = (x, x, x.unsqueeze(-1), x.bool(), x)
        with capture_assignments(criterion) as assignments:
            for head in (criterion.one2many, criterion.one2one):
                self.assertIs(head.assigner(vals), vals)
        self.assertEqual(len(assignments), 2)
        self.assertFalse(criterion.one2many.assigner._forward_hooks)

    def test_differences(self):
        a = torch.tensor([1., 1., 0., -1.])
        b = torch.tensor([-1., 1., 0., 0.])
        d = vector_metrics(a,b)
        self.assertEqual(d["flip_rate"], .25)
        self.assertEqual(d["nonzero_flip_rate"], .5)
        self.assertEqual(d["zero_mismatch"], 1)
        self.assertAlmostEqual(d["cosine"], 0.)
        self.assertIsNone(vector_metrics(a,b*0)["cosine"])
        self.assertIsNone(tensor_metrics(a,b*0,0,0)["rel_l2"])
        self.assertAlmostEqual(tensor_metrics(a,b,0,0)["rel_l2"], (5/2)**.5)
        self.assertEqual(parameter_at([("a", 3),("b", 2)], 3), ("b", 0))

    def test_warmup(self):
        run = trials()["exp006_ua_yolo26s_bayer1_D_seed0"]
        groups = [{"param_group":g} for g in ("bias","weight","stem")]
        opt = SimpleNamespace(param_groups=groups)
        set_rates(run, opt, 1, 3222)
        self.assertEqual([g["lr"] for g in groups], [.1,0,0])
        set_rates(run, opt, 2, 3222)
        self.assertAlmostEqual(groups[2]["lr"], .001/3222/3)
        set_rates(run, opt, 1, 0)
        self.assertAlmostEqual(groups[2]["lr"], .001/3)
        self.assertAlmostEqual(groups[0]["lr"], .001)

    def test_training_snapshots(self):
        with tempfile.TemporaryDirectory() as root:
            log = UpdateLog()
            log.inputs([42], [torch.empty(0,5)])
            x = torch.nn.Parameter(torch.ones(1,3,1,1))
            x.grad = torch.full_like(x, 8.)
            groups = [dict(param_group=name,lr=.001,weight_decay=.0005)
                      for name in ("stem", "weight", "bias")]
            log.start(x, groups)
            with torch.no_grad():
                x.add_(.25)
            log.finish(x, torch.tensor(1.), 1)
            run = SimpleNamespace(results=Path(root), settings={"clip":10})
            metrics = log.save(run, 2, [torch.tensor(192.).sqrt()], 9)
            self.assertEqual(metrics["K_step_mean"], .75)
            self.assertGreater(metrics["clip_single_gap_mean"], 0)
            with (run.results/"updates/epoch_002.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["update"], "9")
            self.assertEqual(row["image_ids"], "42")
            self.assertEqual(float(row["single_clip_coef_est"]), 1.)


if __name__ == "__main__":
    unittest.main()
