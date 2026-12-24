"""Small CPU regression tests. No dataset, checkpoints or GPU required."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plan import trials, BASE, HOME
from channels import Planes, split_stem, check_groups
import report
import torch

torch.set_num_threads(1)


class Tests(unittest.TestCase):
    def setUp(self):
        self.runs = trials()
        self.r = {t.condition: t for t in self.runs.values()
                  if t.dataset == "ua_detrac_full" and t.seed == 0 and t.format == "bayer1"}

    def test_registry(self):
        self.assertEqual(len(self.runs), 18)
        self.assertEqual(sum(t.condition != "A" for t in self.runs.values()), 12)
        for t in self.runs.values():
            self.assertTrue(t.weights.is_relative_to(HOME))
            self.assertTrue(t.initial.is_relative_to(BASE))
            self.assertNotEqual(t.results, t.reference().results)

    def test_replica_check(self):
        class Frame:
            entries = [(1, "a.png")]
            root = None
            image = torch.ones(3, 3, 3)

            def __getitem__(self, i):
                return self.image, 1, []

        frame = Frame()
        for code, t in self.r.items():
            d = Planes(frame, t)
            self.assertEqual(d[0][0].shape[-1], 1 if code in "BC" else 3)
        frame.image[0, 0, 2] = 0
        with self.assertRaises(ValueError):
            Planes(frame, self.r["B"])[0]

    def test_matched_adamw_updates(self):
        torch.manual_seed(2)
        init = torch.randn(2, 3, 3, 3, dtype=torch.float64)
        kernels = {}
        for c, t in self.r.items():
            stem = torch.nn.Parameter(init.clone() if t.channels == 3 else init.sum(1, keepdim=True))
            tail = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))
            opt = torch.optim.AdamW([dict(params=[stem, tail], param_group="weight")],
                                    lr=.001, weight_decay=.0005, betas=(.937,.999))
            split_stem(opt, stem, t)
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i+1)/10)
            for _ in range(3):
                check_groups(opt, t)
                self.assertEqual(opt.param_groups[0]["weight_decay"], .0005)
                self.assertIs(opt.param_groups[0]["params"][0], tail)
                stem.grad = torch.ones_like(stem)
                opt.step()
                scheduler.step()
            kernels[c] = stem.detach().sum(1)
        for x,y in ("AC","DB"):
            torch.testing.assert_close(kernels[x], kernels[y], rtol=0, atol=1e-14)
        self.assertGreater(float((kernels["A"]-kernels["B"]).norm()), .0001)

    def test_opposing_seeds(self):
        summary = report.paired_summary(dict(seed0_pt=1.5, seed1_pt=-1.5))
        self.assertEqual(summary["mean_pt"], 0.)
        self.assertEqual(summary["mean_abs_pt"], 1.5)
        self.assertIsNone(report.paired_summary({})["max_abs_pt"])

    def test_matching_epochs(self):
        a = {"updates":"3", "map":"0.32", "clip_coef_mean":"0.1"}
        b = {"updates":"3", "map":"0.30"}
        row, = report.paired_curve("bayer1", 0, "B", "A", {1:a,2:a}, {1:b})
        self.assertAlmostEqual(row["map_pt"], 2.)
        self.assertIsNone(row["clip_coef_mean"])

    def test_missing_pairs(self):
        import csv
        def collect(t, r, args):
            c = getattr(r, "condition", r.format)
            if r.seed == 1 and c == "B":
                raise ValueError("missing")
            return ({"map": .3 if c == "B" else .25},
                    {"source_initial":str(r.seed), "attempts":[{}]}, {})

        args = SimpleNamespace(seeds=[0,1], dataset="motsynth_full", split="val", references_only=False)
        with tempfile.TemporaryDirectory() as tmp, patch.object(report,"HOME", Path(tmp)), \
                patch.object(report,"collect", collect), contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(report.report(args))
            with next(Path(tmp).rglob("paired.csv")).open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["contrast"], "B-A")
            self.assertEqual(row["pairs"], "1")
            self.assertAlmostEqual(float(row["mean_pt"]), 5.)
            self.assertEqual(row["sd_pt"], "")


if __name__ == "__main__":
    unittest.main()
