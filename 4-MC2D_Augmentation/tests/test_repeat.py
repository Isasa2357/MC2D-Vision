import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plan import METHODS, MOT, UA, trial
from repeat import condition, jobs
from report_repeats import aggregate


class TestRepeat(unittest.TestCase):
    def test_matrix(self):
        for ds in [MOT, UA]:
            planned = jobs(ds, (0, 2))
            self.assertEqual(len(planned), 66)
            self.assertEqual(len({r.name for r in planned}), 66)
            self.assertEqual(len({r.initial for r in planned}), 2)
            for seed in (0, 2):
                one = [r for r in planned if r.seed == seed]
                self.assertEqual(len({r.initial for r in one}), 1)
                self.assertEqual([r.method for r in one[:3]], ["none"] * 3)
                self.assertEqual(len({r.method for r in one}), 11)
                for r in one:
                    old = trial(r.format, r.method, 8, dataset=ds)
                    self.assertEqual(r.settings, old.settings)
                    self.assertNotEqual(r.initial, old.initial)
                    self.assertNotEqual(r.results, old.results)
                    self.assertNotEqual(r.weights, old.weights)
                    self.assertEqual(condition(ds, 1, r.method, r.format), old)

    def test_seed_guard(self):
        for seeds in [(0, 0), (1,), (0, 2, 2)]:
            with self.assertRaises(ValueError):
                jobs(MOT, seeds)

    def test_summary(self):
        groups = [[dict(seed=s, method=m, best_rgb_gain=float(s)) for m in METHODS] for s in (0, 1, 2)]
        rows = list(aggregate(groups))
        self.assertEqual(len(rows), 11)
        self.assertTrue(all(x["mean"] == x["sd"] == 1 and x["n"] == 3 for x in rows))


if __name__ == "__main__":
    unittest.main()
