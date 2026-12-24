"""Exercise EXP-006 ordering with the two iterators used by the native Trainer."""
import hashlib
import os
from pathlib import Path
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / ".runtime/testconfig"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
import torch
from plan import trials
from trainer import verify_order


class OrderTests(unittest.TestCase):
    def test_replay_prefetch_and_reject_out_of_order(self):
        for workers, size in [(0, 37), (1, 37), (1, 4), (1, 5)]:
            with self.subTest(workers=workers, size=size):
                ids = torch.arange(size) * 19 + 42
                dataset = torch.utils.data.TensorDataset(ids)
                dataset.entries = [(i, "") for i in ids.tolist()]
                sampler = torch.utils.data.RandomSampler(dataset, generator=torch.Generator())
                loader = torch.utils.data.DataLoader(dataset, batch_size=3, sampler=sampler,
                    num_workers=workers, persistent_workers=workers > 0)
                for seed in (1, 2):
                    sampler.generator.manual_seed(seed)
                    batches = enumerate(loader)
                    batches = enumerate(loader)
                    actual = np.asarray(torch.cat([x for _, (x,) in batches]), dtype="<i8")
                    self.assertEqual(sorted(actual), ids.tolist())
                    before = sampler.generator.get_state()
                    verify_order(loader, seed, hashlib.sha256(actual.tobytes()).hexdigest())
                    self.assertTrue(torch.equal(before, sampler.generator.get_state()))
                    actual[[-1, -2]] = actual[[-2, -1]]
                    with self.assertRaisesRegex(ValueError, "Sample order mismatch"):
                        verify_order(loader, seed, hashlib.sha256(actual.tobytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
