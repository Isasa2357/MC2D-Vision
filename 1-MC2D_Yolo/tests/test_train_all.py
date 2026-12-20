"""Test queue order, failure and restart in an isolated project without GPUs."""

import json
import subprocess
import sys
import unittest

import yaml

from test_prepare_dataset import TinyExperiment


@unittest.skipUnless(sys.platform == "linux", "the queue runs on WSL2/Linux")
class QueueTest(TinyExperiment):
    def test_queue(self):
        cfg = self.exp / "config/dataset.yaml"
        options = yaml.safe_load(cfg.read_text())
        options["stages"]["main"] = dict(train=2, val=1, epochs=2)
        cfg.write_text(yaml.safe_dump(options))
        self.run_cli("--stage", "main")
        # Replace only the fixture's training process. Fail the second condition once.
        (self.exp / "scripts/train.py").write_text("""
from experiment import ROOT, parser, save_json
from training_config import run_name
p = parser("stub")
p.add_argument("--seed", type=int)
p.add_argument("--resume", action="store_true")
args = p.parse_args()
assert args.stage == "main"
name = run_name(args.stage, args.format, args.seed)
out = ROOT / "results" / name
weights = ROOT / "weights" / name
assert args.resume == out.exists()
out.mkdir(parents=True, exist_ok=args.resume)
weights.mkdir(parents=True, exist_ok=args.resume)
(weights / "last.pt").write_bytes(b"mock")
with (ROOT / "order").open("a") as f:
    print(args.format, args.seed, args.resume, file=f)
stop = args.format == "gray1" and args.seed == 0 and not args.resume
status = "interrupted" if stop else "completed"
save_json(out / "run_info.json", dict(name=name, stage=args.stage, format=args.format,
          seed=args.seed, attempts=[dict(status=status)]))
if stop:
    raise SystemExit(130)
(out / "results.csv").write_text("epoch\\n1\\n2\\n")
""")

        def queue(*args, success=True):
            proc = subprocess.run([sys.executable, "-B", "scripts/train_all.py", *args],
                                  cwd=self.exp, capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode == 0, success, proc.stdout + proc.stderr)
            return proc.stdout

        order = self.exp / "order"
        self.assertEqual(queue("--dry-run").count("start  main_"), 15)
        self.assertFalse(order.exists())
        queue(success=False)
        self.assertEqual(len(order.read_text().splitlines()), 2)
        self.assertIn("resume main_gray1_seed0", queue())
        expected = [f"{mode} {seed} False" for seed in range(3) for mode in options["representations"]]
        expected.insert(2, "gray1 0 True")
        self.assertEqual(order.read_text().splitlines(), expected)
        self.assertEqual(queue().count("skip   main_"), 15)
        first = self.exp / "results/main_rgb_seed0_wsl_b64"
        (first / "results.csv").write_text("epoch\n1\n")
        queue(success=False)
        info = json.loads((first / "run_info.json").read_text())
        self.assertEqual(info["attempts"][-1]["status"], "completed")
        self.assertEqual(order.read_text().splitlines(), expected)
