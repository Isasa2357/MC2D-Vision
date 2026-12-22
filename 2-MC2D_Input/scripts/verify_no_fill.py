"""Compare real MC2D updates with memory filling on and off. No production outputs."""
import argparse
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch

from detection_data import dataset, loader
from diagnostics import input_layer
from models.detectors import adamw, build
from runs import DATA, DATASETS, FORMATS, MODELS, ROOT, Run, check, inputs, save_json
from train import epoch_train


@dataclass(frozen=True)
class Trial(Run):
    folder_override: Path = Path()

    @property
    def root(self):
        return self.folder_override


class FixedBatches:
    """Replay the same tensors while preserving the full epoch's warmup schedule."""
    def __init__(self, batches, steps, seed):
        self.sampler = batches.sampler
        self.dataset = batches.dataset
        self.length = len(batches)
        self.sampler.generator.manual_seed(seed + 1)
        self.items = list(islice(batches, steps))
        check(len(self.items) == steps, "Insufficient training data")

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return self.length


def capture(job, classes, batches, device, fill):
    torch.utils.deterministic.fill_uninitialized_memory = fill
    check(torch.utils.deterministic.fill_uninitialized_memory == fill, "Cannot change fill mode")
    random.seed(job.seed)
    torch.manual_seed(job.seed)
    model = build(job, [c["name"] for c in classes])
    initial = input_layer(model, job).detach().clone()
    model.to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    opt = adamw(model, job.settings)
    stats = epoch_train(model, ema, opt, batches, job, device, 1, 0, initial)
    check(stats["updates"] == len(batches.items), "Unexpected number of updates")
    stats = {k: v for k, v in stats.items() if k.startswith(("train/", "input/", "grad_"))}
    states = {}
    for name, net in (("model", model), ("ema", ema)):
        states[name] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    states["optimizer"] = {f"{i}.{k}": v.detach().cpu()
                           for i, state in opt.state_dict()["state"].items() for k, v in state.items()}
    return stats, states


def differences(left, right):
    """Exact equality. Do not hide small differences behind a tolerance."""
    a, b = left[0], right[0]
    result = {"stats": sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))}
    check(left[1].keys() == right[1].keys(), "Different state groups")
    for group, tensors in left[1].items():
        other = right[1][group]
        check(tensors.keys() == other.keys(), f"Different keys in {group}")
        result[group] = [key for key, x in tensors.items() if x.dtype != other[key].dtype
                         or not torch.equal(x, other[key])]
    return {k: v for k, v in result.items() if v}


def verify(job, classes, batches, device):
    baseline = capture(job, classes, batches, device, True)
    candidate = capture(job, classes, batches, device, False)
    diff = differences(baseline, candidate)
    result = dict(run=job.name, steps=len(batches.items), passed=not diff, differences=diff,
                  loss=baseline[0]["train/loss"], no_fill_loss=candidate[0]["train/loss"])
    if diff:
        del candidate
        repeat = capture(job, classes, batches, device, True)
        result["baseline_repeat_differences"] = differences(baseline, repeat)
        print("  differing items:", {key: len(v) for key, v in diff.items()},
              "baseline reproducible:", not result["baseline_repeat_differences"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="motsynth", choices=DATASETS)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--formats", nargs="+", choices=FORMATS, default=FORMATS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--size", type=int, choices=(384, 512), default=384)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()
    if not 2 <= args.steps <= 32:
        p.error("Use 2 to 32 steps. The first update has zero learning rate for non-bias layers.")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    check(torch.cuda.is_bf16_supported(), "CUDA BF16 support required")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    gpu = torch.cuda.get_device_name(device)
    report = dict(gpu=gpu, torch=str(torch.__version__), cuda=torch.version.cuda, results=[], passed=False)
    name = f"no_fill_{args.dataset}_{'_'.join(args.models)}_{args.size}_cuda{args.device}.json"
    out = ROOT / ".runtime" / name
    save_json(out, report)
    print(f"{gpu} | {torch.__version__} | {args.steps} updates per mode | {out}", flush=True)
    for fmt in args.formats:
        base = Run(args.dataset, args.models[0], fmt, args.seeds[0], args.size)
        spec, classes = inputs(base, args.data_root)
        ds, _ = dataset(base, base.folder(args.data_root), spec, classes, "train")
        for seed in args.seeds:
            batches = FixedBatches(loader(ds, base, 0, device, shuffle=True), args.steps, seed)
            for model in args.models:
                with TemporaryDirectory() as tmp:
                    job = Trial(args.dataset, model, fmt, seed, args.size, folder_override=Path(tmp))
                    result = verify(job, classes, batches, device)
                report["results"].append(result)
                save_json(out, report)
                print("PASS" if result["passed"] else "FAIL", job.name, flush=True)
            del batches
        del ds
    report["passed"] = all(row["passed"] for row in report["results"])
    save_json(out, report)
    if not report["passed"]:
        print(f"Mismatch. Retain default memory fill for failing conditions. See {out}", flush=True)
        raise SystemExit(3)
    print("All selected comparisons matched.")


if __name__ == "__main__":
    main()
