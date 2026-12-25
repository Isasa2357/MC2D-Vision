"""Time real YOLO26n optimizer steps, without touching pilot artifacts."""

import argparse
import gc
from copy import copy, deepcopy
import json
from types import SimpleNamespace

from plan import add_dataset, DATA, HOME, cache_info, check, digest, inputs, trial
from train import initialize, stop_reason


def measure(case, args):
    import torch
    from pilot_trainer import PilotExperiment, Measured, fit

    method, workers, *extra = case.split(":")
    check(extra in ([], ["force"]), "Expected method:workers[:force]")
    opts = SimpleNamespace(
        device="cuda:0",
        no_fill=True,
        workers=int(workers),
        data_root=DATA,
        force=bool(extra),
        warmup=args.warmup,
        measure=args.steps,
    )
    run = trial(args.format, method, opts.workers, "bench", dataset=args.dataset)
    check(run.initial.is_file(), "Missing shared weights")
    manifest, classes = inputs(run, DATA)
    info = dict(code={}, manifest=digest(run.folder(DATA) / run.format / "manifest.json"), attempts=[{}])
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    # Reuse immutable CPU annotations. Each case starts with the original model.
    if not hasattr(args, "template"):
        args.template = PilotExperiment(run, opts, info, manifest, classes, initialize, stop_reason)
    exp = copy(args.template)
    exp.model = deepcopy(exp.model)
    exp.info = deepcopy(exp.info)
    exp.run, exp.args, exp.cfg = run, opts, run.settings
    exp.native = run.weights / "native"
    exp.train = copy(exp.train)
    exp.train.fds = {}
    exp.train.run, exp.train.force = run, opts.force
    try:
        fit(exp)
    except Measured:
        return dict(**exp.measurement, dataset=run.dataset, gpu=torch.cuda.get_device_name(), batch=run.batch_size)
    raise RuntimeError("Measurement did not complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_dataset(p)
    p.add_argument("cases", nargs="+", help="method:workers[:force]")
    p.add_argument("--format", default="bayer3")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--warmup", type=int, default=20)
    args = p.parse_args()
    check(0 < args.warmup and 0 < args.steps and args.warmup + args.steps < 1074, "Invalid benchmark length")
    cache_info(args.dataset)
    for case in args.cases:
        row = measure(case, args)
        print(json.dumps(row), flush=True)
        with (HOME / ".runtime/bench.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        gc.collect()
