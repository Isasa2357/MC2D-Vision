"""Run or resume one EXP-004 condition."""

import argparse
from dataclasses import replace
import platform
import sys
import traceback

from plan import add_dataset, BASE, HOME, DATA, FORMATS, METHODS, cache_info, check, trial
from runs import digest, inputs, lock, read, save_json, state
from train import Tee, initialize, now, stop_reason


def execute(run, args):
    from contextlib import redirect_stdout, redirect_stderr
    from importlib.metadata import version

    step = state(run)
    if step == "skip":
        print("Already complete:", run.name)
        return
    if step == "resume" and not args.resume:
        raise SystemExit("Use --resume to continue this condition.")
    manifest, classes = inputs(run, args.data_root)
    backend = "ultra_trainer"
    paths = [
        backend + ".py",
        "native_log.py",
        "runs.py",
        "train.py",
        "models/detectors.py",
        "metrics.py",
        "detection_data.py",
        "diagnostics.py",
    ]
    code = {"scripts/" + name: digest(BASE / "scripts" / name) for name in paths}
    code.update(
        {
            "pilot/" + p.name: digest(p)
            for p in (HOME / "scripts").glob("*.py")
            if p.stem in ("plan", "augment", "pilot_trainer", "train_trial")
        }
    )
    code["cache"] = cache_info(run.dataset)
    check(run.initial.is_file(), "Missing EXP-001 initialization")
    identity = dict(
        run=run.record,
        settings=run.settings,
        code=code,
        manifest=digest(run.folder(args.data_root) / run.format / "manifest.json"),
    )
    if step == "resume":
        info = read(run.info)
        check(all(info[k] == v for k, v in identity.items()), "Changed script, manifest or settings")
    else:
        info = dict(**identity, attempts=[])
    attempt = dict(
        start=now(),
        fill_uninitialized_memory=not args.no_fill,
        deterministic_warn_only=True,
        argv=sys.argv,
        python=sys.version,
        platform=platform.platform(),
        packages={
            p: version(p)
            for p in (
                "torch",
                "torchvision",
                "ultralytics",
                "transformers",
                "accelerate",
                "scipy",
                "faster-coco-eval",
                "numpy",
                "opencv-python",
            )
        },
    )
    info["attempts"].append(attempt)
    info["status"] = "running"
    save_json(run.info, info)
    with (
        (run.results / "console.log").open("a", buffering=1) as log,
        redirect_stdout(Tee(sys.stdout, log)),
        redirect_stderr(Tee(sys.stderr, log)),
    ):
        try:
            import torch

            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
            from diagnostics import gpu_log
            from pilot_trainer import PilotExperiment, fit

            with gpu_log(run, torch.device(args.device)):
                exp = PilotExperiment(run, args, info, manifest, classes, initialize, stop_reason)
                if not exp.finished():
                    fit(exp)
                exp.complete()
            info["status"] = "completed"
        except BaseException as e:
            info["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
            traceback.print_exc(file=log)
            raise
        finally:
            attempt.update(end=now(), status=info["status"])
            save_json(run.info, info)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_dataset(p)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--format", choices=FORMATS, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-fill", action="store_true", required=True)
    args = p.parse_args()
    args.device, args.data_root = "cuda:0", DATA
    args.measure, args.force = 0, args.smoke
    run = trial(args.format, args.method, args.workers, f"check/w{args.workers}" if args.smoke else "pilot", dataset=args.dataset)
    if args.smoke:
        run = replace(run, smoke=True)
    with lock(run.root / ".runtime" / (run.name + ".lock")):
        execute(run, args)


if __name__ == "__main__":
    main()
