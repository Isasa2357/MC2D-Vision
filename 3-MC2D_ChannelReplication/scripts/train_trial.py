"""Train one planned EXP-006 condition. A is read-only unless explicitly rerun."""
import argparse
from dataclasses import replace
import platform
import sys
import traceback

from plan import BASE, HOME, TABLE, configure, options, trials, verify
from runs import lock, check, digest, inputs, read, save_json, state
from train import Tee, now, stop_reason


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
    check(run.initial.is_file(), f"Missing EXP-001 initialization: {run.initial}")
    sources = ["train.py", "ultra_trainer.py", "native_log.py", "runs.py", "models/detectors.py",
               "metrics.py", "detection_data.py", "diagnostics.py"]
    code = {"base/" + name: digest(BASE / "scripts" / name) for name in sources}
    code.update({name: digest(HOME / "scripts" / name) for name in
                 ("plan.py", "train_trial.py", "channels.py", "trainer.py", "channel_stats.py", "update_log.py")})
    code["table"] = digest(TABLE)
    identity = dict(run=run.record, settings=run.settings, code=code,
                    manifest=digest(run.folder(args.data_root) / run.format / "manifest.json"))
    if step == "resume":
        info = read(run.info)
        check(all(info[k] == v for k, v in identity.items()), "Changed script, manifest or settings")
    else:
        info = dict(**identity, attempts=[])
    attempt = dict(start=now(), fill_uninitialized_memory=not args.no_fill,
                   deterministic_warn_only=True, argv=sys.argv, python=sys.version, platform=platform.platform(),
                   packages={p: version(p) for p in ("torch", "torchvision", "ultralytics",
                             "transformers", "accelerate", "scipy", "faster-coco-eval", "numpy", "opencv-python")})
    info["attempts"].append(attempt)
    info["status"] = "running"
    save_json(run.info, info)
    with (run.results / "console.log").open("a", buffering=1) as log, \
            redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
        try:
            import torch
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
            from diagnostics import gpu_log
            from trainer import ChannelExperiment, fit
            from channels import initialize
            with gpu_log(run, torch.device(args.device)):
                exp = ChannelExperiment(run, args, info, manifest, classes,
                                        lambda r, c: initialize(r, c, info), stop_reason)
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
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-fill", action="store_true")
    parser.add_argument("--rerun-a", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run = replace(trials()[args.trial], smoke=args.smoke)
    reuse = run.condition == "A" and not args.rerun_a and not args.smoke
    if args.dry_run:
        print("audit" if reuse else state(run), run.name, run.settings, run.initial)
        return
    configure(args)
    if reuse:
        info, _, _ = verify(run.reference(), args.data_root)
        print("Verified EXP-001 reference", run.reference().name, info["best_map"])
        return
    check(run.smoke or args.device == "cuda:0", "CPU is for --smoke only")
    with lock(run.root / ".runtime" / (run.name + ".lock")):
        execute(run, args)


if __name__ == "__main__":
    main()
