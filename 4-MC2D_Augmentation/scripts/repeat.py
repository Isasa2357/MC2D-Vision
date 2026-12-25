"""EXP-004: repeat all eleven single-factor conditions for independent seeds."""
import argparse
from dataclasses import replace
import os
import subprocess
import sys

from plan import DATA, FORMATS, HOME, METHODS, MOT, UA, Trial, cache_info, check, inputs
from runs import lock, state

EXTRA_SEEDS = (0, 2)
ALL_SEEDS = (0, 1, 2)


class Repeat(Trial):
    @property
    def initial(self):
        # Use the standard seed-specific initializer in EXP-004. No old RGB
        # checkpoint or seed-1 input IDs are required on the second machine.
        return self.root / "weights" / "initial" / (self.group + ".pt")


def condition(dataset, seed, method, fmt, workers=8):
    check(dataset in (MOT, UA) and seed in ALL_SEEDS, "Invalid dataset or seed")
    check(method in METHODS and fmt in FORMATS, "Invalid method or format")
    cls = Trial if seed == 1 else Repeat
    return cls(dataset, "yolo26n", fmt, seed, "672x384", method=method, workers=workers)


def jobs(dataset, seeds, workers=8):
    check(len(seeds) == len(set(seeds)) and set(seeds) <= set(EXTRA_SEEDS), "Expected distinct seeds 0 and/or 2")
    return [condition(dataset, s, m, f, workers) for s in seeds for m in METHODS for f in FORMATS]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=(UA, MOT), required=True)
    p.add_argument("--seeds", nargs="+", type=int, choices=EXTRA_SEEDS, default=EXTRA_SEEDS)
    p.add_argument("--workers", type=int, choices=(8,), default=8)
    p.add_argument("--no-fill", action="store_true", required=True)
    p.add_argument("--dry-run", action="store_true", help="List planned runs without requiring local data")
    p.add_argument("--check", action="store_true", help="Also verify local data and completed trials, no training")
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--format", choices=FORMATS)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Duplicate seed")
    single = args.method is not None or args.format is not None
    if single and (len(args.seeds) != 1 or not args.method or not args.format):
        p.error("Single trial requires one seed, --method and --format")
    queue = ([condition(args.dataset, args.seeds[0], args.method, args.format, args.workers)]
             if single else jobs(args.dataset, args.seeds, args.workers))
    if args.dry_run and not args.check:
        for index, run in enumerate(queue, 1):
            print(f"[{index:02}/{len(queue)}] plan {run.name}")
        return
    cache_info(args.dataset)
    for fmt in FORMATS:
        inputs(replace(queue[0], format=fmt), DATA)
    if args.check:
        for index, run in enumerate(queue, 1):
            print(f"[{index:02}/{len(queue)}] {state(run)} {run.name}")
        return
    if single:
        from repeat_trial import execute
        run = queue[0]
        with lock(HOME / ".runtime" / (run.name + ".lock")):
            execute(run)
        return
    with lock(HOME / ".runtime/pilot.lock") as guard:
        for index, run in enumerate(queue, 1):
            step = state(run)
            print(f"[{index:02}/{len(queue)}] {step} {run.name}", flush=True)
            if step == "skip":
                continue
            cmd = [sys.executable, "-u", os.path.abspath(__file__), "--dataset", run.dataset,
                   "--seeds", str(run.seed), "--workers", str(run.workers), "--no-fill",
                   "--method", run.method, "--format", run.format]
            subprocess.run(cmd, check=True, pass_fds=(guard.fileno(),))
            check(state(run) == "skip", f"Not complete: {run.name}")


if __name__ == "__main__":
    main()
