"""Run the planned new trials on ONE dataset, one fresh process per trial."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from plan import options, trials, state, check, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser, queue=True)
    parser.add_argument("--no-fill", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    check(len(set(args.seeds)) == len(args.seeds), "Duplicate seeds")
    selected = [r for r in trials().values()
                if r.dataset == args.dataset and r.seed in args.seeds and r.condition != "A"]
    if not args.dry_run:
        for r in selected:
            inputs(r, args.data_root)
            check(r.initial.is_file(), f"Missing EXP-001 initialization: {r.initial}")
    for i, run in enumerate(selected, 1):
        cmd = [sys.executable, str(Path(__file__).with_name("train_trial.py")), "--trial", run.name,
               "--device", args.device, "--data-root", str(args.data_root), "--workers", str(args.workers),
               "--resume"]
        if args.no_fill:
            cmd.append("--no-fill")
        action = state(run)
        print(f"[{i}/{len(selected)}] {action} {shlex.join(cmd)}", flush=True)
        if not args.dry_run and action != "skip":
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
