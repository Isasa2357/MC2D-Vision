"""Run one seed in independent processes. Only EXP-004 pilot files are written."""

import argparse
import subprocess
import sys

from plan import add_dataset, HOME, FORMATS, METHODS, trial, DATA, cache_info, check, digest, inputs, read, reference
from runs import lock, state


def verify_reference(fmt, reuse, dataset):
    ref = reference(fmt, dataset)
    inputs(ref, DATA)
    info = read(ref.info)
    check(digest(ref.initial) == info["initial_sha256"], "Initial state differs")
    check(len(read(ref.results / "input_samples/index.json")["ids"]) == 3, "Missing training IDs")
    if reuse:
        (attempt,) = info["attempts"]
        argv = attempt["argv"]
        check(
            state(ref) == "skip"
            and argv[argv.index("--workers") + 1] == "6"
            and not attempt["fill_uninitialized_memory"]
            and info["manifest"] == digest(ref.folder(DATA) / fmt / "manifest.json"),
            "Baseline differs",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_dataset(p)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--baseline", choices=("train", "reuse"), required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-fill", action="store_true", required=True)
    args = p.parse_args()
    reuse = args.baseline == "reuse"
    check(not reuse or args.workers == 6, "Changed workers require --baseline train")
    cache_info(args.dataset)
    for fmt in FORMATS:
        verify_reference(fmt, reuse, args.dataset)
    jobs = [trial(f, m, args.workers, dataset=args.dataset) for m in METHODS if not reuse or m != "none" for f in FORMATS]
    with lock(HOME / ".runtime/pilot.lock") as guard:
        steps = [state(run) for run in jobs]
        for i, (run, step) in enumerate(zip(jobs, steps), 1):
            print(f"[{i:02}/{len(jobs)}] {step} {run.name}", flush=True)
            if args.dry_run or step == "skip":
                continue
            cmd = [
                sys.executable,
                "-u",
                str(HOME / "scripts/train_trial.py"),
                "--dataset",
                args.dataset,
                "--workers",
                str(run.workers),
                "--method",
                run.method,
                "--format",
                run.format,
                "--no-fill",
                "--resume",
            ]
            subprocess.run(cmd, pass_fds=(guard.fileno(),), check=True)
            check(state(run) == "skip", "Incomplete trial")


if __name__ == "__main__":
    main()
