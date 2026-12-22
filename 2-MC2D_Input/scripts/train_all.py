"""Sequential queue: subprocess per condition, fail fast, safely restart."""

from itertools import product
import signal
import subprocess
import sys

from runs import ROOT, Run, check, cli, digest, inputs, lock, no_fill_enabled, read, state


def plan(args):
    return [Run(dataset, model, fmt, seed, args.size, args.smoke)
            for seed, dataset, model, fmt in product(
                args.seeds, args.datasets, args.models, args.formats)]


def preflight(jobs, data_root):
    """Check only selected datasets and formats, before starting a long queue."""
    identities = {}
    for job in jobs:
        key = (job.dataset, job.size, job.format)
        if key in identities:
            continue
        data, _ = inputs(job, data_root)
        identity = (data["recipe"], data["coco_sha256"])
        if any(other != identity for k, other in identities.items() if k[:2] == key[:2]):
            raise ValueError(f"Source split or annotations differ between formats: {job.dataset}")
        identities[key] = identity


def command(args, job, step):
    cmd = [sys.executable, "-u", str(ROOT / "scripts/train.py"),
           "--dataset", job.dataset, "--model", job.model, "--format", job.format,
           "--size", str(job.size), "--seed", str(job.seed), "--device", args.device,
           "--workers", str(args.workers), "--data-root", str(args.data_root)]
    if no_fill_enabled(job.model, args.no_fill):
        cmd.append("--no-fill")
    if job.smoke:
        cmd.append("--smoke")
    if step == "resume":
        cmd.append("--resume")
    return cmd


def launch(cmd, guard):
    with subprocess.Popen(cmd, pass_fds=(guard.fileno(),), start_new_session=True) as child:
        try:
            status = child.wait()
        except KeyboardInterrupt:
            child.send_signal(signal.SIGINT)
            child.wait()
            raise
    if status:
        raise SystemExit(f"Queue stopped: train.py exited with code {status}")


def queue(args, jobs, guard=None):
    if guard is not None:
        preflight(jobs, args.data_root)
    print(f"{len(jobs)} conditions | device={args.device} | size={args.size}", flush=True)
    if args.no_fill:
        print("--no-fill applies to YOLO26n only. YOLOS-Tiny keeps default memory fill.", flush=True)
    for i, job in enumerate(jobs, 1):
        step = state(job)
        print(f"[{i:02}/{len(jobs):02}] {step:6} {job.name}", flush=True)
        if guard is None:
            continue
        if step == "skip":
            path = job.folder(args.data_root) / job.format / "manifest.json"
            check(read(job.info)["manifest"] == digest(path), f"Changed dataset: {job.name}")
            continue
        launch(command(args, job, step), guard)
        check(state(job) == "skip", f"Missing completion record: {job.name}")
    if guard is not None:
        print("All selected conditions completed.", flush=True)


def main():
    args = cli(queue=True)
    jobs = plan(args)
    if args.dry_run:
        return queue(args, jobs)
    with lock(ROOT / ".runtime/train_all.lock") as guard:
        queue(args, jobs, guard)


if __name__ == "__main__":
    main()
