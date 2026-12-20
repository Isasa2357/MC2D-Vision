"""Run the main experiment sequentially, one fresh train.py process per condition."""

import argparse
import csv
import json
import signal
import subprocess
import sys

from experiment import CFG, ROOT
from training_config import BATCH, COMPILE, run_name
from verify_dataset import local_dataset_yaml


def action(mode, seed):
    name = run_name("main", mode, seed)
    results = ROOT / "results" / name
    weights = ROOT / "weights" / name
    if not results.exists() and not weights.exists():
        return "start"

    info = json.loads((results / "run_info.json").read_text(encoding="utf-8"))
    if (info["name"], info["stage"], info["format"], info["seed"]) != (name, "main", mode, seed):
        raise ValueError(f"Run metadata mismatch in {results}")
    status = info["attempts"][-1]["status"]
    if status == "running":
        raise ValueError(f"{name} is marked running. Check for a live trainer before manual recovery.")
    last = weights / "last.pt"
    if not last.is_file() or not last.stat().st_size:
        raise ValueError(f"No usable {last}. Preserve and inspect the existing run before restarting.")
    if status in {"interrupted", "failed"}:
        return "resume"
    if status != "completed":
        raise ValueError(f"Unexpected status for {name}: {status}")
    with (results / "results.csv").open(encoding="utf-8", newline="") as stream:
        epochs = [int(row["epoch"]) for row in csv.DictReader(stream)]
    attempt = info["attempts"][-1]
    stopped = (attempt.get("stop_reason") == "pose_patience" and epochs
               and attempt.get("last_epoch") == epochs[-1]
               and epochs[-1] >= CFG["main_early_stopping"]["min_epochs"]
               and epochs[-1] - info["best_pose"]["epoch"] >= CFG["main_early_stopping"]["patience"]
               and (weights / "best_pose.pt").is_file())
    if not epochs or (epochs[-1] != CFG["stages"]["main"]["epochs"] and not stopped):
        raise ValueError(f"{name} did not reach the planned final epoch")
    return "skip"


def launch(mode, seed, resume, lock):
    cmd = [sys.executable, "-u", str(ROOT / "scripts/train.py"),
           "--stage", "main", "--format", mode, "--seed", str(seed)]
    if resume:
        cmd.append("--resume")
    # Keep the queue lock in the child if the parent dies. Forward Ctrl+C once
    # and let train.py finish writing the interrupted attempt before returning.
    with subprocess.Popen(cmd, pass_fds=(lock.fileno(),), start_new_session=True) as child:
        try:
            code = child.wait()
        except KeyboardInterrupt:
            child.send_signal(signal.SIGINT)
            raise
    if code:
        raise RuntimeError(f"{run_name('main', mode, seed)} stopped with exit code {code}")


def run_queue(lock=None):
    modes = CFG["representations"]
    jobs = [(mode, seed) for seed in range(3) for mode in modes]
    print(f"main: {len(jobs)} runs, up to {CFG['stages']['main']['epochs']} epochs each, "
          f"batch={BATCH}, compile={COMPILE}", flush=True)
    if lock is not None:
        for mode in modes:
            local_dataset_yaml("main", mode)
    for i, (mode, seed) in enumerate(jobs, 1):
        name = run_name("main", mode, seed)
        step = action(mode, seed)
        print(f"[{i:02d}/{len(jobs)}] {step:6} {name}", flush=True)
        if lock is None or step == "skip":
            continue
        launch(mode, seed, step == "resume", lock)
        if action(mode, seed) != "skip":
            raise RuntimeError(f"Missing completion record for {name}")
    if lock is not None:
        print(f"All {len(jobs)} runs completed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Show order and state without training")
    if parser.parse_args().dry_run:
        return run_queue()
    if sys.platform != "linux":
        parser.error("Run training in WSL2 after sourcing ./wsl_env.sh")
    import fcntl

    runtime = ROOT / ".runtime"
    runtime.mkdir(exist_ok=True)
    with (runtime / "train_all.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another training queue is already running")
        run_queue(lock)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, KeyError, IndexError, RuntimeError) as exc:
        sys.exit(f"Queue stopped: {exc}")
