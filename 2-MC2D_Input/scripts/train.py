"""Dispatch a single condition to its framework trainer."""

import csv
from datetime import datetime, timezone
import json
import os
import platform
import sys
import traceback

from runs import (ROOT, atomic, check, cli, digest, inputs, lock, read, save_json,
                  single, state)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_weights(path, obj):
    import torch
    with atomic(path, binary=True) as f:
        torch.save(obj, f)


def same_state(a, b):
    import torch
    return a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and
                                        torch.equal(a[k], b[k]) for k in a)


def initialize(run, classes):
    import torch
    from models.detectors import build

    torch.manual_seed(run.seed)
    model = build(run, [c["name"] for c in classes])
    meta = dict(group=run.group, classes=classes)
    with lock(run.root / ".runtime" / (run.group + ".init.lock")):
        if not run.initial.exists():
            save_weights(run.initial, dict(meta=meta, state=model.state_dict()))
        saved = torch.load(run.initial, map_location="cpu", weights_only=True)
        check(saved["meta"] == meta, "Shared initial weights have different categories")
        model.load_state_dict(saved["state"], strict=True)
        check(same_state(model.state_dict(), saved["state"]), "Initial weights differ")
        return model, digest(run.initial)


def stop_reason(cfg, epoch, best):
    if epoch >= cfg["epochs"]:
        return "max_epochs"
    if epoch >= cfg["minimum"] and epoch - best >= cfg["patience"]:
        return "box_patience"
    return None


def save_csv(run, rows):
    with atomic(run.results / "results.csv") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        return self.stream.write(text)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, key):
        return getattr(self.stream, key)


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
    backend = "hf_trainer" if run.model == "yolos-tiny" else "ultra_trainer"
    paths = [backend + ".py", "native_log.py", "runs.py", "train.py", "models/detectors.py",
             "metrics.py", "detection_data.py", "diagnostics.py"]
    code = {"scripts/" + name: digest(ROOT / "scripts" / name) for name in paths}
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
            from native_log import Experiment
            from importlib import import_module
            train = import_module(backend).fit
            with gpu_log(run, torch.device(args.device)):
                exp = Experiment(run, args, info, manifest, classes, initialize, stop_reason)
                if not exp.finished():
                    train(exp)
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
    args = cli()
    run = single(args)
    if args.dry_run:
        print(state(run), run.name, json.dumps(run.settings))
        return
    if args.device.startswith("cuda:"):
        # Both native trainers use the first visible device in a single-process run.
        devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        index = int(args.device.split(":")[1])
        os.environ["CUDA_VISIBLE_DEVICES"] = devices.split(",")[index] if devices else str(index)
        check(bool(os.environ["CUDA_VISIBLE_DEVICES"]), "No visible CUDA device")
        args.device = "cuda:0"
    elif args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        raise ValueError("Use cpu or cuda:N")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with lock(run.root / ".runtime" / (run.name + ".lock")):
        execute(run, args)


if __name__ == "__main__":
    main()
