"""Train one MC2D condition and select an EMA checkpoint on validation AP."""

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
import platform
import random
import sys
import time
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


def rates(optimizer, cfg, epoch, step, steps):
    phase = (epoch - 1) / max(cfg["epochs"] - 1, 1)
    factor = (1 + math.cos(math.pi * phase)) / 2
    target = cfg["lr"] * (cfg["lrf"] + (1 - cfg["lrf"]) * factor)
    alpha = min(1., ((epoch-1) * steps + step) / max(1, cfg["warmup"] * steps))
    for g in optimizer.param_groups:
        start = cfg["bias_lr"] if g["role"] == "bias" else 0.
        g["lr"] = start * (1 - alpha) + target * alpha


def stop_reason(cfg, epoch, best):
    if epoch >= cfg["epochs"]:
        return "max_epochs"
    if epoch >= cfg["minimum"] and epoch - best >= cfg["patience"]:
        return "box_patience"
    return None


def save_csv(run, rows):
    with atomic(run.results / "results.csv") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def best_file(run, checkpoint):
    if checkpoint["epoch"] == checkpoint["best_epoch"]:
        save_weights(run.weights / "best.pt",
                     {key: checkpoint[key] for key in ("identity", "epoch", "ema", "best_map")})


def epoch_train(model, ema, optimizer, train, run, device, epoch, updates):
    import torch
    from models.detectors import criterion, loss_for

    cfg = run.settings
    model.train()
    criterion(model, run, epoch)
    train.sampler.generator.manual_seed(run.seed + epoch)
    sums = {}
    seen = 0
    start = time.monotonic()
    source = [v for v in model.state_dict().values() if v.is_floating_point()]
    dest = [v for v in ema.state_dict().values() if v.is_floating_point()]
    for step, (pixels, _, labels) in enumerate(train):
        x = pixels.to(device, non_blocking=True).float().div_(255)
        rates(optimizer, cfg, epoch, step, len(train))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, parts = loss_for(model, run, x, labels)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
        optimizer.step()
        updates += 1
        with torch.no_grad():
            decay = cfg["ema"] * (1 - math.exp(-updates / cfg["ema_tau"]))
            torch._foreach_lerp_(dest, source, 1 - decay)
        n = len(x)
        seen += n
        # Ultralytics returns a batch-scaled objective. Log its per-image equivalent.
        parts["loss"] = loss.detach() / (n if run.model == "yolo26n" else 1)
        parts["grad_norm"] = norm.detach()
        for key, value in parts.items():
            sums[key] = sums.get(key, 0) + value.float() * n
        if (step+1) % 50 == 0 or step+1 == len(train):
            print(f"  {epoch}/{cfg['epochs']} batch {step+1}/{len(train)} "
                  f"loss={float(sums['loss'])/seen:.5f}", flush=True)
    averages = {"train/" + k: float(v)/seen for k, v in sums.items()}
    check(all(map(math.isfinite, averages.values())), "Non-finite training statistics")
    seconds = time.monotonic() - start
    return dict(**averages, updates=updates, train_s=seconds, images_s=seen/seconds,
                **{"lr/" + g["role"]: g["lr"] for g in optimizer.param_groups})


def train(args, run, info, manifest, classes):
    from copy import deepcopy
    import torch
    from faster_coco_eval import COCO
    from detection_data import dataset, loader
    from metrics import detect, metrics
    from models.detectors import adamw

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        check(torch.cuda.is_bf16_supported(), "Training requires BF16 support on CUDA")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    random.seed(run.seed)
    cfg = run.settings
    base = run.folder(args.data_root)
    model, initial_hash = initialize(run, classes)
    identity = dict(run=asdict(run), settings=cfg, classes=classes, initial=initial_hash,
                    manifest=info["manifest"], code=info["code"])
    check(info.get("initial_sha256", initial_hash) == initial_hash, "Changed initial file")
    info.update(initial_sha256=initial_hash, initial_verified=True,
                parameters=sum(p.numel() for p in model.parameters()))
    info["attempts"][-1].update(device=str(device), torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else None,
        cuda=torch.version.cuda, precision="bf16" if device.type=="cuda" else "fp32")
    save_json(run.info, info)
    model.to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = adamw(model, cfg)
    last = run.weights / "last.pt"
    rows = []
    best_epoch, best_map, updates = 0, -1., 0
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        check(ck["identity"] == identity, "Checkpoint belongs to another condition")
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        rows, updates = ck["history"], ck["updates"]
        best_epoch, best_map = ck["best_epoch"], ck["best_map"]
        check(len(rows) == ck["epoch"] == rows[-1]["epoch"], "Broken checkpoint history")
        torch.set_rng_state(ck["cpu_rng"])
        if device.type == "cuda" and ck["gpu_rng"] is not None:
            torch.cuda.set_rng_state(ck["gpu_rng"], device)
        best_file(run, ck)
        save_csv(run, rows)
        del ck
        check((run.weights / "best.pt").is_file(), "Missing best checkpoint")
    else:
        check(not info.get("epoch"), "Cannot resume without last.pt")
    print(f"{run.name}: verified initial={initial_hash}, starting epoch {len(rows)+1}", flush=True)
    tr, _ = dataset(run, base, manifest, classes, "train")
    va, truth = dataset(run, base, manifest, classes, "val")
    gt = COCO(truth)
    train_loader = loader(tr, run, args.workers, device, shuffle=True)
    val_loader = loader(va, run, min(args.workers, 4), device)
    save_json(run.results / "counts.json", {"train": len(tr), "val": len(va)})
    while not (reason := stop_reason(cfg, len(rows), best_epoch)):
        epoch = len(rows) + 1
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training = epoch_train(model, ema, optimizer, train_loader, run, device, epoch, updates)
        updates = training["updates"]
        start = time.monotonic()
        detections = detect(ema, run, val_loader, device)
        scores = metrics(gt, detections)
        del detections
        elapsed = time.monotonic() - start
        check(math.isfinite(scores["map"]), "Invalid validation AP")
        if scores["map"] > best_map:
            best_epoch, best_map = epoch, scores["map"]
        rows.append(dict(epoch=epoch, **training, **scores, val_s=elapsed,
                         peak_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else 0))
        ck = dict(identity=identity, model=model.state_dict(), ema=ema.state_dict(),
                  optimizer=optimizer.state_dict(), history=rows, updates=updates,
                  epoch=epoch, best_epoch=best_epoch, best_map=best_map,
                  cpu_rng=torch.get_rng_state(),
                  gpu_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None)
        save_weights(last, ck)
        best_file(run, ck)
        save_csv(run, rows)
        info.update(epoch=epoch, best_epoch=best_epoch, best_map=best_map)
        save_json(run.info, info)
        print(f"epoch={epoch} val mAP50-95={scores['map']:.5f} best={best_map:.5f} "
              f"@{best_epoch} train={training['train_s']:.1f}s val={elapsed:.1f}s", flush=True)
    info.update(epoch=len(rows), best_epoch=best_epoch, best_map=best_map, stop_reason=reason)
    info["hashes"] = {p.name: digest(p) for p in (
        last, run.weights / "best.pt", run.results / "results.csv")}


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
    code = {p.relative_to(ROOT).as_posix(): digest(p)
            for p in sorted((ROOT / "scripts").rglob("*.py")) if p.name in {"runs.py", "train.py", "detectors.py", "metrics.py", "detection_data.py"}}
    identity = dict(run=asdict(run), settings=run.settings, code=code,
                    manifest=digest(run.folder(args.data_root) / run.format / "manifest.json"))
    if step == "resume":
        info = read(run.info)
        check(all(info[k] == v for k, v in identity.items()), "Changed script, manifest or settings")
    else:
        info = dict(**identity, attempts=[])
    attempt = dict(start=now(), argv=sys.argv, python=sys.version, platform=platform.platform(),
                   packages={p: version(p) for p in ("torch", "torchvision", "ultralytics",
                             "transformers", "scipy", "faster-coco-eval", "numpy", "opencv-python")})
    info["attempts"].append(attempt)
    info["status"] = "running"
    save_json(run.info, info)
    with (run.results / "console.log").open("a", buffering=1) as log, \
            redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
        try:
            train(args, run, info, manifest, classes)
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
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    with lock(run.root / ".runtime" / (run.name + ".lock")):
        execute(run, args)


if __name__ == "__main__":
    main()
