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
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def best_file(run, checkpoint):
    if checkpoint["epoch"] == checkpoint["best_epoch"]:
        save_weights(run.weights / "best.pt",
                     {key: checkpoint[key] for key in ("identity", "epoch", "ema", "best_map")})


def update_ema(ema, model, updates, cfg, pairs=None):
    import torch
    if pairs is None:
        state = model.state_dict()
        pairs = [(v, state[k]) for k, v in ema.state_dict().items() if v.is_floating_point()]
    dest, source = zip(*pairs)
    decay = cfg["ema"] * (1 - math.exp(-updates / cfg["ema_tau"]))
    with torch.no_grad():
        torch._foreach_lerp_(dest, source, 1 - decay)


def epoch_train(model, ema, optimizer, train, run, device, epoch, updates, initial):
    from diagnostics import channels, input_layer, samples, summarize
    import torch
    from models.detectors import criterion, loss_for

    cfg = run.settings
    model.train()
    criterion(model, run, epoch)
    train.sampler.generator.manual_seed(run.seed + epoch)
    sums = {}
    seen = 0
    start = time.monotonic()
    state = model.state_dict()
    pairs = [(v, state[k]) for k, v in ema.state_dict().items() if v.is_floating_point()]
    layer = input_layer(model, run)
    gradients, norms = [], []
    wait = 0.
    tick = time.monotonic()
    for step, (pixels, ids, labels) in enumerate(train):
        wait += time.monotonic() - tick
        x = pixels.to(device, non_blocking=True).float().div_(255)
        if step == 0:
            samples(run, epoch, x, ids, labels, train.dataset.entries)
        rates(optimizer, cfg, epoch, step, len(train))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, parts = loss_for(model, run, x, labels)
        loss.backward()
        gradients.append(channels(layer.grad).norm(dim=1))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
        norms.append(norm.detach())
        optimizer.step()
        updates += 1
        update_ema(ema, model, updates, cfg, pairs)
        n = len(x)
        seen += n
        # Ultralytics returns a batch-scaled objective. Log its per-image equivalent.
        parts["loss"] = loss.detach() / (n if run.model == "yolo26n" else 1)
        parts["grad_norm"] = norm.detach()
        for key, value in parts.items():
            sums[key] = sums.get(key, 0) + value.float() * n
        if (step+1) % 50 == 0 or step+1 == len(train):
            text = " ".join(f"{k}={float(v)/seen:.4g}" for k, v in sums.items())
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.
            print(f"  {epoch}/{cfg['epochs']} batch {step+1}/{len(train)} "
                  f"{mem:.2f}GiB {text} instances={sum(map(len, labels))} size={run.size}", flush=True)
        tick = time.monotonic()
    averages = {"train/" + k: float(v)/seen for k, v in sums.items()}
    check(all(map(math.isfinite, averages.values())), "Non-finite training statistics")
    averages.update(summarize(run, epoch, layer, initial, gradients, norms))
    seconds = time.monotonic() - start
    return dict(**averages, updates=updates, train_s=seconds, images_s=seen/seconds,
                data_wait_s=wait, train_images=seen, train_batches=len(train),
                **{"lr/" + g["role"]: g["lr"] for g in optimizer.param_groups})


def train(args, run, info, manifest, classes):
    from copy import deepcopy
    import torch
    from faster_coco_eval import COCO
    from detection_data import dataset, loader
    from metrics import detect, metrics, precision_recall
    from models.detectors import adamw, criterion
    from diagnostics import input_layer

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        check(torch.cuda.is_bf16_supported(), "Training requires BF16 support on CUDA")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.utils.deterministic.fill_uninitialized_memory = not args.no_fill
    random.seed(run.seed)
    cfg = run.settings
    base = run.folder(args.data_root)
    model, initial_hash = initialize(run, classes)
    initial = input_layer(model, run).detach().cpu().clone()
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
        valid = ck["identity"] == identity
        if info.get("legacy_code") in COMPATIBLE_CODES:
            valid |= ck["identity"] == dict(identity, code=info["legacy_code"])
        check(valid, "Checkpoint belongs to another condition")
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
    tr, subset = dataset(run, base, manifest, classes, "train", diagnostics=True)
    va, truth = dataset(run, base, manifest, classes, "val", diagnostics=True)
    from detection_data import Images
    probe = Images(base, run, "train", subset["images"], {})
    probe_loader = loader(probe, run, min(args.workers, 2), device)
    probe_gt = COCO(subset)
    save_json(run.results / "train_probe.json", [v[0] for v in probe.entries])
    gt = COCO(truth)
    train_loader = loader(tr, run, args.workers, device, shuffle=True)
    val_loader = loader(va, run, min(args.workers, 4), device)
    save_json(run.results / "counts.json", {"train": len(tr), "val": len(va)})
    while not (reason := stop_reason(cfg, len(rows), best_epoch)):
        epoch = len(rows) + 1
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = now()
        training = epoch_train(model, ema, optimizer, train_loader, run, device, epoch, updates, initial)
        updates = training["updates"]
        start = time.monotonic()
        criterion(ema, run, epoch)
        losses = {}
        detections = detect(ema, run, val_loader, device, losses=losses)
        inferred = time.monotonic()
        scores = metrics(gt, detections) | precision_recall(gt, detections) | losses
        del detections
        elapsed = time.monotonic() - start
        probe_start = time.monotonic()
        train_map = metrics(probe_gt, detect(ema, run, probe_loader, device))["map"]
        probe_s = time.monotonic() - probe_start
        check(math.isfinite(scores["map"]), "Invalid validation AP")
        if scores["map"] > best_map:
            best_epoch, best_map = epoch, scores["map"]
        rows.append(dict(epoch=epoch, **training, **scores, val_s=elapsed,
                         start_utc=started, end_utc=now(), train_probe_map=train_map, probe_s=probe_s,
                         val_forward_loss_s=inferred-start, val_metrics_s=elapsed-(inferred-start),
                         reserved_mib=torch.cuda.max_memory_reserved(device)/2**20 if device.type=="cuda" else 0,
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
        print(f"epoch={epoch} train probe mAP={train_map:.5f} val loss={losses['val/loss']:.4g} "
              f"P={scores['precision']:.4f} R={scores['recall']:.4f} AP50={scores['ap50']:.5f} "
              f"val mAP50-95={scores['map']:.5f} best={best_map:.5f} "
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


# Known compatible releases with unchanged training state and update rules.
LEGACY = {
    "scripts/detection_data.py": "2dd975988e45b7901e395b9fab7b562cff151df7fa37dd5393bce93d2b5d3741",
    "scripts/metrics.py": "c82d93d4ef36640495f46ebc02d9777499ae6831504ba99b680ad3ce47901d77",
    "scripts/models/detectors.py": "f07dbae3f6cc0165b53e2fad0a61ff6851dfa7d226af321491b6d9708f3822b1",
    "scripts/runs.py": "f5eeabe0e0ceecaf23b473fdfad15b5204b34e00a8b6748b0db10d71a0704946",
    "scripts/train.py": "af0989a66df0d16951d2691a38ce03887d727c5cf5ae81823c7e1980dc322eb0",
}

LOGGING_PATCH = {
    "scripts/detection_data.py": "75b30ecda0f373dcfe21f94e00dd6bd38b5d4135b7c61986c30bfc0cf112ec91",
    "scripts/diagnostics.py": "c861f4173d839f266bf136853032b768c35cd6126ddeb3001c827b082f2ce5ee",
    "scripts/metrics.py": "46d00d279300a37de58fef98d82b09b31f6f7a3187ab810e2eaca3a47d51e83e",
    "scripts/models/detectors.py": "3b8c9f63bbf3e0874355c2307f90c1bb87db8934a3a5095c3d58abb5eefb7249",
    "scripts/runs.py": "916762f6e2fce46d94bae92e3785b1995290eadad079af1080bb134e4a7470c7",
    "scripts/train.py": "92ba7078085b9f1c08d36f06cac0f5b4e25375328c5ee51475909def11f99abe",
}

# a255c84 stored the same labels but shared their long-lived storage with workers.
BEFORE_FD_FIX = {
    **LOGGING_PATCH,
    "scripts/runs.py": "2f40c115dd304f4d6ceee970eb4b84aa565214d7afe41afea64d7a01126f24ea",
    "scripts/train.py": "ded0866a5d33a3487ba4f7088a2c0806b7f9104041e6c7855ae6614328d8de5d",
}
COMPATIBLE_CODES = (LEGACY, LOGGING_PATCH, BEFORE_FD_FIX)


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
            for p in sorted((ROOT / "scripts").rglob("*.py")) if p.name in {"runs.py", "train.py", "detectors.py", "metrics.py", "detection_data.py", "diagnostics.py"}}
    identity = dict(run=asdict(run), settings=run.settings, code=code,
                    manifest=digest(run.folder(args.data_root) / run.format / "manifest.json"))
    if step == "resume":
        info = read(run.info)
        if info.get("code") in COMPATIBLE_CODES:
            info.update(legacy_code=info["code"], code=code, legacy_epochs=info.get("epoch", 0))
        check(all(info[k] == v for k, v in identity.items()), "Changed script, manifest or settings")
    else:
        info = dict(**identity, attempts=[])
    attempt = dict(start=now(), fill_uninitialized_memory=not args.no_fill,
                   deterministic_warn_only=True, argv=sys.argv, python=sys.version, platform=platform.platform(),
                   packages={p: version(p) for p in ("torch", "torchvision", "ultralytics",
                             "transformers", "scipy", "faster-coco-eval", "numpy", "opencv-python")})
    info["attempts"].append(attempt)
    info["status"] = "running"
    save_json(run.info, info)
    with (run.results / "console.log").open("a", buffering=1) as log, \
            redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
        try:
            import torch
            from diagnostics import gpu_log
            with gpu_log(run, torch.device(args.device)):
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
