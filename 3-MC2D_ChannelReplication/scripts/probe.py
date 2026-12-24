"""Paired short updates, never used as training checkpoints."""
import argparse
import csv
import math
import sys
from importlib.metadata import version
from datetime import datetime, timezone
from pathlib import Path

from plan import DATA, HOME, check, configure, inputs, trials
from runs import save_json, digest


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", choices=["AC", "DB", "AA"], default="AC")
    p.add_argument("--optimizer", choices=["SGD", "AdamW"], default="AdamW")
    p.add_argument("--clip", choices=["off", "global", "single"], default="off")
    p.add_argument("--dtype", choices=["fp32", "fp64", "bf16"], default="fp32")
    p.add_argument("--warmup", action="store_true",
                   help="Use production LR warmup in optimizer steps (3 x 1074)")
    p.add_argument("--seed", type=int, choices=(0, 1), default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--atol", type=float)
    p.add_argument("--rtol", type=float)
    args = p.parse_args()
    check(1 <= args.steps <= 500 and 1 <= args.batch <= 32, "steps 1..500; batch 1..32")
    if args.atol is None:
        args.atol = 1e-9 if args.dtype == "fp64" else 1e-4
    if args.rtol is None:
        args.rtol = 1e-7 if args.dtype == "fp64" else 1e-3
    check(all(math.isfinite(t) and t >= 0 for t in (args.atol, args.rtol)), "Invalid tolerance")
    return args


def setup(run, classes, args, dtype):
    import torch
    from channels import initialize, split_stem
    from ultralytics.models.yolo.detect import DetectionTrainer
    model, _ = initialize(run, classes, {})
    model.to(device=args.device, dtype=dtype).train()
    stem = model.model[0].conv.weight
    if args.optimizer == "SGD":
        groups = {"weight": [], "bias": [], "stem": [stem]}
        for name, p in model.named_parameters():
            if p is not stem:
                groups["bias" if "bias" in name else "weight"].append(p)
        opt = torch.optim.SGD([dict(params=params, param_group=name) for name, params in groups.items()],
                              lr=0.001, momentum=0., weight_decay=0.)
    else:
        # Same Ultralytics groups as production, including separate weight decay groups.
        trainer = object.__new__(DetectionTrainer)
        opt = trainer.build_optimizer(model, name="AdamW", lr=0.001, momentum=0.937, decay=0.0005)
        split_stem(opt, stem, run)
    return model, opt


def set_rates(run, opt, step, warmup_steps):
    # At most 500 updates: still epoch 0 in the full UA-DETRAC run (cosine multiplier 1).
    cfg = run.settings
    ratio = min((step-1)/warmup_steps, 1.) if warmup_steps else 1.
    for group in opt.param_groups:
        name = group["param_group"]
        target = cfg["lr"] * (run.lr_scale if name == "stem" else 1.)
        start = cfg["bias_lr"] if name == "bias" else 0.
        group["lr"] = target if ratio == 1. else start + ratio*(target-start)


def update(run, model, opt, images, labels, clip, bf16=False):
    import torch
    from channels import check_input
    from pair_metrics import capture_assignments, HEADS
    from models.detectors import targets_for
    x = images[:, :run.channels].contiguous()
    check_input(x, run)
    block = model.model[0]
    stem = block.conv.weight
    opt.zero_grad(set_to_none=True)
    tensors = {}

    def capture(name):
        def store(_, inputs, output):
            tensors[name] = output.detach()
        return store

    if getattr(model, "criterion", None) is None:
        model.criterion = model.init_criterion()
    hooks = [block.conv.register_forward_hook(capture("conv")), block.register_forward_hook(capture("silu"))]
    try:
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=bf16):
            preds = model(x)
            for head in HEADS:
                for part in ("boxes", "scores"):
                    tensors[f"{head}_{part}"] = preds[head][part].detach()
            with capture_assignments(model.criterion) as assigned:
                total, _ = model.loss(targets_for(run, x, labels), preds)
            loss = total.sum()
    finally:
        for h in hooks:
            h.remove()
    tensors["loss"] = loss.detach()
    for name, value in zip(model.criterion.one2one.loss_names, total.detach()):
        tensors["total_"+name] = value
    if bf16:
        check(tensors["conv"].dtype == torch.bfloat16, "BF16 autocast inactive")
    loss.backward()
    with torch.no_grad():
        named = [(n,p) for n,p in model.named_parameters() if p is not stem and p.grad is not None]
        layout = [(n,p.numel()) for n,p in named]
        others = [p for _,p in named]
        tail = torch.cat([p.detach().flatten() for p in others])
        grad = stem.grad
        tensors["grad"] = grad[:, :1].clone()
        tensors["K_before"] = stem.sum(1)
        tensors["tail_grad"] = torch.cat([p.grad.flatten() for p in others])
        spread = (grad - grad[:, :1]).abs().max()
        norm = torch.nn.utils.get_total_norm([grad]+[p.grad for p in others], error_if_nonfinite=True)
        measured = norm
        if clip == "single":
            measured = torch.nn.utils.get_total_norm([grad[:, :1]]+[p.grad for p in others])
        coefficient = min(1., 10./(float(measured)+1e-6)) if clip != "off" else 1.
        values = {"lr_"+g["param_group"]: g["lr"] for g in opt.param_groups}
        values.update({"weighted_"+k: float(v) for k,v in tensors.items() if k.startswith("total_")})
        values.update(conv_dtype=str(tensors["conv"].dtype), loss=float(loss), stem_grad=float(grad.norm()), grad_spread=float(spread),
                      total_grad=float(norm), clip_norm=float(measured), coefficient=coefficient)
        if clip != "off":
            torch.nn.utils.clip_grads_with_norm_(model.parameters(), 10., measured)
        opt.step()
        group = opt.param_groups[-1]
        lr, wd = group["lr"], group["weight_decay"]
        after = tensors["K_after"] = stem.sum(1)
        delta = tensors["K_update"] = after - tensors["K_before"]
        tensors["tail_after"] = torch.cat([p.flatten() for p in others])
        tensors["tail_update"] = tensors["tail_after"] - tail
        values.update(lr=lr, wd=wd, K_before=float(tensors["K_before"].norm()),
                      K_after=float(after.norm()), step_norm=float(delta.norm()),
                      relative_step=float(delta.norm()/(tensors["K_before"].norm()+1e-12)),
                      adaptive_step=float((delta+lr*wd*tensors["K_before"]).norm()),
                      tail_step=float(tensors["tail_update"].norm()))
    return values, tensors, assigned, layout


def main():
    args = arguments()
    configure(args)
    import torch
    from torch.utils.data import DataLoader, RandomSampler
    from channels import Planes
    from detection_data import dataset, collate
    from pair_metrics import compare, HEADS
    import cv2
    cv2.setNumThreads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    registry = trials()
    pair = [registry[f"exp006_ua_yolo26s_bayer1_{c}_seed{args.seed}"] for c in args.pair]
    run = pair[0]
    base = run.folder(args.data_root)
    manifest, classes = inputs(run, args.data_root)
    ds, _ = dataset(run, base, manifest, classes, "train")
    ds = Planes(ds, run)
    sampler = RandomSampler(ds, generator=torch.Generator().manual_seed(args.seed+1))
    batches = DataLoader(ds, batch_size=args.batch, num_workers=args.workers, sampler=sampler,
                         collate_fn=collate)
    dtype = torch.float64 if args.dtype == "fp64" else torch.float32
    bf16 = args.dtype == "bf16"
    if bf16 and args.device.startswith("cuda"):
        check(torch.cuda.is_bf16_supported(), "GPU does not support BF16")
    warmup_steps = round(run.settings["warmup"]*math.ceil(len(ds)/run.settings["batch"])) if args.warmup else 0
    if bf16 and args.device == "cpu":
        # oneDNN lacks BF16 convolution backward on some WSL CPUs.
        torch.backends.mkldnn.enabled = False
    models = [setup(t, classes, args, dtype) for t in pair]
    if dtype == torch.float64:
        # Remove initial FP32 summation round-off for the high-precision diagnostic only.
        if pair[1].channels == 1:
            with torch.no_grad():
                models[1][0].model[0].conv.weight.copy_(
                    models[0][0].model[0].conv.weight.sum(1, keepdim=True))
        torch.set_default_dtype(dtype)
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    schedule = "warmup" if args.warmup else "constant"
    folder = HOME / "results/probes" / f"{args.pair}_{args.optimizer}_{args.clip}_{args.dtype}_{schedule}_{tag}"
    folder.mkdir(parents=True)
    save_json(folder/"settings.json", dict(vars(args), data_root=str(args.data_root),
              source=digest(run.initial), manifest=digest(base/run.format/"manifest.json"),
              torch=str(torch.__version__), ultralytics=version("ultralytics"),
              cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
              warmup_steps=warmup_steps, reference_batch=run.settings["batch"], base_lr=run.settings["lr"],
              constant_lr=None if args.warmup else run.settings["lr"], schema=2, argv=sys.argv, mkldnn=torch.backends.mkldnn.enabled,
              code={name: digest(HOME/"scripts"/name) for name in
                    ("probe.py","channels.py","pair_metrics.py","plan.py")},
              conditions=[t.record for t in pair]))
    print(folder, flush=True)
    with (folder/"steps.csv").open("x", buffering=1) as f:
        first, events = {}, {}
        totals = {h: {"union": 0, "same_gt": 0, "changed_images": 0} for h in HEADS}
        for step, (x, ids, labels) in enumerate(batches, 1):
            x = x.to(device=args.device, dtype=dtype)/255
            labels = [t.to(dtype) for t in labels]
            for t, (_, opt) in zip(pair, models):
                set_rates(t, opt, step, warmup_steps)
            row = dict(step=step, gt_boxes=sum(len(t) for t in labels), image_ids=" ".join(map(str, ids)))
            row.update(compare(*(update(t, m, opt, x, labels, args.clip, bf16)
                                 for t, (m, opt) in zip(pair, models)), args))
            if step == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            for k, v in row.items():
                if k.endswith("_close") and not v:
                    first.setdefault(k, step)
            for head in HEADS:
                for key in totals[head]:
                    totals[head][key] += row[head+"_"+key]
                if row[head+"_changed_images"]:
                    events.setdefault(head+"_assignment_change", step)
            for key in ("tail_grad_opposite_signs", "grad_opposite_signs", "left_lr_stem"):
                if row[key]:
                    events.setdefault(key, step)
            if step == args.steps:
                break
    for counts in totals.values():
        counts["agreement"] = counts["same_gt"]/counts["union"] if counts["union"] else None
    save_json(folder/"summary.json", dict(steps=step, first_outside_tolerance=first,
              first_events=events, assignments=totals))
    print("First step outside tolerance per tensor:", first)


if __name__ == "__main__":
    main()
