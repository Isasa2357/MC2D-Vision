"""Run or resume one YOLO26n-Pose experiment on a verified dataset."""

from functools import partial

from experiment import CFG, ROOT, parser, summary
from run_log import record_run
from training_config import BATCH, COMPILE, run_name
from verify_dataset import verify


def main():
    p = parser(__doc__, test=False)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="Continue this run from last.pt")
    args = p.parse_args()
    summary(args)
    print(f"init={args.init}, seed={args.seed}")
    name = run_name(args.stage, args.format, args.seed, args.dt, args.init)
    weights = ROOT / "weights" / name
    results = ROOT / "results" / name
    if args.resume:
        model = weights / "last.pt"
    elif args.init == "scratch":
        model = "yolo26n-pose.yaml"
    else:
        model = ROOT / "weights" / "yolo26n-pose.pt"
    print(f"Model: {model}\nRun: {name}")
    print(f"batch={BATCH}, compile={COMPILE}")
    print(f"epochs={CFG['stages'][args.stage]['epochs']}")
    if args.stage == "main":
        stop = CFG["main_early_stopping"]
        print(f"monitor=metrics/mAP50-95(P), min_epochs={stop['min_epochs']}, "
              f"patience={stop['patience']}, checkpoint=best_pose.pt")
    if args.dry_run:
        return
    if not args.resume and (weights.exists() or results.exists()):
        p.error(f"{name} already exists. Use --resume for an interrupted run.")
    if args.resume and not model.is_file():
        p.error(f"No checkpoint at {model}")
    data = verify(args.stage, args.format, args.dt)
    with record_run(results, args) as run:
        print(f"Verified {args.stage}/{args.format} (SHA-256). Model: {model}")
        train(args, name, weights, model, run, data)


def train(args, name, weights, model, run, data):
    from ultralytics import YOLO
    from training_logs import LoggedPoseTrainer

    def save_weights(trainer):
        trainer.wdir = weights
        weights.mkdir(exist_ok=True, parents=True)
        trainer.last, trainer.best = weights / "last.pt", weights / "best.pt"

    scratch = getattr(args, "init", "pretrained") == "scratch"
    net = YOLO(str(model))
    if args.resume and (net.ckpt.get("optimizer") is None or net.ckpt.get("epoch", -1) < 0):
        raise ValueError("This last.pt is already finalized. Cannot resume a completed run.")
    patience = CFG["main_early_stopping"]["patience"] if args.stage == "main" else 0
    if args.resume:
        previous = net.ckpt["train_args"]
        if (previous["epochs"], previous["patience"]) != (CFG["stages"][args.stage]["epochs"], patience):
            raise ValueError("Resume requires the same epoch and patience settings as the checkpoint.")
        if previous.get("name") != name or previous.get("pretrained", True) != (not scratch):
            raise ValueError("Checkpoint run or initialization does not match this request.")
    if scratch and not args.resume:
        if net.ckpt:
            raise ValueError("Scratch requires an architecture without checkpoint weights.")
        run.attempt.update(source=None, source_sha256=None, architecture=str(model))
        run.save()
    else:
        run.record_source(net.ckpt_path)
    net.add_callback("on_pretrain_routine_start", save_weights)
    net.train(
        trainer=partial(LoggedPoseTrainer, run=run),
        data=str(data), project=str(ROOT / "results"), save_dir=str(run.directory),
        name=name, exist_ok=True, resume=args.resume, seed=args.seed, pretrained=not scratch,
        imgsz=CFG["size"], epochs=CFG["stages"][args.stage]["epochs"],
        batch=BATCH, compile=COMPILE, workers=8,
        optimizer="AdamW", lr0=0.001, lrf=0.01, cos_lr=True, warmup_epochs=3,
        weight_decay=0.0005, patience=patience, deterministic=True, plots=False,
        hsv_h=0, hsv_s=0, hsv_v=0, translate=0, scale=0, degrees=0, shear=0,
        perspective=0, fliplr=0, flipud=0, bgr=0, mosaic=0, close_mosaic=0,
        mixup=0, cutmix=0, copy_paste=0, multi_scale=0.0,
    )


if __name__ == "__main__":
    main()
