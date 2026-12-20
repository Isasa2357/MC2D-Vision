"""Evaluate a saved checkpoint using the built-in YOLO box and pose metrics."""

from experiment import CFG, ROOT, parser, save_json, summary
from training_config import run_name
from verify_dataset import verify


def main():
    p = parser(__doc__)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    summary(args)
    print(f"init={args.init}, seed={args.seed}")
    split = "test" if args.stage == "test" else "val"
    stage = "main" if split == "test" else args.stage
    name = run_name(stage, args.format, args.seed, args.dt, args.init)
    checkpoint = "best_pose.pt" if stage == "main" else "last.pt"
    model = ROOT / "weights" / name / checkpoint
    print(f"Model: {model}\nSplit: {split}")
    if args.dry_run:
        return
    if not model.is_file():
        p.error(f"No checkpoint at {model}")
    data = verify(args.stage, args.format, args.dt)
    from ultralytics import YOLO

    result = YOLO(str(model)).val(
        data=str(data), split=split,
        imgsz=CFG["size"], project=str(ROOT / "results"), name=f"{name}_{split}",
        plots=False, augment=False, rect=False,
    )
    save_json(result.save_dir / "metrics.json", {k: float(v) for k, v in result.results_dict.items()})


if __name__ == "__main__":
    main()
