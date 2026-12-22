"""Evaluate one best validation EMA on val or, explicitly, test."""

from dataclasses import asdict
import os

from runs import cli, single, inputs, read, save_json, check, digest, state


def main():
    args = cli(evaluation=True)
    run = single(args)
    check(state(run) == "skip", f"Training incomplete: {run.name}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from faster_coco_eval import COCO
    from detection_data import dataset, loader
    from metrics import detect, metrics, precision_recall
    from models.detectors import build

    base = run.folder(args.data_root)
    manifest, classes = inputs(run, args.data_root)
    best = torch.load(run.weights / "best.pt", map_location="cpu", weights_only=True)
    identity = best["identity"]
    check(identity["run"] == asdict(run) and identity["classes"] == classes and
          identity["manifest"] == digest(base / run.format / "manifest.json"),
          "Checkpoint does not match these data")
    device = torch.device(args.device)
    model = build(run, [c["name"] for c in classes])
    model.load_state_dict(best["ema"], strict=True)
    model.to(device)
    images, truth = dataset(run, base, manifest, classes, args.split)
    predictions = detect(model, run, loader(images, run, args.workers, device), device)
    gt = COCO(truth)
    scores = metrics(gt, predictions) | precision_recall(gt, predictions)
    folder = run.results / "evaluation" / args.split
    save_json(folder / "predictions.json", predictions)
    summary = dict(run=run.name, split=args.split, epoch=best["epoch"], images=len(images),
                   weights_sha256=read(run.info)["hashes"]["best.pt"], metrics=scores)
    save_json(folder / "metrics.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
