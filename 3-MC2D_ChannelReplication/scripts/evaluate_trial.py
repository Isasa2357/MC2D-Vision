"""Export predictions for a verified local trial or an EXP-001 reference."""
import argparse
from dataclasses import replace

from plan import configure, options, trials, verify, check
from runs import save_json, lock


def source(trial, reference=None):
    if reference:
        check(not trial.smoke, "No RGB reference for smoke tests")
        return trial.reference(reference)
    if trial.condition == "A" and not trial.smoke and not trial.info.exists():
        return trial.reference()
    return trial


def output(trial, run, split):
    return trial.root / "results" / "evaluation" / run.name / split


def evaluate(trial, args):
    run = source(trial, args.reference)
    info, manifest, classes = verify(run, args.data_root)
    import torch
    from faster_coco_eval import COCO
    from detection_data import dataset, loader
    from channels import architecture, Planes
    from trainer import detect
    from metrics import metrics, precision_recall

    best = torch.load(run.weights/"best.pt", map_location="cpu", weights_only=True)
    ident = best["identity"]
    check(ident["run"] == run.record and ident["classes"] == classes and
          ident["settings"] == run.settings and ident["manifest"] == info["manifest"] and
          ident["initial"] == info["initial_sha256"] and best["epoch"] == info["best_epoch"],
          "Best checkpoint identity mismatch")
    model = architecture(run, classes)
    model.load_state_dict(best["model"], strict=True)
    device = torch.device(args.device)
    model.to(device)
    images, truth = dataset(run, run.folder(args.data_root), manifest, classes, args.split)
    batches = loader(Planes(images, run), run, args.workers, device)
    predictions = detect(model, run, batches, device)
    gt = COCO(truth)
    summary = dict(run=run.name, split=args.split, epoch=best["epoch"], images=len(images),
                   weights_sha256=info["best_sha256"], manifest=info["manifest"],
                   metrics=metrics(gt, predictions) | precision_recall(gt, predictions))
    folder = output(trial, run, args.split)
    save_json(folder/"predictions.json", predictions)
    save_json(folder/"metrics.json", summary)
    print(folder, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--reference", choices=["rgb", "bayer3"])
    args = parser.parse_args()
    configure(args)
    trial = replace(trials()[args.trial], smoke=args.smoke)
    run = source(trial, args.reference)
    with lock(trial.root / ".runtime" / ("eval_" + run.name + ".lock")):
        evaluate(trial, args)


if __name__ == "__main__":
    main()
