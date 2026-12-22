"""Prepare one detection dataset in parallel on WSL. Rerun to resume by video."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path

import cv2
import yaml

from datasets.sources import (
    DATASETS as VIDEO_DATASETS, ROOT, SPLITS, categories as video_categories,
    check_source, load, require, selection, sha256,
)
from datasets import ua_detrac
from input_data import MODES, coco_chunks, convert, convert_frames, video_hash

DATASETS = {**VIDEO_DATASETS, "ua_detrac": "UA-DETRAC"}

HOME = Path.home() / "datasets" / "MC2D"


def categories(dataset):
    return ua_detrac.categories() if dataset == "ua_detrac" else video_categories(dataset)


def dataset_name(value):
    return "ua_detrac" if value.lower() in ("ua-detrac", "uadetrac") else value.lower()


def args_for(verify):
    parser = argparse.ArgumentParser(description="Verify converted images" if verify else __doc__)
    parser.add_argument("--dataset", required=True, type=dataset_name, choices=DATASETS)
    parser.add_argument("--size", type=int, choices=(384, 512), default=384)
    parser.add_argument("--format", choices=("all", *MODES), default="all")
    parser.add_argument("--workers", "-j", type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument("--source", type=Path, help="Original dataset folder")
    parser.add_argument("--output-root", type=Path, default=HOME / ROOT.name / "dataset")
    parser.add_argument("--sample", type=int, metavar="N",
                        help="Only first N targets of each video, under a separate sample_N folder")
    if verify:
        parser.add_argument("--deep", action="store_true", help="Recompute every pixel and label")
    else:
        parser.add_argument("--dry-run", action="store_true", help="Verify input files only")
    args = parser.parse_args()
    if args.workers < 1 or (args.sample is not None and args.sample < 1):
        parser.error("workers and sample must be positive")
    args.modes = MODES if args.format == "all" else (args.format,)
    args.source = (args.source or HOME / "dataset" / DATASETS[args.dataset]).expanduser().resolve()
    base = args.output_root.expanduser().resolve()
    if args.sample:
        base /= f"sample_{args.sample}"
    args.out = base / args.dataset / str(args.size) / "dt1"
    if args.out.resolve().is_relative_to(args.source):
        parser.error("Output must be outside the original dataset")
    args.verify = verify
    return args


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode() + b"\n"


def publish(path, chunks, verify=False):
    """Do not replace an existing file with different content."""
    if verify or path.exists():
        expected = hashlib.sha256()
        for chunk in chunks:
            expected.update(chunk)
        require(sha256(path) == expected.hexdigest(), f"Mismatch: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as f:
        for chunk in chunks:
            f.write(chunk)
    temp.replace(path)


def recipe(args, videos):
    files = [Path(__file__), ROOT / "scripts/input_data.py",
             ROOT / "scripts/datasets/sources.py", ROOT / "scripts/datasets/animaltrack.py",
             *(ROOT.parent / "common" / name for name in ("bayer.py", "grayscale.py", "image_utils.py"))]
    if args.dataset == "ua_detrac":
        files += [ROOT / "scripts/datasets/ua_detrac.py",
                  *(ua_detrac.META / name for name in ("checksums.sha256", "sequences.csv", "split.json"))]
    return dict(dataset=args.dataset, size=args.size, dt=1, sample=args.sample,
                opencv=cv2.__version__, classes=categories(args.dataset),
                code={p.relative_to(ROOT.parent).as_posix(): sha256(p) for p in files},
                videos=[dict(name=v.name, split=v.split, video_sha256=v.movie_hash,
                             label_sha256=v.labels_hash) for v in videos])


def record_path(out, video):
    return out / ".records" / (video.name + ".json")


def process(args, index, video):
    cv2.setNumThreads(1)
    if args.dataset != "ua_detrac":
        check_source(video)
    if getattr(args, "dry_run", False):
        if args.dataset == "ua_detrac":
            ua_detrac.annotations(video)
        return "source OK", None
    out = args.out
    record = record_path(out, video)
    markers = {m: out / m / ".done" / (video.name + ".json") for m in args.modes}
    pending = []
    completed = {}
    for mode, marker in markers.items():
        if not marker.exists() and not args.verify:
            require(not (out / mode / "manifest.json").exists(), f"Missing marker: {marker}")
            pending.append(mode)
            continue
        saved = load(marker)
        require(saved["record"] == sha256(record), f"Damaged annotation record: {record}")
        actual = video_hash(out / mode, video, saved["samples"])
        require(saved["sha256"] == actual, f"Damaged output: {mode}/{video.name}")
        completed[mode] = saved

    deep = getattr(args, "deep", False)
    if pending or deep:
        modes = args.modes if deep else pending
        if args.dataset == "ua_detrac":
            generated, hashes = convert_frames(
                video, index, args.size, args.sample, out, modes, deep,
                ua_detrac.WIDTH, ua_detrac.HEIGHT, video.frames, ua_detrac.annotations(video),
                lambda n: ua_detrac.read_frame(video, n))
            if not args.sample:
                require(generated["meta"]["boxes"] == video.positives, f"Lost targets: {video.name}")
        else:
            generated, hashes = convert(video, index, args.size, args.sample, out, modes, compare=deep)
        publish(record, [encode(generated)], args.verify)
        for mode in pending:
            count = generated["meta"]["samples"]
            actual = video_hash(out / mode, video, count)
            require(actual == hashes[mode], f"Write verification failed: {mode}/{video.name}")
            saved = dict(record=sha256(record), samples=count, sha256=actual)
            publish(markers[mode], [encode(saved)])
            completed[mode] = saved
    meta = load(record)["meta"]
    require(all(m["samples"] == meta["samples"] for m in completed.values()), video.name)
    return ("generated " + ",".join(pending) if pending else "checked"), (meta, completed)


def entries(folder, kind):
    # Ultralytics may add its own *.cache index next to a sequence or split.
    return {p.name for p in folder.iterdir()
            if not (kind == "labels" and p.is_file() and p.suffix == ".cache")}


def finalize(args, videos, results):
    out = args.out
    classes = categories(args.dataset)
    annotations = {}
    for split in SPLITS:
        group = [v for v in videos if v.split == split]
        records = [record_path(out, v) for v in group]
        path = out / "annotations" / f"instances_{split}.json"
        publish(path, coco_chunks(records, classes), args.verify)
        annotations[split] = sha256(path)
        stats = [results[v.name][0] for v in group]
        counts = {key: sum(m[key] for m in stats) for key in ("samples", "boxes", "crowd")}
        print(f"{split}: {counts}")
    for mode in args.modes:
        base = out / mode
        for kind in ("images", "labels"):
            folder = base / kind
            require(entries(folder, kind) == set(SPLITS), f"Wrong splits: {folder}")
            for split in SPLITS:
                expected = {v.name for v in videos if v.split == split}
                require(entries(folder / split, kind) == expected,
                        f"Unexpected sequences: {folder / split}")
        spec = dict(path=str(base), names=[c["name"] for c in classes],
                    **{part: f"images/{part}" for part in SPLITS})
        manifest = dict(recipe=sha256(out / "recipe.json"), format=mode, coco_sha256=annotations,
                        videos=[{**results[v.name][0], **results[v.name][1][mode]} for v in videos])
        # Keep a small reference even after the disposable images are removed.
        if not args.sample and args.output_root == HOME / ROOT.name / "dataset":
            folder = ROOT / "metadata" / args.dataset / "manifests"
            ref = folder / f"{args.size}_dt1_{mode}_{manifest['recipe'][:16]}.json"
            publish(ref, [encode(manifest)], args.verify)
        publish(base / "manifest.json", [encode(manifest)], args.verify)
        publish(base / "data.yaml", [yaml.safe_dump(spec, sort_keys=False).encode()], args.verify)
        print(base / "data.yaml")


def check_recipe(config, current, verify):
    # Old MP4 datasets retain the recipe from their original conversion. Allow
    # checking/resuming only the known pre-JPEG revision, with all other keys unchanged.
    if config.exists() and current["dataset"] in VIDEO_DATASETS:
        saved = load(config)
        legacy = {
            f"{ROOT.name}/scripts/prepare_dataset.py": "08dae25aecc4a4dde845f11f63d0824afd9995ca7cf0be91f6ec4a1d56181747",
            f"{ROOT.name}/scripts/input_data.py": "5156291b200c15eb8da7feebd2e0c1fd7cc7ac9fea2528ec1723be37b34c7be2",
        }
        if saved == dict(current, code={**current["code"], **legacy}):
            current = saved
    publish(config, [encode(current)], verify)


def run(args, videos):
    dry = getattr(args, "dry_run", False)
    if not dry:
        out = args.out
        config = out / "recipe.json"
        if not config.exists():
            require(not any(out.iterdir()), f"Refusing to write into unrelated directory: {out}")
        check_recipe(config, recipe(args, videos), args.verify)
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(process, args, i, v): v for i, v in enumerate(videos)}
        try:
            for i, job in enumerate(as_completed(jobs), 1):
                video = jobs[job]
                message, results[video.name] = job.result()
                print(f"[{i}/{len(videos)}] {video.split}/{video.name}: {message}", flush=True)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    if not dry:
        finalize(args, videos, results)


def main(verify=False):
    args = args_for(verify)
    videos = (ua_detrac.selection(args.source) if args.dataset == "ua_detrac"
              else selection(args.dataset, args.source))
    print(f"Source: {args.source}\nOutput: {args.out}\n"
          f"Formats: {', '.join(args.modes)} | workers={args.workers}", flush=True)
    if getattr(args, "dry_run", False):
        run(args, videos)
    else:
        if not verify:
            args.out.mkdir(parents=True, exist_ok=True)
        fd = os.open(args.out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args, videos)
        finally:
            os.close(fd)
    print("OK")


if __name__ == "__main__":
    main()
