"""Paths, immutable video splits and per-stage dataset descriptors."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "metadata"
CONFIG = ROOT / "config" / "dataset.yaml"
CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
DATA_ROOT = Path(CFG["data_root"]).expanduser()
if not DATA_ROOT.is_absolute():
    raise ValueError("data_root must be an absolute path or start with ~/")
DATA = DATA_ROOT / ROOT.name / "dataset"
SOURCE = DATA_ROOT / CFG["source"]
SPLITS = json.loads((META / "split.json").read_text(encoding="utf-8"))


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    temp.replace(path)


TEMPORAL = ("gray3", "bayer3")
INTERVALS = (1, 2, 4)


def dataset_key(mode, dt=1):
    if dt not in INTERVALS or (dt != 1 and mode not in TEMPORAL):
        raise ValueError(f"Invalid frame interval {dt} for {mode}")
    return mode if dt == 1 else f"{mode}_dt{dt}"


def metadata_file(stem, dt=1):
    suffix = "" if dt == 1 else f"_dt{dt}"
    return META / f"{stem}{suffix}.json"


def first_frame(split, dt):
    # Keep all existing train/val windows. Test the same targets across every run.
    return 2 * (max(INTERVALS) if split == "test" else dt)


def parser(description, *, multiple=False, test=True):
    p = argparse.ArgumentParser(description=description)
    stages = [s for s in CFG["stages"] if test or s != "test"]
    p.add_argument("--stage", choices=stages, default="smoke")
    choices = CFG["representations"] + (["all"] if multiple else [])
    p.add_argument("--format", choices=choices, default="rgb")
    p.add_argument("--dt", type=int, default=1, choices=INTERVALS,
                   help="Frame spacing for gray3/bayer3. With --format all, dt>1 selects only these two.")
    if not multiple:
        p.add_argument("--init", choices=("pretrained", "scratch"), default="pretrained")
    p.add_argument("--dry-run", action="store_true", help="Print the plan without writing files")
    return p


def selections(args):
    if args.format != "all":
        return [args.format]
    return CFG["representations"] if args.dt == 1 else list(TEMPORAL)


def videos(stage):
    if SPLITS["seed"] != CFG["split_seed"]:
        raise ValueError("split_seed and metadata/split.json disagree")
    parts = SPLITS["videos"]
    if set(parts["train"]) & set(parts["val"]):
        raise ValueError("Train and validation videos overlap")
    for split, count in CFG["stages"][stage].items():
        if split == "epochs":
            continue
        ids = parts[split][:count]
        if len(set(ids)) != count:
            raise ValueError(f"Invalid {split} split")
        for seq in ids:
            yield split, seq, SOURCE / ("test" if split == "test" else "train") / seq


def summary(args):
    groups = list(videos(args.stage))
    if args.dt != 1 and args.format not in (*TEMPORAL, "all"):
        raise SystemExit("--dt 2/4 requires --format gray3, bayer3 or all")
    start = first_frame(groups[0][0], args.dt)
    if start >= CFG["frames_per_video"]:
        raise SystemExit("No valid target frames at this interval")
    frames = len(groups) * (CFG["frames_per_video"] - start)
    print(f"dt={args.dt}, target frames {start}..{CFG['frames_per_video'] - 1}")
    print(f"{args.stage}: {len(groups)} videos, {frames} samples per format")
    for mode in selections(args):
        print(f"  {mode}: {DATA / dataset_key(mode, args.dt)}")


def dataset_yaml(stage, mode):
    return DATA / mode / f"{stage}.yaml"


def descriptor(stage, mode):
    """Use explicit video paths so a later larger stage cannot enlarge a small run."""
    result = {"path": (DATA / mode).as_posix(), "names": {0: "hand"}, "kpt_shape": [21, 3]}
    for split, seq, _ in videos(stage):
        result.setdefault(split, []).append(f"images/{split}/{seq}")
    if stage == "test":
        # Ultralytics requires train and val keys even when selecting split=test.
        result.update(train=[], val=list(result["test"]))
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
