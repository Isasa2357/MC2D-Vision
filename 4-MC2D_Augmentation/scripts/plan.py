"""EXP-004 pilot. EXP-001 artifacts are read-only."""

from dataclasses import dataclass
from pathlib import Path
import os
import sys

HOME = Path(__file__).resolve().parents[1]
BASE = HOME.parent / "2-MC2D_Input"
sys.path.insert(1, str(BASE / "scripts"))
sys.path.insert(2, str(HOME.parent))
from runs import DATA, Run, check, inputs, digest, read

os.environ.setdefault("YOLO_CONFIG_DIR", str(HOME / ".runtime/yolo"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
FORMATS = ("rgb", "bayer1", "bayer3")
STRENGTH = dict(
    none=0,
    flip=0.5,
    translate=0.10,
    scale=0.30,
    value=0.4,
    saturation=0.7,
    hue=0.015,
    rotate=5.0,
    perspective=0.0001,
    mosaic=0.5,
    mixup=0.1,
)
METHODS = tuple(STRENGTH)
CACHE = DATA.parents[1] / HOME.name / "dataset/ua_train_rgb"
FRAME = 384 * 672 * 3
SEED = 1


UA = "ua_detrac_full"
MOT = "motsynth_full"
MOT_DATA = CACHE.parent / MOT / "672x384/stride20"


def add_dataset(parser):
    parser.add_argument("--dataset", choices=(UA, MOT), default=UA)


def cache_path(dataset):
    return MOT_DATA / "train_rgb" if dataset == MOT else CACHE


class PilotData(Run):
    def folder(self, data_root):
        # Original EXP-002 weights and results stay in place. Its MOTSynth
        # annotations and evaluation PNGs have been adopted by EXP-004.
        if self.dataset == MOT:
            return MOT_DATA
        return super().folder(data_root)


def reference(fmt, dataset=UA):
    check(dataset in (UA, MOT), "Unsupported dataset")
    return PilotData(dataset, "yolo26n", fmt, SEED, "672x384")


@dataclass(frozen=True)
class Trial(PilotData):
    method: str = "none"
    workers: int = 6
    tag: str = "pilot"

    @property
    def root(self):
        return HOME if self.tag == "pilot" else HOME / ".runtime" / self.tag

    @property
    def initial(self):
        return reference(self.format, self.dataset).initial

    @property
    def name(self):
        source = "mot" if self.dataset == MOT else "ua"
        return f"exp004_{source}_26n_seed{self.seed}_{self.method}_{self.format}"

    @property
    def settings(self):
        return dict(
            super().settings,
            augment=self.method != "none",
            method=self.method,
            strength=STRENGTH[self.method],
            workers=self.workers,
        )


def trial(fmt, method, workers, tag="pilot", dataset=UA):
    check(fmt in FORMATS and method in METHODS and workers > 0, "Invalid trial")
    return Trial(**vars(reference(fmt, dataset)), method=method, workers=workers, tag=tag)


def video_specs(dataset=UA):
    ref = reference("rgb", dataset)
    manifest, _ = inputs(ref, DATA)
    if dataset == MOT:
        return {i["video"]: 3 * i["samples"] for i in manifest["videos"] if i["split"] == "train"}
    return {i["video"]: 2 * i["samples"] + 1 for i in manifest["videos"] if i["split"] == "train"}


def cache_info(dataset=UA):
    cache = cache_path(dataset)
    data = read(cache / "manifest.json")
    if dataset == MOT:
        check((data["stride"], data["first"], data["offsets"]) == (20, 3, [-2, -1, 0]), "Wrong clips")
    check(data["recipe"] == digest(reference("rgb", dataset).folder(DATA) / "recipe.json"), "Stale cache")
    counts = video_specs(dataset)
    check(data["frames"] == counts and set(data["sha256"]) == set(counts), "Bad cache index")
    for video, count in counts.items():
        check((cache / (video + ".rgb")).stat().st_size == FRAME * count, f"Bad cache: {video}")
    return digest(cache / "manifest.json")
