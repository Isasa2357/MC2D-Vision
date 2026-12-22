"""Experiment identities and on-disk state. Importable without PyTorch."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / "datasets" / "MC2D" / ROOT.name / "dataset"
DATASETS = ("animaltrack", "motsynth")
FULL_DATASETS = {"motsynth_full": 20, "ua_detrac_full": 2}
YOLO_MODELS = ("yolo26n", "yolo26s", "yolo26m")
MODELS = (*YOLO_MODELS, "yolos-tiny")
FORMATS = ("rgb", "gray1", "bayer1", "bayer3")
DEFAULT_BATCH = 32
SETTINGS = dict(epochs=300, minimum=30, patience=15, batch=DEFAULT_BATCH, lr=0.001, lrf=0.01,
                warmup=3, bias_lr=0.1, decay=0.0005, betas=[0.937, 0.999],
                clip=10.0, ema=0.9999, ema_tau=2000, max_det=100, conf=0.001,
                optimizer="AdamW", schedule="cosine", augment=False, compile=False,
                init="scratch", dt=1)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def atomic(path, binary=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent,
                                     delete=False) as tmp:
        try:
            yield tmp
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def save_json(path, obj):
    with atomic(path) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


@contextmanager
def lock(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Already running: {path.stem}") from e
        yield f


@dataclass(frozen=True)
class Run:
    dataset: str
    model: str
    format: str
    seed: int
    size: int | str = 384
    smoke: bool = False
    batch_size: int = DEFAULT_BATCH

    @property
    def record(self):
        # Existing YOLO26n / YOLOS-Tiny checkpoints store the legacy batch only in settings.
        data = asdict(self)
        if self.model in MODELS and (self.smoke or self.batch_size == 64):
            del data["batch_size"]
        return data

    @property
    def is_yolo(self):
        return self.model in YOLO_MODELS

    @property
    def yolo_yaml(self):
        check(self.is_yolo, f"Not a YOLO26 model: {self.model}")
        return f"{self.model}.yaml"

    @property
    def width(self):
        return 672 if self.size == "672x384" else self.size

    @property
    def height(self):
        return 384 if self.size == "672x384" else self.size

    @property
    def group(self):
        interval = f"_stride{FULL_DATASETS[self.dataset]}" if self.dataset in FULL_DATASETS else ""
        return f"native_{self.dataset}_{self.model}_{self.size}{interval}_dt1_scratch_seed{self.seed}"

    @property
    def name(self):
        legacy = self.batch_size == 64 or (self.smoke and self.model in MODELS)
        suffix = "" if legacy else f"_bs{self.batch_size}"
        return f"{self.group}_{self.format}{suffix}"

    @property
    def root(self):
        return ROOT / ".runtime/smoke" if self.smoke else ROOT

    @property
    def results(self):
        return self.root / "results" / self.name

    @property
    def weights(self):
        return self.root / "weights" / self.name

    @property
    def initial(self):
        return self.root / "weights" / "initial" / (self.group + ".pt")

    @property
    def info(self):
        return self.results / "run_info.json"

    @property
    def settings(self):
        cfg = dict(SETTINGS, batch=self.batch_size, trainer="ultralytics", eval_weights="ema")
        if self.model == "yolos-tiny":
            cfg.update(trainer="transformers", lr=1e-4, bias_lr=0., decay=1e-4,
                       betas=[0.9, 0.999], clip=0.1, ema=None, ema_tau=None,
                       eval_weights="model", schedule="cosine_with_min_lr")
        if self.dataset in FULL_DATASETS:
            cfg.update(stride=FULL_DATASETS[self.dataset], first_frame_n=3, resize="letterbox")
        if self.smoke:
            cfg.update(epochs=2, minimum=1, patience=1, batch=2, warmup=1)
        return cfg

    def folder(self, data_root):
        suffix = f"stride{FULL_DATASETS[self.dataset]}" if self.dataset in FULL_DATASETS else "dt1"
        return data_root / self.dataset / str(self.size) / suffix


def no_fill_enabled(model, requested):
    return requested and model in YOLO_MODELS


def cli(queue=False, evaluation=False):
    p = argparse.ArgumentParser()
    for key, options, cast, default in (
        ("dataset", (*DATASETS, *FULL_DATASETS), str.lower, None), ("model", MODELS, str.lower, YOLO_MODELS),
        ("format", FORMATS, str.lower, FORMATS), ("seed", None, int, (0, 1)),
    ):
        if queue:
            p.add_argument("--" + key + "s", "--" + key, nargs="+", choices=options,
                           type=cast, default=default)
        else:
            p.add_argument("--" + key, required=key != "seed", type=cast, choices=options, default=0)
    p.add_argument("--size", choices=("384", "512", "672x384"))
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--batch", "--batch-size", type=int, choices=(32, 64), default=DEFAULT_BATCH,
                   help="Batch size (default 32, 64 for legacy runs)")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--device", default="cuda:0", help="cuda:0 / cuda:1 / cpu")
    p.add_argument("--smoke", action="store_true", help="2 short diagnostic epochs, isolated outputs")
    if evaluation:
        p.add_argument("--split", choices=("val", "test"), default="val")
    else:
        p.add_argument("--no-fill", action="store_true",
                       help="Disable filling of uninitialized memory for YOLO26n/s/m only")
        p.add_argument("--dry-run", action="store_true")
        if queue:
            p.add_argument("--fresh", action="store_true",
                           help="Archive selected runs and start at epoch 1. Keep shared initial weights.")
        else:
            p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.smoke and args.batch != DEFAULT_BATCH:
        p.error("--smoke uses a fixed batch of 2. Omit --batch.")
    if queue and args.datasets is None:
        args.datasets = DATASETS if args.size in ("384", "512") else tuple(FULL_DATASETS)
    selected = tuple(args.datasets) if queue else (args.dataset,)
    if args.size is None:
        args.size = "672x384" if selected[0] in FULL_DATASETS else "384"
    if any((d in FULL_DATASETS) != (args.size == "672x384") for d in selected):
        p.error("Use --size 672x384 for motsynth_full and ua_detrac_full only")
    if args.size != "672x384":
        args.size = int(args.size)
    if not queue and not evaluation and args.no_fill and not no_fill_enabled(args.model, args.no_fill):
        print("--no-fill ignored for YOLOS-Tiny. Keeping default memory fill.")
        args.no_fill = False
    args.data_root = args.data_root.expanduser().resolve()
    if str(args.device).isdigit():
        args.device = "cuda:" + args.device
    if args.workers < 0:
        p.error("--workers must be >= 0")
    if queue:
        for values in (args.datasets, args.models, args.formats, args.seeds):
            if len(set(values)) != len(values):
                p.error("duplicate conditions")
    if any(not 0 <= s < 2**32 for s in (args.seeds if queue else [args.seed])):
        p.error("invalid seed")
    return args


def single(args):
    return Run(args.dataset, args.model, args.format, args.seed, args.size, args.smoke, args.batch)


def inputs(run, data_root):
    base = run.folder(data_root)
    folder = base / run.format
    full = run.dataset in FULL_DATASETS
    marker = "manifest.json" if full else "data.yaml"
    check((folder / marker).is_file(), f"Conversion not finished: {folder}")
    recipe = read(base / "recipe.json")
    manifest = read(folder / "manifest.json")
    check((recipe["dataset"], recipe["size"], recipe["dt"], recipe["sample"]) ==
          (run.dataset, run.size, 1, None), f"Wrong data or preview: {base}")
    check(manifest["recipe"] == digest(base / "recipe.json") and manifest["format"] == run.format,
          f"Wrong manifest: {folder}")
    if full:
        check(run.size == "672x384" and
              (recipe["stride"], recipe["first_frame_n"], recipe["geometry"]) == (FULL_DATASETS[run.dataset], 3, "672x378+3+3")
              and recipe["split_sha256"] == digest(ROOT / "metadata" / run.dataset / "split.json"),
              "Wrong geometry, split or sampling interval")
        if run.format != "rgb":
            reference = read(base / "rgb" / "manifest.json")
            check(reference["format"] == "rgb" and reference["recipe"] == manifest["recipe"]
                  and reference["coco_sha256"] == manifest["coco_sha256"]
                  and reference["videos"] == manifest["videos"],
                  f"Annotations or sampling differ from RGB: {folder}")
            records = manifest.get("input_records", {})
            check(all(records.get(v["video"]) == digest(base / ".input_records" / (v["video"] + ".json"))
                      for v in reference["videos"]), f"Changed input records: {folder}")
        videos = manifest["videos"]
        if run.dataset == "motsynth_full":
            check(len(videos) == 764 and all(v["samples"] == 90 for v in videos),
                  "Wrong full MOTSynth sample counts")
        else:
            path = ROOT / "metadata/ua_detrac_full/frames.json"
            lengths = read(path)
            check(recipe["frames_sha256"] == digest(path) and len(videos) == len(lengths) == 100
                  and {v["video"] for v in videos} == set(lengths)
                  and all(v["samples"] == len(range(3, lengths[v["video"]] + 1, recipe["stride"])) for v in videos),
                  "Wrong full UA-DETRAC sample counts")
    expected = read(ROOT / "metadata" / run.dataset /
                    ("proposed_split.json" if run.dataset == "animaltrack" else "split.json"))
    for part, ids in expected.items():
        actual = [v["video"] for v in manifest["videos"] if v["split"] == part]
        check(actual == ids, f"Wrong {part} split: {folder}")
    return manifest, recipe["classes"]


def state(run):
    if not run.info.exists():
        check(not run.results.exists() and not run.weights.exists(),
              f"Existing files without run_info: {run.name}")
        return "start"
    info = read(run.info)
    check(info["run"] == run.record and info["settings"] == run.settings, f"Run mismatch: {run.name}")
    if info["status"] != "completed":
        check(info["status"] in ("running", "interrupted", "failed"), run.name)
        return "resume"
    check(info["epoch"] == run.settings["epochs"] or
          (info["epoch"] >= run.settings["minimum"] and
           info["epoch"] - info["best_epoch"] >= run.settings["patience"]),
          f"Invalid stop record: {run.name}")
    for path in (run.weights / "best.pt", run.weights / "last.pt", run.results / "results.csv"):
        check(path.is_file() and path.stat().st_size and digest(path) == info["hashes"][path.name],
              f"Missing/damaged result: {path}")
    return "skip"
