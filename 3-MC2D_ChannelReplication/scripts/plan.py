"""EXP-006 trial registry. The previous experiment is a read-only dependency."""
import csv
from dataclasses import dataclass
from fractions import Fraction
import os
from pathlib import Path
import sys

HOME = Path(__file__).resolve().parents[1]
BASE = HOME.parent / "2-MC2D_Input"
TABLE = HOME / "doc/試行一覧.csv"
sys.path.insert(1, str(BASE / "scripts"))
from runs import DATA, Run, check, digest, read, state, inputs

DATASETS = ("ua_detrac_full", "motsynth_full")


@dataclass(frozen=True)
class Trial(Run):
    condition: str = "A"
    trial_id: str = ""
    channels: int = 3
    lr_scale: float = 1.
    wd_scale: float = 1.

    @property
    def root(self):
        return HOME / ".runtime/smoke" if self.smoke else HOME

    @property
    def name(self):
        return self.trial_id

    def reference(self, fmt=None):
        return Run(self.dataset, self.model, fmt or self.format, self.seed, self.size)

    @property
    def initial(self):
        return self.reference().initial

    @property
    def settings(self):
        return dict(super().settings, condition=self.condition, channels=self.channels,
                    stem_lr_multiplier=self.lr_scale, stem_wd_multiplier=self.wd_scale)


def trials():
    result = {}
    expected = {(ds, fmt, c, seed)
                for ds, fmt, codes in [(DATASETS[0], "bayer1", "ABCD"),
                                       (DATASETS[0], "gray1", "AB"), (DATASETS[1], "bayer1", "ABC")]
                for c in codes for seed in (0, 1)}
    with TABLE.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ds, fmt, c = row["dataset"], row["format"], row["condition"]
            seed = int(row["seed"])
            key = ds, fmt, c, seed
            check(key in expected, f"Duplicate or unscheduled: {key}")
            expected.remove(key)
            tag = "ua" if ds == DATASETS[0] else "mot"
            name = f"exp006_{tag}_yolo26s_{fmt}_{c}_seed{seed}"
            lr, wd = (Fraction(row[k]) for k in ("stem_lr_multiplier", "stem_wd_multiplier"))
            ch = int(row["input_channels"])
            check(ch == (3 if c in "AD" else 1) and lr*wd == 1 and ch*lr == (3 if c in "AC" else 1),
                  f"Bad optimizer settings: {key}")
            run = Trial(ds, "yolo26s", fmt, seed, "672x384", condition=c, trial_id=name,
                        channels=ch, lr_scale=float(lr), wd_scale=float(wd))
            check(row["trial_id"] == name and row["model"] == run.model and
                  row["reference_A_run"] == run.reference().name and
                  row["plan"] == ("reuse_if_verified" if c == "A" else "train"), name)
            result[name] = run
    check(not expected, f"Incomplete table: {expected}")
    return result


def options(parser, queue=False):
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda:0")
    if queue:
        parser.add_argument("--dataset", choices=DATASETS, required=True)
        parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1), default=[0, 1])
    else:
        parser.add_argument("--trial", choices=trials(), required=True, metavar="TRIAL_ID")
        parser.add_argument("--smoke", action="store_true")


def configure(args):
    check(args.workers >= 0, "Negative worker count")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        check(args.device.startswith("cuda:") and args.device[5:].isdigit(), "Use cpu or cuda:N")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        index = int(args.device[5:])
        if visible is not None:
            devices = visible.split(",")
            check(index < len(devices) and devices[index], "No visible GPU at this index")
            os.environ["CUDA_VISIBLE_DEVICES"] = devices[index]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
        args.device = "cuda:0"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(HOME / ".runtime/yolo"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args.data_root = args.data_root.expanduser().resolve()


def environment(attempt):
    env = {k: attempt[k] for k in ("gpu", "precision", "fill_uninitialized_memory", "cuda")}
    env.update({k: attempt["packages"][k] for k in
                ("torch", "torchvision", "ultralytics", "faster-coco-eval")})
    return env


def verify(run, data_root):
    """Check completed trial including the shared initialization and actual manifest."""
    check(state(run) == "skip", f"Not complete: {run.name}")
    info = read(run.info)
    manifest, classes = inputs(run, data_root)
    check(digest(run.folder(data_root) / run.format / "manifest.json") == info["manifest"],
          f"Changed manifest: {run.name}")
    check(info["initial_verified"] and info["input_verified"], "Input/initial verification missing")
    source = info.get("source_initial_sha256", info["initial_sha256"])
    check(source == digest(run.initial), "Source initialization mismatch")
    check(info["best_sha256"] == info["hashes"]["best.pt"], "Best hash mismatch")
    return info, manifest, classes
