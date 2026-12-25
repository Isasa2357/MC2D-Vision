"""Launch one additional seed with the existing EXP-004 Ultralytics trainer."""
from collections import defaultdict
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from importlib.metadata import version
import platform
import sys
import traceback
from types import SimpleNamespace

from plan import BASE, DATA, HOME, MOT, cache_info, check, digest, inputs, read
from runs import save_json, state
from train import Tee, initialize, now, stop_reason

import numpy as np
import torch
from augment import Augmented, W, H
from detection_data import loader
from diagnostics import gpu_log
from native_log import Experiment
from pilot_trainer import CacheProbe, fit


class RepeatExperiment(Experiment):
    """Pilot inputs and probes without the seed-1-only EXP-001 reference checks."""

    def __init__(self, run, args, info, manifest, classes):
        super().__init__(run, args, info, manifest, classes, initialize, stop_reason)
        crowds = defaultdict(list)
        for obj in read(run.folder(DATA) / "annotations/instances_train.json")["annotations"]:
            if obj["iscrowd"]:
                x, y, w, h = obj["bbox"]
                crowds[obj["image_id"]].append([-1, (x+w/2)/W, (y+h/2)/H, w/W, h/H])
        self.train = Augmented(self.train, run, crowds)
        if run.dataset == MOT:
            probe = CacheProbe(self.probe_loader.dataset, replace(run, method="none"), {})
            self.probe_loader = loader(probe, run, min(args.workers, 2), self.device)
        check(info["initial_sha256"] == digest(run.initial), "Changed shared initialization")

    def begin(self, epoch):
        super().begin(epoch)
        self.train.epoch[0] = epoch
        self.totals = np.zeros(9)
        self.ids = []
        self.wait_times = []

    def inputs(self, images, ids, labels):
        self.ids.extend(ids)
        super().inputs(images, ids, labels)


def execute(run):
    step = state(run)
    if step == "skip":
        print("Already complete:", run.name)
        return
    args = SimpleNamespace(device="cuda:0", data_root=DATA, workers=run.workers,
                           no_fill=True, force=False, measure=0)
    manifest, classes = inputs(run, DATA)
    common = ("ultra_trainer", "native_log", "runs", "train", "models/detectors",
              "metrics", "detection_data", "diagnostics")
    code = {"scripts/"+n+".py": digest(BASE / "scripts" / (n+".py")) for n in common}
    for n in ("plan", "augment", "pilot_trainer", "repeat", "repeat_trial"):
        code["pilot/"+n+".py"] = digest(HOME / "scripts" / (n+".py"))
    code["cache"] = cache_info(run.dataset)
    identity = dict(run=run.record, settings=run.settings, code=code,
                    manifest=digest(run.folder(DATA) / run.format / "manifest.json"))
    if step == "resume":
        info = read(run.info)
        check(all(info[k] == v for k, v in identity.items()), "Changed script, manifest or settings")
        if "initial_sha256" in info:
            check(info["initial_sha256"] == digest(run.initial), "Initialization missing or changed")
    else:
        info = dict(**identity, attempts=[])
    packages = ("torch", "torchvision", "ultralytics", "transformers", "accelerate",
                "scipy", "faster-coco-eval", "numpy", "opencv-python")
    attempt = dict(start=now(), fill_uninitialized_memory=False, deterministic_warn_only=True,
                   argv=sys.argv, python=sys.version, platform=platform.platform(),
                   packages={p: version(p) for p in packages})
    info["attempts"].append(attempt)
    info["status"] = "running"
    save_json(run.info, info)
    with (run.results / "console.log").open("a", buffering=1) as log, \
            redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
            with gpu_log(run, torch.device(args.device)):
                exp = RepeatExperiment(run, args, info, manifest, classes)
                if not exp.finished():
                    fit(exp)
                exp.complete()
            info["status"] = "completed"
        except BaseException as exc:
            info["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            traceback.print_exc(file=log)
            raise
        finally:
            attempt.update(end=now(), status=info["status"])
            save_json(run.info, info)
