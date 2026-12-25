"""Native YOLO26 training, including the legacy shared evaluation and probes."""

from collections import defaultdict
from dataclasses import replace
import hashlib
import time
import numpy as np
import torch

from detection_data import loader
from plan import MOT, check, read, DATA, reference
from augment import Augmented, pack, W, H
from native_log import Experiment
from ultra_trainer import MC2DTrainer


class CacheProbe(Augmented):
    """Evaluate the fixed training subset without augmentation or training PNGs."""

    def __getitem__(self, index):
        return super().__getitem__(index)[:3]


class PilotExperiment(Experiment):
    def __init__(self, *args):
        super().__init__(*args)
        crowds = defaultdict(list)
        path = self.run.folder(DATA) / "annotations/instances_train.json"
        for a in read(path)["annotations"]:
            if a["iscrowd"]:
                x, y, w, h = a["bbox"]
                crowds[a["image_id"]].append([-1, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H])
        self.train = Augmented(self.train, self.run, crowds, self.args.force)
        if self.run.dataset == MOT:
            probe = CacheProbe(self.probe_loader.dataset, replace(self.run, method="none"), {})
            self.probe_loader = loader(probe, self.run, min(self.args.workers, 2), self.device)
        self.ref = reference(self.run.format, self.run.dataset)
        check(self.info["initial_sha256"] == read(self.ref.info)["initial_sha256"], "Wrong initial state")

    def begin(self, epoch):
        super().begin(epoch)
        self.train.epoch[0] = epoch
        self.totals = np.zeros(9)
        self.ids = []
        self.wait_times = []

    def inputs(self, images, ids, labels):
        if not self.steps and self.epoch == 1 and not self.run.smoke:
            expected = read(self.ref.results / "input_samples/index.json")["ids"]
            check(list(ids[:3]) == expected, "First IDs differ from EXP-001")
        self.ids.extend(ids)
        super().inputs(images, ids, labels)


class Measured(Exception):
    pass


class PilotTrainer(MC2DTrainer):
    def get_dataloader(self, *args, **kwargs):
        dl = super().get_dataloader(*args, **kwargs)
        if isinstance(dl.dataset, Augmented):
            dl.collate_fn = pack
        return dl

    def preprocess_batch(self, batch):
        self.exp.totals += batch[3]
        return super().preprocess_batch(batch[:3])

    def start_batch(self, trainer):
        old = self.exp.wait
        super().start_batch(trainer)
        self.exp.wait_times.append(self.exp.wait - old)

    def end_batch(self, trainer):
        super().end_batch(trainer)
        exp = self.exp
        args = exp.args
        if args.measure:
            if exp.steps == args.warmup:
                torch.cuda.synchronize()
                self.t0 = time.perf_counter()
                self.totals0 = exp.totals.copy()
                self.tick = time.monotonic()
            if exp.steps == args.warmup + args.measure:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - self.t0
                waits = np.array(exp.wait_times[-args.measure :])
                totals = exp.totals - self.totals0
                samples = args.measure * exp.run.batch_size
                exp.measurement = dict(
                    method=exp.run.method,
                    fmt=exp.run.format,
                    workers=args.workers,
                    force=args.force,
                    steps=args.measure,
                    warmup=args.warmup,
                    images_s=samples / elapsed,
                    batch_ms=elapsed * 1000 / args.measure,
                    wait_ms=1000 * waits.mean(),
                    wait_p95_ms=1000 * np.percentile(waits, 95),
                    wait_pct=100 * waits.sum() / elapsed,
                    apply_pct=100 * totals[0] / samples,
                    frames_per_image=totals[1] / samples,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                    order=hashlib.sha256(np.asarray(exp.ids, dtype="<i8").tobytes()).hexdigest(),
                )
                # End the short benchmark cleanly before the next worker pool.
                self.train_loader._iterator._shutdown_workers()
                raise Measured

    def validate(self):
        exp = self.exp
        # The installed trainer iterates twice. The first prefetch consumes a
        # permutation. Replay both independently of the training generator.
        ids = np.asarray([i for i, _ in exp.train.entries], dtype="<i8")
        gen = torch.Generator().manual_seed(exp.run.seed + exp.epoch)
        sampler = torch.utils.data.RandomSampler(ids, generator=gen)
        from itertools import islice

        dl = self.train_loader
        batches = torch.utils.data.BatchSampler(sampler, dl.batch_size, False)
        list(islice(batches, dl.num_workers * (dl.prefetch_factor or 0)))
        check(np.array_equal(ids[list(sampler)], exp.ids), "Training order mismatch")
        result = super().validate()
        a, frames, removed, crowds, change, alpha, small, medium, large = exp.totals
        exp.pending.update(
            order_verified=True,
            order_sha256=hashlib.sha256(np.asarray(exp.ids, dtype="<i8").tobytes()).hexdigest(),
            boxes_small=int(small),
            boxes_medium=int(medium),
            boxes_large=int(large),
            mixup_alpha_mean=alpha / a if a and exp.run.method == "mixup" else None,
            applied=int(a),
            applied_rate=a / exp.seen,
            rgb_frames=int(frames),
            dropped_boxes_including_crowd=int(removed),
            crowd_boxes=int(crowds),
            mean_pixel_change=change / exp.seen,
            wait_p95_ms=1000 * np.percentile(exp.wait_times, 95),
        )
        return result


def fit(exp):
    cfg = exp.cfg
    args = dict(
        model=exp.run.yolo_yaml,
        data=str(exp.run.folder(exp.args.data_root) / "recipe.json"),
        project=str(exp.native.parent),
        name=exp.native.name,
        exist_ok=True,
        pretrained=False,
        device="0" if exp.cuda else "cpu",
        epochs=cfg["epochs"],
        batch=cfg["batch"],
        nbs=cfg["batch"],
        imgsz=max(exp.run.width, exp.run.height),
        workers=exp.args.workers,
        amp="bf16" if exp.cuda else False,
        optimizer=cfg["optimizer"],
        lr0=cfg["lr"],
        lrf=cfg["lrf"],
        momentum=cfg["betas"][0],
        weight_decay=cfg["decay"],
        warmup_epochs=cfg["warmup"],
        warmup_bias_lr=cfg["bias_lr"],
        cos_lr=True,
        patience=0,
        seed=exp.run.seed,
        max_det=cfg["max_det"],
        conf=cfg["conf"],
        nms=False,
        compile=False,
        plots=False,
        save=True,
        val=True,
        close_mosaic=0,
        multi_scale=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        translate=0.0,
        scale=0.0,
        resume=str(exp.resume) if exp.resume else False,
    )
    trainer = PilotTrainer(exp, args)
    torch.utils.deterministic.fill_uninitialized_memory = not exp.args.no_fill
    trainer.train()
