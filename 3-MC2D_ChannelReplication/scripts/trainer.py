"""EXP-006 adaptations of MC2D trainer and logs; backward/step remain native."""
import hashlib
from itertools import islice
import math
import time
import numpy as np
import torch

from channels import Planes, check_input, split_stem, check_groups
from channel_stats import samples, channels, summarize
from detection_data import loader
from diagnostics import input_layer
from metrics import metrics, precision_recall
from models.detectors import criterion
from native_log import Experiment
from runs import check, read
from plan import environment
from train import now
from ultra_trainer import MC2DTrainer
from update_log import UpdateLog


def verify_order(train_loader, seed, actual):
    """Replay the reference trainer's sample order without touching the training RNG."""
    entries = train_loader.dataset.entries
    rng = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.RandomSampler(entries, generator=rng)
    # Ultralytics 8.4.250 creates an iterator, then a second one for TQDM.
    # Only multiprocessing prefetch advances the first iterator. Replay the
    # batches (including sampler exhaustion on tiny datasets), not a fixed skip.
    prefetch = train_loader.num_workers * (train_loader.prefetch_factor or 0)
    if prefetch:
        batches = torch.utils.data.BatchSampler(sampler, train_loader.batch_size, drop_last=False)
        list(islice(batches, prefetch))
    ids = [entries[i][0] for i in sampler]
    expected = hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()
    check(actual == expected, f"Sample order mismatch: seed={seed}, prefetch={prefetch}, "
                              f"expected={expected}, actual={actual}")


def detect(net, run, batches, device, **kwargs):
    from metrics import detect as common_detect

    def checked():
        for x, ids, labels in batches:
            check_input(x, run)
            yield x, ids, labels

    return common_detect(net, run, checked(), device, **kwargs)


class ChannelExperiment(Experiment):
    def __init__(self, *args):
        super().__init__(*args)
        run = self.run
        self.reference_ids = None
        ref = run.reference()
        if not run.smoke and run.condition != "A" and ref.info.is_file():
            ref_info = read(ref.info)
            if ref_info["status"] == "completed":
                current = environment(self.info["attempts"][-1])
                expected = environment(ref_info["attempts"][-1])
                self.info["reference_environment_matches"] = current == expected
                if current != expected:
                    print("WARNING: environment differs from EXP-001:", current, expected)
                index = ref.results / "input_samples/index.json"
                if index.exists():
                    self.reference_ids = read(index)["ids"]
        self.train = Planes(self.train, run)
        self.val = Planes(self.val, run)
        probe = Planes(self.probe_loader.dataset, run)
        self.probe_loader = loader(probe, run, min(self.args.workers, 2), self.device)
        self.val_loader = loader(self.val, run, min(self.args.workers, 4), self.device)

    def begin(self, epoch):
        super().begin(epoch)
        self.order = hashlib.sha256()
        self.update_log = UpdateLog()

    def inputs(self, images, ids, labels):
        check_input(images, self.run)
        self.update_log.inputs(ids, labels)
        self.order.update(np.asarray(ids, dtype="<i8").tobytes())
        if self.steps == 0:
            if self.epoch == 1:
                # Compare actual Trainer input against independently reloaded PNGs.
                index = {image_id: i for i, (image_id, _) in enumerate(self.train.entries)}
                for image_id, image in zip(ids[:3], images[:3]):
                    original = self.train[index[image_id]][0].permute(2, 0, 1)
                    torch.testing.assert_close(image.cpu(), original.float()/255, rtol=0, atol=1e-7)
                if self.reference_ids is not None:
                    check(list(ids[:3]) == self.reference_ids, "EXP-001 first training IDs differ")
                    self.info["reference_first_ids_verified"] = True
                self.info["input_verified"] = True
            samples(self.run, self.epoch, images, ids, labels, self.train.entries)
        self.batch_size = len(images)

    def gradients_before_clip(self, model):
        # Single GPU, one unscaled BF16/FP32 backward per step. No in-place operations.
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.norms.append(torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True).detach())
        self.gradients.append(channels(input_layer(model, self.run).grad).norm(dim=1).detach())

    def evaluate(self, raw, evaluated, updates, lr, observer=None):
        run = self.run
        check(self.seen == len(self.train) and self.steps == len(self.norms),
              f"Unexpected sample/update counts: {self.seen}, {self.steps}, {len(self.norms)}")
        stats = {"train/" + k: float(v) / self.seen for k, v in self.sums.items()}
        check(all(math.isfinite(v) for v in stats.values()), "Non-finite losses")
        stats.update(summarize(run, self.epoch, input_layer(raw, run), self.initial,
                               self.gradients, self.norms))
        stats.update(self.update_log.save(run, self.epoch, self.norms, updates))
        n = torch.stack(self.norms)
        stats["train/grad_norm"] = float((n[:-1].sum()*self.cfg["batch"] + n[-1]*self.batch_size)/self.seen)
        train_s = time.monotonic() - self.start
        started = time.monotonic()
        losses = {}
        criterion(evaluated, run, self.epoch)
        predictions = detect(evaluated, run, self.val_loader, self.device, losses=losses, observer=observer)
        inferred = time.monotonic()
        scores = metrics(self.gt, predictions) | precision_recall(self.gt, predictions) | losses
        del predictions
        end = time.monotonic()
        probe = metrics(self.probe_gt, detect(evaluated, run, self.probe_loader, self.device))["map"]
        check(math.isfinite(scores["map"]), "Non-finite validation AP")
        self.pending = dict(epoch=self.epoch, **stats, **scores, **lr, updates=updates,
            train_s=train_s, images_s=self.seen/train_s, data_wait_s=self.wait,
            train_images=self.seen, train_batches=self.steps, val_s=end-started,
            start_utc=self.start_utc, end_utc=now(), train_probe_map=probe,
            probe_s=time.monotonic()-end, val_forward_loss_s=inferred-started,
            val_metrics_s=end-inferred, reserved_mib=torch.cuda.max_memory_reserved()/2**20 if self.cuda else 0,
            peak_mib=torch.cuda.max_memory_allocated()/2**20 if self.cuda else 0)
        self.pending["train_probe_minus_val_pt"] = 100 * (probe - scores["map"])
        if scores["map"] > self.best_map:
            self.best_epoch, self.best_map = self.epoch, scores["map"]
        return scores


class ChannelTrainer(MC2DTrainer):
    def get_dataset(self):
        return dict(super().get_dataset(), channels=self.exp.run.channels)

    def build_optimizer(self, model, **kwargs):
        opt = super().build_optimizer(model, **kwargs)
        split_stem(opt, model.model[0].conv.weight, self.exp.run)
        return opt

    def optimizer_step(self):
        group = check_groups(self.optimizer, self.exp.run)
        if not self.exp.steps:
            self.first_lr = group["lr"]
        stem = input_layer(self.model, self.exp.run)
        self.exp.update_log.start(stem, self.optimizer.param_groups)
        super().optimizer_step()
        self.exp.update_log.finish(stem, self.loss, self.exp.batch_size)

    def validate(self):
        group = check_groups(self.optimizer, self.exp.run)
        order = self.exp.order.hexdigest()
        verify_order(self.train_loader, self.exp.run.seed + self.exp.epoch, order)
        out = super().validate()
        self.exp.pending.update(order_sha256=order, order_verified=True,
                                stem_lr_first=self.first_lr, stem_wd=group["weight_decay"])
        return out


def fit(exp):
    cfg = exp.cfg
    args = dict(model=exp.run.yolo_yaml, data=str(exp.run.folder(exp.args.data_root)/"recipe.json"),
                project=str(exp.native.parent), name=exp.native.name, exist_ok=True, pretrained=False,
                device="0" if exp.cuda else "cpu", epochs=cfg["epochs"], batch=cfg["batch"],
                nbs=cfg["batch"], imgsz=max(exp.run.width, exp.run.height), workers=exp.args.workers,
                amp="bf16" if exp.cuda else False, optimizer=cfg["optimizer"], lr0=cfg["lr"], lrf=cfg["lrf"],
                momentum=cfg["betas"][0], weight_decay=cfg["decay"], warmup_epochs=cfg["warmup"],
                warmup_bias_lr=cfg["bias_lr"], cos_lr=True, patience=0, seed=exp.run.seed,
                max_det=cfg["max_det"], conf=cfg["conf"], nms=False, compile=False,
                plots=False, save=True, val=True, close_mosaic=0, multi_scale=0.,
                mosaic=0., mixup=0., copy_paste=0., fliplr=0., flipud=0., hsv_h=0., hsv_s=0.,
                hsv_v=0., translate=0., scale=0., resume=str(exp.resume) if exp.resume else False)
    trainer = ChannelTrainer(exp, args)
    torch.utils.deterministic.fill_uninitialized_memory = not exp.args.no_fill
    trainer.train()
